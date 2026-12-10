#include "handlers.h"
#include "failure.h"
#include "http.h"
#include "instance.h"
#include "models/instances.h"
#include "models/serving.h"
#include "decision.h"
#include "protocol.h"
#include <charconv>
#include <map>

namespace tyloi::server {
namespace {
using json = nlohmann::json;
struct Generation {
    StreamSlot slot;
    std::shared_ptr<tyloi::protocol::CompletionStream> completion;
    explicit Generation(std::shared_ptr<std::atomic<std::size_t>> count) : slot(std::move(count)) {}
};

json chunk(const std::string& id, std::int64_t created, const std::string& model, json delta, json finish = nullptr) {
    return {{"id", "chatcmpl-" + id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model},
        {"choices", json::array({{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", std::move(finish)}}})}};
}
bool sse(httplib::DataSink& sink, const json& value) {
    const auto text = "data: " + value.dump() + "\n\n";
    return sink.write(text.data(), text.size());
}
}

void compat_root(const Services&, const httplib::Request& request, httplib::Response& response) {
    set_json(response, {{"status", "ok"}, {"service", "tyloinfer-server"},
        {"endpoints", {"/v1/models", anthropic_request(request) ? "/v1/messages" : "/v1/chat/completions"}}});
}

void compat_models(const Services& services, const httplib::Request& request, httplib::Response& response) {
    auto& models = services.instances;
    auto data = json::array();
    const bool anthropic = anthropic_request(request);
    for (const auto& name : models.names()) {
        if (anthropic) data.push_back({{"id", name}, {"type", "model"}, {"display_name", name}, {"created_at", "1970-01-01T00:00:00Z"}});
        else data.push_back({{"id", name}, {"object", "model"}, {"created", 0}, {"owned_by", "mfq"}});
    }
    if (anthropic) {
        unsigned limit = 20;
        if (request.has_param("limit")) {
            const auto value = request.get_param_value("limit");
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), limit);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || !limit || limit > 1000)
                throw ApiError(400, "invalid_request", "limit must be between 1 and 1000");
        }
        std::size_t begin = 0, end = data.size();
        for (const auto* cursor : {"after_id", "before_id"}) if (request.has_param(cursor)) {
            const auto id = request.get_param_value(cursor);
            const auto found = std::find_if(data.begin(), data.end(), [&](const json& value) { return value.at("id") == id; });
            if (found == data.end()) throw ApiError(400, "invalid_request", "unknown model cursor");
            const auto index = static_cast<std::size_t>(found - data.begin());
            if (std::string_view(cursor) == "after_id") begin = index + 1;
            else end = index;
        }
        auto page = json::array();
        for (auto i = begin; i < end && page.size() < limit; ++i) page.push_back(data[i]);
        set_json(response, {{"data", page}, {"has_more", begin + page.size() < end},
            {"first_id", page.empty() ? json(nullptr) : page.front().at("id")}, {"last_id", page.empty() ? json(nullptr) : page.back().at("id")}});
        return;
    }
    set_json(response, {{"object", "list"}, {"data", std::move(data)}});
}

void compat_model(const Services& services, const httplib::Request& request, httplib::Response& response) {
    auto& models = services.instances;
    const std::string model = request.matches[1];
    const auto names = models.names();
    if (std::find(names.begin(), names.end(), model) == names.end()) models.get(model);
    set_json(response, {{"id", model}, {"type", "model"}, {"display_name", model}, {"created_at", "1970-01-01T00:00:00Z"}});
}

void inference_cancel(const Services& services, const httplib::Request& request, httplib::Response& response) {
    auto& models = services.instances;
    const auto body = parse_json(request);
    if (!body.is_object() || body.size() != 1 || !body.contains("instance_id") || !body["instance_id"].is_string())
        throw ApiError(400, "invalid_request", "cancel requires an instance_id");
    const auto instance = models.get(normalize_uuid(body["instance_id"].get<std::string>()));
    set_json(response, {{"cancel_requested", instance->cancel(normalize_uuid(request.matches[1]))}});
}

void decisions(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto body = parse_json(request);
    auto decision = tyloi::protocol::parse_decision_request(body);
    if (decision.model.empty())
        throw ApiError(400, "invalid_request", "model must select a registered decision model or loaded instance");
    StreamSlot slot(services.streams);
    const auto instance = services.instances.acquire(decision.model, request.is_connection_closed);
    const auto capabilities = instance->snapshot().capabilities;
    if (!capabilities.decisions)
        throw ApiError(501, "decisions_unavailable", "decision reads are unavailable for this model");
    if (capabilities.model_type == "lfm3_d1")
        decision = tyloi::protocol::parse_d1_decision_request(nlohmann::ordered_json::parse(request.body));
    engine::EngineRequest work;
    const auto id = work.id = normalize_uuid({});
    work.decision = std::move(decision.input);
    auto outbox = instance->submit(std::move(work));
    response.set_header("X-Request-ID", id);
    const auto reads = tyloi::protocol::collect_decisions(
        *outbox, request.is_connection_closed, [&] { instance->cancel(id); });
    set_json(response, tyloi::protocol::decision_result_json(decision, reads, instance->model));
}

void chat_completions(const Services& services, const httplib::Request& request, httplib::Response& response) {
    auto& models = services.instances;
    const auto active = services.streams;
    auto body = parse_json(request);
    if (!body.is_object() || !body.contains("model") || !body["model"].is_string())
        throw ApiError(400, "invalid_request", "model must select a registered model or loaded instance");
    if (request.has_header("x-tyloinfer-output-budget")) {
        const auto budget = request.get_header_value("x-tyloinfer-output-budget");
        if (budget == "default") {
            body.erase("max_tokens");
            body.erase("max_completion_tokens");
        } else {
            std::int32_t limit = 0;
            const auto parsed = std::from_chars(budget.data(), budget.data() + budget.size(), limit);
            if (parsed.ec != std::errc{} || parsed.ptr != budget.data() + budget.size() || limit <= 0)
                throw ApiError(400, "invalid_request", "invalid X-TyloInfer-Output-Budget");
            body["max_completion_tokens"] = limit;
        }
    }
    const auto model = body["model"].get<std::string>();
    MfqSamplingParams validation; validation.temperature = 0; validation.top_p = 1; validation.top_k = 1;
    tyloi::protocol::parse_input(body, true, validation);
    auto generation = std::make_shared<Generation>(active);
    auto instance = models.acquire(model, request.is_connection_closed);
    auto input = tyloi::protocol::parse_input(body, true, instance->sampling());
    const bool stream = input.stream, include_usage = input.include_usage;
    const auto id = normalize_uuid({});
    const auto created = tyloi::protocol::unix_time_seconds();
    auto outbox = instance->submit({id, std::move(input)});
    auto completion = generation->completion = std::make_shared<tyloi::protocol::CompletionStream>(
        std::move(outbox), stream, [instance, id] { instance->cancel(id); });
    response.set_header("X-Request-ID", id);
    auto disconnected = request.is_connection_closed;
    if (!stream) {
        while (completion->next()) if (disconnected()) { completion->cancel(); return; }
        const auto& result = completion->result;
        if (result.cancelled) throw ApiError(409, "request_cancelled", "native generation was cancelled");
        record_serving_request(services.storage, instance->id, id, instance->model, completion->prompt_tokens, result, completion->metrics);
        json message{{"role", "assistant"}, {"content", result.text}};
        if (!result.reasoning_text.empty()) message["reasoning_content"] = result.reasoning_text;
        if (!result.tool_calls.empty()) {
            message["tool_calls"] = json::array();
            for (const auto& call : result.tool_calls)
                message["tool_calls"].push_back({{"id", call.id}, {"type", "function"}, {"function", {{"name", call.name}, {"arguments", call.arguments}}}});
        }
        set_json(response, {{"id", "chatcmpl-" + id}, {"object", "chat.completion"}, {"created", created}, {"model", model},
            {"choices", json::array({{{"index", 0}, {"message", std::move(message)}, {"finish_reason", result.finish_reason}}})},
            {"usage", tyloi::protocol::usage_json(completion->prompt_tokens, result.completion_tokens, completion->metrics.cached_tokens)}});
        return;
    }
    response.set_header("Cache-Control", "no-cache");
    response.set_header("X-Accel-Buffering", "no");
    response.set_chunked_content_provider("text/event-stream; charset=utf-8",
        [generation, instance, &storage = services.storage, id, created, model, include_usage, disconnected](std::size_t, httplib::DataSink& sink) {
            const auto& completion = generation->completion;
            try {
                std::map<std::size_t, common_chat_tool_call> identities;
                // Convert complete native identities to append-only OpenAI field fragments.
                const auto identity_delta = [](std::string & previous, std::string & value) {
                    auto fragment = tyloi::protocol::identity_fragment(previous, value);
                    if (!fragment)
                        throw ApiError(502, "invalid_tool_output", "native tool identity changed after it was streamed");
                    value = std::move(*fragment);
                };
                if (!sse(sink, chunk(id, created, model, {{"role", "assistant"}}))) return false;
                while (auto diffs = completion->next()) {
                    if (disconnected()) { completion->cancel(); return false; }
                    for (auto& diff : *diffs) {
                        if (diff.tool_call_index != std::string::npos) {
                            auto& identity = identities[diff.tool_call_index];
                            identity_delta(identity.id, diff.tool_call_delta.id);
                            identity_delta(identity.name, diff.tool_call_delta.name);
                        }
                        auto delta = tyloi::protocol::chat_diff_json(diff);
                        if (!delta.empty() && !sse(sink, chunk(id, created, model, std::move(delta)))) {
                            completion->cancel(); return false;
                        }
                    }
                }
                if (completion->result.cancelled) throw ApiError(409, "request_cancelled", "native generation was cancelled");
                record_serving_request(storage, instance->id, id, instance->model, completion->prompt_tokens, completion->result, completion->metrics);
                if (!sse(sink, chunk(id, created, model, json::object(), completion->result.finish_reason))) return false;
                if (include_usage) {
                    auto usage = chunk(id, created, model, json::object());
                    usage["choices"] = json::array();
                    usage["usage"] = tyloi::protocol::usage_json(completion->prompt_tokens, completion->result.completion_tokens, completion->metrics.cached_tokens);
                    if (!sse(sink, usage)) return false;
                }
                constexpr char done[] = "data: [DONE]\n\n";
                if (!sink.write(done, sizeof(done) - 1)) return false;
            } catch (...) {
                sse(sink, compat_error(describe_failure(std::current_exception()), false));
            }
            sink.done();
            return true;
        }, [generation](bool) {});
}

}
