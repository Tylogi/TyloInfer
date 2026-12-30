#include "inference.h"

#include "engine/engine.h"
#include "engine/requests/request.h"
#include "engine/requests/result.h"
#include "media.h"
#include "runtime.h"
#include "transport/rpc/transport.h"
#include "worker.grpc.pb.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace tyloi::worker {
namespace {
using json = nlohmann::ordered_json;
using ::MfqSamplingParams;

constexpr std::size_t max_request_text = 262144;
constexpr std::size_t max_continuations = 64;
constexpr std::size_t max_continuation_text = 65536;
constexpr std::size_t max_constraint_json = 1 << 20;

grpc::Status failure(grpc::ServerContext& context, grpc::StatusCode status, ErrorCode code, std::string message,
                     std::string field = {}) {
    ErrorDetail detail;
    detail.set_code(code);
    detail.set_message(message);
    if (!field.empty())
        (*detail.mutable_metadata())["field_path"] = std::move(field);
    return rpc::failure(context, status, detail);
}

grpc::Status invalid(grpc::ServerContext& context, std::string message, std::string field = {}) {
    return failure(context, grpc::StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, std::move(message),
                   std::move(field));
}

grpc::Status unavailable(grpc::ServerContext& context, std::string message) {
    return failure(context, grpc::StatusCode::FAILED_PRECONDITION, ERROR_CODE_MODEL_UNSUPPORTED, std::move(message));
}

std::string json_error(const char* field, const std::exception& error) {
    return std::string(field) + " must contain valid JSON: " + error.what();
}

void validate_instance(const Runtime& runtime, const std::string& instance_id, grpc::ServerContext& context) {
    if (instance_id.empty())
        throw std::invalid_argument("instance_id is required");
    const auto& spec = runtime.spec();
    if (spec.has_instance_id() && !spec.instance_id().empty() && spec.instance_id() != instance_id)
        throw std::invalid_argument("instance_id does not identify this worker");
    if (context.IsCancelled())
        throw grpc::Status(grpc::StatusCode::CANCELLED, "request cancelled");
}

template <class Proto> void validate_nonempty_bounded(const Proto& value, std::size_t limit, const char* field) {
    if (value.empty() || value.size() > limit)
        throw std::invalid_argument(std::string(field) + " must be nonempty and at most " + std::to_string(limit) +
                                    " bytes");
}

void apply_sampling(const SamplingParams& source, MfqSamplingParams& target) {
    if (source.has_max_tokens()) {
        if (source.max_tokens() < 1)
            throw std::invalid_argument("max_tokens must be positive");
        target.max_tokens = source.max_tokens();
    }
    if (source.has_temperature()) {
        if (!std::isfinite(source.temperature()) || source.temperature() < 0.0 || source.temperature() > 10.0)
            throw std::invalid_argument("temperature must be in [0, 10]");
        target.temperature = source.temperature();
    }
    if (source.has_top_k()) {
        if (source.top_k() < 0 || source.top_k() > 1024)
            throw std::invalid_argument("top_k must be in [0, 1024]");
        target.top_k = source.top_k();
    }
    if (source.has_top_p()) {
        if (!std::isfinite(source.top_p()) || source.top_p() <= 0.0 || source.top_p() > 1.0)
            throw std::invalid_argument("top_p must be in (0, 1]");
        target.top_p = source.top_p();
    }
    if (source.has_presence_penalty()) {
        if (!std::isfinite(source.presence_penalty()) || source.presence_penalty() < -2.0 ||
            source.presence_penalty() > 2.0)
            throw std::invalid_argument("presence_penalty must be in [-2, 2]");
        target.presence_penalty = source.presence_penalty();
    }
    if (source.has_frequency_penalty()) {
        if (!std::isfinite(source.frequency_penalty()) || source.frequency_penalty() < -2.0 ||
            source.frequency_penalty() > 2.0)
            throw std::invalid_argument("frequency_penalty must be in [-2, 2]");
        target.frequency_penalty = source.frequency_penalty();
    }
    if (source.has_repetition_penalty()) {
        if (!std::isfinite(source.repetition_penalty()) || source.repetition_penalty() <= 0.0 ||
            source.repetition_penalty() > 10.0)
            throw std::invalid_argument("repetition_penalty must be in (0, 10]");
        target.repetition_penalty = source.repetition_penalty();
    }
    if (source.has_enable_thinking())
        target.enable_thinking = source.enable_thinking();
    if (source.has_enable_vision())
        target.enable_vision = source.enable_vision();
    if (source.has_enable_mtp())
        target.enable_mtp = source.enable_mtp();
    if (source.has_mtp_max_draft_tokens()) {
        if (source.mtp_max_draft_tokens() < 1 || source.mtp_max_draft_tokens() > 7)
            throw std::invalid_argument("mtp_max_draft_tokens must be in [1, 7]");
        target.mtp_max_draft_tokens = source.mtp_max_draft_tokens();
    }
    if (source.has_seed())
        target.seed = source.seed();
    if (source.stop_sequences_size() > 16)
        throw std::invalid_argument("stop_sequences accepts at most 16 strings");
    for (const auto& stop : source.stop_sequences()) {
        if (stop.empty())
            throw std::invalid_argument("stop_sequences entries must be nonempty");
    }
    if (target.temperature > 0.0 && target.top_k == 0 && target.top_p < 1.0)
        throw std::invalid_argument("top_p below 1 requires top_k above 0 in this sampler");
}

std::vector<engine::Tool> parse_tools(const ChatInput& source) {
    std::vector<engine::Tool> result;
    if (source.tools_json().empty())
        return result;
    if (source.tools_json().size() > max_constraint_json)
        throw std::invalid_argument("tools_json is too large");
    json tools;
    try {
        tools = json::parse(source.tools_json());
    } catch (const std::exception& error) {
        throw std::invalid_argument(json_error("tools_json", error));
    }
    if (!tools.is_array() || tools.size() > 128)
        throw std::invalid_argument("tools_json must be an array of at most 128 tools");
    result.reserve(tools.size());
    for (const auto& tool : tools) {
        if (!tool.is_object() || tool.value("type", std::string{}) != "function" || !tool.contains("function") ||
            !tool.at("function").is_object())
            throw std::invalid_argument("tools_json entries must be function tools");
        const auto& function = tool.at("function");
        if (!function.contains("name") || !function.at("name").is_string() ||
            function.at("name").get<std::string>().empty() || function.at("name").get<std::string>().size() > 256)
            throw std::invalid_argument("tool function name must be nonempty and at most 256 bytes");
        if (function.contains("description") && !function.at("description").is_string())
            throw std::invalid_argument("tool description must be a string");
        json parameters = function.value("parameters", json::object());
        if (!parameters.is_object())
            throw std::invalid_argument("tool parameters must be a JSON object");
        result.push_back(
            {function.at("name").get<std::string>(), function.value("description", ""), parameters.dump()});
    }
    return result;
}

engine::ToolChoice parse_tool_choice(const ChatInput& source, std::vector<engine::Tool>& tools) {
    if (source.tool_choice_json().empty())
        return engine::ToolChoice::Auto;
    if (source.tool_choice_json().size() > max_constraint_json)
        throw std::invalid_argument("tool_choice_json is too large");
    json choice;
    try {
        choice = json::parse(source.tool_choice_json());
    } catch (const std::exception& error) {
        throw std::invalid_argument(json_error("tool_choice_json", error));
    }
    if (choice.is_string()) {
        const auto value = choice.get<std::string>();
        if (value == "auto")
            return engine::ToolChoice::Auto;
        if (value == "none")
            return engine::ToolChoice::None;
        if (value == "required")
            return engine::ToolChoice::Required;
        throw std::invalid_argument("tool_choice_json must be auto, none, required, or a function selector");
    }
    if (!choice.is_object() || choice.value("type", std::string{}) != "function" || !choice.contains("function") ||
        !choice.at("function").is_object() || !choice.at("function").contains("name") ||
        !choice.at("function").at("name").is_string())
        throw std::invalid_argument("named tool choice must select a function name");
    const auto name = choice.at("function").at("name").get<std::string>();
    const auto selected =
        std::find_if(tools.begin(), tools.end(), [&](const engine::Tool& tool) { return tool.name == name; });
    if (selected == tools.end())
        throw std::invalid_argument("named tool choice does not match a supplied tool");
    const auto chosen = *selected;
    tools = {chosen};
    return engine::ToolChoice::Required;
}

void apply_message(const ChatMessage& source, engine::Message& target) {
    if (source.role().empty())
        throw std::invalid_argument("chat message role must be nonempty");
    target.role = source.role();
    target.content = source.content();
    if (source.has_reasoning_content())
        target.reasoning_content = source.reasoning_content();
    if (source.has_tool_call_id())
        target.tool_call_id = source.tool_call_id();
    for (const auto& call : source.tool_calls()) {
        if (call.name().empty())
            throw std::invalid_argument("tool call name must be nonempty");
        target.tool_calls.push_back({call.name(), call.arguments_json(), call.id()});
    }
    if (target.content.empty() && target.tool_calls.empty() && target.role != "assistant")
        throw std::invalid_argument("chat message must contain content or tool calls");
}

engine::ReasoningFormat reasoning_format(std::string_view value) {
    if (value.empty() || value == "auto")
        return engine::ReasoningFormat::Auto;
    if (value == "none")
        return engine::ReasoningFormat::None;
    if (value == "deepseek")
        return engine::ReasoningFormat::DeepSeek;
    if (value == "deepseek-legacy")
        return engine::ReasoningFormat::DeepSeekLegacy;
    throw std::invalid_argument("unknown reasoning_format");
}

engine::Continuation continuation(bool enabled) {
    return enabled ? engine::Continuation::Auto : engine::Continuation::None;
}

engine::ChatInput parse_chat(const ChatInput& source, const MfqSamplingParams& sampling) {
    if (source.messages_size() == 0)
        throw std::invalid_argument("chat.messages must be nonempty");
    engine::ChatInput result;
    auto& input = result.template_inputs;
    input.enable_thinking = sampling.enable_thinking;
    input.grammar = source.has_grammar_gbnf() ? source.grammar_gbnf() : "";
    if (input.grammar.size() > max_constraint_json)
        throw std::invalid_argument("grammar_gbnf is too large");
    if (source.has_json_schema() && !source.json_schema().empty()) {
        if (source.json_schema().size() > max_constraint_json)
            throw std::invalid_argument("json_schema is too large");
        try {
            const auto schema = json::parse(source.json_schema());
            if (!schema.is_object())
                throw std::invalid_argument("json_schema must be a JSON object");
            input.json_schema = schema.dump();
        } catch (const std::exception& error) {
            if (std::string(error.what()) == "json_schema must be a JSON object")
                throw;
            throw std::invalid_argument(json_error("json_schema", error));
        }
    }
    if (!input.grammar.empty() && !input.json_schema.empty())
        throw std::invalid_argument("grammar_gbnf and json_schema cannot both be specified");
    input.reasoning_format = reasoning_format(source.has_reasoning_format() ? source.reasoning_format() : "");
    input.continue_final_message = continuation(source.has_continuation() && source.continuation());
    input.tools = parse_tools(source);
    input.tool_choice = parse_tool_choice(source, input.tools);
    if (input.tool_choice == engine::ToolChoice::Required && input.tools.empty())
        throw std::invalid_argument("required tool choice needs at least one tool");
    if (source.has_parallel_tool_calls())
        input.parallel_tool_calls = source.parallel_tool_calls();
    for (const auto& item : source.chat_template_kwargs())
        input.chat_template_kwargs[item.first] = item.second;
    input.messages.reserve(source.messages_size());
    for (const auto& message : source.messages()) {
        engine::Message converted;
        apply_message(message, converted);
        input.messages.push_back(std::move(converted));
    }
    return result;
}

MfqPromptCachePlan parse_cache_plan(const GenerateRequest& source, bool& enabled) {
    MfqPromptCachePlan result;
    enabled = true;
    if (!source.has_cache_plan())
        return result;
    const auto& cache = source.cache_plan();
    result.session_id = cache.session_id();
    if (!cache.cache_salt().empty())
        throw std::invalid_argument("cache_plan.cache_salt is not supported by this worker");
    if (result.session_id.size() > 128 ||
        !std::all_of(result.session_id.begin(), result.session_id.end(), [](unsigned char value) {
            return std::isalnum(value) || value == '-' || value == '_' || value == '.' || value == ':';
        }))
        throw std::invalid_argument("cache_plan.session_id must contain safe identifier bytes");
    if (cache.has_read_prefix_cache() && !cache.read_prefix_cache())
        enabled = false;
    if (cache.has_write_prefix_cache() && !cache.write_prefix_cache())
        enabled = false;
    return result;
}

engine::EngineRequest make_request(const GenerateRequest& source) {
    if (source.request_id().empty() || source.request_id().size() > 128)
        throw std::invalid_argument("request_id must contain 1-128 bytes");

    engine::EngineRequest result;
    result.id = source.request_id();
    result.input.stream = true;
    result.input.chat = source.input_case() == GenerateRequest::kChat;
    result.input.default_output_limit = !source.sampling().has_max_tokens();
    if (source.has_sampling())
        apply_sampling(source.sampling(), result.input.sampling);
    if (source.has_sampling())
        for (const auto& stop : source.sampling().stop_sequences())
            result.input.stops.push_back(stop);
    result.input.cache_plan = parse_cache_plan(source, result.input.prefix_cache_enabled);
    switch (source.input_case()) {
    case GenerateRequest::kChat:
        result.input.chat_input = parse_chat(source.chat(), result.input.sampling);
        break;
    case GenerateRequest::kRawPrompt:
        validate_nonempty_bounded(source.raw_prompt(), max_request_text, "raw_prompt");
        result.input.chat = false;
        result.input.prompt = source.raw_prompt();
        break;
    case GenerateRequest::kTokenIds:
        if (source.token_ids().ids_size() == 0)
            throw std::invalid_argument("token_ids must be nonempty");
        result.input.chat = false;
        result.token_ids.assign(source.token_ids().ids().begin(), source.token_ids().ids().end());
        break;
    case GenerateRequest::INPUT_NOT_SET:
        throw std::invalid_argument("Generate input is required");
    }
    return result;
}

std::unordered_set<std::int64_t> stop_token_ids(const GenerateRequest& source) {
    std::unordered_set<std::int64_t> result;
    if (!source.has_sampling())
        return result;
    for (const auto id : source.sampling().stop_token_ids()) {
        if (id < 0)
            throw std::invalid_argument("stop_token_ids must be non-negative");
        result.insert(id);
    }
    return result;
}

InferenceMetrics metrics(const engine::Completed& event) {
    InferenceMetrics output;
    output.set_prompt_tokens(static_cast<std::int32_t>(event.usage.prompt_tokens));
    output.set_completion_tokens(static_cast<std::int32_t>(event.usage.completion_tokens));
    output.set_prefill_ms(event.metrics.prefill_ms);
    output.set_cached_tokens(static_cast<std::int32_t>(event.metrics.cached_tokens));
    output.set_mtp_accepted_tokens(static_cast<std::int32_t>(event.metrics.mtp.accepted_tokens));
    output.set_mtp_proposed_tokens(static_cast<std::int32_t>(event.metrics.mtp.drafted_tokens));
    const auto decode_ms =
        event.metrics.saw_token
            ? std::chrono::duration<double, std::milli>(event.metrics.last_token - event.metrics.first_token).count()
            : 0.0;
    output.set_decode_ms(decode_ms);
    output.set_tokens_per_second(
        decode_ms > 0.0 ? 1000.0 * static_cast<double>(event.usage.completion_tokens) / decode_ms : 0.0);
    return output;
}

bool write_delta(grpc::ServerWriter<GenerateEvent>& writer, const std::vector<engine::MessageDiff>& diffs) {
    if (diffs.empty())
        return true;
    MessageDelta delta;
    for (const auto& diff : diffs) {
        delta.set_content_delta(delta.content_delta() + diff.content_delta);
        delta.set_reasoning_delta(delta.reasoning_delta() + diff.reasoning_content_delta);
        if (diff.tool_call_index == std::string::npos)
            continue;
        auto* call = delta.add_tool_call_deltas();
        call->set_index(static_cast<std::int32_t>(diff.tool_call_index));
        if (!diff.tool_call_delta.id.empty())
            call->set_id(diff.tool_call_delta.id);
        if (!diff.tool_call_delta.name.empty())
            call->set_name(diff.tool_call_delta.name);
        if (!diff.tool_call_delta.arguments.empty())
            call->set_arguments_delta(diff.tool_call_delta.arguments);
    }
    GenerateEvent event;
    *event.mutable_delta() = std::move(delta);
    return writer.Write(event);
}

class ActiveRequest {
  public:
    ActiveRequest(const engine::ScheduledEngine& engine, std::string id, std::shared_ptr<engine::Output> output)
        : engine_(engine), id_(std::move(id)), output_(std::move(output)) {}
    ~ActiveRequest() { cancel_and_drain(); }

    void finished() noexcept { done_ = true; }
    void cancel_and_drain() noexcept {
        if (done_ || !output_ || output_->done()) {
            done_ = true;
            return;
        }
        try {
            engine_.cancel_async(id_);
            while (!output_->done())
                (void)output_->wait_for(std::chrono::milliseconds(100));
        } catch (...) {
            // The scheduler owns the final cleanup when it is already stopping.
        }
        done_ = true;
    }

  private:
    const engine::ScheduledEngine& engine_;
    std::string id_;
    std::shared_ptr<engine::Output> output_;
    bool done_ = false;
};

class InferenceService final : public MediaService {
  public:
    InferenceService(std::function<std::shared_ptr<Runtime>()> acquire, Authorize authorize)
        : MediaService(std::move(acquire), std::move(authorize)) {}

    grpc::Status Generate(grpc::ServerContext* context, const GenerateRequest* request,
                          grpc::ServerWriter<GenerateEvent>* writer) override {
        if (auto status = authorize_(*context); !status.ok())
            return status;
        std::shared_ptr<Runtime> runtime;
        try {
            runtime = acquire_();
            if (!runtime)
                return failure(*context, grpc::StatusCode::UNAVAILABLE, ERROR_CODE_INSTANCE_NOT_FOUND,
                               "worker instance is not loaded");
            validate_instance(*runtime, request->instance_id(), *context);
            auto submitted = make_request(*request);
            if (!request->media().empty())
                attach_media(request->media(), submitted, *runtime, runtime->engine().info());
            submitted.input.stop_token_ids = stop_token_ids(*request);
            const auto& speculative = runtime->spec().speculative();
            if (!request->sampling().has_enable_mtp() && speculative.has_enable_mtp() && !speculative.has_draft_model())
                submitted.input.sampling.enable_mtp = speculative.enable_mtp();
            if (!request->sampling().has_mtp_max_draft_tokens() && speculative.has_mtp_max_draft_tokens())
                submitted.input.sampling.mtp_max_draft_tokens = speculative.mtp_max_draft_tokens();
            auto output = runtime->engine().submit(std::move(submitted));
            ActiveRequest active(runtime->engine(), request->request_id(), output);
            bool terminal = false;
            while (!terminal) {
                if (context->IsCancelled()) {
                    active.cancel_and_drain();
                    return grpc::Status(grpc::StatusCode::CANCELLED, "request cancelled");
                }
                for (auto& event : output->wait_for(std::chrono::milliseconds(100))) {
                    if (context->IsCancelled()) {
                        active.cancel_and_drain();
                        return grpc::Status(grpc::StatusCode::CANCELLED, "request cancelled");
                    }
                    if (auto* progress = std::get_if<engine::PrefillProgress>(&event.data)) {
                        PrefillProgress value;
                        value.set_processed_tokens(static_cast<std::int32_t>(progress->timing.prompt_tokens));
                        value.set_total_tokens(static_cast<std::int32_t>(progress->timing.prompt_tokens));
                        value.set_cached_tokens(0);
                        GenerateEvent event;
                        *event.mutable_prefill() = std::move(value);
                        if (!writer->Write(event)) {
                            active.cancel_and_drain();
                            return grpc::Status(grpc::StatusCode::CANCELLED, "client disconnected");
                        }
                    } else if (auto* delta = std::get_if<engine::OutputDelta>(&event.data)) {
                        if (!write_delta(*writer, delta->diffs)) {
                            active.cancel_and_drain();
                            return grpc::Status(grpc::StatusCode::CANCELLED, "client disconnected");
                        }
                    } else if (auto* completed = std::get_if<engine::Completed>(&event.data)) {
                        GenerateCompleted value;
                        value.set_finish_reason(completed->finish_reason);
                        *value.mutable_metrics() = metrics(*completed);
                        GenerateEvent event;
                        *event.mutable_completed() = std::move(value);
                        if (!writer->Write(event)) {
                            active.cancel_and_drain();
                            return grpc::Status(grpc::StatusCode::CANCELLED, "client disconnected");
                        }
                        terminal = true;
                    } else if (auto* cancelled = std::get_if<engine::Cancelled>(&event.data)) {
                        GenerateCompleted value;
                        value.set_finish_reason("cancelled");
                        engine::Completed completed;
                        completed.usage = cancelled->usage;
                        completed.metrics = cancelled->metrics;
                        *value.mutable_metrics() = metrics(completed);
                        GenerateEvent event;
                        *event.mutable_completed() = std::move(value);
                        writer->Write(event);
                        terminal = true;
                    } else if (auto* failed = std::get_if<engine::Failed>(&event.data)) {
                        active.finished();
                        if (failed->code == "invalid_request")
                            return invalid(*context, failed->message);
                        if (failed->code == "unsupported_input")
                            return unavailable(*context, failed->message);
                        if (failed->code == "prefix_cache_miss")
                            return failure(*context, grpc::StatusCode::FAILED_PRECONDITION,
                                           ERROR_CODE_PREFIX_CACHE_MISS, failed->message);
                        if (failed->code == "resource_exhausted")
                            return failure(*context, grpc::StatusCode::RESOURCE_EXHAUSTED, ERROR_CODE_UNSPECIFIED,
                                           failed->message);
                        return failure(*context, grpc::StatusCode::INTERNAL, ERROR_CODE_UNSPECIFIED, failed->message);
                    }
                }
            }
            active.finished();
            return grpc::Status::OK;
        } catch (const grpc::Status& status) {
            return status;
        } catch (const std::invalid_argument& error) {
            return invalid(*context, error.what());
        } catch (const std::exception& error) {
            if (context->IsCancelled())
                return grpc::Status::CANCELLED;
            return unavailable(*context, error.what());
        }
    }

    grpc::Status CountTokens(grpc::ServerContext* context, const CountTokensRequest* request,
                             CountTokensResponse* response) override {
        if (auto status = authorize_(*context); !status.ok())
            return status;
        try {
            auto runtime = acquire_();
            if (!runtime)
                return failure(*context, grpc::StatusCode::UNAVAILABLE, ERROR_CODE_INSTANCE_NOT_FOUND,
                               "worker instance is not loaded");
            validate_instance(*runtime, request->instance_id(), *context);
            engine::CountTokens count;
            if (request->input_case() == CountTokensRequest::kRawPrompt) {
                if (request->raw_prompt().size() > max_request_text)
                    return invalid(*context, "raw_prompt is too long", "raw_prompt");
                count.prompt = request->raw_prompt();
            } else if (request->input_case() == CountTokensRequest::kChat) {
                MfqSamplingParams sampling;
                count.chat = parse_chat(request->chat(), sampling);
            } else {
                return invalid(*context, "CountTokens input is required");
            }
            const auto result = std::get<engine::TokenCount>(runtime->engine().control(std::move(count)));
            response->set_token_count(static_cast<std::int32_t>(result.prompt_tokens));
            response->set_context_size(result.context_size);
            return grpc::Status::OK;
        } catch (const grpc::Status& status) {
            return status;
        } catch (const std::invalid_argument& error) {
            return invalid(*context, error.what());
        } catch (const std::exception& error) {
            if (context->IsCancelled())
                return grpc::Status::CANCELLED;
            return unavailable(*context, error.what());
        }
    }

    grpc::Status Score(grpc::ServerContext* context, const ScoreRequest* request, ScoreResponse* response) override {
        if (auto status = authorize_(*context); !status.ok())
            return status;
        try {
            auto runtime = acquire_();
            if (!runtime)
                return failure(*context, grpc::StatusCode::UNAVAILABLE, ERROR_CODE_INSTANCE_NOT_FOUND,
                               "worker instance is not loaded");
            validate_instance(*runtime, request->instance_id(), *context);
            validate_nonempty_bounded(request->prompt(), max_request_text, "prompt");
            if (request->continuations_size() == 0 ||
                static_cast<std::size_t>(request->continuations_size()) > max_continuations)
                return invalid(*context, "continuations must contain 1-64 entries", "continuations");
            for (const auto& continuation : request->continuations())
                validate_nonempty_bounded(continuation, max_continuation_text, "continuations");
            if (!runtime->engine().info().probability)
                return failure(*context, grpc::StatusCode::UNIMPLEMENTED, ERROR_CODE_MODEL_UNSUPPORTED,
                               "probability scoring is unavailable for this model");
            const auto result = std::get<engine::LikelihoodResult>(runtime->engine().control(
                engine::ScoreText{request->prompt(),
                                  {request->continuations().begin(), request->continuations().end()},
                                  request->next_token(),
                                  [context] { return context->IsCancelled(); }}));
            if (result.scores.size() != static_cast<std::size_t>(request->continuations_size()))
                throw std::runtime_error("engine returned an incomplete continuation score result");
            response->set_prompt_tokens(static_cast<std::uint64_t>(result.prompt_tokens));
            for (const auto& score : result.scores) {
                auto* output = response->add_scores();
                output->mutable_token_ids()->Assign(score.token_ids.begin(), score.token_ids.end());
                output->mutable_token_logprobs()->Assign(score.token_logprobs.begin(), score.token_logprobs.end());
                output->set_log_likelihood(score.log_likelihood);
            }
            return grpc::Status::OK;
        } catch (const grpc::Status& status) {
            return status;
        } catch (const std::invalid_argument& error) {
            return invalid(*context, error.what());
        } catch (const std::exception& error) {
            if (context->IsCancelled())
                return grpc::Status::CANCELLED;
            return unavailable(*context, error.what());
        }
    }
};
} // namespace

std::unique_ptr<grpc::Service> make_inference(std::function<std::shared_ptr<Runtime>()> acquire, Authorize authorize) {
    return std::make_unique<InferenceService>(std::move(acquire), std::move(authorize));
}
} // namespace tyloi::worker
