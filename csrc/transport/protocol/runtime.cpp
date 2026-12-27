#include "runtime.h"

#include "engine/engine.h"
#include "multimodal.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace tyloi::protocol {
namespace {
using json = nlohmann::ordered_json;

[[noreturn]] void invalid_params(const std::string& message, const std::string& param = {}) {
    throw ApiError(400, "invalid_request_error", message, param);
}

json sampling_params_json(const MfqSamplingParams& sampling) {
    return json{
        {"max_tokens", sampling.max_tokens},
        {"temperature", sampling.temperature},
        {"top_k", sampling.top_k},
        {"top_p", sampling.top_p},
        {"presence_penalty", sampling.presence_penalty},
        {"frequency_penalty", sampling.frequency_penalty},
        {"repetition_penalty", sampling.repetition_penalty},
        {"enable_thinking", sampling.enable_thinking},
        {"enable_vision", sampling.enable_vision},
        {"enable_mtp", sampling.enable_mtp},
        {"mtp_max_draft_tokens", sampling.mtp_max_draft_tokens},
    };
}

json model_capability_json(const MfqModelCapabilities& profile) {
    return {
        {"architecture_family", profile.family},
        {"media_processor", profile.media_processor},
        {"source", profile.source.empty() ? "architecture-registry:" + profile.family : profile.source},
        {"features",
         {
             {"text", profile.text},
             {"image_input", profile.image_input},
             {"video_input", profile.video_input},
             {"audio_input", profile.audio_input},
             {"audio_output", profile.audio_output},
             {"full_duplex", profile.full_duplex},
             {"mtp", profile.mtp},
             {"interleaved_vision", profile.interleaved_vision},
         }},
    };
}

json duplex_profile_json(const MfqDuplexSamplingProfile& profile) {
    json result = json::object();
#define TYLOINFER_SET(field)                                                                                           \
    if (profile.field)                                                                                                 \
    result[#field] = *profile.field
    TYLOINFER_SET(system_prompt);
    TYLOINFER_SET(decode_mode);
    TYLOINFER_SET(temperature);
    TYLOINFER_SET(top_k);
    TYLOINFER_SET(top_p);
    TYLOINFER_SET(text_repetition_penalty);
    TYLOINFER_SET(text_repetition_window_size);
    TYLOINFER_SET(length_penalty);
    TYLOINFER_SET(listen_prob_scale);
    TYLOINFER_SET(force_listen_count);
    TYLOINFER_SET(max_new_speak_tokens_per_chunk);
#undef TYLOINFER_SET
    return result;
}

json tts_profile_json(const MfqTtsSamplingProfile& profile) {
    json result = json::object();
    if (profile.temperature)
        result["temperature"] = *profile.temperature;
    if (profile.repetition_penalty)
        result["repetition_penalty"] = *profile.repetition_penalty;
    if (profile.token2wav_steps)
        result["token2wav_steps"] = *profile.token2wav_steps;
    return result;
}

json chat_template_json(const engine::ChatTemplateCapabilities& capabilities) {
    return {
        {"thinking", {{"supported", capabilities.thinking}}},
        {"reasoning_effort",
         {
             {"supported", !capabilities.reasoning_effort_values.empty()},
             {"values", capabilities.reasoning_effort_values},
         }},
    };
}

void write_media_capabilities(json& result, const MfqModelCapabilities& capabilities) {
    result["vision_available"] = capabilities.image_input;
    result["video_available"] = capabilities.video_input;
}

void add_engine_metrics(json& result, const engine::ScheduledEngine::Snapshot& snapshot) {
    result["runtime_metrics_age_ms"] =
        std::chrono::duration<double, std::milli>(engine::Clock::now() - snapshot.captured).count();
    for (const auto& [name, value] : snapshot.engine)
        result[name] = value;
    for (const auto& [name, value] : snapshot.session)
        result[name] = value;
}

void add_session_metrics(json& result, const engine::ScheduledEngine::Snapshot& snapshot) {
    for (const auto& [name, value] : snapshot.session)
        result[name] = value;
}

json request_activity_json(const engine::RequestActivity& activity) {
    return {
        {"id", activity.id},
        {"phase", activity.phase},
        {"prompt_tokens", activity.prompt_tokens},
        {"processed_tokens", activity.processed_tokens},
        {"generated_tokens", activity.generated_tokens},
        {"first_step_tokens", activity.first_step_tokens},
        {"prefill_tps", activity.prefill_tps},
        {"cached_tokens", activity.cached_tokens},
        {"decode_tps", activity.decode_tps},
        {"average_decode_tps", activity.average_decode_tps},
        {"peak_decode_tps", activity.peak_decode_tps},
        {"elapsed_seconds", activity.elapsed_seconds},
        {"updated_at", activity.updated_at},
    };
}

void add_activity(json& result, const engine::ScheduledEngine::Snapshot& snapshot, const std::string& model) {
    json requests = json::array();
    std::size_t queued = 0;
    for (const auto& activity : snapshot.activity) {
        queued += activity.phase == "queued";
        requests.push_back(request_activity_json(activity));
    }
    json experts = json::array();
    for (const auto& row : snapshot.experts) {
        experts.push_back({
            {"id", row.id},
            {"layer", row.layer},
            {"device", row.device},
            {"sampled", row.sampled},
            {"heat", row.heat},
            {"resident", row.resident},
        });
    }
    const auto age = result.value("runtime_metrics_age_ms", 0.0);
    result["activity"] = {
        {"model", model},
        {"instance_id", model},
        {"state", "loaded"},
        {"active_requests", snapshot.requests - std::min(snapshot.requests, queued)},
        {"queued_requests", queued},
        {"sample_age_seconds", age / 1000.0},
        {"requests", std::move(requests)},
        {"experts", std::move(experts)},
        {"last_request", snapshot.last_request ? request_activity_json(*snapshot.last_request) : json(nullptr)},
    };
}

std::string session_id_field(const json& params, const char* field) {
    if (!params.contains(field) || !params.at(field).is_string())
        invalid_params(std::string(field) + " must be a string", field);
    const auto id = params.at(field).get<std::string>();
    if (!valid_mfq_session_id(id))
        invalid_params(std::string(field) + " must contain 1 to 128 safe identifier bytes", field);
    return id;
}

std::optional<std::uint64_t> nonnegative_integer(const json& params, const char* field) {
    if (!params.contains(field) || params.at(field).is_null())
        return std::nullopt;
    const auto& value = params.at(field);
    if (!value.is_number_integer())
        invalid_params(std::string(field) + " must be a non-negative integer", field);
    if (value.is_number_unsigned())
        return value.get<std::uint64_t>();
    const auto bytes = value.get<std::int64_t>();
    if (bytes < 0)
        invalid_params(std::string(field) + " must be non-negative", field);
    return static_cast<std::uint64_t>(bytes);
}

engine::SessionCommand session_command(engine::SessionCommand::Kind kind, std::string source = {},
                                       std::string target = {}, std::uint64_t bytes = 0) {
    return {kind, std::move(source), std::move(target), bytes, std::nullopt, std::nullopt, std::nullopt};
}

} // namespace

Runtime::Runtime(const MfqRuntimeTransportConfig& config, const engine::ScheduledEngine& engine,
                 const engine::ScheduledEngine& decisions)
    : config(config), engine(engine), decisions(decisions),
      sampling_defaults(default_sampling_params(config.runtime_profile)),
      capabilities(media::available_inputs(config.model_capabilities.value_or(engine.info().capabilities),
                                           engine.supports_multimodal_generation())),
      decision_inputs(protocol::decision_capabilities(decisions.info())), duplex(engine.info().duplex),
      active_context(config.max_context) {}

bool Runtime::cancel(std::string_view params, const std::function<bool(const std::string&)>& mark) {
    const auto body = json::parse(params);
    if (!body.contains("target_id") || !body["target_id"].is_string() ||
        body["target_id"].get_ref<const std::string&>().empty())
        invalid_params("request.cancel requires a target id", "target_id");
    const auto& id = body["target_id"].get_ref<const std::string&>();
    if (!mark)
        return engine.cancel(id) || (&decisions != &engine && decisions.cancel(id));
    if (!mark(id))
        return false;
    try {
        engine.cancel_async(id);
        if (&decisions != &engine)
            decisions.cancel_async(id);
    } catch (const std::exception& error) {
        throw ApiError(503, "runtime_cancel_failed", error.what());
    }
    return true;
}

std::string Runtime::command(std::string_view op, std::string_view params, bool duplex_active) {
    if (op == "count_tokens")
        return token_count_json(std::get<engine::TokenCount>(engine.control(parse_token_count_request(params))));
    if (op == "score") {
        if (!engine.info().probability)
            throw ApiError(501, "probability_unavailable", "probability scoring is unavailable for this model");
        return likelihood_result_json(std::get<engine::LikelihoodResult>(engine.control(parse_score_request(params))));
    }
    if (op == "request.cancel")
        return json{{"status", "ok"}, {"cancelled", cancel(params)}}.dump();

    const auto body = json::parse(params);
    if (!body.is_object())
        invalid_params("runtime params must be a JSON object");

    if (op == "health" || op == "status") {
        const auto info = engine.info();
        const auto loaded = config.model_capabilities.value_or(info.capabilities);
        const auto snapshot = engine.snapshot();
        json value;
        if (op == "health") {
            value = {
                {"optimization_packages", engine::optimization_packages()},
                {"status", reloading.load() ? "loading" : (snapshot.status.healthy ? "ok" : "unhealthy")},
                {"model", config.model_name},
                {"model_type", config.model_type},
                {"backend", config.backend},
                {"max_requests", info.max_requests},
                {"probability_available", info.probability},
                {"decisions_available", decisions.info().decisions},
                {"max_context", active_context.load()},
            };
        } else {
            value = json::parse(metrics.snapshot(config, active_context.load(), reloading.load()));
        }
        add_engine_metrics(value, snapshot);
        if (op == "status")
            add_activity(value, snapshot, config.model_name);
        value["sampling_defaults"] = sampling_params_json(sampling_defaults);
        value["duplex_sampling_defaults"] = duplex_profile_json(config.runtime_profile.duplex);
        value["tts_sampling_defaults"] = tts_profile_json(config.runtime_profile.tts);
        value["runtime_profile_source"] = config.runtime_profile.source;
        value["chat_template_capabilities"] = chat_template_json(engine.chat_template_capabilities());
        value["model_capabilities"] = model_capability_json(capabilities);
        value["decision_capabilities"] = model_capability_json(decision_inputs);
        value["vision_supported"] = loaded.image_input || loaded.video_input;
        value["mtp_supported"] = capabilities.mtp;
        value["mtp_available"] = info.mtp_available;
        value["vision_enabled_default"] = sampling_defaults.enable_vision;
        value["mtp_enabled_default"] = sampling_defaults.enable_mtp;
        value["duplex_available"] = duplex;
        value["duplex_active"] = duplex_active;
        write_media_capabilities(value, capabilities);
        return value.dump();
    }

    if (op == "models") {
        return json{{"models", json::array({{{"name", config.model_name},
                                             {"type", config.model_type},
                                             {"capabilities", model_capability_json(capabilities)}}})}}
            .dump();
    }

    if (op == "realtime.capabilities") {
        return json{{"available", duplex}, {"modes", duplex ? json::array({"audio"}) : json::array()}}.dump();
    }

    // Mutating scheduler controls are serialized so that a reload cannot race
    // a cache/session change. Read-only health/status above remain responsive
    // while the engine performs a potentially long reload.
    std::lock_guard<std::mutex> lock(control_mutex_);

    if (op == "session.cancel") {
        const auto session_id = session_id_field(body, "session_id");
        return json{{"status", "ok"}, {"cancelled", engine.cancel_session(session_id)}}.dump();
    }

    if (op == "session.fork") {
        const auto source = session_id_field(body, "source_session_id");
        const auto target = session_id_field(body, "target_session_id");
        if (source == target)
            invalid_params("source and target sessions must differ", "target_session_id");
        const auto copied = engine.session(session_command(engine::SessionCommand::Kind::fork, source, target)).count;
        return json{{"status", "ok"}, {"copied_snapshots", copied}}.dump();
    }

    if (op == "session.close") {
        const auto session_id = session_id_field(body, "session_id");
        const auto released = engine.session(session_command(engine::SessionCommand::Kind::close, session_id)).count;
        return json{{"status", "ok"}, {"released_snapshots", released}}.dump();
    }

    if (op == "cache.clear") {
        const auto released = engine.session(session_command(engine::SessionCommand::Kind::clear)).count;
        json result{{"status", "ok"}, {"released_snapshots", released}};
        add_session_metrics(result, engine.snapshot());
        return result.dump();
    }

    if (op == "memory.budget") {
        auto command = session_command(engine::SessionCommand::Kind::memory_budget, {}, {},
                                       nonnegative_integer(body, "target_bytes").value_or(0));
        command.weight_bytes = nonnegative_integer(body, "weight_target_bytes");
        json result{{"status", "ok"}, {"released_bytes", engine.session(command).count}};
        add_session_metrics(result, engine.snapshot());
        return result.dump();
    }

    if (op == "cache.refresh") {
        json result{{"status", "ok"},
                    {"removed_blocks", engine.session(session_command(engine::SessionCommand::Kind::refresh)).count}};
        add_session_metrics(result, engine.snapshot());
        return result.dump();
    }

    if (op == "cache.trim" || op == "cache.budget") {
        const auto target = nonnegative_integer(body, "target_bytes").value_or(0);
        auto command = session_command(op == "cache.trim" ? engine::SessionCommand::Kind::trim
                                                          : engine::SessionCommand::Kind::budget,
                                       {}, {}, target);
        if (op == "cache.budget") {
            command.disk_bytes = nonnegative_integer(body, "disk_target_bytes");
            command.ram_bytes = nonnegative_integer(body, "ram_target_bytes");
        }
        json result{{"status", "ok"}, {"released_bytes", engine.session(command).count}, {"target_bytes", target}};
        add_session_metrics(result, engine.snapshot());
        return result.dump();
    }

    if (op == "reload") {
        if (!engine.supports_reload())
            throw ApiError(501, "unsupported_operation", "this runtime does not support model reload");
        const auto requested = nonnegative_integer(body, "context_size").value_or(active_context.load());
        const auto capacity = config.context_capacity > 0 ? config.context_capacity : config.max_context;
        if (requested < 1 || requested > std::numeric_limits<std::int64_t>::max() ||
            (capacity > 0 && requested > static_cast<std::uint64_t>(capacity)))
            invalid_params("context_size must be within the model context capacity", "context_size");
        reloading.store(true, std::memory_order_release);
        try {
            const auto loaded = engine.reload(requested);
            if (loaded < 1 || (capacity > 0 && loaded > capacity))
                throw std::runtime_error("runtime reload returned an invalid context size");
            active_context.store(loaded, std::memory_order_release);
            reloading.store(false, std::memory_order_release);
            return json{
                {"status", "ok"}, {"model", config.model_name}, {"max_context", loaded}, {"context_capacity", capacity}}
                .dump();
        } catch (...) {
            reloading.store(false, std::memory_order_release);
            throw;
        }
    }

    throw ApiError(404, "unsupported_operation", "unknown runtime operation: " + std::string(op), "op");
}

} // namespace tyloi::protocol
