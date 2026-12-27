#include "realtime.h"

#include "protocol.h"
#include "engine/engine.h"
#include "multimodal.h"
#include <limits>

#include <nlohmann/json.hpp>

#include <chrono>
#include <string>
#include <utility>

namespace tyloi::protocol {
namespace {

using json = nlohmann::ordered_json;

std::string serialize_event(json event) {
    event["server_send_ts"] =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    return event.dump();
}

[[noreturn]] void throw_audio_encoding_error(const char* field) {
    throw ApiError(400, "invalid_request_error", std::string(field) + " must be base64 float32 Mel data", field);
}

template <typename Integer> Integer integer_field(const json& body, const char* name, Integer fallback) {
    if (!body.contains(name) || body[name].is_null())
        return fallback;
    if (!body[name].is_number_integer())
        throw ApiError(400, "invalid_request_error", std::string(name) + " must be an integer", name);
    const auto& value = body[name];
    if (value.is_number_unsigned() ? value.get<uint64_t>() > std::numeric_limits<Integer>::max()
                                   : !std::in_range<Integer>(value.get<int64_t>()))
        throw ApiError(400, "invalid_request_error", std::string(name) + " is out of range", name);
    return value.get<Integer>();
}

double number_field(const json& body, const char* name, const double fallback) {
    if (!body.contains(name) || body[name].is_null())
        return fallback;
    if (!body[name].is_number())
        throw ApiError(400, "invalid_request_error", std::string(name) + " must be a number", name);
    return body[name].get<double>();
}

} // namespace

RealtimeSession::RealtimeSession(const MfqRuntimeProfile& profile, std::string backend_name)
    : profile_(profile), backend_name_(std::move(backend_name)) {}

std::string RealtimeSession::handle(const engine::ScheduledEngine& engine, const std::string_view message,
                                    const RealtimeEventSink& emit) {
    json body;
    try {
        body = json::parse(message);
    } catch (const json::parse_error& error) {
        throw ApiError(400, "invalid_request_error", std::string("invalid realtime JSON: ") + error.what());
    }
    if (!body.is_object() || !body.contains("type") || !body["type"].is_string())
        throw ApiError(400, "invalid_request_error", "realtime message requires a string type");

    const auto emit_or_close = [&](json event) {
        if (!emit(serialize_event(std::move(event)))) {
            close(engine);
            throw ApiError(503, "runtime_backpressure", "realtime event sink is not writable");
        }
    };
    const std::string type = body["type"].get<std::string>();
    if (type == "session.init") {
        if (active())
            throw ApiError(409, "conflict", "realtime session is already initialized");

        const json payload = body.value("payload", json::object());
        if (!payload.is_object())
            throw ApiError(400, "invalid_request_error", "session.init payload must be an object");
        const std::string mode = payload.value("mode", std::string("full_duplex"));
        if (mode != "full_duplex")
            throw ApiError(400, "unsupported_operation", "realtime backend supports full_duplex only");

        MfqDuplexSessionParams parameters;
        const std::string system_prompt =
            payload.value("system_prompt", profile_.duplex.system_prompt.value_or("Streaming Omni Conversation."));
        engine.prepare_duplex_session(system_prompt, parameters);
        if (payload.contains("reference_audio_features")) {
            if (!payload["reference_audio_features"].is_string())
                throw_audio_encoding_error("reference_audio_features");
            parameters.reference_audio_frames =
                static_cast<int32_t>(integer_field(payload, "reference_audio_frames", 0));
            parameters.reference_audio_features = decode_audio_features(
                payload["reference_audio_features"].get<std::string>(), parameters.reference_audio_frames);
        }

        const json generation = payload.value("config", json::object());
        if (!generation.is_object()) {
            throw ApiError(400, "invalid_request_error", "session config must be an object", "config");
        }
        const auto& defaults = profile_.duplex;
        parameters.greedy = generation.value("decode_mode", defaults.decode_mode.value_or("sampling")) == "greedy";
        parameters.temperature = number_field(generation, "temperature", defaults.temperature.value_or(0.7));
        parameters.top_k = static_cast<int32_t>(integer_field(generation, "top_k", defaults.top_k.value_or(100)));
        parameters.top_p = number_field(generation, "top_p", defaults.top_p.value_or(0.8));
        parameters.listen_probability_scale =
            number_field(generation, "listen_prob_scale", defaults.listen_prob_scale.value_or(1.0));
        parameters.repetition_penalty =
            number_field(generation, "text_repetition_penalty", defaults.text_repetition_penalty.value_or(1.05));
        parameters.repetition_window = static_cast<int32_t>(integer_field(
            generation, "text_repetition_window_size", defaults.text_repetition_window_size.value_or(512)));
        parameters.length_penalty = number_field(generation, "length_penalty", defaults.length_penalty.value_or(1.0));
        parameters.tts_temperature =
            number_field(generation, "tts_temperature", profile_.tts.temperature.value_or(0.8));
        parameters.tts_repetition_penalty =
            number_field(generation, "tts_repetition_penalty", profile_.tts.repetition_penalty.value_or(1.05));
        parameters.seed = parse_seed(generation.dump());

        auto id = request_id("sess-");
        std::unordered_set<std::int64_t> tokens(parameters.special_ids.begin(), parameters.special_ids.end());
        (void)engine.control(parameters);
        session_id_ = std::move(id);
        control_tokens_ = std::move(tokens);
        emit_or_close({
            {"type", "session.created"},
            {"session_id", session_id_},
            {"mode", "full_duplex"},
            {"metrics", {{"backend", backend_name_}}},
        });
        return json{{"status", "ok"}}.dump();
    }

    if (type != "input.append")
        throw ApiError(400, "invalid_request_error", "unsupported realtime message type: " + type);
    if (!active())
        throw ApiError(409, "conflict", "session.init must precede input.append");

    const json input = body.value("input", json::object());
    if (!input.is_object())
        throw ApiError(400, "invalid_request_error", "input must be an object", "input");
    const bool has_audio = input.contains("audio_features");
    const bool has_text = input.contains("text");
    if (!has_audio && !has_text)
        throw ApiError(400, "invalid_request_error", "input requires audio_features or text", "input");

    MfqDuplexStepInput step;
    if (has_audio) {
        if (!input["audio_features"].is_string())
            throw_audio_encoding_error("input.audio_features");
        step.audio_frames = static_cast<int32_t>(integer_field(input, "audio_frames", 0));
        step.audio_features = decode_audio_features(input["audio_features"].get<std::string>(), step.audio_frames);
        step.audio_prefix_extra_frames = integer_field<int64_t>(input, "audio_prefix_extra_frames", 0);
        step.audio_suffix_extra_frames = integer_field<int64_t>(input, "audio_suffix_extra_frames", 0);
    }
    if (has_text) {
        if (!input["text"].is_string() || input["text"].get_ref<const std::string&>().empty()) {
            throw ApiError(400, "invalid_request_error", "input.text must be a non-empty string", "text");
        }
        engine.prepare_duplex_step(input["text"].get<std::string>(), step);
    }
    step.max_new_speak_tokens = static_cast<int32_t>(
        integer_field(input, "max_new_speak_tokens", profile_.duplex.max_new_speak_tokens_per_chunk.value_or(20)));
    if (input.contains("force_listen") && !input["force_listen"].is_boolean())
        throw ApiError(400, "invalid_request_error", "force_listen must be boolean", "force_listen");
    if (input.contains("force_speak") && !input["force_speak"].is_boolean())
        throw ApiError(400, "invalid_request_error", "force_speak must be boolean", "force_speak");
    step.force_listen = input.value("force_listen", false);
    step.force_speak = input.value("force_speak", false);
    if (step.force_listen && step.force_speak)
        throw ApiError(400, "invalid_request_error", "force_listen and force_speak are mutually exclusive");

    const auto result = std::get<MfqDuplexStepResult>(engine.control(step));
    const std::string response_id = request_id("resp-");
    const json metrics = {
        {"backend", backend_name_},
        {"wall_clock_ms", result.inference_ms},
        {"kv_cache_length", result.language_cache_position},
        {"audio_cache_length", result.audio_cache_position},
        {"tts_cache_length", result.tts_cache_position},
        {"audio_chunk_index", result.audio_chunk_index},
    };
    const std::string text_delta = engine.decode_tokens(result.generated_tokens, control_tokens_);
    if (!text_delta.empty()) {
        emit_or_close({
            {"type", "response.output.delta"},
            {"kind", "text"},
            {"text", text_delta},
            {"session_id", session_id_},
            {"response_id", response_id},
            {"end_of_turn", result.end_of_turn},
            {"metrics", metrics},
        });
    }
    if (!result.audio_tokens.empty() || (result.end_of_turn && !result.is_listen)) {
        emit_or_close({
            {"type", "response.output.delta"},
            {"kind", "audio_tokens"},
            {"audio_tokens", result.audio_tokens},
            {"session_id", session_id_},
            {"response_id", response_id},
            {"end_of_turn", result.end_of_turn},
            {"force_flush", result.tts_force_flush},
            {"metrics", metrics},
        });
    }
    if (result.is_listen) {
        emit_or_close({
            {"type", "response.output.delta"},
            {"kind", "listen"},
            {"session_id", session_id_},
            {"response_id", response_id},
            {"metrics", metrics},
        });
    }
    emit_or_close({
        {"type", "response.step.done"},
        {"session_id", session_id_},
        {"response_id", response_id},
        {"end_of_turn", result.end_of_turn},
        {"metrics", metrics},
    });
    return json{{"status", "ok"}}.dump();
}

bool RealtimeSession::close(const engine::ScheduledEngine& engine, const std::string_view expected_id) {
    if (!active() || (!expected_id.empty() && expected_id != session_id_))
        return false;
    session_id_.clear();
    control_tokens_.clear();
    (void)engine.control(engine::StopDuplex{});
    return true;
}

std::string realtime_session_closed_json(const std::string_view session_id, const std::string_view reason,
                                         const std::string_view diagnostic) {
    return serialize_event({
        {"type", "session.closed"},
        {"session_id", session_id},
        {"reason", reason},
        {"diagnostic", {{"message", diagnostic}}},
    });
}

} // namespace tyloi::protocol
