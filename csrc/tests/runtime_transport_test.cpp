#include "tests/support/check.h"
#include "engine/scheduler/scheduler.h"
#include "engine/scheduler/admission.h"
#include "engine/generation/step.h"
#include "engine/generation/batch/draft.h"
#include "engine/requests/dsml.h"
#include "engine/ops/ops.h"
#include "transport/include/transport.h"
#include <iostream>
#include <sstream>
#ifndef _WIN32
#include <unistd.h>
#endif
#include "engine/error.h"
#include "transport/protocol/protocol.h"
#include "transport/protocol/decision.h"
#include "transport/protocol/multimodal.h"
#include <nlohmann/json.hpp>
#include <limits>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using test_check::require;
using namespace tyloi::engine;
using namespace std::chrono_literals;
using json = nlohmann::ordered_json;

json parse_json(std::string_view value) { return json::parse(value); }

std::string generated_text(const json& params, const std::string& model = {}) {
    return tyloi::protocol::runtime_generate_body(params.dump(), model);
}

json generated_body(const json& params, const std::string& model = {}) {
    return parse_json(generated_text(params, model));
}

std::string base64(const void* data, std::size_t size) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    std::string result;
    result.reserve((size + 2) / 3 * 4);
    for (std::size_t offset = 0; offset < size; offset += 3) {
        const auto remaining = size - offset;
        const std::uint32_t value = (std::uint32_t(bytes[offset]) << 16) |
                                    (remaining > 1 ? std::uint32_t(bytes[offset + 1]) << 8 : 0) |
                                    (remaining > 2 ? bytes[offset + 2] : 0);
        result.push_back(alphabet[(value >> 18) & 63]);
        result.push_back(alphabet[(value >> 12) & 63]);
        result.push_back(remaining > 1 ? alphabet[(value >> 6) & 63] : '=');
        result.push_back(remaining > 2 ? alphabet[value & 63] : '=');
    }
    return result;
}

template <typename Value>
json tensor(const char* dtype, std::vector<std::int64_t> shape, const std::vector<Value>& values) {
    return {{"dtype", dtype},
            {"shape", std::move(shape)},
            {"data_base64", base64(values.data(), values.size() * sizeof(Value))}};
}

json grid_media(std::optional<std::vector<std::string>> cached, bool image = true) {
    const std::vector<std::int32_t> grid =
        image ? std::vector<std::int32_t>{1, 1, 1, 2, 1, 1, 1, 1, 2} : std::vector<std::int32_t>{2, 1, 1, 1, 1, 2};
    const std::vector<std::int32_t> types =
        image ? std::vector<std::int32_t>{1, 2, 2} : std::vector<std::int32_t>{2, 2};
    std::size_t rows = image ? 1 : 0;
    if (!cached)
        rows += 4;
    if (cached) {
        for (const auto& hash : *cached)
            if (hash.empty())
                rows += 2;
    }
    json result = {
        {"processor", "grid_vision"},
        {"pixel_values", tensor("float32", {static_cast<std::int64_t>(rows), 4}, std::vector<float>(rows * 4))},
        {"vision_grid_thw", tensor("int32", {static_cast<std::int64_t>(types.size()), 3}, grid)},
        {"vision_types", tensor("int32", {static_cast<std::int64_t>(types.size())}, types)},
        {"video_grid_thw",
         tensor("int32", {2, 3}, std::vector<std::int32_t>(grid.begin() + (image ? 3 : 0), grid.end()))},
    };
    if (image)
        result["image_grid_thw"] = tensor("int32", {1, 3}, std::vector<std::int32_t>{1, 1, 1});
    if (cached)
        result["cached_video_hashes"] = *cached;
    return result;
}

template <typename Function> void expect_api_error(Function&& function) {
    bool rejected = false;
    try {
        function();
    } catch (const tyloi::protocol::ApiError&) {
        rejected = true;
    }
    require(rejected);
}

struct FakeEngine final : ScheduledEngine {
    using ScheduledEngine::start;
    ~FakeEngine() override {
        if (scheduler_)
            shutdown();
    }
    std::function<void()> batch_check;
    struct Work {
        EngineRequest request;
        int steps = 0;
    };
    std::map<std::string, Work> active;
    std::array<std::atomic<int>, 16> advances{};
    std::atomic<int> released{0}, reloads{0};
    std::atomic<bool> blocked{false}, resume{false};
    std::thread::id owner;
    std::atomic<int64_t> context{128};
    std::atomic<bool> loaded{true};

  protected:
    EngineInfo describe() const override { return {2, context.load(), 64, false, false, true, {}}; }
    bool ready() const override { return loaded; }
    bool can_batch(const EngineRequest&) const override { return true; }
    bool exclusive() const override { return false; }
    std::unique_ptr<tyloi::Executor::Scope> enter() override {
        check_thread();
        return {};
    }
    void check_thread() {
        if (owner == std::thread::id{})
            owner = std::this_thread::get_id();
        require(owner == std::this_thread::get_id());
    }
    void prepare_request(Request& request, bool batched) override {
        check_thread();
        require(active.size() < 2);
        tyloi::engine::prepare_request(request, nullptr, describe(), batched, true);
        active.emplace(request.submitted.id, Work{request.submitted});
    }
    void execute(const std::vector<RequestId>& eligible) override {
        check_thread();
        if (batch_check && active.size() == 2)
            std::exchange(batch_check, {})();
        for (const auto& id : eligible) {
            const auto& work = active.at(id);
            if (work.request.token_ids == std::vector<int64_t>{58} && work.steps == 2)
                throw tyloi::GraphMemoryBudgetExceeded("graph reservation refused");
            if (work.request.token_ids == std::vector<int64_t>{59} && !resume.load()) {
                blocked = true;
                while (!resume)
                    std::this_thread::sleep_for(1ms);
            }
            if (work.request.token_ids == std::vector<int64_t>{63})
                throw std::runtime_error("device failure");
        }
    }
    Generation generate(const RequestId& id, Request& request) override {
        auto& work = active.at(id);
        auto& output = *request.output;
        output.metrics.mtp.cycles = std::stoi(id);
        output.metrics.cached_tokens = 16 + std::stoul(id);
        // This transport fixture emits three-token quanta. max_tokens retains
        // its original role here as the number of mock output quanta.
        const auto end = int(work.request.token_ids.size()) + work.request.input.sampling.max_tokens;
        while (!output.result.cancelled && work.steps < end) {
            check_thread();
            ++advances.at(std::stoi(id));
            ++work.steps;
            if (work.steps <= int(work.request.token_ids.size()))
                co_yield PrefillProgress{{std::size_t(work.steps), 1, 0, 1}};
            else {
                OutputDelta delta{{1, 2, 3}, {}};
                if (work.request.token_ids == std::vector<int64_t>{60} ||
                    work.request.token_ids == std::vector<int64_t>{61} ||
                    work.request.token_ids == std::vector<int64_t>{62}) {
                    tyloi::engine::MessageDiff diff;
                    const auto marker = work.request.token_ids.front();
                    diff.content_delta.assign(
                        marker == 60 ? (work.steps == 2 ? 2000 : 6000) : (marker == 61 ? 1024 : 8192), 'x');
                    delta.diffs.push_back(std::move(diff));
                }
                output.result.completion_tokens += 3;
                output.metrics.mark_token(3);
                // Exercise a final delta and terminal in the same scheduler
                // quantum while its consumer's byte budget is exhausted.
                if (work.request.token_ids == std::vector<int64_t>{60} && work.steps == end)
                    request.complete();
                co_yield std::move(delta);
            }
        }
    }
    void retire_request(Request& request) noexcept override {
        check_thread();
        request.generation = {};
        if (active.erase(request.submitted.id))
            ++released;
    }
    SessionResult session_command(const SessionCommand&) override {
        check_thread();
        return {7, {}};
    }
    void unload_model() override {
        check_thread();
        require(active.empty());
        loaded = false;
    }
    ControlResult control_command(ControlRequest) override {
        check_thread();
        return Metrics{{"released", released.load()}};
    }
};

// The production Scheduler owns execution, while a separate reload consumer
// supplies the new model. Keep both owners alive until shutdown has joined.
class TestScheduler final : public Scheduler {
  public:
    explicit TestScheduler(FakeEngine& engine, Limits limits = {})
        : Scheduler(engine, limits), reloader_([this, &engine] {
              while (auto job = next_reload()) {
                  require(engine.active.empty());
                  if (job->context == 13) {
                      job->reply.set_exception(std::make_exception_ptr(std::runtime_error("load failed")));
                  } else {
                      engine.context = job->context;
                      engine.loaded = true;
                      ++engine.reloads;
                      job->reply.set_value();
                  }
              }
          }) {
        enable_reload();
    }
    ~TestScheduler() {
        shutdown();
        reloader_.join();
    }

  private:
    std::jthread reloader_;
};
EngineRequest request(int id, int tokens = 12) {
    EngineRequest result;
    result.id = std::to_string(id);
    result.token_ids = {1, 2};
    result.input.sampling.max_tokens = tokens;
    return result;
}
int drain(const std::shared_ptr<Output>& handle, bool cancelled = false, bool failed = false) {
    int terminals = 0;
    while (!handle->done())
        for (const auto& event : handle->wait()) {
            if (const auto* delta = std::get_if<OutputDelta>(&event.data))
                require(delta->token_ids == std::vector<int64_t>({1, 2, 3}));
            if (terminal(event.data)) {
                ++terminals;
                require(std::holds_alternative<Cancelled>(event.data) == cancelled);
                require(std::holds_alternative<Failed>(event.data) == failed);
                if (const auto* completed = std::get_if<Completed>(&event.data)) {
                    require(completed->metrics.mtp.available);
                    require(completed->metrics.mtp.cycles == std::stoul(event.id));
                    require(completed->metrics.cached_tokens == 16 + std::stoul(event.id));
                }
            }
        }
    require(terminals == 1);
    require(handle->wait().empty());
    return terminals;
}
void test_decode_timing() {
    const auto now = InferenceMetrics::Clock::now();
    InferenceMetrics metrics;
    metrics.started = now - 80ms;
    metrics.first_token = now - 70ms;
    metrics.last_token = now - 20ms;
    metrics.saw_token = true;
    InferenceResult result;
    result.completion_tokens = 6;
    const auto values = tyloi::protocol::request_metric_values(result, metrics);
    require(std::abs(values.ttft_ms - 10.0) < 1e-12);
    require(std::abs(values.decode_ms - 50.0) < 1e-12);
    require(std::abs(values.decode_tps - 100.0) < 1e-12);
    require(values.generation_ms >= 80.0);
    require(values.generation_ms - values.ttft_ms - values.decode_ms >= 20.0);
    result.cancelled = true;
    require(tyloi::protocol::request_metric_values(result, metrics).decode_ms == values.decode_ms);
    InferenceMetrics single;
    single.mark_token();
    result.completion_tokens = 1;
    const auto one = tyloi::protocol::request_metric_values(result, single);
    require(one.decode_ms == 0.0 && one.decode_tps == 0.0);
    result.completion_tokens = 0;
    const auto empty = tyloi::protocol::request_metric_values(result, InferenceMetrics{});
    require(empty.decode_ms == 0.0 && empty.decode_tps == 0.0);
}
void test_token_count_contract() {
    using namespace tyloi::protocol;
    require(parse_token_count_request(json{{"prompt", "raw <s> text"}}.dump()).prompt == "raw <s> text");
    for (const auto& invalid : std::vector<json>{json::array(),
                                                 json::object(),
                                                 {{"prompt", ""}},
                                                 {{"prompt", 1}},
                                                 {{"prompt", "a"}, {"parse_special", true}},
                                                 {{"prompt", std::string(262145, 'a')}}}) {
        bool rejected = false;
        try {
            (void)parse_token_count_request(invalid.dump());
        } catch (const ApiError&) {
            rejected = true;
        }
        require(rejected);
    }
    const auto counted = parse_json(token_count_json(TokenCount{2100, 2048}));
    require(counted["prompt_tokens"] == 2100 && counted["context_size"] == 2048);
    require(counted["tokenization"] == "raw-no-special-tokens");
}

void test_chat_input_contract() {
    auto body = json::parse(R"({
        "messages": [
            {"role":"user","content":[{"type":"text","text":"weather"},{"type":"media_marker","text":"<image>"}]},
            {"role":"assistant","reasoning_content":"check","task":{"id":2},
             "tool_calls":[{"id":"c","type":"function","function":{"name":"weather","arguments":{"city":"LA"}}}]}
        ],
        "tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],
        "tool_choice":"required","reasoning_format":"deepseek-legacy","add_generation_prompt":false
    })");
    const auto request = tyloi::protocol::parse_input(body.dump(), true, {});
    require(request.chat_input);
    const auto& inputs = request.chat_input->template_inputs;
    require(inputs.reasoning_format == ReasoningFormat::DeepSeekLegacy && inputs.tool_choice == ToolChoice::Required);
    require(inputs.tools.at(0).parameters == R"({"type":"object"})");
    const auto& parts = inputs.messages.at(0).content_parts;
    require(parts.at(0).text == "weather" && parts.at(1).type == "media_marker" && parts.at(1).text == "<image>");
    const auto& reply = inputs.messages.at(1);
    require(reply.reasoning_content == "check" && reply.extra_fields.at("task") == R"({"id":2})");
    const auto& call = reply.tool_calls.at(0);
    require(call.id == "c" && call.name == "weather" && call.arguments == R"({"city":"LA"})");
    for (const auto& [value, expected] :
         std::vector<std::pair<json, Continuation>>{{true, Continuation::Auto},
                                                    {"reasoning_content", Continuation::Reasoning},
                                                    {"content", Continuation::Content},
                                                    {false, Continuation::None}}) {
        body["continue_final_message"] = value;
        const auto parsed = tyloi::protocol::parse_input(body.dump(), true, {});
        require(parsed.chat_input && parsed.chat_input->template_inputs.continue_final_message == expected);
    }
}

void test_benchmark_input_contract() {
    using namespace tyloi::protocol;
    json params = {{"input",
                    {{"messages", json::array({{{"role", "user"}, {"content", "test input"}}})},
                     {"preformatted_prompt", "test input"},
                     {"benchmark_prompt_tokens", 32}}},
                   {"cache", {{"enabled", false}}}};
    json chat = {{"input", {{"messages", params["input"]["messages"]}}},
                 {"tools", json::array({{{"type", "function"}, {"function", {{"name", "weather"}}}}})},
                 {"tool_choice", "none"}};
    for (const auto* architecture : {"deepseek_v4", "deepseek_v41"}) {
        auto prompt = generated_body(chat, architecture).at("mfq_preformatted_prompt").get<std::string>();
        require(prompt.find("weather") == std::string::npos);
        require(prompt.find("test input") != std::string::npos);
    }
    auto tool_request = chat;
    tool_request["tool_choice"] = "auto";
    require(!parse_input(generated_text(tool_request), true, {}).chat_input->parallel_tool_calls.has_value());
    tool_request["parallel_tool_calls"] = nullptr;
    require(generated_body(tool_request, "deepseek_v4")
                .at("mfq_preformatted_prompt")
                .get<std::string>()
                .find("at most one tool") == std::string::npos);
    for (bool parallel : {false, true}) {
        tool_request["parallel_tool_calls"] = parallel;
        auto parsed = parse_input(generated_text(tool_request), true, {});
        require(parsed.chat_input && parsed.chat_input->parallel_tool_calls == parallel);
        for (const auto* architecture : {"deepseek_v4", "deepseek_v41"}) {
            auto rendered = generated_body(tool_request, architecture).at("mfq_preformatted_prompt").get<std::string>();
            require((rendered.find("at most one tool") != std::string::npos) == !parallel);
        }
    }
    chat["input"]["messages"].push_back(
        {{"role", "assistant"}, {"reasoning_content", "private"}, {"content", "answer"}});
    chat["input"]["messages"].push_back({{"role", "user"}, {"content", "followup"}});
    auto prompt = generated_body(chat, "deepseek_v4").at("mfq_preformatted_prompt").get<std::string>();
    require(prompt.find("private") == std::string::npos && prompt.find("answer") != std::string::npos);
    require(generated_body(params, "deepseek_v4").at("mfq_preformatted_prompt") == "test input");
    auto body = generated_body(params);
    const auto input = parse_input(body.dump(), true, {});
    require(!input.prefix_cache_enabled && input.benchmark_prompt_tokens == 32);
    body.erase("mfq_benchmark_prompt_tokens");
    body.erase("mfq_prefix_cache_enabled");
    const auto normal = parse_input(body.dump(), true, {});
    require(normal.prefix_cache_enabled && !normal.benchmark_prompt_tokens);
    const auto defaults = default_sampling_params({});
    require(defaults.max_tokens == 65536);
    const auto automatic = parse_input(body.dump(), true, defaults);
    require(automatic.default_output_limit && automatic.sampling.max_tokens == 65536);
    (void)parse_seed(json{{"seed", nullptr}}.dump());
    auto seeded = params;
    for (const auto& seed : std::vector<json>{0, 42, std::numeric_limits<std::uint64_t>::max()}) {
        require(parse_seed(json{{"seed", seed}}.dump()) == seed.get<std::uint64_t>());
        seeded["sampling"]["seed"] = seed;
        const auto input = parse_input(generated_text(seeded), true, defaults);
        require(input.sampling.seed == seed.get<std::uint64_t>());
    }
    for (const auto& invalid : std::vector<json>{-1, -42, 0.5, true, "1"}) {
        expect_api_error([&] { (void)parse_seed(json{{"seed", invalid}}.dump()); });
        seeded["sampling"]["seed"] = invalid;
        expect_api_error([&] { (void)parse_input(generated_text(seeded), true, defaults); });
    }
    auto limited = body;
    limited["max_tokens"] = 8192;
    require(!parse_input(limited.dump(), true, defaults).default_output_limit);
    limited["max_completion_tokens"] = 131072;
    const auto explicit_limit = parse_input(limited.dump(), true, defaults);
    require(!explicit_limit.default_output_limit && explicit_limit.sampling.max_tokens == 131072);
    limited["max_completion_tokens"] = nullptr;
    require(parse_input(limited.dump(), true, defaults).default_output_limit);
    for (const auto& invalid : std::vector<json>{
             {{"mfq_benchmark_prompt_tokens", 0},
              {"mfq_prefix_cache_enabled", false},
              {"mfq_preformatted_prompt", "test"}},
             {{"mfq_benchmark_prompt_tokens", 32},
              {"mfq_prefix_cache_enabled", true},
              {"mfq_preformatted_prompt", "test"}},
             {{"mfq_benchmark_prompt_tokens", 32}, {"mfq_prefix_cache_enabled", false}, {"messages", json::array()}}}) {
        bool rejected = false;
        try {
            parse_input(invalid.dump(), true, {});
        } catch (const ApiError&) {
            rejected = true;
        }
        require(rejected);
    }
}

void test_cached_video_media_contract() {
    using namespace tyloi::protocol;
    const std::string first_hash(64, 'a');
    const std::string second_hash(64, 'b');
    const auto uncached = parse_mfq_vision(grid_media(std::nullopt).dump());
    require(uncached.pixel_shape == std::vector<std::int64_t>({5, 4}));
    require(uncached.cached_video_hashes.empty());
    auto cached = grid_media(std::vector<std::string>{first_hash, ""});
    const auto parsed = parse_mfq_vision(cached.dump());
    require(parsed.pixel_shape == std::vector<std::int64_t>({3, 4}));
    require(parsed.pixel_values.size() == 12);
    require(parsed.cached_video_hashes == std::vector<std::string>({first_hash, ""}));

    const auto all_cached =
        parse_mfq_vision(grid_media(std::vector<std::string>{first_hash, second_hash}, false).dump());
    require(all_cached.pixel_shape == std::vector<std::int64_t>({0, 4}));
    require(all_cached.pixel_values.empty());

    auto wrong_count = grid_media(std::vector<std::string>{first_hash});
    expect_api_error([&] { (void)parse_mfq_vision(wrong_count.dump()); });
    auto uppercase = grid_media(std::vector<std::string>{std::string(63, 'a') + "A", ""});
    expect_api_error([&] { (void)parse_mfq_vision(uppercase.dump()); });
    expect_api_error([&] {
        (void)parse_mfq_vision(json{{"processor", "minicpmo"}, {"cached_video_hashes", json::array()}}.dump());
    });

    auto missing = cached;
    missing.erase("cached_video_hashes");
    expect_api_error([&] { (void)parse_mfq_vision(missing.dump()); });
    MfqModelCapabilities model;
    model.image_input = model.video_input = model.interleaved_vision = true;
    const auto accepted = parse_media(cached.dump(), true, model);
    require(accepted.cached_video_hashes == parsed.cached_video_hashes);
    model.interleaved_vision = false;
    expect_api_error([&] { (void)parse_media(cached.dump(), true, model); });
}

void test_decision_media_contract() {
    using namespace tyloi::protocol;
    EngineInfo info;
    info.multimodal = info.decisions = true;
    info.capabilities.media_processor = "fixture";
    info.capabilities.image_input = info.capabilities.video_input = info.capabilities.interleaved_vision = true;
    require(!decision_capabilities(info).image_input);
    info.decision_capabilities = info.capabilities;
    info.capabilities = {};
    info.multimodal = false;
    const auto capabilities = decision_capabilities(info);
    require(capabilities.image_input && capabilities.video_input && !info.capabilities.image_input);
    auto body =
        nlohmann::ordered_json::parse(R"({"state":"look","questions":{"z":{"type":"noul"},"a":{"type":"noul"}}})");
    const auto original = body.dump();
    body["mfq_multimodal"] = grid_media(std::nullopt);
    EngineRequest work;
    const auto parse = [&] { return parse_runtime_decision(work, body.dump(), capabilities, true); };
    expect_api_error(parse);
    body["media_prompt"] = "<image><video><video>";
    auto decision = parse();
    require(decision.input.model_format_request == original && decision.questions.front().id == "z");
    require(work.input.media && work.input.media->pixel_values.size() == 20);
    require(work.input.prompt == body["media_prompt"].get<std::string>());
    EngineRequest second;
    (void)parse_runtime_decision(second, body.dump(), capabilities, false);
    require(second.input.media && second.input.media->video_grid.size() == 6);
    expect_api_error([&] { parse_runtime_decision(second, body.dump(), {}, false); });
    body["mfq_multimodal"] = grid_media(std::vector<std::string>{std::string(64, 'a'), ""});
    expect_api_error(parse);
    body.erase("mfq_multimodal");
    expect_api_error(parse);
}

void test_probability_contract() {
    using namespace tyloi::protocol;
    const auto request =
        parse_score_request(json{{"prompt", "Q:\nA:"}, {"continuations", {"A", "B"}}, {"mode", "next_token"}}.dump());
    require(request.next_token && request.prompt == "Q:\nA:" && request.continuations.size() == 2);
    for (const auto& invalid : std::vector<json>{{{"prompt", ""}, {"continuations", {"A"}}},
                                                 {{"prompt", "x"}, {"continuations", json::array()}},
                                                 {{"prompt", "x"}, {"continuations", {1}}},
                                                 {{"prompt", "x"}, {"continuations", {"A"}}, {"mode", 1}},
                                                 {{"prompt", "x"}, {"continuations", {"A"}}, {"mode", "generate"}},
                                                 {{"prompt", "x"}, {"continuations", {"A"}}, {"temperature", 1}}}) {
        bool rejected = false;
        try {
            (void)parse_score_request(invalid.dump());
        } catch (const ApiError& error) {
            rejected = error.status == 400;
        }
        require(rejected);
    }
    const auto result = parse_json(likelihood_result_json({3, {{{1, 2}, {-1., -2.}, -3.}}}));
    require(result["log_base"] == "e" && result["scores"][0]["log_likelihood"] == -3);
}

void test_live_request_metrics() {
    using namespace tyloi::protocol;
    RuntimeRequestMetrics store;
    {
        ActiveRequest first(store), second(store);
        first.progress("one", json{{"generated_tokens", 6}}.dump());
        second.progress("two", json{{"processed_tokens", 2048}}.dump());
        auto value = parse_json(store.snapshot({}, 512, false));
        require(value["live_requests"].size() == 2);
        require(value["live_requests"]["one"]["generated_tokens"] == 6);
        first.complete("one", true, true, 10, {}, {});
        value = parse_json(store.snapshot({}, 512, false));
        require(value["live_requests"].size() == 1);
        require(value["live_requests"].contains("two"));
    }
    require(parse_json(store.snapshot({}, 512, false))["live_requests"].empty());
    FakeEngine engine;
    TestScheduler scheduler(engine);
    CompletionStream completion(scheduler.submit(request(0, 2)), false, [&] { scheduler.cancel_request("0"); });
    while (completion.next()) {
    }
    require(parse_json(completion.progress())["generated_tokens"] == 6);
    require(completion.metrics.cached_tokens == 16);
}

void test_live_decode_rate() {
    InferenceMetrics metrics;
    const auto first = Clock::time_point{} + 10s;
    metrics.started = first - 5s;
    metrics.first_token = first;
    metrics.last_token = first + 500ms;
    metrics.saw_token = true;
    metrics.first_step_tokens = 3;
    metrics.prefill_tokens = 1000;
    metrics.cached_tokens = 100;
    metrics.prefill_ms = 500;
    InferenceResult result;
    result.completion_tokens = 53;
    DecodeRate rate;
    auto value = request_activity("request", 1100, result, metrics, rate, false, first + 500ms);
    require(value.decode_tps == 100 && value.average_decode_tps == 100 && value.peak_decode_tps == 100);
    require(value.prefill_tps == 2000 && value.cached_tokens == 100 && value.elapsed_seconds == 5.5);
    result.completion_tokens = 128;
    metrics.last_token = first + 1s;
    value = request_activity("request", 1100, result, metrics, rate, false, first + 1s);
    require(value.decode_tps == 150 && value.average_decode_tps == 125 && value.peak_decode_tps == 150);
    value = request_activity("request", 1100, result, metrics, rate, false, first + 1500ms);
    require(value.decode_tps == 0 && value.peak_decode_tps == 150);
    value = request_activity("request", 1100, result, metrics, rate, true, first + 6s);
    require(value.decode_tps == 125 && value.average_decode_tps == 125 && value.phase == "completed");
    result.completion_tokens = 3;
    metrics.last_token = first;
    DecodeRate single;
    value = request_activity("single", 1100, result, metrics, single, true, first);
    require(value.decode_tps == 0 && value.peak_decode_tps == 0);
}

void test_verification_refusal() {
    struct Row : BatchDraft {
        std::optional<int> tree = 1;
        int tree_depth = 2;
        int64_t position = 9;
    };
    FakeEngine engine;
    bool continued = false;
    engine.batch_check = [&] {
        Row survivor, victim;
        std::vector<Row*> rows{&survivor, &victim};
        for (auto* row : rows) {
            row->drafts = {1, 2};
            row->proposals = {{0, 1}};
            row->compact_proposals.resize(1);
            row->predictor_base = 7;
        }
        const auto rewind = [](Row* row) { row->position = row->predictor_base; };
        std::weak_ptr<int> routes;
        try {
            verify_draft_round(
                rows,
                [&](bool&) {
                    auto pending = std::make_shared<int>(2);
                    routes = pending;
                    throw InferenceInputError(InferenceInputErrorCode::ContextLength, "verification admission");
                },
                rewind);
            require(false);
        } catch (const InferenceInputError& error) {
            require(error.code == InferenceInputErrorCode::ContextLength);
        }
        require(routes.expired());
        for (auto* row : rows)
            require(row->position == 7 && !row->tree && !row->tree_depth && row->drafts.empty() &&
                    row->proposals.empty() && row->compact_proposals.empty());
        rows.pop_back();
        verify_draft_round(
            rows,
            [&](bool& committed) {
                survivor.drafts.push_back(3);
                ++survivor.position;
                committed = true;
            },
            rewind);
        continued = survivor.position == 8 && survivor.drafts.size() == 1;
    };
    TestScheduler scheduler(engine, {8, 4096});
    auto first = scheduler.submit(request(0, 32));
    auto peer = scheduler.submit(request(1));
    drain(peer);
    drain(first);
    require(continued && scheduler.status().healthy);
}

void test_draft_isolation() {
    using namespace tyloi;
    FakeEngine engine;
    bool checked = false;
    engine.batch_check = [&] {
        const auto cpu = Device(kCPU);
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        const auto edges = ops::reshape(
            ops::tensor(std::array<std::int64_t, 3>{0, 0, std::int64_t(std::bit_cast<std::uint32_t>(nan)) << 32}, cpu),
            {3, 1});
        for (bool conditional : {false, true}) {
            MfqSamplingParams params{.temperature = .8, .top_k = conditional ? 2 : 0, .top_p = 1};
            BatchDraft bad, peer;
            bad.predictor_base = 7;
            bad.drafts = {1};
            bad.proposals = {{0, 1}};
            int depth = 3, healthy_depth = 3;
            std::int64_t position = 9;
            const auto draw = [&] {
                if (conditional)
                    mtp::draw_conditional_block(
                        edges, 3, 2, params, [] { return .25; }, bad.drafts, bad.compact_proposals);
                else
                    bad.proposals.push_back(mtp::probabilities(
                        ops::tensor(std::array<float, 2>{nan, -std::numeric_limits<float>::infinity()}, cpu), params));
            };
            require(!bad.sample_draft(depth, 1, draw, [&](auto base) { position = base; }));
            require(position == 7 && depth == 1 && bad.drafts.empty() && bad.proposals.empty() &&
                    bad.compact_proposals.empty());
            require(peer.sample_draft(
                healthy_depth, 0,
                [&] {
                    auto proposal = mtp::probabilities(ops::tensor(std::array<float, 2>{0, 10}, cpu), params);
                    peer.drafts.push_back(mtp::sample(proposal, .5));
                },
                [](auto) { require(false); }));
            require(healthy_depth == 3 && peer.drafts == std::vector<std::int32_t>{1});
        }
        checked = true;
    };
    TestScheduler scheduler(engine, {8, 4096});
    auto first = scheduler.submit(request(0, 32));
    auto peer = scheduler.submit(request(1));
    drain(peer);
    drain(first);
    require(checked && scheduler.status().healthy);
}

#ifndef _WIN32
void test_dsml_transport() {
    auto* output = std::tmpfile();
    require(output);
    const auto original = dup(STDOUT_FILENO);
    require(dup2(fileno(output), STDOUT_FILENO) >= 0);
    prepare_mfq_stdio_transport();
    require(dup2(original, STDOUT_FILENO) >= 0);
    close(original);
    for (const auto* architecture : {"deepseek_v4", "deepseek_v41"}) {
        FakeEngine engine;
        engine.start();
        std::istringstream input(
            R"({"id":"bad","op":"generate","params":{"input":{"messages":[{"role":"user","content":"hello"}]},"template":{"reasoning_effort":"minimal"}}})"
            "\n");
        auto* saved = std::cin.rdbuf(input.rdbuf());
        require(make_mfq_stdio_transport({.model_type = architecture})->run(engine) == 0);
        std::cin.rdbuf(saved);
        engine.shutdown();
    }
    std::rewind(output);
    int rejected = 0;
    char line[4096];
    while (std::fgets(line, sizeof line, output)) {
        const auto event = json::parse(line);
        if (event.value("id", "") != "bad")
            continue;
        require(event.at("error").at("status_code") == 400);
        require(event.at("error").at("code") == "invalid_request_error");
        ++rejected;
    }
    require(rejected == 2);
    std::fclose(output);
}
#endif

int main() {
    test_verification_refusal();
    test_draft_isolation();
    try {
        FakeEngine engine;
        engine.start();
        throw std::runtime_error("leave live scheduler");
    } catch (const std::runtime_error& error) {
        require(std::string(error.what()) == "leave live scheduler");
    }
    for (const auto* architecture : {"deepseek_v4", "deepseek_v41"}) {
        using Json = nlohmann::ordered_json;
        for (const auto* key : {"tool_calls", "tools", "parallelToolCalls"}) {
            Json message{{"role", "system"}, {"content", "test"}}, options = Json::object();
            if (std::string_view(key) == "parallelToolCalls")
                options[key] = "true";
            else
                message[key] = Json{{"bad", 1}};
            try {
                render_dsml(architecture, Json::array({message}).dump(), options.dump());
                require(false);
            } catch (const std::invalid_argument& error) {
                require(std::string(error.what()).find(key) != std::string::npos);
            }
        }
    }
#ifndef _WIN32
    test_dsml_transport();
#endif
    test_live_decode_rate();
    test_live_request_metrics();
    test_probability_contract();
    test_chat_input_contract();
    test_benchmark_input_contract();
    test_cached_video_media_contract();
    test_decision_media_contract();
    test_token_count_contract();
    test_decode_timing();
    {
        FakeEngine engine;
        Scheduler::Limits limits;
        limits.requests = 1;
        TestScheduler scheduler(engine, limits);
        auto input = request(0, 1);
        input.token_ids = {59};
        auto handle = scheduler.submit(input);
        while (!engine.blocked)
            std::this_thread::yield();
        bool busy = false;
        try {
            scheduler.submit(request(1));
        } catch (const AdmissionError& error) {
            busy = error.reason == AdmissionError::Reason::busy;
        }
        engine.resume = true;
        drain(handle);
        const auto completed = scheduler.snapshot();
        require(completed.requests == 0 && completed.input_bytes == 0);
        require(busy);
        drain(scheduler.submit(request(1, 1)));
    }
    {
        FakeEngine engine;
        Scheduler::Limits limits;
        limits.requests = 1;
        limits.commands = 1;
        TestScheduler scheduler(engine, limits);
        auto input = request(0, 20);
        input.token_ids = {59};
        auto handle = scheduler.submit(input);
        while (!engine.blocked)
            std::this_thread::yield();
        // A stale cancellation must not consume the last active request's stop slot.
        scheduler.cancel_async("expired");
        bool rejected = false;
        try {
            for (int n = 0; n < 16; ++n)
                scheduler.cancel_async("0");
        } catch (const tyloi::ResourceExhausted&) {
            rejected = true;
        }
        engine.resume = true;
        require(!rejected);
        drain(handle, true);
        const auto cancelled = scheduler.snapshot();
        require(cancelled.requests == 0 && cancelled.input_bytes == 0);
        drain(scheduler.submit(request(1, 1)));
    }
    {
        FakeEngine engine;
        Scheduler::Limits limits;
        limits.input_bytes = 64 * 1024;
        limits.pixel_bytes = 128 * 1024;
        TestScheduler scheduler(engine, limits);
        auto input = request(0, 1);
        auto& pixels = input.input.media.emplace().pixel_values;
        pixels.resize(limits.pixel_bytes / sizeof(float));
        drain(scheduler.submit(input));
        pixels.push_back(0);
        try {
            scheduler.submit(input);
            require(false);
        } catch (const AdmissionError& error) {
            require(error.reason == AdmissionError::Reason::too_large);
        }
        pixels.pop_back();
        input.input.prompt.resize(limits.input_bytes);
        try {
            scheduler.submit(input);
            require(false);
        } catch (const AdmissionError& error) {
            require(error.reason == AdmissionError::Reason::too_large);
        }
        input.input.prompt.clear();
        drain(scheduler.submit(input));
    }
    {
        FakeEngine engine;
        TestScheduler scheduler(engine);
        auto input = request(0, 1);
        input.token_ids = {59};
        auto handle = scheduler.submit(input);
        while (!engine.blocked)
            std::this_thread::yield();
        const auto started = Clock::now();
        for (int index = 0; index < 1000; ++index) {
            const auto snapshot = scheduler.snapshot();
            require(snapshot.status.healthy && snapshot.engine == Metrics({{"released", 0}}));
        }
        require(Clock::now() - started < 100ms);
        require(engine.advances[0] == 0);
        engine.resume = true;
        drain(handle);
        // A terminal response must already expose post-cleanup resources.
        // Reading status must not require a later blocking control command.
        require(scheduler.snapshot().engine == Metrics({{"released", 1}}));
        require(scheduler.snapshot().last_request);
        require(scheduler.snapshot().last_request->id == "0");
        require(scheduler.snapshot().last_request->phase == "completed");
    }
    {
        FakeEngine engine;
        TestScheduler scheduler(engine, {8, 4096});
        auto slow = scheduler.submit(request(0));
        auto fast = scheduler.submit(request(1));
        drain(fast);
        const auto paused = engine.advances[0].load();
        require(paused > 0 && paused < 12);
        auto another = scheduler.submit(request(2, 3));
        drain(another);
        require(engine.advances[0] == paused);
        drain(slow);
        auto blocked = scheduler.submit(request(3, 100));
        while (engine.advances[3] == 0)
            std::this_thread::yield();
        require(scheduler.cancel_request("3"));
        require(!scheduler.cancel_request("unknown"));
        drain(blocked, true);
        auto session = request(4, 100);
        session.input.cache_plan.session_id = "session";
        auto handle = scheduler.submit(session);
        require(scheduler.session({SessionCommand::Kind::trim}).count == 7);
        require(scheduler.session({SessionCommand::Kind::budget}).count == 7);
        for (const auto kind :
             {SessionCommand::Kind::clear, SessionCommand::Kind::memory_budget, SessionCommand::Kind::refresh}) {
            bool rejected = false;
            try {
                scheduler.session({kind});
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            require(rejected);
        }
        session.id = "5";
        bool conflict = false;
        try {
            scheduler.submit(session);
        } catch (const std::invalid_argument&) {
            conflict = true;
        }
        require(conflict);
        conflict = false;
        try {
            scheduler.session({SessionCommand::Kind::close, "session"});
        } catch (const std::runtime_error&) {
            conflict = true;
        }
        require(conflict);
        for (const auto& fork : {SessionCommand{SessionCommand::Kind::fork, "session", "other"},
                                 SessionCommand{SessionCommand::Kind::fork, "other", "session"}}) {
            conflict = false;
            try {
                scheduler.session(fork);
            } catch (const std::runtime_error&) {
                conflict = true;
            }
            require(conflict);
        }
        require(scheduler.cancel_session("session"));
        drain(handle, true);
        auto anonymous = scheduler.submit(request(5, 100));
        require(scheduler.session({SessionCommand::Kind::close, "session"}).count == 7);
        require(!scheduler.cancel_session(""));
        drain(anonymous);
        auto deadline = request(6, 100);
        deadline.deadline = Clock::now() + 15ms;
        auto expiring = scheduler.submit(deadline);
        std::this_thread::sleep_for(30ms);
        drain(expiring, true);
        auto active = scheduler.submit(request(7, 100));
        auto queued = scheduler.submit(request(8, 100));
        auto waiting = scheduler.submit(request(9, 100));
        require(scheduler.cancel_request("9"));
        drain(waiting, true);
        require(scheduler.reload(64) == 64 && engine.reloads == 1);
        drain(active, true);
        drain(queued, true);
        auto shutdown = scheduler.submit(request(10, 100));
        scheduler.shutdown();
        drain(shutdown, true);
    }
    {
        FakeEngine engine;
        TestScheduler scheduler(engine);
        auto pressure = request(0);
        pressure.token_ids = {58};
        auto output = scheduler.submit(pressure);
        bool failed = false;
        while (!output->done())
            for (const auto& event : output->wait()) {
                if (const auto* failure = std::get_if<Failed>(&event.data)) {
                    require(failure->code == "resource_exhausted" && failure->retryable);
                    require(failure->message == "graph reservation refused");
                    failed = true;
                }
            }
        require(failed && engine.released == 1 && scheduler.status().healthy);
        drain(scheduler.submit(request(1)));
    }
    {
        FakeEngine engine;
        TestScheduler scheduler(engine);
        auto first = scheduler.submit(request(0, 100));
        auto bad = request(1);
        bad.token_ids = {63};
        auto second = scheduler.submit(bad);
        drain(first, false, true);
        drain(second, false, true);
        require(!scheduler.status().healthy);
        require(engine.active.empty());
    }
    {
        FakeEngine engine;
        TestScheduler scheduler(engine, {64, 4096}); // bytes, not event count, limits progress
        auto large = request(0, 100);
        large.token_ids = {61};
        auto slow = scheduler.submit(large);
        drain(scheduler.submit(request(1, 4)));
        const auto paused = engine.advances[0].load();
        require(paused >= 2 && paused <= 3);
        drain(scheduler.submit(request(2, 4)));
        require(engine.advances[0] == paused);
        scheduler.cancel_request("0");
        drain(slow, true); // reserved terminal space remains available
        auto oversized = request(3);
        oversized.token_ids = {62};
        auto bad = scheduler.submit(oversized);
        drain(scheduler.submit(request(4, 4)));
        drain(bad, false, true);
        require(engine.released == 5);
        bool failed = false;
        try {
            scheduler.reload(13);
        } catch (const std::runtime_error&) {
            failed = true;
        }
        require(failed);
        failed = false;
        try {
            scheduler.submit(request(5));
        } catch (const std::runtime_error&) {
            failed = true;
        }
        require(failed);
        require(scheduler.reload(64) == 64);
        require(scheduler.status().healthy);
        drain(scheduler.submit(request(6, 4)));
    }
    {
        FakeEngine engine;
        TestScheduler scheduler(engine, {64, 8192});
        auto variable = request(0, 4);
        variable.token_ids = {60};
        auto slow = scheduler.submit(variable);
        drain(scheduler.submit(request(1, 4)));
        // Both deltas fit individually. Their sum pauses the producer instead
        // of reporting output_limit or losing the second delta.
        int outputs = 0, terminals = 0;
        while (!slow->done())
            for (const auto& event : slow->wait()) {
                outputs += std::holds_alternative<OutputDelta>(event.data);
                if (terminal(event.data)) {
                    require(std::holds_alternative<Completed>(event.data));
                    ++terminals;
                }
            }
        require(outputs == 4 && terminals == 1);
    }
    {
        FakeEngine engine;
        TestScheduler scheduler(engine, {64, 8192});
        auto variable = request(0, 2);
        variable.token_ids = {60};
        auto slow = scheduler.submit(variable);
        // The final delta and terminal arrive together, with the delta blocked.
        while (engine.released == 0)
            std::this_thread::yield();
        scheduler.shutdown();
        drain(slow); // shutdown must not wait for the consumer to drain
        require(scheduler.snapshot().requests == 0);
    }
}
