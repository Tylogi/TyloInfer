#pragma once

#include "server_jobs_check.h"

#include "components/protocol/protocol.h"
#include "engine/engine.h"
#include "engine/scheduler/request.h"
#include "httplib.h"
#include "models/errors.h"
#include "models/instances.h"
#include "server.h"
#include "server_test_process.h"

#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>

namespace server_test::inference_fixture {
using namespace tyloi::server;
using namespace tyloi::engine;
using namespace std::chrono_literals;
using Json = nlohmann::json;
namespace fs = std::filesystem;

#define CHECK(value) do { if (!(value)) throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #value); } while (false)

inline void write_file(const fs::path& path, std::string_view content) {
    std::ofstream output(path, std::ios::binary);
    output << content;
    CHECK(output.good());
}

inline void fixture_model(const fs::path& root) {
    fs::create_directories(root);
    write_file(root / "config.json", R"({"model_type":"qwen3_5","vocab_size":8,"max_position_embeddings":8192})");
    constexpr std::string_view header = R"({"model.embed_tokens.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})";
    std::ofstream weights(root / "model.safetensors", std::ios::binary);
    const auto bytes = std::uint64_t(header.size());
    weights.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
    weights << header;
    weights.put(0);
    weights.put(0);
    CHECK(weights.good());
    write_file(root / "tokenizer.json", R"({"model":{"type":"BPE","vocab":{"h":0,"i":1,"hi":2},"merges":[["h","i"]]},"added_tokens":[{"id":3,"content":"<eos>","special":true}]})");
    write_file(root / "tokenizer_config.json", R"({"eos_token":"<eos>","add_bos_token":false})");
}

inline std::string fixture_prompt(const InferenceInput& input) {
    if (input.chat_input && !input.chat_input->template_inputs.messages.empty())
        return input.chat_input->template_inputs.messages.back().render_content();
    return input.prompt;
}

inline OutputDelta fixture_delta(common_chat_msg_diff diff) {
    return {{2}, {std::move(diff)}};
}

struct LoadCounters {
    std::atomic<int> alive{0}, requests{0}, cleaned{0};
};

class LoadFixture final : public Engine {
public:
    explicit LoadFixture(std::int64_t context, std::shared_ptr<LoadCounters> counters = {},
        tyloi::engine::EngineOptions::PrefixCacheOptions prefix = {})
        : context_(context), counters_(std::move(counters)), prefix_(std::move(prefix)) {
        start();
        if (counters_) ++counters_->alive;
    }
    ~LoadFixture() override {
        shutdown();
        if (counters_) --counters_->alive;
    }
protected:
    EngineInfo describe() const override {
        EngineInfo result;
        result.max_context = context_;
        result.vocab_size = 8;
        result.model_type = "qwen3_5";
        result.capabilities.family = "fixture";
        result.mtp_available = true;
        return result;
    }
    bool ready() const override { return ready_; }
    std::unique_ptr<tyloi::Executor::Scope> enter() override { return {}; }
    void unload_model() override {
        if (ready_.exchange(false) && counters_) ++counters_->cleaned;
    }
    void prepare_request(Request& request, bool batched) override {
        const auto prompt = fixture_prompt(request.submitted.input);
        request.input.prompt.assign(prompt == "fragmented-tool" || prompt == "bad-tool" ? 12 : 2, 1);
        request.input.sampling = request.submitted.input.sampling;
        request.output.emplace(request.input, nullptr, request.submitted.id);
        request.batched = batched;
        if (counters_) ++counters_->requests;
    }
    Generation generate(const RequestId&, Request& request) override {
        const auto& input = request.submitted.input;
        const auto prompt = fixture_prompt(input);
        if (prompt == "fail") throw std::runtime_error("fixture execution failure");
        if (prompt == "slow") {
            while (!request.output->stopped()) co_yield tyloi::StepState::waiting;
            co_return;
        }

        common_chat_msg_diff diff;
        if (prompt == "fragmented-tool" || prompt == "bad-tool") {
            diff.reasoning_content_delta = "plan";
            diff.content_delta = "checking";
            diff.tool_call_index = 0;
            diff.tool_call_delta = {"look", "", "call-1"};
            co_yield fixture_delta(std::move(diff));

            diff = {};
            diff.tool_call_index = 0;
            diff.tool_call_delta = {"lookup", "{\"x\":", "call-1"};
            co_yield fixture_delta(std::move(diff));

            diff = {};
            diff.tool_call_index = 0;
            diff.tool_call_delta.arguments = prompt == "bad-tool" ? "bad}" : "1}";
            co_yield fixture_delta(std::move(diff));

            if (prompt == "fragmented-tool") {
                diff = {};
                diff.tool_call_index = 1;
                diff.tool_call_delta = {"lookup", "{\"x\":2}", "call-2"};
                co_yield fixture_delta(std::move(diff));
            }
            request.output->result.completion_tokens = prompt == "bad-tool" ? 3 : 4;
            request.output->result.finish_reason = "tool_calls";
            co_return;
        }

        diff.content_delta = "hi";
        if (prompt == "tool") {
            diff.reasoning_content_delta = "thinking";
            diff.tool_call_index = 0;
            diff.tool_call_delta = {"lookup", "{}", "call-1"};
        } else if (prompt == "inspect") {
            auto observed = tyloi::protocol::sampling_params_json(request.input.sampling);
            if (input.chat_input) {
                const auto& chat = input.chat_input->template_inputs;
                observed["messages"] = Json::array();
                for (const auto& message : chat.messages)
                    observed["messages"].push_back({{"role", message.role}, {"content", message.render_content()},
                        {"reasoning", message.reasoning_content}, {"tools", message.tool_calls.size()}});
                observed["tools"] = chat.tools.size();
            }
            diff.content_delta = observed.dump();
        }
        request.output->result.completion_tokens = 1;
        request.output->result.finish_reason = prompt == "tool" ? "tool_calls" : prompt == "limit" ? "length" : "stop";
        co_yield fixture_delta(std::move(diff));
    }
    ControlResult control_command(ControlRequest request) override {
        if (std::holds_alternative<GetMetrics>(request)) return Metrics{};
        throw std::invalid_argument("unsupported fixture control request");
    }
    SessionResult session_command(const SessionCommand& command) override {
        if (command.kind == SessionCommand::Kind::metrics) {
            if (!prefix_.ram_bytes) return {};
            return {0, {{"prefix_cache_supported", 1}, {"prefix_cache_native_hot", 1},
                {"prefix_cache_max_bytes", 0}, {"prefix_cache_ram_max_bytes", static_cast<double>(*prefix_.ram_bytes)},
                {"prefix_cache_disk_max_bytes", static_cast<double>(prefix_.disk_bytes.value_or(0))}}};
        }
        if (command.kind == SessionCommand::Kind::budget && prefix_.ram_bytes) {
            if (command.ram_bytes) prefix_.ram_bytes = command.ram_bytes;
            if (command.disk_bytes) prefix_.disk_bytes = command.disk_bytes;
            return {};
        }
        throw std::invalid_argument("unsupported fixture session command");
    }
private:
    const std::int64_t context_;
    const std::shared_ptr<LoadCounters> counters_;
    std::atomic<bool> ready_{true};
    tyloi::engine::EngineOptions::PrefixCacheOptions prefix_;
};

inline int fixture_server(const fs::path& data) {
    tyloi::server::Config config;
    config.port = 0;
    config.api_key_env = "TYLOINFER_TEST_JOB_API_KEY";
    config.data_dir = data;
    config.exit_on_stdin_close = true;

    EngineFactory factory;
    factory.backend = "fixture";
    factory.unavailable_reason = [](const tyloi::ModelSource&) { return std::string(); };
    factory.load = [](const fs::path& path, const tyloi::server::LoadOptions& options) -> std::unique_ptr<Engine> {
        {
            std::ofstream count(path / "loads", std::ios::app);
            count.put('1');
            count.close();
            CHECK(count.good());
        }
        auto engine = std::make_unique<LoadFixture>(options.context_size ? options.context_size : 128,
            nullptr, options.prefix_cache);
        if (options.context_size == 15 || fs::exists(path / "wait")) {
            write_file(path / "entered", "");
            const auto deadline = Clock::now() + 10s;
            while (!fs::exists(path / "release") && Clock::now() < deadline)
                std::this_thread::sleep_for(1ms);
            CHECK(fs::exists(path / "release"));
        }
        if (options.context_size == 13 || fs::exists(path / "fail-load"))
            throw std::runtime_error("fixture load failure after allocation");
        return engine;
    };
    return tyloi::server::run(config, std::atomic<bool>{false}, std::move(factory));
}

struct Server {
    server_test::job_fixture::Directory directory;
    fs::path root = directory.root;
    std::unique_ptr<server_test::Process> process;
    int port = 0;
    explicit Server(const fs::path& executable, bool fixture = true, std::optional<std::string> allocation_limit_gib = {}) {
        std::vector<std::string> arguments;
        std::map<std::string, std::string> environment;
        if (fixture) arguments = {"--fixture-server", path_utf8(root / "data")};
        else {
            arguments = {"--port", "0", "--data-dir", path_utf8(root / "data"), "--exit-on-stdin-close"};
            environment.emplace("TYLOINFER_RUNTIME_PREFIX_CACHE_DIR", path_utf8(root / "prefix"));
            if (allocation_limit_gib)
                environment.emplace("TYLOINFER_CUDA_VRAM_LIMIT_GIB", *allocation_limit_gib);
        }
        process = std::make_unique<server_test::Process>(executable, arguments, root / "server.log", std::move(environment));
        const auto deadline = Clock::now() + 10s;
        while (!port && Clock::now() < deadline && process->running()) {
            std::istringstream lines(process->output()); std::string line;
            while (std::getline(lines, line)) {
                const auto event = Json::parse(line, nullptr, false);
                if (event.is_object() && event.value("event", "") == "listening") port = event.at("port");
            }
            std::this_thread::sleep_for(10ms);
        }
        if (!port) throw std::runtime_error(process->output());
    }
    ~Server() {
        if (process) { process->close_input(); try { process->wait(); } catch (...) {} }
        process.reset();
    }
    httplib::Result post(const std::string& path, const Json& body, const httplib::Headers& headers = {}) {
        httplib::Client client("127.0.0.1", port); client.set_read_timeout(60);
        return client.Post(path, headers, body.dump(), "application/json");
    }
    Json complete(const httplib::Result& response) {
        CHECK(response && response->status == 202);
        const auto accepted = Json::parse(response->body);
        CHECK(accepted.at("status") == "accepted");
        const auto path = response->get_header_value("Location");
        CHECK(path == "/api/jobs/" + accepted.at("operation_id").get<std::string>());
        const auto deadline = Clock::now() + 60s;
        while (Clock::now() < deadline) {
            auto job = get(path.c_str());
            if (Jobs::terminal(job)) return job;
            std::this_thread::sleep_for(10ms);
        }
        throw std::runtime_error("operation did not terminate");
    }
    Json get(const char* path) {
        httplib::Client client("127.0.0.1", port);
        auto response = client.Get(path); CHECK(response && response->status == 200);
        return Json::parse(response->body);
    }
};

inline std::string register_checkpoint(Server& server, const fs::path& source, const char* name) {
    const auto path = server.root / name;
    fs::create_directories(path);
    for (const auto& file : fs::directory_iterator(source)) if (file.is_regular_file()) {
        std::error_code error;
        fs::create_hard_link(file.path(), path / file.path().filename(), error);
        if (error) fs::copy_file(file.path(), path / file.path().filename());
    }
    const auto response = server.post("/api/models/directories/register", {{"path", path_utf8(path)}});
    CHECK(response && response->status == 200);
    return Json::parse(response->body).at("data").at(0).at("id");
}

template<class Action> void model_error(const char* code, Action action) {
    try { action(); }
    catch (const ModelError& error) { CHECK(std::string(error.code) == code); return; }
    throw std::runtime_error(std::string("expected model error: ") + code);
}

template<class Terminal> void expect_terminal(const std::shared_ptr<Output>& request) {
    const auto deadline = Clock::now() + 5s;
    int terminals = 0;
    while (!terminals && Clock::now() < deadline)
        for (const auto& event : request->wait_for(100ms))
            if (terminal(event.data)) { ++terminals; CHECK(std::holds_alternative<Terminal>(event.data)); }
    CHECK(terminals == 1 && request->done());
}

} // namespace server_test::inference_fixture
