#include "tests/support/check.h"
#include "engine/generation/step.h"
#include "engine/scheduler/request.h"
#include "transport.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using test_check::require;

using Json = nlohmann::json;
using namespace std::chrono_literals;
using tyloi::engine::EngineInfo;
using tyloi::engine::EngineRequest;
using tyloi::engine::Generation;
using tyloi::engine::Request;
using tyloi::engine::RequestId;
using tyloi::engine::ScheduledEngine;

namespace {

class ParityEngine final : public ScheduledEngine {
  public:
    using ScheduledEngine::start;

    explicit ParityEngine(bool hold_generation = false) : hold_generation_(hold_generation) {}

    ~ParityEngine() override {
        if (scheduler_)
            shutdown();
    }

  protected:
    EngineInfo describe() const override {
        EngineInfo info;
        info.max_requests = 4;
        info.max_context = 512;
        info.vocab_size = 32000;
        info.model_type = "transport-parity";
        return info;
    }

    bool ready() const override { return true; }
    bool can_batch(const EngineRequest&) const override { return true; }
    std::unique_ptr<tyloi::Executor::Scope> enter() override { return {}; }

    void prepare_request(Request& request, bool batched) override {
        request.submitted.token_ids = {1, 2};
        tyloi::engine::prepare_request(request, nullptr, describe(), batched, false);
    }

    void execute(const std::vector<RequestId>&) override {}

    Generation generate(const RequestId&, Request& request) override {
        const auto& submitted = request.submitted;
        auto& output = *request.output;
        if (output.result.cancelled)
            co_return;

        while (hold_generation_ && !output.result.cancelled) {
            co_yield tyloi::engine::PrefillProgress{{0, 0, 0, 0}, false, false};
            std::this_thread::sleep_for(1ms);
        }
        if (output.result.cancelled)
            co_return;

        co_yield tyloi::engine::PrefillProgress{{2, 0, 0, 0}, false, false};

        const bool parallel =
            submitted.input.chat_input && submitted.input.chat_input->parallel_tool_calls.value_or(false);
        tyloi::engine::MessageDiff diff;
        diff.content_delta =
            "seed=" + std::to_string(submitted.input.sampling.seed) + ";parallel=" + (parallel ? "true" : "false");
        output.result.completion_tokens = 1;
        output.metrics.mark_token();
        request.complete();
        co_yield tyloi::engine::OutputDelta{{42}, {std::move(diff)}};
    }

    void retire_request(Request&) noexcept override {}

    tyloi::engine::SessionResult session_command(const tyloi::engine::SessionCommand&) override { return {}; }

    void unload_model() override {}

    tyloi::engine::ControlResult control_command(tyloi::engine::ControlRequest request) override {
        if (const auto* count = std::get_if<tyloi::engine::CountTokens>(&request))
            return tyloi::engine::TokenCount{count->prompt.size(), describe().max_context};
        throw std::runtime_error("unsupported parity control request");
    }

  private:
    const bool hold_generation_;
};

Json generate_request(const Json& sampling) {
    return {
        {"input", {{"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})}}},
        {"sampling", sampling},
        {"parallel_tool_calls", true},
        {"stream", false},
    };
}

std::string line_request(const std::string& id, const std::string& op, const Json& params = Json::object()) {
    return Json{{"v", 1}, {"id", id}, {"op", op}, {"params", params}}.dump() + '\n';
}

void write_all(int fd, const char* data, std::size_t size) {
    while (size != 0) {
        const auto written = ::write(fd, data, size);
        require(written > 0);
        data += written;
        size -= static_cast<std::size_t>(written);
    }
}

using tyloi::ipc::Reader;
Json next(Reader& reader) {
    std::string line;
    require(reader.next(line));
    return Json::parse(line);
}

void wait_clean_exit(pid_t child) {
    int status;
    for (int i = 0; i < 300; ++i) {
        const auto waited = ::waitpid(child, &status, WNOHANG);
        require(waited == 0 || waited == child);
        if (waited == child) {
            require(WIFEXITED(status) && WEXITSTATUS(status) == 0);
            return;
        }
        std::this_thread::sleep_for(10ms);
    }
    ::kill(child, SIGKILL);
    ::waitpid(child, &status, 0);
    require(false && "transport did not drain and exit");
}

struct Channels {
    int input, output;
    pid_t child;
};

Channels spawn_stdio(bool managed) {
    int input[2], output[2];
    require(::socketpair(AF_UNIX, SOCK_STREAM, 0, input) == 0);
    require(::socketpair(AF_UNIX, SOCK_STREAM, 0, output) == 0);
    const auto child = ::fork();
    require(child >= 0);
    if (!child) {
        ::close(input[0]);
        ::close(output[0]);
        require(::dup2(input[1], STDIN_FILENO) >= 0);
        require(::dup2(output[1], STDOUT_FILENO) >= 0);
        ::close(input[1]);
        ::close(output[1]);
        std::optional<MfqIpcSession> session;
        if (managed)
            session.emplace();
        else
            prepare_mfq_stdio_transport();
        ParityEngine engine(managed);
        engine.start();
        MfqRuntimeTransportConfig config;
        config.model_name = "parity";
        config.model_type = "transport-parity";
        const int result = make_mfq_stdio_transport(std::move(config))->run(engine);
        engine.shutdown();
        session.reset();
        _exit(result);
    }
    ::close(input[1]);
    ::close(output[1]);
    for (const int fd : {input[0], output[0]}) {
        timeval timeout{3, 0};
        require(::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout) == 0);
    }
    return {input[0], output[0], child};
}

void send_request(int fd, const std::string& line) { write_all(fd, line.data(), line.size()); }

void test_managed_channels() {
    auto [control, inference, child] = spawn_stdio(true);
    Reader commands(control), results(inference);
    require(next(commands).at("transport") == "dual");
    send_request(control, line_request("h", "health"));
    require(next(commands).at("data").at("status") == "ok");

    // Leave a reply larger than the socket buffer unread. Control must still answer.
    const std::string large_id(1024 * 1024, 'x');
    send_request(inference, line_request(large_id, "count_tokens", {{"prompt", "hi"}}));
    send_request(inference, line_request("cancel-me", "generate", generate_request({{"seed", 7}})));
    const auto registered = next(commands);
    require(registered.at("id") == "cancel-me" && registered.at("data").at("event") == "request.registered");
    send_request(control, line_request("s", "status"));
    require(next(commands).at("id") == "s");
    send_request(control, line_request("cancel", "request.cancel", {{"target_id", "cancel-me"}}));
    auto ack = next(commands), release = next(commands);
    if (release.at("id") == "cancel")
        std::swap(ack, release);
    require(ack.at("id") == "cancel" && ack.at("data").at("accepted") == true);
    require(release.at("id") == "cancel-me" && release.at("data").at("event") == "request.released");
    // Reuse the released ID while inference output is still blocked.
    send_request(inference, line_request("cancel-me", "count_tokens", {{"prompt", "new"}}));
    require(next(results).at("id") == large_id);
    const auto event = next(results);
    require(event.at("id") == "cancel-me");
    if (event.at("type") == "event") {
        require(event.at("data").at("finish_reason") == "cancelled");
        require(next(results).at("type") == "done");
    } else {
        require(event.at("type") == "error" && event.at("error").at("code") == "cancelled");
    }
    const auto reused = next(results);
    require(reused.at("id") == "cancel-me" && reused.at("type") == "result");
    require(reused.at("data").at("prompt_tokens") == 3);
    ::shutdown(control, SHUT_WR);
    wait_clean_exit(child);
    std::string extra;
    require(!commands.next(extra) && !results.next(extra));
    ::close(control);
    ::close(inference);
}

int free_port() {
    const auto socket = ::socket(AF_INET, SOCK_STREAM, 0);
    require(socket >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = 0;
    require(::bind(socket, reinterpret_cast<const sockaddr*>(&address), sizeof address) == 0);
    socklen_t length = sizeof address;
    require(::getsockname(socket, reinterpret_cast<sockaddr*>(&address), &length) == 0);
    const auto port = ntohs(address.sin_port);
    ::close(socket);
    return port;
}

struct HttpResponse {
    int status = 0;
    Json body;
};

std::optional<HttpResponse> http_request(int port, const std::string& method, const std::string& path,
                                         const Json& body = {}, bool authenticate = true) {
    const auto socket = ::socket(AF_INET, SOCK_STREAM, 0);
    if (socket < 0)
        return std::nullopt;
    timeval timeout{2, 0};
    ::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
    ::setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(static_cast<std::uint16_t>(port));
    if (::connect(socket, reinterpret_cast<const sockaddr*>(&address), sizeof address) != 0) {
        ::close(socket);
        return std::nullopt;
    }

    const auto payload = body.is_null() ? std::string() : body.dump();
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (authenticate)
        request += "Authorization: Bearer secret\r\n";
    if (!payload.empty())
        request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(payload.size()) + "\r\n";
    else
        request += "Content-Length: 0\r\n";
    request += "\r\n" + payload;
    write_all(socket, request.data(), request.size());

    std::string response;
    char buffer[4096];
    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const auto count = ::recv(socket, buffer, sizeof buffer, 0);
        if (count <= 0) {
            ::close(socket);
            return std::nullopt;
        }
        response.append(buffer, static_cast<std::size_t>(count));
        header_end = response.find("\r\n\r\n");
    }
    const auto header = response.substr(0, header_end);
    const auto status_start = header.find(' ');
    require(status_start != std::string::npos);
    const auto status_end = header.find(' ', status_start + 1);
    const auto status = std::stoi(header.substr(status_start + 1, status_end - status_start - 1));
    const std::string length_marker = "Content-Length:";
    const auto length_start = header.find(length_marker);
    require(length_start != std::string::npos);
    const auto length_value = header.find_first_not_of(' ', length_start + length_marker.size());
    const auto length_end = header.find("\r\n", length_value);
    const auto length = static_cast<std::size_t>(std::stoull(header.substr(length_value, length_end - length_value)));
    const auto body_start = header_end + 4;
    while (response.size() - body_start < length) {
        const auto count = ::recv(socket, buffer, sizeof buffer, 0);
        if (count <= 0) {
            ::close(socket);
            return std::nullopt;
        }
        response.append(buffer, static_cast<std::size_t>(count));
    }
    ::close(socket);
    return HttpResponse{status, Json::parse(response.substr(body_start, length))};
}

void run_http_child(int port) {
    ParityEngine engine;
    engine.start();
    MfqHttpRuntimeTransportConfig config;
    config.model_name = "parity";
    config.model_type = "transport-parity";
    config.host = "127.0.0.1";
    config.port = port;
    config.api_key = "secret";
    const auto result = make_mfq_http_transport(std::move(config))->run(engine);
    engine.shutdown();
    _exit(result);
}

void test_transport_parity() {
    const auto port = free_port();
    const auto child = ::fork();
    require(child >= 0);
    if (!child)
        run_http_child(port);
    auto [input, output, worker] = spawn_stdio(false);
    Reader reader(output);
    require(next(reader).at("type") == "ready");
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (!http_request(port, "GET", "/runtime/status")) {
        require(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(10ms);
    }
    const auto health = http_request(port, "GET", "/runtime/health", {}, false);
    require(health && health->status == 200);
    const std::string bytes =
        line_request("health", "health") + line_request("count", "count_tokens", {{"prompt", "猫"}});
    const auto split = bytes.find("猫") + 1;
    write_all(input, bytes.data(), split);
    const auto status = next(reader);
    require(status.at("id") == "health");
    require(status.at("data").at("status") == health->body.at("status"));
    require(status.at("data").at("model_type") == health->body.at("model_type"));
    const auto generate = generate_request({{"max_new_tokens", 1}, {"seed", 42}});
    send_request(input, bytes.substr(split) + line_request("generate", "generate", generate));
    const auto count = next(reader);
    require(count.at("id") == "count" && count.at("data").at("prompt_tokens") == 3);
    require(count.at("data").at("context_size") == 512);
    require(count.at("data") == http_request(port, "POST", "/runtime/count_tokens", {{"prompt", "猫"}}).value().body);
    const auto event = next(reader);
    require(event.at("id") == "generate" && event.at("type") == "event");
    const auto& data = event.at("data");
    const auto http = http_request(port, "POST", "/runtime/generate", generate).value();
    require(data.at("output").at("text") == "seed=42;parallel=true");
    for (const auto* field : {"output", "finish_reason", "usage"})
        require(data.at(field) == http.body.at(field));
    require(next(reader).at("type") == "done");
    send_request(input, line_request("trim", "cache.trim"));
    const auto trim = next(reader);
    require(trim.at("data").at("target_bytes") == 0);
    require(trim.at("data") == http_request(port, "POST", "/runtime/cache/trim", Json::object()).value().body);
    const Json cache{{"target_bytes", nullptr}, {"disk_target_bytes", nullptr}, {"ram_target_bytes", nullptr}};
    send_request(input, line_request("cache", "cache.budget", cache));
    require(next(reader).at("data").at("target_bytes") == 0);
    const Json memory{{"target_bytes", nullptr}, {"weight_target_bytes", nullptr}};
    require(http_request(port, "POST", "/runtime/memory/budget", memory).value().status == 200);
    const auto check_error = [&](std::string op, const Json& params) {
        send_request(input, line_request("bad-" + op, op, params));
        const auto frame = next(reader);
        const auto error = http_request(port, "POST", "/runtime/" + op, params).value();
        require(frame.at("type") == "error" && frame.at("id") == "bad-" + op);
        require(error.status == 400 && error.body.at("error") == frame.at("error"));
        require(frame.at("error").at("code") == "invalid_request_error");
        require(frame.at("error").at("status_code") == 400 && !frame.at("error").at("retryable").get<bool>());
    };
    check_error("count_tokens", {{"prompt", std::string(262142, 'x') + "猫"}});
    check_error("generate", generate_request({{"seed", -1}}));
    send_request(input, line_request("metrics", "status"));
    for (const auto& stats : {next(reader).at("data"), http_request(port, "GET", "/runtime/status").value().body}) {
        require(stats.at("total_requests") == 1);
        require(stats.at("failed_requests") == 0);
        require(stats.at("active_requests") == 0);
    }
    const auto denied_status = http_request(port, "GET", "/runtime/status", {}, false).value();
    require(denied_status.status == 401 && denied_status.body.at("error").at("type") == "authentication_error");
    for (const auto* path : {"/runtime/cache/clear", "/runtime/reload", "/runtime/shutdown"}) {
        const auto denied = http_request(port, "POST", path, {}, false).value();
        require(denied.status == 401 && denied.body.at("error").at("type") == "authentication_error");
    }
    send_request(input, line_request("stop", "shutdown"));
    require(next(reader).at("id") == "stop");
    wait_clean_exit(worker);
    ::close(input);
    ::close(output);
    require(http_request(port, "POST", "/runtime/shutdown").value().status == 200);
    wait_clean_exit(child);
}
} // namespace

int main() {
    test_transport_parity();
    test_managed_channels();
}
