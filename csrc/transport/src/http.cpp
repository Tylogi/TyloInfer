#include "transport/include/transport.h"
#include "transport/protocol/runtime.h"
#include "transport/protocol/realtime.h"
#include "transport/protocol/protocol.h"
#include "engine/engine.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <iostream>
#include <mutex>

namespace {
using namespace tyloi::protocol;
using json = nlohmann::ordered_json;
using Request = httplib::Request;
using Response = httplib::Response;
using Socket = httplib::ws::WebSocket;

void respond(Response& response, std::string body, int status = 200) {
    response.status = status;
    response.set_content(std::move(body), "application/json; charset=utf-8");
}

std::string error_body(const ApiError& error) { return R"({"error":)" + error_json(error) + "}"; }

bool write_sse(httplib::DataSink& sink, const std::string& data) {
    const auto frame = "data: " + data + "\n\n";
    return sink.write(frame.data(), frame.size());
}

int run_mfq_http_transport(const MfqHttpRuntimeTransportConfig& config, const tyloi::engine::ScheduledEngine& engine) {
    if (config.port < 1 || config.port > 65535)
        throw std::runtime_error("runtime transport port must be in [1, 65535]");

    Runtime runtime(config, engine, engine);
    std::atomic<bool> stopping{false}, duplex_active{false};
    httplib::Server server;
    std::mutex duplex_gate;
    Socket* owner = nullptr;
    RealtimeSession realtime(config.runtime_profile, config.backend);
    const auto close_session = [&](Socket* socket, std::string_view expected_id) {
        std::lock_guard lock(duplex_gate);
        if (!owner || (socket && socket != owner) || (!expected_id.empty() && expected_id != realtime.id()))
            return false;
        auto* previous = std::exchange(owner, nullptr);
        duplex_active = false;
        if (!socket && previous->is_open())
            previous->close(httplib::ws::CloseStatus::Normal, "session closed");
        return realtime.close(engine, expected_id);
    };

    server.set_payload_max_length((engine.supports_multimodal_generation() ? 512ULL : 16ULL) * 1024ULL * 1024ULL);
    server.set_read_timeout(300, 0);
    server.set_write_timeout(300, 0);
    server.set_keep_alive_max_count(100);
    server.set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Headers", "Authorization, Content-Type"},
        {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"},
        {"X-Content-Type-Options", "nosniff"},
    });

    server.set_pre_routing_handler([&](const Request& req, Response& res) {
        using Reply = httplib::Server::HandlerResponse;
        // Probes and CORS preflight carry no credentials. Upgrades use this same gate.
        if (req.method == "OPTIONS" || (req.method == "GET" && req.path == "/runtime/health") ||
            config.api_key.empty() || req.get_header_value("Authorization") == "Bearer " + config.api_key)
            return Reply::Unhandled;
        res.set_header("WWW-Authenticate", "Bearer");
        respond(res, error_body({401, "authentication_error", "invalid API key"}), 401);
        return Reply::Handled;
    });
    server.set_exception_handler([](const Request&, Response& res, std::exception_ptr failure) {
        const auto error = request_error(failure);
        respond(res, error_body(error), error.status);
    });
    server.Options(R"(.*)", [](const Request&, Response& res) { res.status = 204; });

    if (runtime.duplex) {
        server.WebSocket("/runtime/realtime", [&](const Request&, Socket& ws) {
            try {
                std::string message;
                while (!stopping && ws.is_open()) {
                    const auto kind = ws.read(message);
                    if (kind == httplib::ws::ReadResult::Fail)
                        break;
                    if (kind != httplib::ws::ReadResult::Text)
                        throw ApiError(400, "invalid_request_error", "duplex backend accepts JSON text frames only");
                    std::lock_guard lock(duplex_gate);
                    if (stopping || !ws.is_open())
                        break;
                    if (owner && owner != &ws)
                        throw ApiError(409, "conflict", "the worker already owns a duplex session");
                    owner = &ws;
                    realtime.handle(engine, message, [&](std::string_view data) { return ws.send(std::string(data)); });
                    duplex_active = realtime.active();
                }
            } catch (...) {
                const auto error = request_error(std::current_exception());
                std::lock_guard lock(duplex_gate);
                if (ws.is_open()) {
                    const auto id = owner == &ws ? realtime.id() : std::string_view{};
                    ws.send(realtime_session_closed_json(id, error.status < 500 ? "invalid_request" : "backend_error",
                                                         error.what()));
                    ws.close(error.status < 500 ? httplib::ws::CloseStatus::PolicyViolation
                                                : httplib::ws::CloseStatus::InternalError,
                             "duplex session closed");
                }
            }
            close_session(&ws, {});
        });

        server.Post(R"(/runtime/realtime/sessions/([A-Za-z0-9_-]+)/close)", [&](const Request& req, Response& res) {
            const std::string id = req.matches[1].str();
            if (!close_session(nullptr, id))
                throw ApiError(404, "not_found", "duplex session was not found");
            respond(res, json{{"ok", true}, {"session_id", id}, {"closed", true}}.dump());
        });
    }

    const auto command = [&](std::string_view op) {
        return [&, op](const Request& req, Response& res) {
            respond(res, runtime.command(op, req.body.empty() ? std::string_view("{}") : req.body, duplex_active));
        };
    };
    server.Get("/runtime/health", command("health"));
    server.Get("/runtime/status", command("status"));
    server.Get("/runtime/models", command("models"));
    server.Get("/runtime/realtime/capabilities", command("realtime.capabilities"));
    server.Post("/runtime/cache/clear", command("cache.clear"));
    server.Post("/runtime/cache/refresh", command("cache.refresh"));
    server.Post("/runtime/cache/trim", command("cache.trim"));
    server.Post("/runtime/cache/budget", command("cache.budget"));
    server.Post("/runtime/memory/budget", command("memory.budget"));
    server.Post("/runtime/sessions/fork", command("session.fork"));
    server.Post("/runtime/reload", command("reload"));
    server.Post("/runtime/count_tokens", command("count_tokens"));
    server.Post("/runtime/score", command("score"));
    server.Post("/runtime/request/cancel", command("request.cancel"));
    const auto session = [&](std::string_view op) {
        return [&, op](const Request& req, Response& res) {
            respond(res, runtime.command(op, json{{"session_id", req.matches[1].str()}}.dump(), duplex_active));
        };
    };
    server.Post(R"(/runtime/sessions/([A-Za-z0-9._:-]{1,128})/cancel)", session("session.cancel"));
    server.Delete(R"(/runtime/sessions/([A-Za-z0-9._:-]{1,128}))", session("session.close"));

    server.Post("/runtime/decide", [&](const Request& req, Response& res) {
        const auto id = request_id("decide-");
        res.set_header("X-Request-ID", id);
        respond(res, decide(runtime, req.body, id, [&] { return stopping.load() || req.is_connection_closed(); }));
    });
    server.Post("/runtime/generate", [&](const Request& req, Response& res) {
        const auto disconnected = [&] { return stopping.load() || req.is_connection_closed(); };
        auto generation = std::make_shared<Generation>(runtime, req.body, std::string{}, disconnected);
        res.set_header("X-Request-ID", generation->id());
        if (!generation->streaming()) {
            generation->run(
                [&](std::string data) {
                    respond(res, std::move(data));
                    return true;
                },
                disconnected);
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8", [generation, &stopping](size_t offset, httplib::DataSink& sink) {
                if (offset)
                    return false;
                try {
                    if (!generation->run([&](const std::string& data) { return write_sse(sink, data); },
                                         [&] { return stopping.load() || !sink.is_writable(); }))
                        return false;
                    if (!write_sse(sink, "[DONE]"))
                        return false;
                } catch (...) {
                    write_sse(sink, error_body(request_error(std::current_exception())));
                }
                sink.done();
                return false;
            });
    });

    server.Post("/runtime/shutdown", [&](const Request&, Response& res) {
        if (stopping.exchange(true))
            throw ApiError(503, "unavailable", "runtime is stopping");
        server.stop();
        engine.cancel_all();
        close_session(nullptr, {});
        respond(res, R"({"status":"ok"})");
    });
    server.Get("/", [&](const Request&, Response& res) {
        respond(res,
                json{{"name", "MFQ C++ HTTP runtime transport"},
                     {"model", config.model_name},
                     {"endpoints",
                      {"/runtime/generate", "/runtime/score", "/runtime/count_tokens", "/runtime/decide",
                       "/runtime/models", "/runtime/health", "/runtime/status", "/runtime/reload", "/runtime/realtime",
                       "/runtime/cache/clear", "/runtime/cache/trim", "/runtime/cache/budget", "/runtime/cache/refresh",
                       "/runtime/memory/budget", "/runtime/sessions/fork", "/runtime/sessions/{id}",
                       "/runtime/sessions/{id}/cancel", "/runtime/request/cancel", "/runtime/shutdown"}}}
                    .dump());
    });

    if (!server.bind_to_port(config.host, config.port)) {
        throw std::runtime_error("failed to bind " + config.host + ":" + std::to_string(config.port));
    }
    const std::string endpoint = "http://" + config.host + ":" + std::to_string(config.port);
    std::cout << "MFQ HTTP runtime transport ready: " << endpoint << " model=" << config.model_name
              << " context=" << config.max_context << " vocab=" << engine.vocab_size() << std::endl;
    if (!server.listen_after_bind()) {
        throw std::runtime_error("runtime transport stopped after binding " + config.host + ":" +
                                 std::to_string(config.port));
    }
    return 0;
}

class MfqHttpTransport final : public MfqTransport {
  public:
    explicit MfqHttpTransport(MfqHttpRuntimeTransportConfig config) : config_(std::move(config)) {}

    int run(const tyloi::engine::ScheduledEngine& engine) override { return run_mfq_http_transport(config_, engine); }

  private:
    MfqHttpRuntimeTransportConfig config_;
};

} // namespace

std::unique_ptr<MfqTransport> make_mfq_http_transport(MfqHttpRuntimeTransportConfig config) {
    return std::make_unique<MfqHttpTransport>(std::move(config));
}
