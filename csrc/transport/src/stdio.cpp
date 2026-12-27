#include "transport/include/transport.h"
#include "transport/protocol/realtime.h"
#include "transport/protocol/runtime.h"
#include "engine/engine.h"

#include <nlohmann/json.hpp>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <list>
#include <map>
#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace tyloi::ipc {
namespace {

#ifdef _WIN32
int transfer(int fd, void* data, DWORD size, bool writing, HANDLE interrupt = nullptr) {
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    OVERLAPPED operation{};
    operation.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!operation.hEvent)
        return 0;
    DWORD count = 0;
    BOOL ok =
        writing ? WriteFile(handle, data, size, &count, &operation) : ReadFile(handle, data, size, &count, &operation);
    if (!ok && GetLastError() == ERROR_IO_PENDING) {
        if (interrupt) {
            HANDLE events[]{operation.hEvent, interrupt};
            if (WaitForMultipleObjects(2, events, FALSE, INFINITE) != WAIT_OBJECT_0)
                CancelIoEx(handle, &operation);
        }
        ok = GetOverlappedResult(handle, &operation, &count, TRUE);
    }
    CloseHandle(operation.hEvent);
    return ok ? static_cast<int>(count) : 0;
}
#endif

} // namespace

int receive(int fd, char* buffer, unsigned size) {
#ifdef _WIN32
    return transfer(fd, buffer, size, false);
#else
    return static_cast<int>(::read(fd, buffer, size));
#endif
}

struct Reader::State {
    explicit State(int input_fd) : fd(input_fd) {
#ifdef _WIN32
        if (!wake)
            throw std::runtime_error("Cannot create IPC interrupt event");
#endif
    }
    ~State() {
#ifdef _WIN32
        CloseHandle(wake);
#endif
    }

    int fd;
    std::string buffer;
#ifdef _WIN32
    HANDLE wake = CreateEventW(nullptr, TRUE, FALSE, nullptr);
#endif
};

Reader::Reader(int fd) : state(std::make_unique<State>(fd)) {}
Reader::~Reader() = default;

void Reader::interrupt() {
#ifdef _WIN32
    SetEvent(state->wake);
#else
    ::shutdown(state->fd, SHUT_RD);
#endif
}

bool Reader::next(std::string& line) {
    auto& current = *state;
    std::size_t start = 0;
    for (;;) {
        const auto end = current.buffer.find('\n', start);
        if (end != std::string::npos) {
            if (end > frame_limit)
                return false;
            line.assign(current.buffer, 0, end);
            current.buffer.erase(0, end + 1);
            return true;
        }
        if (current.buffer.size() > frame_limit)
            return false;
        start = current.buffer.size();
        char bytes[16384];
#ifdef _WIN32
        const auto count = transfer(current.fd, bytes, sizeof bytes, false, current.wake);
#else
        const auto count = receive(current.fd, bytes, sizeof bytes);
#endif
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            return false;
        current.buffer.append(bytes, static_cast<std::size_t>(count));
    }
}

static bool write_frame(int fd, std::string line, [[maybe_unused]] void* wake = nullptr) {
    if (line.size() > frame_limit)
        return false;
    line.push_back('\n');
    for (std::size_t offset = 0; offset < line.size();) {
#ifdef _WIN32
        const auto count = transfer(fd, line.data() + offset, static_cast<DWORD>(line.size() - offset), true, wake);
#else
        const auto count = ::write(fd, line.data() + offset, line.size() - offset);
#endif
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            return false;
        offset += static_cast<std::size_t>(count);
    }
    return true;
}

bool write_line(int fd, std::string line) { return write_frame(fd, std::move(line)); }

// The writer owns the only blocking write. One frame per request per turn.
struct Writer::State {
    struct Queue {
        std::deque<std::string> frames;
        size_t bytes = 0;
        bool failed = false;
    };
    std::mutex mutex;
    std::condition_variable ready;
    std::map<std::string, Queue> queues;
    std::deque<std::string> order;
    size_t bytes = 0, count = 0;
    bool stopped = false, overflow = false;
    int fd;
#ifdef _WIN32
    HANDLE wake = CreateEventW(nullptr, TRUE, FALSE, nullptr);
#endif
    std::thread thread;

    State(int fd, std::function<void()> disconnected)
        : fd(fd), thread([this, fd, disconnected] {
              std::unique_lock lock(mutex);
              for (;;) {
                  ready.wait(lock, [&] { return stopped || !order.empty(); });
                  if (stopped) {
                      if (overflow) {
                          lock.unlock();
                          disconnected();
                      }
                      return;
                  }
                  auto id = std::move(order.front());
                  order.pop_front();
                  auto& q = queues.at(id);
                  auto line = std::move(q.frames.front());
                  q.frames.pop_front();
                  q.bytes -= line.size();
                  bytes -= line.size();
                  if (!q.frames.empty())
                      order.push_back(id);
                  else if (!q.failed)
                      queues.erase(id);
                  lock.unlock();
#ifdef _WIN32
                  const bool written = write_frame(fd, std::move(line), wake);
#else
                  const bool written = write_frame(fd, std::move(line));
#endif
                  lock.lock();
                  if (!written) {
                      if (stopped && !overflow)
                          return;
                      stopped = true;
                      ready.notify_all();
                      lock.unlock();
                      disconnected();
                      return;
                  }
                  --count;
                  ready.notify_all();
              }
          }) {
    }
    ~State() {
        stop();
#ifdef _WIN32
        CloseHandle(wake);
#endif
    }
    void flush() {
        std::unique_lock lock(mutex);
        // A peer that has stopped reading must not prevent process teardown.
        while (count && !stopped) {
            const auto pending = count;
            if (!ready.wait_for(lock, std::chrono::seconds(3), [&] { return count < pending || stopped; }))
                break;
        }
    }
    void interrupt() {
#ifdef _WIN32
        SetEvent(wake);
#else
        ::shutdown(fd, SHUT_WR);
#endif
        ready.notify_all();
    }
    void stop() {
        if (!thread.joinable())
            return;
        {
            std::lock_guard lock(mutex);
            stopped = true;
        }
        interrupt();
        thread.join();
    }
    bool send(Frame frame, bool throttle) {
        auto& line = frame.line;
        const auto& id = frame.id;
        const auto& type = frame.type;
        std::unique_lock lock(mutex);
        const auto full = [&] {
            const auto item = queues.find(id);
            return count >= 4096 || bytes + line.size() > 2 * frame_limit ||
                   (item != queues.end() &&
                    (item->second.frames.size() >= 256 || item->second.bytes + line.size() > frame_limit));
        };
        // Only an individual producer may pause, never a multiplexed channel reader.
        if (throttle && full())
            ready.wait_for(lock, std::chrono::milliseconds(100), [&] { return stopped || !full(); });
        if (stopped)
            return false;
        auto& q = queues[id];
        const bool terminal = type == "done" || type == "error" || type == "result";
        if (q.failed) {
            if (terminal) {
                q.failed = false;
                if (q.frames.empty())
                    queues.erase(id);
            }
            return false;
        }
        if (line.size() > frame_limit || full()) {
            if (type.empty() || type == "log" || type == "load_progress" || throttle) {
                if (q.frames.empty())
                    queues.erase(id);
                return false;
            }
            if (count >= 4352 || (!terminal && type != "event") || frame.event.starts_with("request.")) {
                stopped = overflow = true;
                interrupt();
                return false;
            }
            q.failed = !terminal;
            using nlohmann::json;
            json error{
                {"id", id},
                {"type", "error"},
                {"error", json::parse(protocol::error_json({503, "runtime_backpressure", "Output queue full"}))}};
            if (!frame.instance_id.empty())
                error["instance_id"] = frame.instance_id;
            line = error.dump();
        }
        if (q.frames.empty())
            order.push_back(id);
        q.bytes += line.size();
        bytes += line.size();
        ++count;
        q.frames.push_back(std::move(line));
        ready.notify_all();
        return !q.failed;
    }
};

Writer::Writer(int fd, std::function<void()> disconnected)
    : state(std::make_unique<State>(fd, std::move(disconnected))) {}
Writer::~Writer() = default;
bool Writer::send(Frame frame, bool throttle) { return state->send(std::move(frame), throttle); }
void Writer::flush() { state->flush(); }
void Writer::stop() { state->stop(); }
} // namespace tyloi::ipc

namespace {
using namespace tyloi::protocol;
using json = nlohmann::ordered_json;
using tyloi::ipc::Frame;
std::mutex stdio_protocol_mutex;
int stdio_protocol_fd = -1;

struct WorkerChannels {
    tyloi::ipc::Reader control_input{0}, inference_input{stdio_protocol_fd};
    std::atomic<bool> stopping{false};
    tyloi::ipc::Writer control{0, [this] { stop(); }};
    tyloi::ipc::Writer output{stdio_protocol_fd, [this] { stop(); }};
    std::mutex dispatch_gate;
    std::function<void(const std::string&)> dispatch;
    std::thread listener{[this] {
        try {
            std::string line;
            while (!stopping && control_input.next(line)) {
                std::lock_guard lock(dispatch_gate);
                if (dispatch)
                    dispatch(line);
                else if (json::parse(line).at("op") == "shutdown")
                    break;
            }
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
        }
        stop();
    }};

    void stop() {
        if (!stopping.exchange(true)) {
            control_input.interrupt();
            inference_input.interrupt();
        }
    }
    ~WorkerChannels() {
        stop();
        listener.join();
        control.flush();
        output.flush();
    }
    void notify(const std::string& id, const char* event) {
        json value{{"id", id}, {"type", "event"}, {"data", {{"event", event}}}};
        control.send({value.dump(), id, "event", event, {}});
    }
};
std::optional<WorkerChannels> worker;

// Standalone stdin may be a synchronous Windows console, pipe or file.
bool read_stdin_frame(std::string& line, bool& oversized) {
    line.clear();
    oversized = false;
    char chunk[8192];
    for (;;) {
        std::cin.getline(chunk, sizeof chunk);
        const auto count = static_cast<size_t>(std::cin.gcount());
        if (std::cin.bad() || !count)
            return !line.empty();
        const bool delimiter = std::cin.good();
        const auto bytes = count - (delimiter ? 1 : 0);
        if (std::cin.fail())
            std::cin.clear();
        if (bytes > tyloi::ipc::frame_limit - line.size()) {
            oversized = true;
            if (!delimiter)
                std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            return true;
        }
        line.append(chunk, bytes);
        if (delimiter || std::cin.eof())
            return true;
    }
}

static bool send_frame(Frame frame, bool control = false, bool throttle = false) {
    if (worker)
        return (control ? worker->control : worker->output).send(std::move(frame), throttle);
    auto& line = frame.line;
    line.push_back('\n');
    std::lock_guard<std::mutex> lock(stdio_protocol_mutex);
    if (stdio_protocol_fd < 0)
        return false;
    size_t offset = 0;
    while (offset < line.size()) {
#ifdef _WIN32
        const auto remaining =
            std::min<size_t>(line.size() - offset, static_cast<size_t>(std::numeric_limits<int>::max()));
        const int written = _write(stdio_protocol_fd, line.data() + offset, static_cast<unsigned int>(remaining));
#else
        const ssize_t written = ::write(stdio_protocol_fd, line.data() + offset, line.size() - offset);
#endif
        if (written < 0 && errno == EINTR)
            continue;
        if (written <= 0)
            return false;
        offset += static_cast<size_t>(written);
    }
    return true;
}

void write_stdio_protocol(const json& frame) {
    send_frame({frame.dump(), {}, frame.at("type").get<std::string>(), {}, {}}, true);
}

bool reply(const std::string& id, const char* type, std::string_view data = {}, bool control = false,
           bool throttle = false) {
    // Protocol payloads are already encoded. Only the outer NDJSON envelope belongs here.
    std::string line = json{{"id", id}, {"type", type}}.dump();
    if (!data.empty()) {
        line.pop_back();
        line += std::string_view(type) == "error" ? R"(,"error":)" : R"(,"data":)";
        line += data;
        line.push_back('}');
    }
    return send_frame({std::move(line), id, type, {}, {}}, control, throttle);
}

class MfqStdioTransport final : public MfqTransport {
  public:
    MfqStdioTransport(MfqRuntimeTransportConfig config, const tyloi::engine::ScheduledEngine* jev)
        : config_(std::move(config)), jev_(jev) {}

    int run(const tyloi::engine::ScheduledEngine& engine) override {
        const auto& decisions = jev_ ? *jev_ : engine;
        if (stdio_protocol_fd < 0)
            throw std::runtime_error("prepare_mfq_stdio_transport must be called before model loading");
        Runtime runtime(config_, engine, decisions);
        RealtimeSession realtime(config_.runtime_profile, config_.backend);
        std::atomic<bool> duplex_active{false};
        std::string channel;
        std::mutex snapshot_order, requests;
        struct Task {
            std::atomic<bool> cancelled{false}, done{false};
            std::jthread thread;
        };
        std::list<Task> tasks;
        std::map<std::string, Task*> active;
        const auto mark_cancelled = [&](const std::string& target) {
            std::lock_guard lock(requests);
            auto item = active.find(target);
            if (item == active.end())
                return false;
            item->second->cancelled = true;
            return true;
        };
        const auto finish = [&](const std::string& id, const char* type, std::string_view data) {
            // The host may unload the worker or reuse the ID as soon as it sees request.released.
            reply(id, type, data);
            {
                std::lock_guard lock(requests);
                active.erase(id);
            }
            if (worker)
                worker->notify(id, "request.released");
        };
        const auto start = [&](const std::string& id, bool decision, std::string params) {
            auto& task = tasks.emplace_back();
            {
                std::lock_guard lock(requests);
                if (!active.emplace(id, &task).second) {
                    tasks.pop_back();
                    throw ApiError(409, "duplicate_request", "Duplicate request ID");
                }
            }
            try {
                if (worker)
                    worker->notify(id, "request.registered");
                task.thread = std::jthread([&, id, decision, params = std::move(params)] {
                    std::string data;
                    const char* type = decision ? "result" : "done";
                    try {
                        const auto cancelled = [&] { return task.cancelled.load(); };
                        if (decision) {
                            data = decide(runtime, params, id, cancelled);
                        } else {
                            Generation generation(runtime, params, id, cancelled);
                            if (!generation.run(
                                    [&](const std::string& event) { return reply(id, "event", event, false, true); }))
                                throw ApiError(503, "runtime_backpressure", "Output queue full");
                        }
                    } catch (...) {
                        type = "error";
                        data = error_json(request_error(std::current_exception()));
                    }
                    finish(id, type, data);
                    task.done = true;
                });
                return;
            } catch (const std::system_error&) {
                finish(id, "error", error_json({503, "runtime_busy", "Cannot start a request thread"}));
            } catch (...) {
                finish(id, "error", error_json(request_error(std::current_exception())));
            }
            tasks.pop_back();
        };

        const auto dispatch = [&](const std::string& line, bool control, bool oversized = false) {
            std::string id;
            try {
                if (oversized)
                    throw ApiError(413, "request_too_large", "stdio frame exceeds 64 MiB");
                auto request = json::parse(line, nullptr, false);
                if (!request.is_object() || (request.contains("id") && !request["id"].is_string()))
                    throw ApiError(400, "backend_protocol_error", "stdio request must be an object with a string id");
                id = request.value("id", "");
                if (!request.contains("op") || !request["op"].is_string())
                    throw ApiError(400, "backend_protocol_error", "stdio request requires a string op");
                const auto op = request.at("op").get<std::string>();
                const json params = request.contains("params") ? std::move(request.at("params")) : json::object();
                if (!params.is_object())
                    throw ApiError(400, "backend_protocol_error", "stdio params must be an object");
                if (op == "shutdown") {
                    if (!id.empty())
                        reply(id, "result", R"({"status":"ok"})", control);
                    if (worker)
                        worker->stop();
                    return false;
                }
                if (op == "request.cancel") {
                    const auto accepted = runtime.cancel(params.dump(), mark_cancelled);
                    if (!id.empty()) {
                        auto ack =
                            control ? json{{"accepted", accepted}} : json{{"status", "ok"}, {"cancelled", accepted}};
                        reply(id, "result", ack.dump(), control);
                    }
                    return true;
                }
                if (id.empty())
                    throw ApiError(400, "backend_protocol_error", "stdio operation requires an id");
                if (control && op != "status" && op != "health" && op != "models" && op != "reload" &&
                    !op.starts_with("cache.") && !op.starts_with("session.") && op != "memory.budget")
                    throw ApiError(400, "unsupported_operation", "Invalid control operation");
                if (op == "generate" || op == "decide") {
                    start(id, op == "decide", params.dump());
                } else if (op == "realtime.open") {
                    if (!runtime.duplex)
                        throw ApiError(501, "unsupported_operation", "this runtime has no realtime backend");
                    if (params.value("mode", "audio") != "audio")
                        throw ApiError(400, "unsupported_operation", "stdio realtime supports audio mode only");
                    if (!channel.empty())
                        throw ApiError(409, "conflict", "a realtime channel is already open");
                    channel = id;
                    reply(id, "result", R"({"status":"ok"})");
                } else if (op == "realtime.close" || op == "realtime.send") {
                    if (channel.empty() || params.value("target_id", "") != channel)
                        throw ApiError(404, "not_found", "realtime channel was not found");
                    if (op == "realtime.close") {
                        realtime.close(engine);
                        duplex_active = false;
                        reply(std::exchange(channel, {}), "done");
                        reply(id, "result", R"({"status":"ok"})");
                    } else {
                        const auto result =
                            realtime.handle(engine, params.value("data", ""), [&](std::string_view data) {
                                return reply(channel, "event", json(data).dump());
                            });
                        duplex_active = realtime.active();
                        reply(id, "result", result);
                    }
                } else if (worker && (op.starts_with("cache.") || op == "memory.budget")) {
                    const auto data = runtime.command(op, params.dump(), duplex_active);
                    std::lock_guard lock(snapshot_order);
                    reply("@snapshot", "result", runtime.command("status", "{}", duplex_active), true);
                    reply(id, "result", data, true);
                } else {
                    std::unique_lock lock(snapshot_order, std::defer_lock);
                    if (control && op == "status")
                        lock.lock();
                    reply(id, "result", runtime.command(op, params.dump(), duplex_active), control);
                }
            } catch (...) {
                if (!control)
                    duplex_active = realtime.active();
                reply(id, "error", error_json(request_error(std::current_exception())), control);
            }
            return true;
        };

        const auto shutdown = [&] {
            if (worker) {
                worker->stop();
                std::lock_guard lock(worker->dispatch_gate);
                worker->dispatch = {};
            }
            for (auto& task : tasks)
                task.cancelled = true;
            const auto attempt = [](auto stop) {
                try {
                    stop();
                } catch (const std::exception& error) {
                    std::cerr << error.what() << '\n';
                }
            };
            if (jev_)
                attempt([&] { jev_->cancel_all(); });
            attempt([&] { engine.cancel_all(); });
            attempt([&] { realtime.close(engine); });
            if (!channel.empty())
                reply(channel, "done");
            tasks.clear();
            worker.reset();
        };
        struct Guard {
            decltype(shutdown)& stop;
            ~Guard() { stop(); }
        } guard{shutdown};
        if (worker) {
            std::lock_guard lock(worker->dispatch_gate);
            worker->dispatch = [&](const std::string& line) { dispatch(line, true); };
            write_stdio_protocol({{"type", "ready"}, {"transport", "dual"}});
        } else {
            write_stdio_protocol({{"type", "ready"}});
        }
        std::string line;
        bool oversized = false;
        while (worker ? !worker->stopping && worker->inference_input.next(line) : read_stdin_frame(line, oversized)) {
            tasks.remove_if([](const Task& task) { return task.done.load(); });
            if (!dispatch(line, false, oversized))
                break;
        }
        return 0;
    }

  private:
    MfqRuntimeTransportConfig config_;
    const tyloi::engine::ScheduledEngine* jev_;
};

} // namespace

MfqIpcSession::MfqIpcSession() {
    prepare_mfq_stdio_transport();
    worker.emplace();
}

MfqIpcSession::~MfqIpcSession() {
    // Loading can fail before run() installs its shutdown guard.
    worker.reset();
}

void report_stdio_expert_progress(std::size_t completed_bytes, std::size_t total_bytes) {
    write_stdio_protocol(
        {{"type", "load_progress"}, {"phase", "experts"}, {"completed", completed_bytes}, {"total", total_bytes}});
}

void report_stdio_load_progress(std::size_t completed, std::size_t total) {
    write_stdio_protocol({{"type", "load_progress"}, {"completed", completed}, {"total", total}});
}

void prepare_mfq_stdio_transport() {
    std::lock_guard<std::mutex> lock(stdio_protocol_mutex);
    if (stdio_protocol_fd >= 0)
        return;
    std::cout.flush();
    std::fflush(stdout);
#ifdef _WIN32
    const HANDLE stdout_handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stdout)));
    HANDLE protocol_handle = nullptr;
    if (stdout_handle == INVALID_HANDLE_VALUE ||
        !DuplicateHandle(GetCurrentProcess(), stdout_handle, GetCurrentProcess(), &protocol_handle, 0, FALSE,
                         DUPLICATE_SAME_ACCESS)) {
        throw std::runtime_error("cannot reserve stdout for MFQ stdio protocol");
    }
    stdio_protocol_fd = _open_osfhandle(reinterpret_cast<intptr_t>(protocol_handle), _O_WRONLY | _O_BINARY);
    if (stdio_protocol_fd < 0) {
        CloseHandle(protocol_handle);
        throw std::runtime_error("cannot reserve stdout for MFQ stdio protocol");
    }
    if (_dup2(_fileno(stderr), _fileno(stdout)) != 0) {
        _close(stdio_protocol_fd);
        stdio_protocol_fd = -1;
        throw std::runtime_error("cannot redirect runtime stdout to stderr");
    }
#else
    stdio_protocol_fd = ::dup(STDOUT_FILENO);
    if (stdio_protocol_fd < 0 || ::fcntl(stdio_protocol_fd, F_SETFD, FD_CLOEXEC) < 0 ||
        ::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
        if (stdio_protocol_fd >= 0)
            ::close(stdio_protocol_fd);
        stdio_protocol_fd = -1;
        throw std::runtime_error("cannot reserve stdout for MFQ stdio protocol");
    }
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::cout.clear();
}

std::unique_ptr<MfqTransport> make_mfq_stdio_transport(MfqRuntimeTransportConfig config,
                                                       const tyloi::engine::ScheduledEngine* jev) {
    return std::make_unique<MfqStdioTransport>(std::move(config), jev);
}
