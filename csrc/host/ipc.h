#pragma once
#include <cerrno>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace tyloi::ipc {
using nlohmann::json;
inline constexpr size_t frame_limit = 64u << 20;

#ifdef _WIN32
// Independent overlapped operations allow a write while the reader waits.
inline int transfer(int fd, void* data, DWORD size, bool writing, HANDLE interrupt = nullptr) {
    auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    OVERLAPPED op{};
    op.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!op.hEvent)
        return 0;
    DWORD count = 0;
    BOOL ok = writing ? WriteFile(handle, data, size, &count, &op) : ReadFile(handle, data, size, &count, &op);
    if (!ok && GetLastError() == ERROR_IO_PENDING) {
        HANDLE events[]{op.hEvent, interrupt};
        if (interrupt && WaitForMultipleObjects(2, events, FALSE, INFINITE) != WAIT_OBJECT_0)
            CancelIoEx(handle, &op);
        ok = GetOverlappedResult(handle, &op, &count, TRUE);
    }
    CloseHandle(op.hEvent);
    return ok ? int(count) : 0;
}
#endif

inline int receive(int fd, char* buffer, unsigned size) {
#ifdef _WIN32
    return transfer(fd, buffer, size, false);
#else
    return ::read(fd, buffer, size);
#endif
}

class Reader {
    int fd;
    std::string buffer;
#ifdef _WIN32
    HANDLE wake = CreateEventW(nullptr, TRUE, FALSE, nullptr);
#endif

  public:
    explicit Reader(int fd) : fd(fd) {
#ifdef _WIN32
        if (!wake)
            throw std::runtime_error("Cannot create IPC interrupt event");
#endif
    }
    Reader(const Reader&) = delete;
    ~Reader() {
#ifdef _WIN32
        CloseHandle(wake);
#endif
    }
    void interrupt() {
#ifdef _WIN32
        SetEvent(wake);
#else
        ::shutdown(fd, SHUT_RD);
#endif
    }
    bool next(std::string& line) {
        size_t start = 0;
        for (;;) {
            auto end = buffer.find('\n', start);
            if (end != std::string::npos) {
                if (end > frame_limit)
                    return false;
                line.assign(buffer, 0, end);
                buffer.erase(0, end + 1);
                return true;
            }
            if (buffer.size() > frame_limit)
                return false;
            start = buffer.size();
            char bytes[16384];
#ifdef _WIN32
            auto n = transfer(fd, bytes, sizeof bytes, false, wake);
#else
            auto n = receive(fd, bytes, sizeof bytes);
#endif
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                return false;
            buffer.append(bytes, n);
        }
    }
};

inline bool write_line(int fd, std::string line) {
    if (line.size() > frame_limit)
        return false;
    line.push_back('\n');
    for (size_t offset = 0; offset < line.size();) {
#ifdef _WIN32
        auto n = transfer(fd, line.data() + offset, unsigned(line.size() - offset), true);
#else
        auto n = ::write(fd, line.data() + offset, line.size() - offset);
#endif
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        offset += n;
    }
    return true;
}

// The writer owns the only blocking write. One frame per request per turn.
class Writer {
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
    std::thread thread;

  public:
    Writer(int fd, std::function<void()> disconnected)
        : thread([this, fd, disconnected] {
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
                  const bool written = write_line(fd, std::move(line));
                  lock.lock();
                  if (!written) {
                      stopped = true;
                      ready.notify_all();
                      lock.unlock();
                      disconnected();
                      return;
                  }
                  if (--count == 0)
                      ready.notify_all();
              }
          }) {}
    ~Writer() { stop(); }
    void flush() {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return !count || stopped; });
    }
    void stop() {
        {
            std::lock_guard lock(mutex);
            stopped = true;
        }
        ready.notify_all();
        if (thread.joinable())
            thread.join();
    }
    bool send(const json& frame, std::string line = {}) {
        if (line.empty())
            line = frame.dump(-1, ' ', false, json::error_handler_t::replace);
        auto id = frame.value("id", "");
        std::lock_guard lock(mutex);
        if (stopped)
            return false;
        auto& q = queues[id];
        const auto type = frame.value("type", "");
        const bool terminal = type == "done" || type == "error" || type == "result";
        if (q.failed) {
            if (terminal) {
                q.failed = false;
                if (q.frames.empty())
                    queues.erase(id);
            }
            return false;
        }
        if (line.size() > frame_limit || count >= 4096 || bytes + line.size() > 2 * frame_limit ||
            q.frames.size() >= 256 || q.bytes + line.size() > frame_limit) {
            if (type.empty() || type == "log" || type == "load_progress") {
                if (q.frames.empty())
                    queues.erase(id);
                return false;
            }
            // Losing a control notification can strand resources. Fail the channel instead.
            if (count >= 4352 || (!terminal && type != "event") ||
                (type == "event" && frame.at("data").is_object() &&
                 frame.at("data").value("event", "").starts_with("request."))) {
                stopped = overflow = true;
                ready.notify_all();
                return false;
            }
            q.failed = !terminal;
            auto error = json{
                {"id", id},
                {"type", "error"},
                {"error", {{"code", "runtime_backpressure"}, {"message", "Output queue full"}, {"status_code", 503}}}};
            if (frame.contains("instance_id"))
                error["instance_id"] = frame.at("instance_id");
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
} // namespace tyloi::ipc
