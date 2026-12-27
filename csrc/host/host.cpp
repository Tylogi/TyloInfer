#include "host.h"
#include "engine/requests/media/prepare.h"
#include "child.h"
#include "transport/include/transport.h"
#include "engine/io/path.h"
#include "engine/models/source/model.h"
#include "engine/requests/processor.h"
#include <nlohmann/json.hpp>
#include <map>
#include <mutex>
#include <thread>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <cstring>
#include <iostream>
#include <optional>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace tyloi::host {
namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using nlohmann::json;

ipc::Frame make_ipc_frame(const json& frame, std::string line = {}) {
    ipc::Frame result{line.empty() ? frame.dump(-1, ' ', false, json::error_handler_t::replace) : std::move(line),
                      frame.value("id", ""),
                      frame.value("type", ""),
                      {},
                      frame.value("instance_id", "")};
    if (result.type == "event") {
        const auto data = frame.find("data");
        if (data != frame.end() && data->is_object())
            result.event = data->value("event", "");
    }
    return result;
}

bool send_frame(ipc::Writer& writer, const json& frame, std::string line = {}) {
    return writer.send(make_ipc_frame(frame, std::move(line)));
}

media::PlanRequest media_plan_request(const json& params) {
    const auto& values = params.at("inputs");
    if (!values.is_array() || values.empty() || values.size() > 64)
        throw std::runtime_error("Invalid media count");

    media::PlanRequest request;
    request.processor = params.at("processor").get_ref<const std::string&>();
    request.inputs.reserve(values.size());
    for (const auto& value : values)
        request.inputs.push_back({value.at("type").get<std::string>(), value.at("role").get<std::string>()});
    for (const auto& text : params.at("texts"))
        request.texts.push_back(text.get_ref<const std::string&>());

    if (const auto index = params.find("video_index"); index != params.end()) {
        if (!index->is_number_integer() || index->get<uint64_t>() >= values.size())
            throw std::runtime_error("Invalid video index");
        request.video_index = index->get<std::size_t>();
    }
    request.validate_only = params.value("validate_only", false);
    if (params.contains("fps"))
        request.fps = params.at("fps").get<double>();
    if (params.contains("times"))
        request.times = params.at("times").get<std::vector<double>>();
    return request;
}

json media_plan_json(const media::PlanResult& result) {
    json response = {{"separator", result.separator}};
    if (result.indices)
        response["indices"] = *result.indices;
    return response;
}

media::PrepareRequest media_prepare_request(const json& params) {
    media::PrepareRequest request;
    request.directory = path_from_utf8(params.at("directory").get<std::string>());
    request.processor = params.at("processor").get_ref<const std::string&>();
    request.token = params.at("token").get_ref<const std::string&>();
    const auto& inputs = params.at("inputs");
    if (!inputs.is_array() || inputs.size() > 64)
        throw std::runtime_error("Invalid media count");
    request.inputs.reserve(inputs.size());
    for (const auto& value : inputs) {
        auto& input = request.inputs.emplace_back();
        input.type = value.at("type").get<std::string>();
        if (value.contains("cached_hash"))
            input.cached_hash = value.at("cached_hash").get<std::string>();
        if (input.type == "input_audio") {
            input.fixed_floor = value.value("fixed_floor", false);
        } else {
            input.width = value.at("width").get<int>();
            input.height = value.at("height").get<int>();
            input.fps = value.value("fps", 1.);
            input.duration = value.value("duration", 0.);
            input.indices = value.value("indices", std::vector<int>{0});
            input.timestamps = value.value("timestamps", std::vector<double>{0});
        }
    }
    return request;
}

json media_prepare_json(media::PrepareResult result) {
    json media = {
        {"binary_file",
         {{"path", result.binary_file.path}, {"token", result.binary_file.token}, {"size", result.binary_file.size}}},
        {"processor", std::move(result.processor)},
    };
    for (const auto& [name, tensor] : result.tensors)
        media[name] = {{"dtype", tensor.dtype},
                       {"shape", tensor.shape},
                       {"data_offset", tensor.data_offset},
                       {"data_length", tensor.data_length}};
    if (!result.cached_video_hashes.empty())
        media["cached_video_hashes"] = std::move(result.cached_video_hashes);

    json response = {{"media", std::move(media)}, {"placeholders", std::move(result.placeholders)}};
    if (!result.video_hashes.empty())
        response["video_hashes"] = std::move(result.video_hashes);
    return response;
}

// Cache browsing also works after the worker has been unloaded. Keep control
// tokens visible here without changing normal generation's decoding policy.
json decode_cache(const json& params) {
    const auto& ids = params.at("tokens");
    if (!ids.is_array() || ids.size() > (1u << 22))
        throw std::invalid_argument("Invalid cache token list");
    const auto source = open_model_source(path_from_utf8(params.at("path").get<std::string>()));
    const auto processor = engine::TextProcessor::load(*source, "", 0, "");
    const auto vocabulary = processor->vocab_size();
    std::string text;
    for (const auto& id : ids) {
        if (!id.is_number_integer() || id < 0 || id >= vocabulary)
            throw std::invalid_argument("Cache token is outside the vocabulary");
        text += processor->decode_token(id.get<int64_t>(), true);
        if (text.size() > (8u << 20))
            throw std::length_error("Cache text exceeds 8 MiB");
    }
    return {{"text", std::move(text)}};
}

int connect_channel(const json& hello, const std::string& role) {
    const auto path = hello.at(role).get<std::string>();
#ifdef _WIN32
    HANDLE pipe = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                              FILE_FLAG_OVERLAPPED, nullptr);
    if (pipe == INVALID_HANDLE_VALUE)
        throw std::runtime_error("Cannot open host pipe");
    int fd = _open_osfhandle(reinterpret_cast<intptr_t>(pipe), _O_BINARY | _O_RDWR);
#else
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (path.size() >= sizeof(address.sun_path))
        throw std::runtime_error("Host socket path too long");
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) < 0 ||
        connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0)
        throw std::runtime_error("Cannot connect to host socket");
#endif
    json frame{{"type", "ready"},
               {"role", role},
               {"token", hello.at("token")},
               {"capabilities", {"request.registered", "request.released"}}};
    if (fd < 0 || !ipc::write_line(fd, frame.dump()))
        throw std::runtime_error("Host handshake failed");
    return fd;
}

struct Instance {
    std::unique_ptr<Child> child;
    std::optional<ipc::Writer> control, inference;
    std::string id, model, load, unload;
    uint64_t bytes, estimate;
    std::vector<std::string> devices;
    bool ready = false, stopping = false;
    Clock::time_point unload_deadline = Clock::time_point::max();
    struct Request {
        bool registered = false, cancelled = false;
        Clock::time_point since = Clock::now();
    };
    std::map<std::string, Request> active;
    void cancel(const std::string& id) {
        auto found = active.find(id);
        if (found == active.end() || found->second.cancelled)
            return;
        auto& request = found->second;
        request.cancelled = true;
        request.since = Clock::now();
        if (request.registered)
            send_frame(*control, {{"op", "request.cancel"}, {"id", "@cancel"}, {"params", {{"target_id", id}}}});
    }
    void shutdown() {
        // Queue orderly shutdown behind the last inference command. The unload
        // watchdog can still terminate a stalled worker independently.
        if (!send_frame(*inference, {{"op", "shutdown"}}))
            child->kill();
    }
    json snapshot;
    Clock::time_point captured;
    uint64_t sequence = 0;
    Instance(const json& params, const std::string& request)
        : id("e-" + request), model(params.at("model")), load(request), bytes(params.value("bytes", uint64_t{})),
          estimate(params.value("estimate", uint64_t{})), devices(params.value("devices", std::vector<std::string>{})) {
    }
};
using Worker = std::shared_ptr<Instance>;

class Host {
    const std::string engine;
    const int control_fd, inference_fd;
    std::mutex mutex;
    std::map<std::string, Worker> instances;
    std::atomic<bool> stopping{false};
    struct ModelRequest {
        std::string id, op;
        json params;
        std::size_t bytes;
    };
    std::mutex inspection_mutex;
    std::condition_variable inspection_ready;
    std::deque<ModelRequest> inspections;
    std::size_t queued_bytes = 0;
    ipc::Writer control, inference;
    json machine;
    Clock::time_point sampled;
    uint64_t sample_sequence = 0;
    std::condition_variable sample_wakeup;
    uint64_t memory_epoch = 0, sampled_epoch = 0;
    bool refresh_requested = false;
    std::deque<std::pair<std::string, Clock::time_point>> sample_waiters;

    void memory_change() {
        ++memory_epoch;
        refresh_requested = true;
        sample_wakeup.notify_one();
    }
    bool stale_sample() const { return sampled_epoch != memory_epoch || Clock::now() - sampled > 1s; }
    void hardware_reply(const std::string& id) {
        auto result = machine;
        result["sample_age_ms"] = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - sampled).count();
        result["sequence"] = sample_sequence;
        result["stale"] = stale_sample();
        result["engines"] = instances.size();
        reply(id, std::move(result));
    }
    void flush_samples(Clock::time_point until = Clock::time_point::max()) {
        while (!sample_waiters.empty() && sample_waiters.front().second <= until) {
            hardware_reply(sample_waiters.front().first);
            sample_waiters.pop_front();
        }
    }

    void reply(const std::string& id, json data) {
        send_frame(control, {{"type", "result"}, {"id", id}, {"data", std::move(data)}});
    }
    void error(const std::string& id, const std::string& code, const std::string& message, int status = 409) {
        send_frame(
            control,
            {{"type", "error"},
             {"id", id},
             {"error", {{"code", code}, {"message", message}, {"status_code", status}, {"retryable", status >= 500}}}});
    }
    [[noreturn]] void stop() {
        if (!stopping.exchange(true)) {
            std::lock_guard lock(mutex);
            for (auto& [id, w] : instances)
                if (w->child)
                    w->child->kill();
        }
        for (;;) {
            {
                std::lock_guard lock(mutex);
                if (instances.empty())
                    std::_Exit(0);
            }
            std::this_thread::sleep_for(10ms);
        }
    }
    void read_worker(const Worker& w, bool commands) {
        ipc::Reader reader(commands ? w->child->control : w->child->inference);
        std::string line;
        try {
            while (reader.next(line)) {
                auto frame = json::parse(line);
                const auto id = frame.value("id", "");
                const auto type = frame.at("type").get<std::string>();
                frame["instance_id"] = w->id;
                if (!commands) {
                    if (!send_frame(inference, frame) && type == "event") {
                        std::lock_guard lock(mutex);
                        w->cancel(id);
                    }
                    continue;
                }
                std::lock_guard lock(mutex);
                if (type == "ready") {
                    if (frame.value("transport", "") != "dual" || w->ready)
                        break;
                    send_frame(*w->control, {{"op", "health"}, {"id", "@health"}});
                } else if (type == "load_progress") {
                    frame["id"] = w->load;
                    send_frame(control, frame);
                } else if (id == "@health") {
                    const auto& data = frame.at("data");
                    if (data.at("model") != w->model || data.at("status") != "ok")
                        break;
                    if (w->stopping)
                        break;
                    send_frame(*w->control, {{"op", "status"}, {"id", "@snapshot"}});
                } else if (id == "@snapshot") {
                    w->snapshot = std::move(frame.at("data"));
                    w->captured = Clock::now();
                    ++w->sequence;
                    if (!w->ready && !w->stopping) {
                        w->ready = true;
                        memory_change();
                        reply(w->load, {{"instance_id", w->id}, {"pid", w->child->pid}});
                    }
                } else if (id != "@cancel") {
                    if (type == "event") {
                        const auto event = frame.at("data").at("event").get<std::string>();
                        if (event == "request.registered") {
                            auto& request = w->active.at(id);
                            request.registered = true;
                            if (request.cancelled)
                                send_frame(
                                    *w->control,
                                    {{"op", "request.cancel"}, {"id", "@cancel"}, {"params", {{"target_id", id}}}});
                            continue;
                        }
                        if (event == "request.released") {
                            frame["data"]["instance_id"] = w->id;
                            w->active.erase(id);
                            if (w->stopping && w->active.empty())
                                w->shutdown();
                        }
                    }
                    send_frame(control, frame);
                }
            }
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
        }
        // A draining worker closes its pipes on normal exit. The unload watchdog
        // still owns the deadline if teardown stalls.
        std::lock_guard lock(mutex);
        if (!w->stopping || !w->ready)
            w->child->kill();
    }
    void publish_reservations() {
        auto data = json::object();
        for (const auto& [key, w] : instances)
            data[w->model] = w->bytes ? json(w->bytes) : json(nullptr);
        send_frame(control, {{"type", "reservations"}, {"data", std::move(data)}});
    }
    void supervise(Worker w, json params) {
        try {
            auto args = params.at("args").get<std::vector<std::string>>();
            args.insert(args.begin(), "--worker");
            auto child = std::make_unique<Child>(engine, args,
                                                 params.at("environment").get<std::map<std::string, std::string>>());
            std::lock_guard lock(mutex);
            w->child = std::move(child);
            w->control.emplace(w->child->control, [ptr = w->child.get()] { ptr->kill(); });
            w->inference.emplace(w->child->inference, [ptr = w->child.get()] { ptr->kill(); });
            if (stopping || w->stopping)
                w->child->kill();
        } catch (const std::exception& e) {
            if (w->child) {
                w->child->kill();
                w->child->wait();
            }
            std::lock_guard lock(mutex);
            instances.erase(w->id);
            memory_change();
            publish_reservations();
            error(w->load, "runtime_start_failed", e.what(), 503);
            if (!w->unload.empty())
                reply(w->unload, {{"status", "ok"}});
            return;
        }
        std::thread commands, output, logs;
        try {
            commands = std::thread([&] { read_worker(w, true); });
            output = std::thread([&] { read_worker(w, false); });
            logs = std::thread([&] {
                char buffer[8192];
                for (;;) {
                    int count = ipc::receive(w->child->logs, buffer, sizeof buffer);
                    if (count <= 0)
                        return;

                    send_frame(control, {{"type", "log"},
                                         {"id", w->load},
                                         {"instance_id", w->id},
                                         {"data", std::string(buffer, count)}});
                }
            });
        } catch (const std::exception&) {
            // Closing the pipes releases any readers already started.
            w->child->kill();
        }
        const int code = w->child->wait();
        for (auto* reader : {&commands, &output, &logs})
            if (reader->joinable())
                reader->join();
        std::lock_guard lock(mutex);
        instances.erase(w->id);
        memory_change();
        publish_reservations();
        if (!w->ready)
            error(w->load, "runtime_start_failed", "Engine failed to start or confirm model identity", 503);
        else
            send_frame(control, {{"type", "exit"}, {"instance_id", w->id}, {"code", code}});
        if (!w->unload.empty())
            reply(w->unload, {{"status", "ok"}});
    }
    void load(const std::string& id, const json& params) {
        const auto model = params.at("model").get<std::string>();
        const auto& args = params.at("args");
        if (!args.is_array() || args.empty() || model.empty())
            return error(id, "invalid_load", "Invalid worker arguments", 400);
        const auto budget = params.value("budget", uint64_t{});
        auto remaining = budget;
        for (const auto& [key, w] : instances) {
            if (w->model == model)
                return error(id, "model_loaded", "Model is already loading or loaded");
            remaining -= std::min(remaining, w->bytes);
        }
        if (instances.size() >= params.at("maxModels").get<size_t>())
            return error(id, "model_capacity", "Unload a model before loading another");
        auto bytes = params.value("bytes", uint64_t{});
        if (budget && (!bytes || bytes > remaining))
            return error(id, "model_memory_budget", "Model memory reservation exceeds the configured budget");
        // Device samples already include live allocations. Count other pending loads once.
        const auto estimate = params.value("estimate", uint64_t{});
        const auto devices = params.value("devices", std::vector<std::string>{});
        if (estimate) {
            if (stale_sample())
                return error(id, "hardware_stale", "Device memory sample expired", 503);
            auto fits = [&](const json& available, const std::string& device) {
                if (!available.is_number_unsigned())
                    return true;
                auto free = available.get<uint64_t>();
                for (auto& [key, w] : instances) {
                    if (w->ready)
                        continue;
                    if (!device.empty() && !w->devices.empty() &&
                        std::find(w->devices.begin(), w->devices.end(), device) == w->devices.end())
                        continue;
                    free -= std::min(free, w->estimate / std::max<size_t>(1, w->devices.size()));
                }
                return estimate / std::max<size_t>(1, devices.size()) <= free;
            };
            if (machine.at("memoryArchitecture") == "unified") {
                if (!fits(machine.at("host").at("availableBytes"), ""))
                    return error(id, "model_memory_budget", "Insufficient unified memory");
            } else
                for (const auto& device : machine.at("devices")) {
                    const auto key = device.at("id").get<std::string>();
                    if (!devices.empty() && std::find(devices.begin(), devices.end(), key) == devices.end())
                        continue;
                    if (!fits(device.at("availableBytes"), key))
                        return error(id, "model_memory_budget", "Insufficient memory on device " + key);
                    if (devices.empty())
                        break;
                }
        }
        auto w = std::make_shared<Instance>(params, id);
        if (!instances.emplace(w->id, w).second)
            return error(id, "duplicate_request", "Duplicate load request ID");
        try {
            std::thread(&Host::supervise, this, w, params).detach();
        } catch (const std::exception&) {
            instances.erase(w->id);
            return error(id, "runtime_busy", "Cannot start engine supervisor", 503);
        }
        publish_reservations();
    }
    void model_request(const std::string& id, json&& params, const std::string& op, std::size_t bytes) {
        // Keep control and cancellation responsive while the two workers process media and headers.
        {
            std::lock_guard lock(inspection_mutex);
            if (inspections.size() >= 64 || bytes > ipc::frame_limit - queued_bytes)
                return error(id, "inspection_busy", "Model preparation queue is full", 429);
            inspections.push_back({id, op, std::move(params), bytes});
            queued_bytes += bytes;
        }
        inspection_ready.notify_one();
    }
    void cancel_model_request(const std::string& id, const std::string& target) {
        bool removed = false;
        {
            std::lock_guard lock(inspection_mutex);
            auto pending = std::find_if(inspections.begin(), inspections.end(),
                                        [&](const ModelRequest& request) { return request.id == target; });
            if (pending != inspections.end()) {
                queued_bytes -= pending->bytes;
                inspections.erase(pending);
                removed = true;
            }
        }
        // A worker that already owns the request finishes it normally.
        if (removed)
            error(target, "cancelled", "Model request cancelled", 499);
        reply(id, {{"removed", removed}});
    }
    void prepare_models() {
        for (;;) {
            ModelRequest request;
            {
                std::unique_lock lock(inspection_mutex);
                inspection_ready.wait(lock, [this] { return !inspections.empty(); });
                if (stopping)
                    return;
                request = std::move(inspections.front());
                inspections.pop_front();
                queued_bytes -= request.bytes;
            }
            const auto& [id, op, params, bytes] = request;
            try {
                if (op == "model.plan_media")
                    reply(id, media_plan_json(media::plan(media_plan_request(params))));
                else if (op == "model.prepare")
                    reply(id, media_prepare_json(media::prepare(media_prepare_request(params))));
                else if (op == "model.decode_tokens")
                    reply(id, decode_cache(params));
                else
                    reply(id, inspect_model(params));
            } catch (const std::exception& e) {
                error(id,
                      (op == "model.prepare" || op == "model.plan_media") ? "media_invalid"
                      : op == "model.decode_tokens"                       ? "cache_decode_failed"
                                                                          : "model_inspection_failed",
                      e.what(), 422);
            }
        }
    }
    json inspect_model(const json& params) {
        std::vector<std::filesystem::path> companions;
        for (auto& path : params.at("companions"))
            companions.emplace_back(path_from_utf8(path.get<std::string>()));
        const auto source =
            open_model_source(path_from_utf8(params.at("path").get<std::string>()), std::move(companions));
        auto result = inspect(*source, params.value("config", ""));
        if (params.value("analysis", false))
            analyze(*source, result);
        auto& tensors = result.at("tensors");
        result["tensor_count"] = tensors.size();
        if (!params.value("include_tensors", false)) {
            if (params.contains("limit")) {
                auto offset = params.value("offset", size_t{});
                auto limit = std::min(params.at("limit").get<size_t>(), size_t{1024});
                auto page = json::object();
                for (auto& [name, record] : tensors.items()) {
                    if (offset) {
                        --offset;
                        continue;
                    }
                    if (page.size() == limit)
                        break;
                    page[name] = std::move(record);
                }
                tensors = std::move(page);
            } else
                result.erase("tensors");
        }
        if (result.dump().size() > (16u << 20))
            throw std::runtime_error("Model metadata exceeds 16 MiB");
        return result;
    }
    void dispatch(json frame, bool commands, std::string ordered, std::size_t bytes) {
        const auto id = frame.at("id").get<std::string>();
        const auto op = frame.at("op").get<std::string>();
        auto& params = frame.at("params");
        if (id.empty() || id.front() == '@' || !params.is_object())
            return error(id, "runtime_protocol", "Invalid host request", 400);
        if (!commands && (op == "request.cancel" || op == "shutdown"))
            return error(id, "runtime_protocol", "Control command on inference channel", 400);
        if (commands &&
            (op == "model.plan_media" || op == "model.prepare" || op == "model.inspect" || op == "model.decode_tokens"))
            return model_request(id, std::move(params), op, bytes);
        if (commands && op == "model.cancel")
            return cancel_model_request(id, params.at("target_id").get<std::string>());
        std::lock_guard lock(mutex);
        if (stopping)
            return;
        if (commands && op == "hardware.status") {
            if (sampled_epoch == memory_epoch)
                return hardware_reply(id);
            // Wait for a post-transition sample without blocking control traffic.
            if (sample_waiters.size() >= 256)
                return error(id, "runtime_busy", "Hardware query queue full", 503);
            sample_waiters.emplace_back(id, Clock::now() + 1s);
            return;
        }
        if (commands && op == "engine.load")
            return load(id, params);
        if (commands && op == "engine.abort_load") {
            for (auto& [key, w] : instances) {
                if (!w->ready && !w->stopping && w->unload.empty() &&
                    w->load == params.at("target_id").get<std::string>()) {
                    w->stopping = true;
                    w->unload = id;
                    if (w->child)
                        w->child->kill();
                    return;
                }
            }
            return reply(id, {{"status", "gone"}});
        }
        auto found = instances.find(params.value("instance_id", ""));
        if (found == instances.end())
            return error(id, "instance_unavailable", "Unknown engine instance", 404);
        auto& w = found->second;
        if (!w->ready || w->stopping)
            return error(id, "instance_unavailable", "Engine unavailable", 503);
        if (commands && op == "engine.unload") {
            if (!w->active.empty() && !params.value("force", false))
                return error(id, "model_busy", "Engine is busy");
            w->stopping = true;
            w->unload = id;
            if (w->active.empty())
                w->shutdown();
            else
                for (const auto& [target, request] : w->active)
                    w->cancel(target);
            w->unload_deadline = Clock::now() + 5s;
            return;
        }
        params.erase("instance_id");
        if (commands) {
            if (op == "request.cancel") {
                const auto target = params.at("target_id").get<std::string>();
                w->cancel(target);
                return reply(id, {{"accepted", w->active.contains(target)}});
            }
            if (op == "engine.status" || op == "status") {
                auto data = w->snapshot;
                auto age = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - w->captured).count() +
                           data.value("runtime_metrics_age_ms", 0.0);
                data["instance_id"] = w->id;
                data["sequence"] = w->sequence;
                data["sample_age_ms"] = age;
                data["stale"] = age > 500;
                if (data.contains("activity"))
                    data["activity"]["instance_id"] = w->id;
                send_frame(control,
                           {{"type", "result"}, {"id", id}, {"instance_id", w->id}, {"data", std::move(data)}});
                return;
            } else if (op != "health")
                return error(id, "unsupported_operation", "Invalid control operation", 400);
        } else if (op == "generate" || op == "decide") {
            if (!w->active.try_emplace(id).second)
                return error(id, "duplicate_request", "Duplicate request ID");
            send_frame(control, {{"id", id},
                                 {"type", "event"},
                                 {"instance_id", w->id},
                                 {"data", {{"event", "request.registered"}, {"instance_id", w->id}}}});
        }
        if (!send_frame(*(commands ? w->control : w->inference), std::move(frame), std::move(ordered))) {
            w->active.erase(id);
            send_frame(
                control,
                {{"type", "error"},
                 {"id", id},
                 {"instance_id", w->id},
                 {"rejected", true},
                 {"error",
                  {{"code", "runtime_backpressure"}, {"message", "Worker input queue full"}, {"status_code", 503}}}});
        }
    }
    void read_client(bool commands) {
        ipc::Reader reader(commands ? control_fd : inference_fd);
        std::string line;
        while (reader.next(line)) {
            std::string id;
            try {
                auto frame = json::parse(line);
                id = frame.at("id").get<std::string>();
                std::string ordered;
                if (!commands && frame.at("op") == "decide") {
                    // D1 decisions use the caller's field order.
                    auto decision = nlohmann::ordered_json::parse(line);
                    decision.at("params").erase("instance_id");
                    ordered = decision.dump();
                }
                dispatch(std::move(frame), commands, std::move(ordered), line.size());
            } catch (const std::exception& e) {
                if (id.empty())
                    break;
                error(id, "runtime_protocol", e.what(), 400);
            }
        }
        stop();
    }

  public:
    Host(std::string engine, const json& hello)
        : engine(std::move(engine)), control_fd(connect_channel(hello, "control")),
          inference_fd(connect_channel(hello, "inference")), control(control_fd, [this] { stop(); }),
          inference(inference_fd, [this] { stop(); }), machine(hardware()), sampled(Clock::now()) {}
    [[noreturn]] void run() {
        for (int i = 0; i < 2; ++i)
            std::thread(&Host::prepare_models, this).detach();
        std::thread([this] {
            std::cin.get();
            stop();
        }).detach();
        std::thread([this] { read_client(false); }).detach();
        std::thread([this] {
            for (;;) {
                std::this_thread::sleep_for(250ms);
                std::lock_guard lock(mutex);
                const auto now = Clock::now();
                flush_samples(now);
                for (auto& [key, w] : instances) {
                    if (w->stopping && now >= w->unload_deadline) {
                        w->child->kill();
                        w->unload_deadline = Clock::time_point::max();
                    }
                    if (!w->ready || w->stopping)
                        continue;
                    for (const auto& [id, r] : w->active) {
                        if ((!r.registered || r.cancelled) && now - r.since > 10s) {
                            w->child->kill();
                            break;
                        }
                    }
                    send_frame(*w->control, {{"op", "status"}, {"id", "@snapshot"}});
                }
            }
        }).detach();
        // A stalled driver query must not delay request or unload timeouts.
        std::thread([this] {
            std::unique_lock lock(mutex);
            for (;;) {
                sample_wakeup.wait_for(lock, 500ms, [this] { return refresh_requested; });
                refresh_requested = false;
                const auto epoch = memory_epoch;
                const auto started = Clock::now();
                lock.unlock();
                json next;
                try {
                    next = hardware();
                } catch (const std::exception&) {
                    lock.lock();
                    continue;
                }
                lock.lock();
                // A worker can finish loading or exiting during a driver query.
                if (epoch != memory_epoch)
                    continue;
                machine = std::move(next);
                sampled_epoch = epoch;
                sampled = started;
                ++sample_sequence;
                flush_samples();
            }
        }).detach();
        read_client(true);
        std::abort();
    }
};
} // namespace

int serve(const std::string& engine) {
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::string line;
    if (!std::getline(std::cin, line))
        return 1;
    auto hello = json::parse(line);
    Host(engine, hello).run();
}
} // namespace tyloi::host
