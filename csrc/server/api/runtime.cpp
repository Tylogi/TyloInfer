#include "handlers.h"
#include "http.h"
#include "instance.h"
#include "instance_json.h"
#include "runtime_capacity.h"
#include "models/instances.h"
#include "models/serving.h"
#include "protocol.h"
#include "storage/sqlite.h"
#include "storage/storage.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#ifdef _WIN32
#include <windows.h>
#endif

namespace tyloi::server {
namespace {
using json = nlohmann::json;

void fields(const json& body, std::initializer_list<const char*> allowed) {
    if (!body.is_object()) throw ApiError(400, "invalid_request", "request must be a JSON object");
    for (const auto& item : body.items())
        if (std::find(allowed.begin(), allowed.end(), item.key()) == allowed.end())
            throw ApiError(400, "invalid_request", "unknown model operation parameter: " + item.key());
}

std::vector<InstanceInfo>::const_iterator find_instance(const std::vector<InstanceInfo>& items, const std::string& id) {
    return std::find_if(items.begin(), items.end(), [&](const auto& item) { return item.id == id; });
}

struct CpuTimes {
    std::int64_t total = 0, idle = 0;
    bool valid = false;
};

CpuTimes cpu_times() {
    CpuTimes result;
#ifdef _WIN32
    FILETIME idle{}, kernel{}, user{};
    if (GetSystemTimes(&idle, &kernel, &user)) {
        const auto ticks = [](const FILETIME& value) {
            return (static_cast<std::uint64_t>(value.dwHighDateTime) << 32) | value.dwLowDateTime;
        };
        result.idle = static_cast<std::int64_t>(ticks(idle));
        result.total = static_cast<std::int64_t>(ticks(kernel) + ticks(user));  // kernel time includes idle
        result.valid = true;
    }
#elif defined(__APPLE__)
    static const mach_port_t host = mach_host_self();
    host_cpu_load_info_data_t loads{};
    mach_msg_type_number_t count = HOST_CPU_LOAD_INFO_COUNT;
    if (host_statistics(host, HOST_CPU_LOAD_INFO, reinterpret_cast<host_info_t>(&loads), &count) == KERN_SUCCESS) {
        result.idle = static_cast<std::int64_t>(loads.cpu_ticks[CPU_STATE_IDLE]);
        result.total = result.idle + loads.cpu_ticks[CPU_STATE_USER] + loads.cpu_ticks[CPU_STATE_SYSTEM] +
            loads.cpu_ticks[CPU_STATE_NICE];
        result.valid = true;
    }
#else
    std::ifstream input("/proc/stat");
    std::string label;
    std::array<std::int64_t, 10> values{};
    std::size_t fields = 0;
    if (input >> label) while (fields < values.size() && input >> values[fields]) ++fields;
    if (fields >= 4) {
        // guest and guest_nice are already counted inside user and nice; iowait counts as idle.
        result.total = 0;
        for (std::size_t index = 0; index < std::min<std::size_t>(fields, 8); ++index) result.total += values[index];
        result.idle = values[3] + values[4];
        result.valid = true;
    }
#endif
    return result;
}

struct WeightMetric {
    const char* field, *counter, *enabled;
};
// The same native runtime counters the Python resource monitor turns into per-instance byte rates.
constexpr std::array<WeightMetric, 5> weight_metrics{{
    {"expert_read_bytes_per_second", "ssd_expert_bytes_read", "ssd_expert_enabled"},
    {"ple_read_bytes_per_second", "ple_source_bytes_read", "ssd_ple_enabled"},
    {"engram_read_bytes_per_second", "engram_bytes_read", nullptr},
    {"kv_read_bytes_per_second", "qsa_kv_ssd_read_bytes", "qsa_kv_offload_enabled"},
    {"kv_write_bytes_per_second", "qsa_kv_ssd_written_bytes", "qsa_kv_offload_enabled"}}};

std::optional<double> counter(const engine::Metrics& metrics, const char* name) {
    const auto found = std::find_if(metrics.begin(), metrics.end(),
        [&](const auto& item) { return item.first == name; });
    if (found == metrics.end()) return std::nullopt;
    return found->second;
}

struct WeightSample {
    std::chrono::steady_clock::time_point at;
    std::map<std::string, double> counters;
};

class ResourceMonitor {
public:
    json sample(const std::vector<InstanceInfo>& items);

private:
    std::mutex mutex_;
    bool sampled_ = false;
    std::chrono::steady_clock::time_point sampled_at_;
    CpuTimes cpu_;
    std::unordered_map<std::string, WeightSample> weights_;
};

json ResourceMonitor::sample(const std::vector<InstanceInfo>& items) {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard guard(mutex_);
    const auto elapsed = std::chrono::duration<double>(now - sampled_at_).count();
    // Rates are only meaningful between samples taken close together, as on the Python side.
    const bool comparable = sampled_ && elapsed > 0 && elapsed <= 10.0;
    const auto current_cpu = cpu_times();
    std::optional<double> utilization;
    if (comparable && current_cpu.valid && cpu_.valid && current_cpu.total > cpu_.total && current_cpu.idle >= cpu_.idle)
        utilization = std::min(100.0, 100.0 * (1.0 - static_cast<double>(current_cpu.idle - cpu_.idle) /
            static_cast<double>(current_cpu.total - cpu_.total)));
    cpu_ = current_cpu;
    sampled_ = true;
    sampled_at_ = now;
    const auto [total, available] = host_memory_bytes();
    auto data = json::array();
    std::unordered_map<std::string, WeightSample> current_weights;
    for (const auto& item : items) {
        if (item.state != InstanceInfo::State::loaded) continue;
        const auto stored = weights_.find(item.id);
        const WeightSample* previous = stored == weights_.end() ? nullptr : &stored->second;
        WeightSample current{now, {}};
        for (const auto& metric : weight_metrics) {
            if (const auto value = counter(item.execution.engine, metric.counter)) current.counters[metric.field] = *value;
            else if (metric.enabled) {
                const auto enabled = counter(item.execution.engine, metric.enabled);
                if (enabled && *enabled == 0.0) current.counters[metric.field] = 0.0;
            }
        }
        auto entry = json{{"instance_id", item.id}, {"model", item.model}};
        for (const auto& metric : weight_metrics) {
            json rate = nullptr;
            const auto value = current.counters.find(metric.field);
            if (comparable && previous && value != current.counters.end()) {
                const auto prior = previous->counters.find(metric.field);
                if (prior != previous->counters.end() && value->second >= prior->second)
                    rate = (value->second - prior->second) / elapsed;
            }
            entry[metric.field] = rate;
        }
        current_weights.emplace(item.id, std::move(current));
        data.push_back(std::move(entry));
    }
    weights_ = std::move(current_weights);
    return {{"sampled_at", std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count()},
        {"interval_seconds", comparable ? json(elapsed) : json(nullptr)},
        {"cpu_name", nullptr},
        {"cpu_cores", static_cast<int>(std::max(1U, std::thread::hardware_concurrency()))},
        {"cpu_utilization_percent", utilization ? json(*utilization) : json(nullptr)},
        {"gpus", json::array()}, {"disks", json::array()},
        {"memory_total_bytes", total ? json(total) : json(nullptr)},
        {"memory_used_bytes", total && available <= total ? json(total - available) : json(nullptr)},
        {"memory_available_bytes", available ? json(available) : json(nullptr)},
        {"memory_bandwidth_bytes_per_second", nullptr},
        {"memory_bandwidth_limit_bytes_per_second", nullptr},
        {"memory_bandwidth_utilization_percent", nullptr},
        {"weights", std::move(data)}};
}

// The monitor and the serving clock live for the process, like every service in Services.
ResourceMonitor& monitor() {
    static ResourceMonitor instance;
    return instance;
}

double epoch_seconds() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}
} // namespace

void record_serving_request(sqlite3* database, const std::string& instance, const std::string& id,
        const std::string& model, std::size_t prompt_tokens, const engine::InferenceResult& result,
        const engine::InferenceMetrics& metrics) noexcept {
    if (result.cancelled) return;
    try {
        const auto perf = protocol::request_metric_values(result, metrics);
        const auto completion = static_cast<std::size_t>(std::max(0, result.completion_tokens));
        const std::array measurements{double(prompt_tokens), double(perf.prefill_tokens), double(completion),
            double(std::min(prompt_tokens, perf.cached_tokens)), perf.prefill_ms, perf.decode_ms, perf.ttft_ms,
            double(completion - std::min(completion, perf.first_step_tokens))};
        sqlite::Statement write(database, "INSERT OR IGNORE INTO serving_requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?)");
        write.bind(1, instance);
        write.bind(2, id);
        write.bind(3, model);
        write.bind(4, json(epoch_seconds()).dump());
        for (std::size_t i = 0; i < measurements.size(); ++i)
            write.bind(static_cast<int>(i) + 5, json(measurements[i]).dump());
        write.step();
    } catch (const std::exception&) { /* Serving statistics cannot fail a completed request. */ }
}

void record_serving_request(Storage& storage, const std::string& instance, const std::string& id,
        const std::string& model, std::size_t prompt_tokens, const engine::InferenceResult& result,
        const engine::InferenceMetrics& metrics) noexcept {
    try {
        auto access = storage.access();
        record_serving_request(access.database, instance, id, model, prompt_tokens, result, metrics);
    } catch (const std::exception&) { /* Serving statistics cannot fail a completed request. */ }
}

void runtime_serving(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto scope = request.has_param("scope") ? request.get_param_value("scope") : "session";
    if (scope != "session" && scope != "alltime") throw ApiError(400, "invalid_request", "scope must be session or alltime");
    const auto model = request.get_param_value("model");
    const auto activity = services.instances.list();
    auto rows = json::array();
    const auto progress_json = [](const engine::RequestActivity& value) {
        return json{{"id", value.id}, {"phase", value.phase}, {"prompt_tokens", value.prompt_tokens},
            {"processed_tokens", value.processed_tokens}, {"generated_tokens", value.generated_tokens},
            {"first_step_tokens", value.first_step_tokens}, {"prefill_tps", value.prefill_tps},
            {"cached_tokens", value.cached_tokens}, {"decode_tps", value.decode_tps}, {"average_decode_tps", value.average_decode_tps},
            {"peak_decode_tps", value.peak_decode_tps}, {"elapsed_seconds", value.elapsed_seconds},
            {"updated_at", value.updated_at}};
    };
    for (const auto& item : activity) {
        if (!model.empty() && item.model != model) continue;
        auto requests = json::array();
        std::size_t queued = 0;
        auto experts = json::array();
        for (const auto& row : item.execution.experts)
            experts.push_back({{"id", row.id}, {"layer", row.layer}, {"device", row.device},
                {"sampled", row.sampled}, {"heat", row.heat}, {"resident", row.resident}});
        for (const auto& progress : item.execution.activity) {
            queued += progress.phase == "queued";
            requests.push_back(progress_json(progress));
        }
        rows.push_back({{"instance_id", item.id}, {"model", item.model}, {"state", instance_json(item).at("state")},
            {"active_requests", item.execution.requests - std::min(item.execution.requests, queued)}, {"queued_requests", queued},
            {"sample_age_seconds", std::chrono::duration<double>(engine::Clock::now() - item.execution.captured).count()},
            {"requests", std::move(requests)}, {"experts", std::move(experts)},
            {"last_request", item.execution.last_request ? progress_json(*item.execution.last_request) : json(nullptr)}});
    }
    std::array<double, 9> values{};
    {
        auto access = services.storage.access();
        sqlite::Statement read(access.database, "SELECT COUNT(*), COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(prefill_tokens),0),"
            " COALESCE(SUM(completion_tokens),0), COALESCE(SUM(cached_tokens),0), COALESCE(SUM(prefill_ms),0),"
            " COALESCE(SUM(decode_ms),0), COALESCE(SUM(ttft_ms),0), COALESCE(SUM(decode_tokens),0) FROM serving_requests"
            " WHERE (? IS NULL OR completed_at >= CAST(? AS REAL)) AND (? IS NULL OR model=?)");
        const json since = scope == "session" ? json(std::to_string(services.started_at)) : json(nullptr);
        const json filter = model.empty() ? json(nullptr) : json(model);
        read.bind(1, since); read.bind(2, since); read.bind(3, filter); read.bind(4, filter);
        if (read.step())
            for (std::size_t i = 0; i < values.size(); ++i) values[i] = std::stod(read.column(static_cast<int>(i)).get<std::string>());
    }
    const auto& [completed, prompt, prefill, generated, cached, pp_ms, decode_ms, ttft_ms, decode] = values;
    const auto rate = [](double numerator, double denominator) -> json { return denominator > 0 ? json(numerator / denominator) : json(nullptr); };
    set_json(response, {{"scope", scope}, {"started_at", services.started_at}, {"sampled_at", epoch_seconds()}, {"activity", std::move(rows)}, {"totals", {
        {"completed_requests", completed}, {"prompt_tokens", prompt}, {"prefill_tokens", prefill},
        {"completion_tokens", generated}, {"cached_tokens", cached}, {"prefill_tps", rate(1000 * prefill, pp_ms)},
        {"decode_tps", rate(1000 * decode, decode_ms)}, {"ttft_ms", rate(ttft_ms, completed)}, {"cache_hit_rate", rate(100 * cached, prompt)}}}});
}

void runtime_instances(const Services& services, const httplib::Request&, httplib::Response& response) {
    auto data = json::array();
    for (const auto& item : services.instances.list()) data.push_back(instance_json(item));
    set_json(response, {{"data", std::move(data)}, {"backend", services.backend},
        {"capacity", runtime_capacity(services.instances)}});
}

void runtime_instance(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto id = normalize_uuid(request.matches[1]);
    const auto items = services.instances.list();
    const auto found = find_instance(items, id);
    if (found == items.end())
        throw ApiError(404, "runtime_instance_not_found", "runtime instance was not found: " + id);
    set_json(response, instance_json(*found));
}


void runtime_resources(const Services& services, const httplib::Request&, httplib::Response& response) {
    auto result = monitor().sample(services.instances.list());
    const auto capacity = runtime_capacity(services.instances);
    for (auto device : capacity.at("gpu_devices")) {
        device["memory_used_bytes"] = device.at("memory_total_bytes").get<std::uint64_t>() -
            device.at("memory_available_bytes").get<std::uint64_t>();
        device["utilization_percent"] = nullptr;
        result["gpus"].push_back(std::move(device));
    }
    set_json(response, result);
}

void runtime_listener(const Services& services, const httplib::Request&, httplib::Response& response) {
    set_json(response, {{"host", services.host}, {"port", services.port}, {"anthropic_port", services.port}, {"configurable", false}});
}


void runtime_aliases_get(const Services& services, const httplib::Request&, httplib::Response& response) {
    set_json(response, {{"aliases", services.instances.aliases()}});
}

void runtime_aliases_put(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto body = parse_json(request);
    fields(body, {"aliases"});
    if (!body.contains("aliases") || !body["aliases"].is_object())
        throw ApiError(400, "invalid_request", "aliases must be an object of strings");
    for (const auto& value : body["aliases"])
        if (!value.is_string()) throw ApiError(400, "invalid_request", "aliases must be an object of strings");
    set_json(response, {{"aliases", services.instances.set_aliases(body["aliases"].get<EngineInstances::Aliases>())}});
}

} // namespace tyloi::server
