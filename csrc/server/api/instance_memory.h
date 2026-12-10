#pragma once

#include "models/instances.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <nlohmann/json.hpp>

namespace tyloi::server {
inline nlohmann::json instance_memory(const InstanceInfo& item) {
    using json = nlohmann::json;
    std::map<std::string, double> metrics;
    for (const auto* source : {&item.execution.engine, &item.execution.session})
        for (const auto& [key, value] : *source)
            if (std::isfinite(value) && value >= 0) metrics[key] = value;
    json result = json::object();
    const auto copy = [&](const char* target, const char* source) {
        if (const auto found = metrics.find(source); found != metrics.end()) result[target] = found->second;
    };
    for (const auto& [target, source] : std::initializer_list<std::pair<const char*, const char*>>{
            {"resident_weight_bytes", "resident_weight_bytes"}, {"resident_buffer_bytes", "resident_buffer_bytes"},
            {"ram_expert_bytes", "ram_expert_payload_bytes"}, {"ram_embedding_bytes", "ram_embedding_bytes"},
            {"ram_weight_bytes", "ram_weight_bytes"}, {"wired_bytes", "metal_wired_bytes"},
            {"wired_limit_bytes", "metal_wired_limit_bytes"}, {"ssd_expert_bytes", "ssd_expert_payload_bytes"},
            {"ssd_ple_bytes", "ssd_ple_payload_bytes"}, {"ssd_kv_bytes", "qsa_kv_ssd_bytes"},
            {"streaming_kv_resident_bytes", "qsa_kv_resident_bytes"}, {"streaming_kv_budget_bytes", "qsa_kv_budget_bytes"},
            {"streaming_kv_pending_bytes", "qsa_kv_pending_bytes"}, {"ssd_kv_read_bytes", "qsa_kv_ssd_read_bytes"},
            {"ssd_kv_written_bytes", "qsa_kv_ssd_written_bytes"}, {"ssd_kv_reads", "qsa_kv_ssd_reads"},
            {"ssd_kv_hits", "qsa_kv_ram_hits"}, {"prefix_cache_bytes", "prefix_cache_bytes"},
            {"prefix_cache_bytes", "prefix_cache_hot_bytes"}, {"prefix_cache_limit_bytes", "prefix_cache_max_bytes"},
            {"prefix_cache_blocks", "prefix_cache_snapshots"}, {"prefix_cache_blocks", "prefix_cache_hot_blocks"},
            {"prefix_cache_ram_bytes", "prefix_cache_ram_bytes"}, {"prefix_cache_ram_limit_bytes", "prefix_cache_ram_max_bytes"},
            {"prefix_cache_ram_blocks", "prefix_cache_ram_blocks"}}) copy(target, source);
    for (const auto& [target, source] : std::initializer_list<std::pair<const char*, const char*>>{
            {"ram_experts", "ram_expert_enabled"}, {"ram_kv", "qsa_kv_ram_enabled"},
            {"ssd_experts", "ssd_expert_enabled"}, {"ssd_ple", "ssd_ple_enabled"},
            {"ssd_kv", "qsa_kv_offload_enabled"}, {"ssd_kv", "qsa_kv_ssd_enabled"},
            {"ssd_kv", "kv_memory_ssd_enabled"}, {"wired_available", "metal_wired_available"}})
        if (metrics.contains(source)) result[target] = metrics.at(source) != 0;
    if (metrics.contains("kv_memory_ram_bytes") || metrics.contains("qsa_kv_ram_bytes")) {
        const auto bytes = metrics["kv_memory_ram_bytes"] + metrics["qsa_kv_ram_bytes"] +
            metrics["qsa_indexer_ram_bytes"] + metrics["qsa_kv_metadata_ram_bytes"];
        result["ram_kv_bytes"] = bytes;
        if (bytes > 0) result["ram_kv"] = true;
        if (metrics.contains("qsa_kv_ram_limit_bytes"))
            result["ram_kv_limit_bytes"] = metrics.at("qsa_kv_ram_limit_bytes") + metrics["kv_memory_ram_bytes"];
    }
    if (metrics.contains("kv_cache_bytes"))
        result["kv_bytes"] = metrics.at("kv_cache_bytes") + result.value("prefix_cache_bytes", 0.0);
    if (metrics.contains("kv_cache_contexts"))
        result["context_count"] = metrics.at("kv_cache_contexts") + metrics["prefix_cache_resident_sessions"];
    result["devices"] = json::array();
    for (const auto& [key, value] : metrics) {
        if (!key.starts_with("gpu_") || !key.ends_with("_resident_bytes")) continue;
        const auto id = key.substr(4, key.size() - 4 - std::string("_resident_bytes").size());
        if (id.empty() || id.find_first_not_of("0123456789") != std::string::npos) continue;
        json device{{"device_id", id}};
        for (const auto* field : {"resident_bytes", "resident_weight_bytes", "resident_buffer_bytes", "kv_bytes",
                "prefix_cache_bytes", "memory_total_bytes", "memory_available_bytes"})
            if (const auto found = metrics.find("gpu_" + id + "_" + field); found != metrics.end())
                device[field] = found->second;
        result["devices"].push_back(std::move(device));
    }
    return result;
}
}
