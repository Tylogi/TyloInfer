#pragma once

#include "engine/requests/result.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace tyloi::rpc {

struct TensorEntry {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::uint64_t nbytes = 0;
    std::vector<double> expert_bytes;
    std::string granularity;
};

struct Capabilities {
    bool chat = false;
    bool tools = false;
    bool thinking = false;
    bool vision = false;
    bool video = false;
    bool audio_in = false;
    bool audio_duplex = false;
    bool decision = false;
    bool mtp = false;
    bool prefix_cache = false;
};

struct Inspection {
    std::string architecture;
    std::string format;
    std::uint64_t total_weight_bytes = 0;
    std::int64_t num_layers = 0;
    std::int64_t hidden_size = 0;
    std::int64_t vocab_size = 0;
    std::int64_t native_context_length = 0;
    Capabilities capabilities;
    std::string graph_json;
    std::vector<TensorEntry> tensors;
    std::size_t tensor_count = 0;
    std::optional<std::size_t> next_offset;
    std::vector<std::string> paths;
    std::map<std::string, std::string, std::less<>> metadata;
    std::vector<std::string> warnings;
    std::string config_json;
    std::int64_t default_context_size = 0;
    bool sparse_attention = false;
    std::map<std::string, std::uint64_t> qsa_cache_layout;
    std::optional<bool> decision_vocabulary_readout;
    std::optional<bool> vision_resident;
    std::optional<planning::CacheProfile> cache_profile;
    std::optional<planning::YarnLimits> yarn;
};

struct InspectRequest {
    std::filesystem::path model_path;
    std::vector<std::filesystem::path> companion_paths;
    std::string config_path;
    bool analysis = false;
    bool include_tensors = false;
    std::size_t offset = 0;
    std::optional<std::size_t> limit;
};

struct DecodeRequest {
    std::filesystem::path model_path;
    std::vector<std::filesystem::path> companion_paths;
    std::vector<std::int64_t> token_ids;
};

} // namespace tyloi::rpc
