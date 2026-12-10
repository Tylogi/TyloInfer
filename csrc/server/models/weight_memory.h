#pragma once
#include "engine/weights/source/tensor.h"
#include <cstdint>
#include <regex>
#include <string>
#include <unordered_set>
#include <vector>

namespace tyloi::server {
inline bool streamed_weight_table(const std::string& name) {
    static const std::regex pattern(R"((?:\.associative_memory\.embedding\.weight|\.engram\.embed\.weight|\.position_embedding\.ngram\.shard\.[0-9]+\.(?:weight|scales|biases))$)");
    return std::regex_search(name, pattern);
}

struct WeightMemory {
    std::uint64_t dense = 0, experts = 0, embedding = 0, streamed = 0;
    std::uint64_t resident() const { return dense + experts + embedding; }
};

// Canonical tensor metadata already includes each format's packed codes and scales.
inline WeightMemory weight_memory(const std::vector<TensorMetadata>& tensors) {
    WeightMemory result;
    std::unordered_set<std::string> names;
    for (const auto& tensor : tensors) names.insert(tensor.name);
    static const std::regex expert_member(R"(^(.*\.mlp\.experts\.)[0-9]+\.(.+)$)");
    for (const auto& tensor : tensors) {
        const auto& name = tensor.name;
        std::smatch member;
        // Aggregate expert views refer to the same storage as their members.
        if (std::regex_match(name, member, expert_member) &&
            names.count(member[1].str() + member[2].str())) continue;
        if (streamed_weight_table(name)) result.streamed += tensor.nbytes;
        else if (name.find(".mlp.experts.") != std::string::npos) result.experts += tensor.nbytes;
        else if (name == "model.embedding.weight" || name == "model.embed_tokens.weight" || name == "model.token_embedding.weight") result.embedding += tensor.nbytes;
        else result.dense += tensor.nbytes;
    }
    return result;
}
}
