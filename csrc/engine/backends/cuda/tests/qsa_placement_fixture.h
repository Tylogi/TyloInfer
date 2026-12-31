#pragma once

#include "engine/ops/qsa.h"
#include "engine/state/kv/layout.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace tyloi::cuda::test::qsa_placement {

// Test storage belongs to this invocation and outlives its KV stores. Remove
// only the empty directory; session-owned files must release themselves.
struct Directory {
    std::filesystem::path path;
    explicit Directory(const char* label) {
        static std::atomic<unsigned> sequence{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int attempt = 0; attempt < 16; ++attempt) {
            path = std::filesystem::current_path() /
                   (std::string(label) + "-" + std::to_string(stamp) + "-" + std::to_string(sequence.fetch_add(1)));
            if (std::filesystem::create_directory(path))
                return;
        }
        throw std::runtime_error("Could not create an isolated QSA test directory");
    }
    ~Directory() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
    Directory(const Directory&) = delete;
    Directory& operator=(const Directory&) = delete;
};

inline state::QsaLayout layout(const ::tyloi::ops::QsaConfig& config) {
    const auto raw = state::kv_layout(1, config.kv_heads, config.maximum, config.width, false, tensor::kFloat16,
                                      config.quantization);
    // The public INT16 affine indexer stores two scalar metadata fields per row.
    return {config.maximum,         config.kv_heads, raw.key_width,    raw.value_width,
            config.index_width + 2, config.pool,     raw.storage_dtype};
}

} // namespace tyloi::cuda::test::qsa_placement
