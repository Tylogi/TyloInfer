#pragma once

#include "engine/requests/result.h"

#include <cstddef>
#include <string>

struct sqlite3;

namespace tyloi::server {
class Storage;

void record_serving_request(sqlite3* database, const std::string& instance, const std::string& id,
    const std::string& model, std::size_t prompt_tokens, const engine::InferenceResult& result,
    const engine::InferenceMetrics& metrics) noexcept;
void record_serving_request(Storage& storage, const std::string& instance, const std::string& id,
    const std::string& model, std::size_t prompt_tokens, const engine::InferenceResult& result,
    const engine::InferenceMetrics& metrics) noexcept;
} // namespace tyloi::server
