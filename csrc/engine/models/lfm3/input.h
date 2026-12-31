#pragma once
#include "config.h"
#include "engine/weights/source/source.h"
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace tyloi::models::lfm3::d1 {
struct HostWeight {
    std::vector<std::uint16_t> values;
    std::vector<std::uint8_t> packed;
    std::shared_ptr<const std::byte> mapping;
    weights::TensorFileRange range;
    bool quantized = false;
};
class Input {
  public:
    Input(const std::filesystem::path& assets, const std::filesystem::path& weights);
    ~Input();
    Input(const Input&) = delete;
    Input& operator=(const Input&) = delete;
    models::lfm3::Config config;
    std::string format;
    double conversion_ms = 0;
    HostWeight load(const std::string& name, const std::vector<std::int64_t>& shape, bool mapped = false);
    bool has_visual() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tyloi::models::lfm3::d1
