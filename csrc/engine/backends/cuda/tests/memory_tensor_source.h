#pragma once

#include "engine/weights/source/source.h"

#include <cstdint>
#include <functional>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct MemoryTensorSource final : tyloi::weights::Source {
    std::vector<std::uint8_t> bytes;
    std::vector<tyloi::weights::TensorMetadata> records{{"weight", "F32", "F32", std::nullopt, 0}};
    std::vector<std::filesystem::path> paths;
    std::shared_ptr<const tyloi::weights::RowResidualFile> residual;
    std::unordered_map<std::string, std::string> meta;
    std::vector<std::string> asset_names;
    std::function<void(std::uint64_t, const std::byte*, std::size_t)> before_read;

    const std::vector<std::filesystem::path>& source_paths() const noexcept override;
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override;
    const std::vector<tyloi::weights::TensorMetadata>& tensors() const noexcept override;
    std::shared_ptr<const tyloi::weights::RowResidualFile> row_residual(std::string_view name) const override;
    const tyloi::weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override;
    TensorReader tensor_reader(std::string_view name) const override;
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* output,
                         std::size_t size) const override;
    const std::vector<std::string>& assets() const noexcept override;
    bool has_asset(std::string_view name) const noexcept override;
    std::vector<std::byte> read_asset(std::string_view name) const override;
};
