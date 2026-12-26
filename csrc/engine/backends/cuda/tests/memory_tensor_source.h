#pragma once

#include "engine/weights/source/source.h"

#include <cstring>
#include <functional>

struct MemoryTensorSource final : tyloi::source::Source {
    std::vector<uint8_t> bytes;
    std::vector<tyloi::TensorMetadata> records{{"weight", "F32", "F32", std::nullopt, 0}};
    std::vector<std::filesystem::path> paths;
    std::shared_ptr<const tyloi::RowResidualFile> residual;
    std::unordered_map<std::string, std::string> meta;
    std::vector<std::string> asset_names;
    std::function<void(std::uint64_t, const std::byte*, std::size_t)> before_read;
    const std::vector<std::filesystem::path>& source_paths() const noexcept override { return paths; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override { return meta; }
    const std::vector<tyloi::TensorMetadata>& tensors() const noexcept override { return records; }
    std::shared_ptr<const tyloi::RowResidualFile> row_residual(std::string_view name) const override {
        return find_tensor(name) ? residual : nullptr;
    }
    const tyloi::TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        for (const auto& record : records)
            if (record.name == name)
                return &record;
        return nullptr;
    }
    TensorReader tensor_reader(std::string_view name) const override {
        if (!find_tensor(name))
            throw std::out_of_range("memory fixture tensor");
        auto image = std::make_shared<const std::vector<uint8_t>>(bytes);
        return [image = std::move(image)](uint64_t offset, std::byte* output, size_t count) {
            if (offset > image->size() || count > image->size() - offset)
                throw std::out_of_range("memory fixture range");
            if (count)
                std::memcpy(output, image->data() + offset, count);
        };
    }
    void read_range_into(std::string_view, uint64_t offset, std::byte* output, size_t size) const override {
        if (offset > bytes.size() || size > bytes.size() - offset)
            throw std::out_of_range("memory fixture range");
        if (before_read)
            before_read(offset, output, size);
        if (size)
            std::memcpy(output, bytes.data() + offset, size);
    }
    const std::vector<std::string>& assets() const noexcept override { return asset_names; }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override { throw std::runtime_error("no assets"); }
};
