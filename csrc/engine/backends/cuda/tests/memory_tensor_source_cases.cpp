#include "memory_tensor_source.h"

#include "engine/weights/source/source.h"

#include <cstring>
#include <stdexcept>

const std::vector<std::filesystem::path>& MemoryTensorSource::source_paths() const noexcept { return paths; }
const std::unordered_map<std::string, std::string>& MemoryTensorSource::metadata() const noexcept { return meta; }
const std::vector<tyloi::weights::TensorMetadata>& MemoryTensorSource::tensors() const noexcept { return records; }
std::shared_ptr<const tyloi::weights::RowResidualFile> MemoryTensorSource::row_residual(std::string_view name) const {
    return find_tensor(name) ? residual : nullptr;
}
const tyloi::weights::TensorMetadata* MemoryTensorSource::find_tensor(std::string_view name) const noexcept {
    for (const auto& record : records)
        if (record.name == name)
            return &record;
    return nullptr;
}
tyloi::weights::Source::TensorReader MemoryTensorSource::tensor_reader(std::string_view name) const {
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
void MemoryTensorSource::read_range_into(std::string_view, uint64_t offset, std::byte* output, size_t size) const {
    if (offset > bytes.size() || size > bytes.size() - offset)
        throw std::out_of_range("memory fixture range");
    if (before_read)
        before_read(offset, output, size);
    if (size)
        std::memcpy(output, bytes.data() + offset, size);
}
const std::vector<std::string>& MemoryTensorSource::assets() const noexcept { return asset_names; }
bool MemoryTensorSource::has_asset(std::string_view) const noexcept { return false; }
std::vector<std::byte> MemoryTensorSource::read_asset(std::string_view) const { throw std::runtime_error("no assets"); }
