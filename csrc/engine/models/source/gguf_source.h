#pragma once

#include "engine/models/source/model.h"

namespace tyloi::models {

class GgufSource final : public ModelSource {
  public:
    explicit GgufSource(const std::filesystem::path& path, std::vector<std::filesystem::path> companions = {});
    ~GgufSource() override;
    const std::vector<std::filesystem::path>& source_paths() const noexcept override;
    std::string_view architecture() const noexcept override;
    TensorLayout tensor_layout() const noexcept override;
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override;
    const weights::HadamardTransforms* hadamard_transforms() const noexcept override;
    const std::vector<weights::TensorMetadata>& tensors() const noexcept override;
    const weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override;
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* destination,
                         std::size_t size) const override;
    TensorReader tensor_reader(std::string_view name) const override;
    TensorReader mapped_tensor_reader(std::string_view name) const override;
    TensorBatchReader mapped_tensor_batch_reader(std::string_view name) const override;
    TensorBatchReader tensor_batch_reader(std::string_view name) const override;
    std::optional<weights::TensorFileRange> tensor_file_range(std::string_view name) const override;
    io::FileReadStats file_read_stats() const noexcept override;
    bool supports_parallel_tensor_reads() const noexcept override { return true; }
    const std::vector<std::string>& assets() const noexcept override;
    bool has_asset(std::string_view name) const noexcept override;
    std::vector<std::byte> read_asset(std::string_view name) const override;
    std::optional<ModelGraph> model_graph() const override;

  private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace tyloi::models
