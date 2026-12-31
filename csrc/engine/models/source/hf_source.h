#pragma once

#include "engine/models/source/model.h"

#include <filesystem>
#include <memory>

namespace tyloi::models {

// Canonical runtime view of an HF checkpoint. Dense and native-MX tensors are
// exposed with the same logical payload contract as MFQ records, so backend
// model loaders do not branch on checkpoint format.
class HfSource final : public ModelSource {
  public:
    explicit HfSource(std::filesystem::path root, std::string source_prefix = {});
    ~HfSource() override;

    HfSource(HfSource&&) noexcept;
    HfSource& operator=(HfSource&&) noexcept;
    HfSource(const HfSource&) = delete;
    HfSource& operator=(const HfSource&) = delete;

    const std::vector<std::filesystem::path>& source_paths() const noexcept override;
    const CheckpointMetadata* checkpoint_metadata() const noexcept override;
    void drop_file_cache() const noexcept override;

    std::string_view architecture() const noexcept override;
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override;
    const std::vector<weights::TensorMetadata>& tensors() const noexcept override;
    const weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override;
    TensorLayout tensor_layout() const noexcept override;
    TensorBatchReader tensor_batch_reader(std::string_view name) const override;
    bool supports_parallel_tensor_reads() const noexcept override;
    std::optional<weights::TensorFileRange> tensor_file_range_at(std::string_view name, std::uint64_t offset,
                                                                 std::size_t size) const override;
    void read_range_into(std::string_view name, std::uint64_t relative_offset, std::byte* destination,
                         std::size_t size) const override;
    TensorReader tensor_reader(std::string_view name) const override;
    const std::vector<std::string>& assets() const noexcept override;
    bool has_asset(std::string_view name) const noexcept override;
    std::vector<std::byte> read_asset(std::string_view name) const override;
    std::optional<ModelGraph> model_graph() const override;

  private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace tyloi::models
