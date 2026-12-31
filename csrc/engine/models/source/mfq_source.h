#pragma once

#include "engine/models/source/model.h"
#include "engine/weights/source/formats.h"

#include <filesystem>
#include <memory>
#include <unordered_map>

namespace tyloi::models {

struct StoredShape {
    std::vector<std::int64_t> shape;
    std::vector<double> expert_bytes;
};
StoredShape stored_shape(const ModelSource& source, const weights::TensorMetadata& tensor);

class MfqSource final : public ModelSource {
  public:
    explicit MfqSource(std::filesystem::path path, std::optional<io::FileReadMode> mode = {});
    ~MfqSource() override;

    MfqSource(MfqSource&&) noexcept;
    MfqSource& operator=(MfqSource&&) noexcept;
    MfqSource(const MfqSource&) = delete;
    MfqSource& operator=(const MfqSource&) = delete;

    const weights::archive::Header& header() const noexcept;
    const std::vector<std::filesystem::path>& source_paths() const noexcept override;
    const std::vector<weights::archive::Record>& records() const noexcept;

    std::string_view architecture() const noexcept override;
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override;
    const std::vector<weights::TensorMetadata>& tensors() const noexcept override;
    const weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override;
    TensorLayout tensor_layout() const noexcept override;
    void read_range_into(std::string_view name, std::uint64_t relative_offset, std::byte* destination,
                         std::size_t size) const override;
    void drop_file_cache() const noexcept override;
    io::FileReadStats file_read_stats() const noexcept override;
    bool supports_parallel_tensor_reads() const noexcept override;
    TensorReader tensor_reader(std::string_view name) const override;
    // Read-only virtual mapping; only requested bytes are touched. The reader
    // owns its mapping independently of the source and preserves tensor bounds.
    TensorReader mapped_tensor_reader(std::string_view name) const override;
    TensorBatchReader mapped_tensor_batch_reader(std::string_view name) const override;
    TensorBatchReader tensor_batch_reader(std::string_view name) const override;
    const std::vector<std::string>& assets() const noexcept override;
    bool has_asset(std::string_view name) const noexcept override;
    std::vector<std::byte> read_asset(std::string_view name) const override;
    std::optional<ModelGraph> model_graph() const override;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::models
