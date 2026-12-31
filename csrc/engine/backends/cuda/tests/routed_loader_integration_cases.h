#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "engine/weights/source/source.h"
#include "routed_resident_overlap_cases.h"
#include <atomic>
#include <filesystem>
#include <unordered_map>

namespace tyloi::cuda::test {
class RoutedLoaderSource final : public weights::Source {
  public:
    using Bytes = std::vector<std::uint8_t>;
    void add_dense(std::string name, const tensor::DenseTensor& data);
    void add(std::string name, const std::string& dtype, std::vector<std::int64_t> shape, Bytes bytes);
    const std::vector<std::filesystem::path>& source_paths() const noexcept override;
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override;
    const std::vector<weights::TensorMetadata>& tensors() const noexcept override;
    const weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override;
    TensorReader tensor_reader(std::string_view name) const override;
    std::size_t reads() const noexcept;
    long image_owners(const std::string& name) const;
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* output,
                         std::size_t size) const override;
    const std::vector<std::string>& assets() const noexcept override;
    bool has_asset(std::string_view) const noexcept override;
    std::vector<std::byte> read_asset(std::string_view) const override;

  private:
    std::vector<weights::TensorMetadata> records_;
    std::unordered_map<std::string, std::shared_ptr<const Bytes>> images_;
    std::vector<std::filesystem::path> paths_;
    std::unordered_map<std::string, std::string> metadata_;
    std::vector<std::string> assets_;
    std::shared_ptr<std::atomic_size_t> reads_ = std::make_shared<std::atomic_size_t>(0);
};
void verify_routed_loader_integration(const std::shared_ptr<encoding::TqTable>& table, Executor& executor);
} // namespace tyloi::cuda::test
