#pragma once

#include "gguf_combined_contract_cases.h"
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/executor/residency/prepare/load.h"
#include "engine/models/source/model.h"
#include "engine/residency.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/tensor/encoding/ggml/quant.h"
#include "engine/weights/source/source.h"
#include "engine/tensor/encoding/ggml/tensor.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tyloi::cuda::test::gguf_runtime_contract {
using Settings = gguf_combined_contract_detail::Settings;

class Source final : public tyloi::ModelSource, public gguf_storage_test::TensorImages {
    std::shared_ptr<std::atomic<std::size_t>> read_count_ = std::make_shared<std::atomic<std::size_t>>(0);
    std::shared_ptr<std::atomic<std::size_t>> batch_count_ = std::make_shared<std::atomic<std::size_t>>(0);
    std::shared_ptr<bool> fail_batch_ = std::make_shared<bool>(false);
    std::shared_ptr<std::atomic<bool>> fail_read_ = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<std::atomic<bool>> fail_background_ = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<std::atomic<std::size_t>> fail_skip_ = std::make_shared<std::atomic<std::size_t>>(0);
    std::map<std::string, std::shared_ptr<const tyloi::weights::RowResidualFile>> corrections_;
    bool batched_ = false, mapped_ = false, parallel_ = false;
    std::unordered_map<std::string, std::string> metadata_;

  public:
    bool supports_parallel_tensor_reads() const noexcept override;
    void enable_parallel_reads();
    void add_correction(const std::string& name, const std::filesystem::path& path);
    std::shared_ptr<const tyloi::weights::RowResidualFile> row_residual(std::string_view name) const override;
    void add_hadamard(const std::string& name, int block = 128, bool identity = false, int salt = 0);
    std::size_t read_calls() const;
    void enable_batches();
    void enable_mapping();
    void fail_next_batch();
    void fail_next_read(bool background_only = false, std::size_t skip = 0);
    void clear_read_failure();
    std::size_t batch_calls() const;
    void large_q4_scale(const std::string& name);
    void full_q2_codes(const std::string& name);
    void full_q6_codes(const std::string& name);
    void full_iq3_codes(const std::string& name);
    void full_compact_codes(const std::string& name, ggml_type type);
    void add_dense(const std::string& name, const std::vector<std::int64_t>& shape);
    const std::vector<std::filesystem::path>& source_paths() const noexcept override;
    std::string_view architecture() const noexcept override;
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override;
    const std::vector<tyloi::weights::TensorMetadata>& tensors() const noexcept override;
    const tyloi::weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override;
    TensorReader tensor_reader(std::string_view name) const override;
    TensorReader mapped_tensor_reader(std::string_view name) const override;
    TensorBatchReader tensor_batch_reader(std::string_view name) const override;
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* target,
                         std::size_t count) const override;
    const std::vector<std::string>& assets() const noexcept override;
    bool has_asset(std::string_view name) const noexcept override;
    std::vector<std::byte> read_asset(std::string_view name) const override;
    std::optional<tyloi::ModelGraph> model_graph() const override;
    tensor::DenseTensor decoded(const std::string& name) const;
};

tensor::DenseTensor input(std::int64_t tokens, std::int64_t routes, bool routed);
tensor::DenseTensor routes(std::int64_t tokens, int rotation);
encoding::GgmlQuantizedTensor load(const weights::Source& source, const std::string& name, bool gpu = true,
                                   std::int64_t first = 0, std::int64_t last = -1, std::int64_t column_first = 0,
                                   std::int64_t column_last = -1);

struct Layer {
    Residency owner;
    std::array<tensor::Tensor, 2> gate_up;
    tensor::Tensor down;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::int64_t experts = 0, width = 0, hidden = 0;

    Layer(const weights::Source& source, const std::string& prefix = {}, bool resident = false);
    const encoding::GgmlQuantizedTensor& image(int role) const;
    tensor::DenseTensor pairs(const tensor::DenseTensor& x, const tensor::DenseTensor& ids, float limit) const;
    tensor::DenseTensor forward(const tensor::DenseTensor& x, const tensor::DenseTensor& ids,
                                const tensor::DenseTensor& scores, float limit = 0) const;
};

void check_moe(const tensor::DenseTensor& actual, const Layer& banks, const tensor::DenseTensor& x,
               const tensor::DenseTensor& ids, const tensor::DenseTensor& scores, float limit = 0);
} // namespace tyloi::cuda::test::gguf_runtime_contract
