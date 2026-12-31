#pragma once

#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/projection/gguf/quad/storage.h"
#include "engine/weights/memory.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/gguf/row_correction.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/gguf/rotation.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/tensor/encoding/ggml/tensor.h"
#include "engine/tensor/encoding/ggml/quant.h"
#include "engine/weights/source/source.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gguf_storage_test {
inline void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void progress(const char* phase);

struct Execution {
    std::unique_ptr<tyloi::cuda::Executor> owner;
    std::unique_ptr<tyloi::Executor::Scope> scope;
    Execution();
};

class TensorImages {
  protected:
    std::vector<tyloi::weights::TensorMetadata> records_;
    std::map<std::string, std::shared_ptr<std::vector<std::byte>>> images_;

  public:
    void add(const std::string& name, const std::vector<std::int64_t>& shape, ggml_type type = GGML_TYPE_Q4_0);
};

class Source final : public tyloi::weights::Source, public TensorImages {

  public:
    struct Read {
        std::string name;
        std::uint64_t offset;
        std::size_t bytes;
    };
    std::shared_ptr<std::vector<Read>> reads = std::make_shared<std::vector<Read>>();
    void full_q2_codes(const std::string& name);
    void join(const std::string& name, const std::string& first, const std::string& second, ggml_type type);
    const std::vector<std::filesystem::path>& source_paths() const noexcept override;
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override;
    const std::vector<tyloi::weights::TensorMetadata>& tensors() const noexcept override;
    const tyloi::weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override;
    TensorReader tensor_reader(std::string_view name) const override;
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* output,
                         std::size_t bytes) const override;
    const std::vector<std::string>& assets() const noexcept override;
    bool has_asset(std::string_view name) const noexcept override;
    std::vector<std::byte> read_asset(std::string_view name) const override;
};

tyloi::encoding::GgmlQuantizedTensor load_canonical(const Source& source, const std::string& name, int device);
tyloi::encoding::GgmlQuantizedTensor load_quad(const Source& source, const std::string& name, int device);
bool complete_quad_rows(const tyloi::encoding::GgmlQuantizedTensor& weight);
tyloi::tensor::DenseTensor fixture_image(ggml_type format, int rows, int columns, bool large_q4_scale = false);
tyloi::encoding::GgmlQuantizedTensor packed_weight(ggml_type type, int rows, int columns,
                                                   const tyloi::tensor::DenseTensor& bytes, bool quad);
tyloi::encoding::GgmlQuantizedTensor quantized_weight(ggml_type type, int rows, int columns, bool quad = true);
void capture_window(
    tyloi::cuda::DecodeWindow& window, const std::function<void()>& forward,
    const std::function<void()>& release = [] {});
tyloi::encoding::GgmlRowCorrection correction(int rows, int columns, tyloi::tensor::Device device);
} // namespace gguf_storage_test
