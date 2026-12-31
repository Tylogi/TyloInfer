#pragma once

#include "engine/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace tyloi::cuda {

// Mathematical input preparation only. The FFN owner supplies the selected
// source rows; no representation can choose experts or retain cache entries.
struct HostProjectionInput {
    tensor::DenseTensor values, scratch;
    std::size_t capacity_rows = 0, capacity_selected = 0;
    std::vector<std::byte> packed;
    std::vector<std::size_t> offsets;

    void reserve_packed(std::size_t rows, std::size_t row_bytes, std::size_t selected) {
        if (row_bytes && rows > std::numeric_limits<std::size_t>::max() / row_bytes)
            throw std::overflow_error("host packed projection workspace overflows");
        const auto bytes = rows * row_bytes;
        // Touch newly acquired pages before the measured CPU lane. Reused
        // capacity, including a previously shortened logical view, stays put.
        if (packed.capacity() < bytes)
            packed.resize(bytes);
        if (offsets.capacity() < selected)
            offsets.resize(selected);
    }
};

struct HostProjectionRows {
    // Outputs retain their original column indices within each output row.
    // The caller owns parallelism and all buffers until every row job joins.
    std::function<void(const HostProjectionInput&, int offset, int count, float* output, int stride, int begin,
                       int end)>
        run;
};

struct HostExpertProjection {
    int columns = 0, outputs = 0;
    // The row primitive accumulates F32; its consumer applies this result
    // boundary before activation or before publishing the final pair value.
    bool half_output = false;
    std::function<bool(std::int64_t expert)> supports;
    std::function<void(HostProjectionInput&)> reserve_workspace;
    std::function<void(const tensor::DenseTensor&, std::span<const int>, HostProjectionInput&)> prepare;
    std::function<HostProjectionRows(std::int64_t expert, const tensor::DenseTensor&)> bind;
    // Only for immutable source bytes returned by retain_ram_expert.
    std::function<HostProjectionRows(std::int64_t expert, const tensor::DenseTensor&)> bind_retained;
    std::function<bool(const tensor::Tensor&)> shares_input;
    // Optional existing device input preparation that also exports F32 to
    // the mapped host operand. An empty callback uses route publication.
    std::function<tensor::DenseTensor(const tensor::DenseTensor&, float*)> export_input;
    std::function<std::size_t(std::size_t rows, std::size_t selected)> workspace_bytes;

    explicit operator bool() const noexcept { return bool(supports) && bool(prepare) && bool(bind); }
};

// Unsupported mathematics leaves the expert on the ordinary device path.
// Binding consumes a borrowed immutable byte image, never a source reader.
enum class HostExpertProjectionMath { native, factored_f16 };
HostExpertProjection host_expert_projection(const tensor::Tensor& weight, bool down,
                                            HostExpertProjectionMath math = HostExpertProjectionMath::native);

} // namespace tyloi::cuda
