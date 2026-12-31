#include "host_experts.h"

#include "engine/ops/host_projection.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/gguf/rotation.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace tyloi::cuda {
namespace {

std::size_t host_workspace_add(std::size_t a, std::size_t b) {
    return a > std::numeric_limits<std::size_t>::max() - b ? std::numeric_limits<std::size_t>::max() : a + b;
}
std::size_t host_workspace_mul(std::size_t a, std::size_t b) {
    return b && a > std::numeric_limits<std::size_t>::max() / b ? std::numeric_limits<std::size_t>::max() : a * b;
}

void validate_input(const tensor::DenseTensor& input, int columns, std::span<const int> selected) {
    if (!input.defined() || !input.is_cpu() || input.scalar_type() != tensor::kFloat32 || !input.is_contiguous() ||
        input.dim() != 2 || input.size(1) != columns || input.size(0) > INT_MAX ||
        selected.size() > std::size_t(INT_MAX))
        throw std::invalid_argument("host projection input geometry differs");
    for (const auto row : selected)
        if (row < 0 || row >= input.size(0))
            throw std::out_of_range("host projection selected input row");
}

void reserve_input_rows(HostProjectionInput& result, std::size_t rows, int columns) {
    if (!rows)
        return;
    if (!result.scratch.defined() || result.scratch.size(0) < rows || result.scratch.size(1) != columns)
        result.scratch = cuda::zeros({std::int64_t(rows), columns},
                                     tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32));
}

void prepare_raw_input(const tensor::DenseTensor& input, int columns, std::span<const int> selected,
                       HostProjectionInput& result) {
    validate_input(input, columns, selected);
    if (selected.empty())
        result.values = input;
    else {
        reserve_input_rows(result, std::max(result.capacity_selected, selected.size()), columns);
        result.values = result.scratch.narrow(0, 0, std::int64_t(selected.size()));
        for (std::size_t row = 0; row < selected.size(); ++row)
            std::memcpy(result.values.data_ptr<float>() + row * columns,
                        input.data_ptr<float>() + std::size_t(selected[row]) * columns,
                        std::size_t(columns) * sizeof(float));
    }
}

HostExpertProjection tq_projection(const tensor::Tensor& weight, const TqBank& bank, bool down,
                                   HostExpertProjectionMath math) {
    const auto kernel =
        cpu::packed_tq_rows_kernel(math == HostExpertProjectionMath::factored_f16 ? cpu::PackedTqMath::factored_f16
                                                                                  : cpu::PackedTqMath::decoded_f16);
    if (!kernel || !bank.defined() || !bank.slices.empty() || bank.input > INT_MAX || bank.out > INT_MAX)
        return {};
    HostExpertProjection result;
    result.columns = int(bank.input);
    result.outputs = int(bank.out);
    result.reserve_workspace = [columns = int(bank.input), down](HostProjectionInput& input) {
        if (!down)
            reserve_input_rows(input, input.capacity_selected, columns);
    };
    result.half_output = true;
    result.workspace_bytes = [columns = bank.input, down](std::size_t, std::size_t selected) {
        return down ? 0 : host_workspace_mul(selected, host_workspace_mul(columns, sizeof(float)));
    };
    result.supports = [weight, experts = bank.experts](std::int64_t expert) { return expert >= 0 && expert < experts; };
    result.shares_input = [columns = bank.input](const tensor::Tensor& other) {
        const auto* next = other.representation<TqBank>();
        return next && next->input == columns && next->slices.empty();
    };
    result.prepare = [columns = int(bank.input)](const tensor::DenseTensor& input, std::span<const int> selected,
                                                 HostProjectionInput& result) {
        prepare_raw_input(input, columns, selected, result);
    };
    const auto bind = [cache = bank.cache, source = bank.source_id,
                       kernel](std::int64_t expert, const tensor::DenseTensor& image, bool retained) {
        if (!image.defined() || !image.is_cpu())
            throw std::invalid_argument("host TQ expert image must be in RAM");
        const auto tensor = cache->view_image(source, expert, image);
        const auto& layout = tensor.layout();
        const auto* bytes = image.data_ptr<std::uint8_t>();
        const cpu::PackedTqView view{reinterpret_cast<const std::uint64_t*>(bytes + 64),
                                     reinterpret_cast<const std::uint32_t*>(bytes + layout.words),
                                     bytes + layout.scales,
                                     reinterpret_cast<const std::uint16_t*>(bytes + layout.relative),
                                     layout.words_bytes / 4,
                                     layout.scales_bytes,
                                     tensor.size(0),
                                     tensor.size(1),
                                     layout.stored_columns,
                                     layout.gslog,
                                     layout.columns};
        // The registered TqCache reader has already checked every descriptor
        // while slicing its image. Its lease preserves those immutable bytes.
        if (!retained)
            cpu::validate_packed_tq(view);
        return HostProjectionRows{[image, view, kernel](const HostProjectionInput& input, int offset, int count,
                                                        float* output, int stride, int begin, int end) {
            kernel(view, input.values.data_ptr<float>() + std::size_t(offset) * view.columns, count, view.columns,
                   output, stride, begin, end);
        }};
    };
    result.bind = [bind](std::int64_t expert, const tensor::DenseTensor& image) { return bind(expert, image, false); };
    result.bind_retained = [bind](std::int64_t expert, const tensor::DenseTensor& image) {
        return bind(expert, image, true);
    };
    return result;
}

HostExpertProjection gguf_projection(const tensor::Tensor& weight, const GgmlExpertBank& bank, bool down) {
    const auto image = bank.image;
    if (!cpu::gguf::available() || image.correction || image.quad_storage_rows || image.neuron_len <= 0 ||
        image.neuron_len > INT_MAX || image.out <= 0 || image.out > INT_MAX || !cpu::gguf::input_supported(image.type))
        return {};
    {
        try {
            (void)cpu::gguf::hidden_bytes(int(image.neuron_len), image.type);
        } catch (const std::invalid_argument&) {
            return {};
        }
    }
    HostExpertProjection result;
    result.columns = int(image.neuron_len);
    result.outputs = int(image.out);
    result.reserve_workspace = [image, down](HostProjectionInput& input) {
        const auto row_bytes = down ? cpu::gguf::hidden_bytes(int(image.neuron_len), image.type)
                                    : cpu::gguf::input_bytes(int(image.neuron_len), image.type);
        input.reserve_packed(input.capacity_rows, row_bytes, input.capacity_selected);
        if (image.rotation)
            reserve_input_rows(input, input.capacity_rows, int(image.neuron_len));
    };
    // F16 routed input defines F16 Gate/Up operands. The existing fused
    // host reduction consumes Down's unrounded F32 accumulation directly.
    result.half_output = !down;
    result.workspace_bytes = [image, down](std::size_t rows, std::size_t selected) {
        const auto packed = down ? cpu::gguf::hidden_bytes(int(image.neuron_len), image.type)
                                 : cpu::gguf::input_bytes(int(image.neuron_len), image.type);
        const auto rotated = image.rotation ? host_workspace_mul(image.neuron_len, sizeof(float)) : 0;
        return host_workspace_add(host_workspace_mul(rows, host_workspace_add(packed, rotated)),
                                  host_workspace_mul(selected, sizeof(std::size_t)));
    };
    if (!down && !image.rotation)
        result.export_input = [image](const tensor::DenseTensor& input, float* mapped) {
            return gguf::prepare_indexed_input(image, input, mapped);
        };
    result.supports = [weight, experts = bank.experts](std::int64_t expert) { return expert >= 0 && expert < experts; };
    result.shares_input = [image, down](const tensor::Tensor& other) {
        const auto* next = other.representation<GgmlExpertBank>();
        return !down && next && cpu::gguf::input_supported(next->image.type) &&
               cpu::gguf::activation_kind(image.type) == cpu::gguf::activation_kind(next->image.type) &&
               gguf::same_input_basis(image, next->image);
    };
    result.prepare = [image, down](const tensor::DenseTensor& input, std::span<const int> selected,
                                   HostProjectionInput& result) {
        validate_input(input, int(image.neuron_len), selected);
        if (image.rotation && input.size(0)) {
            // A graph may be waiting for this CPU lane. Cloning pinned input
            // would allocate or free CUDA host storage while the graph waits.
            reserve_input_rows(result, std::max(result.capacity_rows, std::size_t(input.size(0))),
                               int(image.neuron_len));
            result.values = result.scratch.narrow(0, 0, input.size(0));
            std::memcpy(result.values.data_ptr<float>(), input.data_ptr<float>(), input.nbytes());
            gguf::apply_rotation_inplace(*image.rotation, result.values);
        } else {
            result.values = input;
        }
        const auto row_bytes = down ? cpu::gguf::hidden_bytes(int(image.neuron_len), image.type)
                                    : cpu::gguf::input_bytes(int(image.neuron_len), image.type);
        if (std::uint64_t(input.size(0)) > std::numeric_limits<std::size_t>::max() / row_bytes)
            throw std::overflow_error("host packed projection input overflows");
        result.packed.reserve(std::max(result.capacity_rows, std::size_t(input.size(0))) * row_bytes);
        result.packed.resize(std::size_t(input.size(0)) * row_bytes);
        for (int row = 0; row < input.size(0); ++row) {
            const auto* source = result.values.data_ptr<float>() + std::size_t(row) * image.neuron_len;
            auto* target = result.packed.data() + std::size_t(row) * row_bytes;
            if (down)
                cpu::gguf::quantize_hidden(source, target, int(image.neuron_len), image.type);
            else
                cpu::gguf::quantize_input(source, target, int(image.neuron_len), image.type);
        }
        const auto rows = selected.empty() ? std::size_t(input.size(0)) : selected.size();
        result.offsets.clear();
        result.offsets.reserve(std::max(result.capacity_selected, rows));
        for (std::size_t row = 0; row < rows; ++row)
            result.offsets.push_back((selected.empty() ? row : std::size_t(selected[row])) * row_bytes);
    };
    result.bind = [image](std::int64_t, const tensor::DenseTensor& bytes) {
        if (!bytes.defined() || !bytes.is_cpu() || bytes.scalar_type() != tensor::kUInt8 || !bytes.is_contiguous() ||
            bytes.dim() != 1 || bytes.nbytes() != std::size_t(image.out) * image.row_bytes)
            throw std::invalid_argument("host GGUF expert image extent differs");
        const cpu::gguf::Projection projection{bytes.data_ptr<std::uint8_t>(), image.row_bytes, image.type,
                                               int(image.out), int(image.neuron_len)};
        const auto dispatch = cpu::gguf::projection_dispatch();
        return HostProjectionRows{[bytes, projection, dispatch](const HostProjectionInput& input, int offset, int count,
                                                                float* output, int stride, int begin, int end) {
            // The native arithmetic primitive accepts at most four input rows.
            // Larger router batches reuse it without restricting the scheduler.
            for (int first = 0; first < count; first += 4) {
                std::array<const void*, 4> inputs{};
                std::array<float*, 4> outputs{};
                const int rows = std::min(4, count - first);
                for (int row = 0; row < rows; ++row) {
                    inputs[row] = input.packed.data() + input.offsets.at(offset + first + row);
                    outputs[row] = output + std::size_t(first + row) * stride;
                }
                cpu::gguf::project(projection, inputs.data(), rows, outputs.data(), begin, end, dispatch);
            }
        }};
    };
    return result;
}

} // namespace

HostExpertProjection host_expert_projection(const tensor::Tensor& weight, bool down, HostExpertProjectionMath math) {
    if (!weight)
        return {};
    if (const auto* bank = weight.representation<TqBank>())
        return tq_projection(weight, *bank, down, math);
    if (math != HostExpertProjectionMath::native)
        return {};
    if (const auto* bank = weight.representation<GgmlExpertBank>())
        return gguf_projection(weight, *bank, down);
    return {};
}

} // namespace tyloi::cuda
