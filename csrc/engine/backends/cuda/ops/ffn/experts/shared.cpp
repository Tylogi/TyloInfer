#include "moe.h"

#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/ops/ffn/experts/shared_gate.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/tensor/encoding/tq/tensor.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"

#include <stdexcept>
#include <algorithm>
#include <utility>

#include "engine/backends/cuda/executor/executor.h"

namespace tyloi::cuda {
namespace {
using DenseTensor = tensor::DenseTensor;
template <class Project>
tensor::DenseTensor preserve_rows(const tensor::DenseTensor& source, int64_t rows, Project project) {
    if (rows <= 0 || source.size(0) <= rows)
        return project(source);
    tensor::DenseTensor output;
    for (int64_t begin = 0; begin < source.size(0); begin += rows) {
        const auto count = std::min<int64_t>(rows, source.size(0) - begin);
        auto part = project(source.narrow(0, begin, count));
        if (!output.defined()) {
            auto shape = part.sizes().vec();
            shape[0] = source.size(0);
            output = ::tyloi::cuda::empty(shape, part.options());
        }
        output.narrow(0, begin, count).copy_(part);
    }
    return output;
}
} // namespace

MoeSharedExpert::MoeSharedExpert(tensor::Tensor gate, tensor::Tensor up, tensor::Tensor down, tensor::Tensor scalar)
    : projections{std::move(gate), std::move(up), std::move(down)}, scalar_gate(std::move(scalar)) {
    if (!(projections[0] && projections[1] && projections[2] && scalar_gate))
        throw std::runtime_error("Qwen shared expert requires projection weights");
    const auto* g = projections[0].representation<tyloi::encoding::TqTensor>();
    const auto* u = projections[1].representation<tyloi::encoding::TqTensor>();
    tq = g && u && g->image().device().is_cuda() && u->image().device().is_cuda();
}

tensor::DenseTensor MoeSharedExpert::scale_output(const Projector& project, const tensor::DenseTensor& source,
                                                  const tensor::DenseTensor& output, int64_t rows) const {
    const auto* weight = scalar_gate.representation<tensor::DenseTensor>();
    if (weight && !weight->is_encoded()) {
        if (numeric_scale)
            if (auto result = numeric_scale(source, *weight, output); result.defined())
                return result;
        if (auto result = try_shared_gate_multiply_cuda(source, *weight, output))
            return std::move(*result);
    }
    auto scale = preserve_rows(source, rows, [&](const tensor::DenseTensor& part) {
        if (part.size(0) <= 6)
            return gate(project, part);
        return ::tyloi::cuda::sigmoid(project.run(scalar_gate, part));
    });
    return scale * output;
}

bool MoeSharedExpert::accepts_indexed_input(const encoding::GgmlQuantizedTensor& routed,
                                            const tensor::DenseTensor& source, std::int64_t rows) const {
    const auto tokens = source.size(0);
    if (tokens < 1 || tokens > 32 || (rows > 0 && tokens > rows) || gguf::original_input(routed) ||
        source.scalar_type() != tensor::kFloat16 || projections[0].size(0) != projections[1].size(0))
        return false;
    return std::all_of(projections.begin(), projections.begin() + 2, [&](const tensor::Tensor& weight) {
        const auto* image = weight.representation<encoding::GgmlQuantizedTensor>();
        return image && image->packed.defined() && image->packed.device() == source.device() &&
               image->neuron_len == routed.neuron_len && !image->rotation && !image->correction &&
               !gguf::original_input(*image) && gguf::same_input_basis(*image, routed) &&
               !gguf::position_major_q8(*image, tokens) && (tokens != 1 || !gguf::prefers_m1_aligned(image->type));
    });
}

tensor::DenseTensor MoeSharedExpert::prepare_indexed_input(std::span<const tensor::Tensor> routed_gate_up,
                                                           const tensor::DenseTensor& source, std::int64_t rows) const {
    if (!source.defined() || !source.is_cuda() || source.dim() != 2 || !source.is_contiguous())
        return {};
    for (const auto& weight : routed_gate_up) {
        const auto* bank = weight.representation<GgmlExpertBank>();
        if (bank && bank->device() == source.device() && bank->image.neuron_len == source.size(1) &&
            gguf::supports_indexed_routed(bank->image) && accepts_indexed_input(bank->image, source, rows))
            return gguf::prepare_indexed_input(bank->image, source);
    }
    return {};
}

tensor::DenseTensor MoeSharedExpert::raw(const Projector& project, const tensor::DenseTensor& source,
                                         const tensor::DenseTensor& indexed_input) const {
    return scale_output(project, source, unscaled(project, source, indexed_input));
}

tensor::DenseTensor MoeSharedExpert::unscaled(const Projector& project, const tensor::DenseTensor& source,
                                              const tensor::DenseTensor& indexed_input) const {
    const auto& shared_g = projections[0];
    const auto& shared_u = projections[1];
    const auto& shared_d = projections[2];
    const std::array<tensor::Tensor, 2> weights{shared_g, shared_u};
    if (tq) {
        const auto group = project.group(weights);
        return project.run(shared_d, project.swiglu(group, source));
    }
    const auto* down = shared_d.representation<encoding::GgmlQuantizedTensor>();
    if (source.is_cuda() && source.size(0) >= 1 && source.size(0) <= 32 && source.scalar_type() == tensor::kFloat16 &&
        shared_g.size(0) == shared_u.size(0) && shared_g.representation<encoding::GgmlQuantizedTensor>() &&
        shared_u.representation<encoding::GgmlQuantizedTensor>()) {
        tensor::DenseTensor gate_up;
        std::vector<tensor::DenseTensor> parts;
        if (indexed_input.defined()) {
            const std::vector encoded{*shared_g.representation<encoding::GgmlQuantizedTensor>(),
                                      *shared_u.representation<encoding::GgmlQuantizedTensor>()};
            const gguf::ProjectionInput prepared{indexed_input,        {},   {}, source.sizes().vec(), source.size(0),
                                                 source.scalar_type(), false};
            parts = gguf::project_input(prepared, encoded, &gate_up);
        } else {
            parts = project.run(weights, source, source.size(0) == 1 ? weights.size() : 1);
            if (parts.size() == 1)
                gate_up = parts.front();
        }
        if (down && !gate_up.defined() && parts.size() == 2) {
            auto output = gguf::project_swiglu(*down, parts[0], parts[1]);
            if (output.defined())
                return output;
        }
        if (!gate_up.defined())
            gate_up = cuda::cat(parts, -1);
        auto output = down ? gguf::project_swiglu(*down, gate_up) : tensor::DenseTensor{};
        if (!output.defined()) {
            const auto width = shared_g.size(0);
            const auto stream = cuda::current_stream(gate_up.get_device());
            auto hidden = cuda::empty({source.size(0), width}, gate_up.options());
            mfq_cuda_record_stream(gate_up, stream);
            mfq_cuda_record_stream(hidden, stream);
            gguf::gate_up_swiglu_f16(gate_up.data_ptr(), source.size(0), width, hidden.data_ptr(), 0.f,
                                     stream.stream());
            output = project.run(shared_d, hidden);
        }
        return output;
    }
    tensor::DenseTensor hidden;
    {
        auto g = project.run(shared_g, source);
        auto u = project.run(shared_u, source);
        hidden = (g * ::tyloi::cuda::sigmoid(g)) * u;
    }
    return project.run(shared_d, hidden);
}

tensor::DenseTensor MoeSharedExpert::forward(const Projector& project, const tensor::DenseTensor& source, int64_t rows,
                                             const tensor::DenseTensor& indexed_input) const {
    if (indexed_input.defined())
        return raw(project, source, indexed_input);
    return preserve_rows(source, rows, [&](const tensor::DenseTensor& part) { return raw(project, part); });
}

tensor::DenseTensor MoeSharedExpert::gate(const Projector& project, const tensor::DenseTensor& input) const {
    const auto* gate_dense = scalar_gate.representation<tensor::DenseTensor>();
    if (gate_dense)
        if (auto output = try_shared_gate_sigmoid_cuda(input, *gate_dense))
            return *output;
    return ::tyloi::cuda::sigmoid(project.run(scalar_gate, input));
}

tensor::DenseTensor MoeSharedExpert::forward(const tensor::DenseTensor& source, int64_t rows,
                                             const tensor::DenseTensor& indexed_input) const {
    auto& executor = Executor::current();
    return forward(executor.projector(Executor::current_ffn()), source, rows, indexed_input);
}
} // namespace tyloi::cuda
