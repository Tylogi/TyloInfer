#include "engine/ops/ple.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/kernels/embedding/ple.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include <stdexcept>
#include <cmath>
#include <optional>
#include <array>
#include <climits>

namespace tyloi::ops {
void prepare_ple(const PleWeights&, std::int64_t, std::int64_t, std::int64_t, double) {}
std::vector<PleTreeResult> ple_tree_batch(std::span<const PleTreeRow>, const PleWeights&, std::int64_t, std::int64_t,
                                          std::int64_t, double, const tensor::Tensor&, tensor::Tensor*,
                                          const tensor::Tensor&) {
    throw std::logic_error("CUDA PLE tree verification is unavailable");
}
std::vector<tensor::Tensor> ple_batch(std::span<const PleRow> rows, const PleWeights& weights, std::int64_t hidden,
                                      std::int64_t streams, std::int64_t dilation, double eps) {
    std::vector<tensor::Tensor> result;
    for (const auto& row : rows) {
        if (!row.convolution)
            throw std::invalid_argument("PLE row has no convolution state");
        result.push_back(ple(row.input, row.embeddings, weights, *row.convolution, true, hidden, streams, dilation, eps,
                             row.checkpoints));
    }
    return result;
}
tensor::Tensor ple(const tensor::Tensor& input, const tensor::Tensor& embeddings, const PleWeights& w,
                   tensor::Tensor& convolution, bool cache, std::int64_t hidden, std::int64_t streams,
                   std::int64_t dilation, double eps, std::vector<tensor::Tensor>* checkpoints,
                   std::size_t checkpoint_offset) {
    const auto& x = input.dense();
    const auto& rows = embeddings.dense();
    const auto b = x.size(0), t = x.size(1);
    auto conv = convolution.defined() ? convolution.dense() : tensor::DenseTensor{};
    const auto retain_state = [](tensor::DenseTensor value) {
        const bool resident =
            value.is_cuda() && ::tyloi::cuda::default_context(value.get_device())->workspace_loan_active();
        ::tyloi::cuda::ResidentAllocationScope allocation(resident);
        return resident ? value.clone() : value;
    };
    const auto save_prefixes = [&](const tensor::DenseTensor& normalized) {
        if (!checkpoints)
            return;
        if (!(cache && conv.defined()))
            throw std::runtime_error("PLE prefix history is unavailable");
        const auto lookback = conv.size(1);
        for (std::int64_t count = 1; count < t; ++count) {
            auto& saved = checkpoints->at(checkpoint_offset + std::size_t(count - 1)).dense();
            if (count >= lookback)
                saved.copy_(normalized.narrow(1, count - lookback, lookback));
            else {
                saved.narrow(1, 0, lookback - count).copy_(conv.narrow(1, count, lookback - count));
                saved.narrow(1, lookback - count, count).copy_(normalized.narrow(1, 0, count));
            }
        }
    };
    // The gate runs one block per stream row and the convolution reads the
    // complete normalized sequence. Neither launch depends on a decode window.
    const auto taps = w.conv.dense().size(-1);
    const bool compatible_state =
        !cache || !conv.defined() || (conv.is_contiguous() && conv.scalar_type() == tensor::kFloat32);
    if (x.is_contiguous() && hidden > 128 && hidden <= 8192 && compatible_state && t > 0 && t <= INT_MAX && b > 0 &&
        x.numel() / hidden <= INT_MAX && taps > 0 && taps <= 32 && dilation > 0 && dilation <= INT_MAX &&
        (taps - 1) * dilation <= INT_MAX - t && x.size(2) <= INT_MAX / taps &&
        (x.scalar_type() == tensor::kFloat16 || x.scalar_type() == tensor::kFloat32)) {
        const std::array<tensor::Tensor, 2> projections{w.key, w.value};
        auto projected = project_group(embeddings, projections);
        auto key = projected[0].dense();
        auto value = projected[1].dense().contiguous();
        std::vector<tensor::DenseTensor> prepared;
        if (key.is_contiguous() && (key.scalar_type() == tensor::kFloat16 || key.scalar_type() == tensor::kFloat32)) {
            prepared = mfq_qwen4_exp::ple_prepare_cuda(
                key, x, value, w.key_norm.dense().to(tensor::kFloat32).contiguous(),
                w.query_norm.dense().to(tensor::kFloat32).contiguous(),
                w.conv_norm.dense().to(tensor::kFloat32).contiguous(), hidden, streams, eps);
        } else {
            auto normalized_key = mfq_qwen4_exp::grouped_rms_norm(key, w.key_norm.dense(), hidden, eps);
            auto query = mfq_qwen4_exp::grouped_rms_norm(x, w.query_norm.dense(), hidden, eps);
            prepared = mfq_qwen4_exp::ple_gate_norm_cuda(normalized_key, query, value,
                                                         w.conv_norm.dense().to(tensor::kFloat32).contiguous(), hidden,
                                                         streams, eps);
        }
        save_prefixes(prepared[1]);
        auto output = mfq_qwen4_exp::ple_conv_add_cuda(
            prepared[1], w.conv.dense(),
            cache && conv.defined() ? std::optional<tensor::DenseTensor>(conv) : std::nullopt, dilation, prepared[0],
            x.scalar_type() == tensor::kFloat16);
        if (cache) {
            if (conv.defined())
                conv.copy_(output[1]);
            else
                convolution = retain_state(output[1]);
        }
        return output[0];
    }
    auto key = mfq_qwen4_exp::grouped_rms_norm(project(rows, w.key).dense(), w.key_norm.dense(), hidden, eps)
                   .reshape({b, t, streams, hidden});
    auto query = mfq_qwen4_exp::grouped_rms_norm(x, w.query_norm.dense(), hidden, eps).reshape({b, t, streams, hidden});
    auto score = (key.to(tensor::kFloat32) * query.to(tensor::kFloat32)).sum(-1) / std::sqrt(double(hidden));
    auto sign = (score > 0).to(tensor::kFloat32) - (score < 0).to(tensor::kFloat32);
    auto root = sign * cuda::clamp_min(score.abs(), 1e-6).sqrt();
    auto gated = (cuda::sigmoid(root).unsqueeze(-1) * project(rows, w.value).dense().to(tensor::kFloat32).unsqueeze(-2))
                     .reshape({b, t, streams * hidden});
    auto normalized = mfq_qwen4_exp::grouped_rms_norm(gated, w.conv_norm.dense(), hidden, eps);
    save_prefixes(normalized);
    auto convolved = mfq_qwen4_exp::ple_dilated_conv_silu(
        normalized, w.conv.dense(), cache && conv.defined() ? std::optional<tensor::DenseTensor>(conv) : std::nullopt,
        dilation);
    auto output = (gated + convolved[0]).to(x.scalar_type());
    if (cache) {
        if (conv.defined())
            conv.copy_(convolved[1]);
        else
            convolution = retain_state(convolved[1]);
    }
    return output;
}
} // namespace tyloi::ops
