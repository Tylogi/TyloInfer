#include "engine/ops/ple.h"
#include "engine/ops/ops.h"
#include "engine/ops/tree.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/common/mlx_linear_attention.h"
#include "backends/metal/models/flash_next/qwen4_ops.h"
#include "engine/backends/metal/native/kernel_prepare.h"

#include <mlx/mlx.h>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>

namespace tyloi::ops {
namespace mx = mlx::core;

namespace {
std::pair<mx::array, mx::array> project_ple(const tensor::Tensor& input, const tensor::Tensor& embeddings,
                                            const PleWeights& w, std::int64_t hidden, std::int64_t streams,
                                            double eps) {
    const auto batch = int(input.size(0)), tokens = int(input.size(1)), channels = int(hidden * streams);
    auto key_value = project_group(embeddings, std::array<tensor::Tensor, 2>{w.key, w.value});
    auto key = mx::reshape(metal::qwen4_grouped_rms_norm(metal::as_array(key_value[0]), metal::as_array(w.key_norm),
                                                         int(hidden), float(eps)),
                           {batch, tokens, int(streams), int(hidden)});
    auto query = mx::reshape(
        metal::qwen4_grouped_rms_norm(metal::as_array(input), metal::as_array(w.query_norm), int(hidden), float(eps)),
        {batch, tokens, int(streams), int(hidden)});
    auto score = mx::sum(mx::astype(key, mx::float32) * mx::astype(query, mx::float32), -1) / std::sqrt(float(hidden));
    auto sign = mx::astype(mx::less(mx::array(0.0f), score), mx::float32) -
                mx::astype(mx::less(score, mx::array(0.0f)), mx::float32);
    auto root = sign * mx::sqrt(mx::maximum(mx::abs(score), mx::array(1e-6f)));
    auto gated = mx::reshape(mx::expand_dims(mx::sigmoid(root), -1) *
                                 mx::expand_dims(mx::astype(metal::as_array(key_value[1]), mx::float32), -2),
                             {batch, tokens, channels});
    auto normalized = metal::qwen4_grouped_rms_norm(gated, metal::as_array(w.conv_norm), int(hidden), float(eps));
    return {std::move(gated), std::move(normalized)};
}
std::pair<mx::array, mx::array> convolve_ple(const mx::array& gated, const mx::array& normalized, const PleWeights& w,
                                             std::optional<mx::array> prior, int dilation, mx::Dtype dtype,
                                             std::vector<tensor::Tensor>* checkpoints, std::size_t offset = 0) {
    const int batch = normalized.shape(0), tokens = normalized.shape(1), channels = normalized.shape(2);
    if (checkpoints) {
        if (!prior || prior->ndim() != 3 || offset > checkpoints->size() ||
            std::size_t(tokens - 1) > checkpoints->size() - offset)
            throw std::invalid_argument("Metal PLE prefix history is unavailable");
        const int lookback = prior->shape(1);
        auto joined = mx::concatenate({*prior, normalized}, 1);
        for (int count = 1; count < tokens; ++count)
            metal::replace(checkpoints->at(offset + std::size_t(count - 1)),
                           mx::contiguous(mx::slice(joined, {0, count, 0}, {batch, count + lookback, channels})));
    }
    auto result = metal::cached_depthwise_conv_silu(normalized, metal::as_array(w.conv), prior, dilation);
    return {mx::astype(gated + result.output, dtype), std::move(result.state)};
}
} // namespace

void prepare_ple(const PleWeights& weights, std::int64_t hidden, std::int64_t streams, std::int64_t dilation,
                 double eps) {
    if (auto* preparation = metal::MlxKernelPreparation::current())
        preparation->collect([&] {
            for (const auto dtype : {mx::float16, mx::bfloat16, mx::float32})
                for (const auto rows : preparation->row_buckets()) {
                    const auto input = metal::tensor(mx::zeros({1, rows, int(hidden * streams)}, dtype));
                    const auto embeddings = metal::tensor(mx::zeros({1, rows, int(weights.key.size(-1))}, mx::float16));
                    for (const bool cached : {false, true}) {
                        tensor::Tensor history;
                        if (cached)
                            history = metal::tensor(mx::zeros(
                                {1, int((weights.conv.size(-1) - 1) * dilation), int(hidden * streams)}, mx::float32));
                        preparation->add(metal::as_array(
                            ple(input, embeddings, weights, history, cached, hidden, streams, dilation, eps)));
                        if (history)
                            preparation->add(metal::as_array(history));
                    }
                }
        });
}

tensor::Tensor ple(const tensor::Tensor& input, const tensor::Tensor& embeddings, const PleWeights& w,
                   tensor::Tensor& convolution, bool cache, std::int64_t hidden, std::int64_t streams,
                   std::int64_t dilation, double eps, std::vector<tensor::Tensor>* checkpoints,
                   std::size_t checkpoint_offset) {
    if (!input.is_metal() || input.dim() != 3 || !embeddings.is_metal() || embeddings.dim() != 3 ||
        input.size(0) != embeddings.size(0) || input.size(1) != embeddings.size(1) || input.size(0) <= 0 ||
        input.size(1) <= 0 || input.size(0) > std::numeric_limits<int>::max() ||
        input.size(1) > std::numeric_limits<int>::max() || hidden <= 0 || streams <= 0 ||
        hidden > std::numeric_limits<int>::max() / streams || input.size(2) != hidden * streams || dilation <= 0 ||
        dilation > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid Metal PLE input geometry");
    auto [gated, normalized] = project_ple(input, embeddings, w, hidden, streams, eps);
    std::optional<mx::array> prior;
    if (cache && convolution)
        prior = metal::as_array(convolution);

    if (checkpoints && !cache)
        throw std::invalid_argument("Metal PLE checkpoints require caching");
    auto result = convolve_ple(gated, normalized, w, prior, int(dilation), metal::as_array(input).dtype(), checkpoints,
                               checkpoint_offset);
    if (cache) {
        if (convolution)
            metal::replace(convolution, std::move(result.second));
        else
            convolution = metal::tensor(std::move(result.second));
    }
    return metal::tensor(std::move(result.first));
}

std::vector<tensor::Tensor> ple_batch(std::span<const PleRow> rows, const PleWeights& weights, std::int64_t hidden,
                                      std::int64_t streams, std::int64_t dilation, double eps) {
    if (rows.empty())
        return {};
    if (hidden <= 0 || streams <= 0 || hidden > std::numeric_limits<int>::max() / streams || dilation <= 0 ||
        dilation > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid Metal PLE batch geometry");
    std::vector<mx::array> inputs, embeddings;
    std::vector<int> offsets{0};
    std::set<tensor::Tensor*> states;
    for (const auto& row : rows) {
        if (!row.convolution || !states.insert(row.convolution).second || !row.input.is_metal() ||
            row.input.dim() != 3 || row.input.size(0) != 1 || row.input.size(1) < 1 ||
            row.input.size(1) > std::numeric_limits<int>::max() - offsets.back() ||
            row.input.size(2) != hidden * streams || !row.embeddings.is_metal() || row.embeddings.dim() != 3 ||
            row.embeddings.size(0) != 1 || row.embeddings.size(1) != row.input.size(1) ||
            row.embeddings.size(2) != weights.key.size(-1) ||
            row.input.scalar_type() != rows.front().input.scalar_type())
            throw std::invalid_argument("invalid independent Metal PLE row");
        if (row.checkpoints && (!*row.convolution || row.checkpoints->size() < std::size_t(row.input.size(1) - 1)))
            throw std::invalid_argument("Metal PLE batch prefix history is unavailable");
        inputs.push_back(metal::as_array(row.input));
        embeddings.push_back(metal::as_array(row.embeddings));
        offsets.push_back(offsets.back() + int(row.input.size(1)));
    }
    const auto packed = [](const auto& values) {
        return values.size() == 1 ? values.front() : mx::concatenate(values, 1);
    };
    auto [gated, normalized] =
        project_ple(metal::tensor(packed(inputs)), metal::tensor(packed(embeddings)), weights, hidden, streams, eps);
    std::vector<tensor::Tensor> outputs, history;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        std::optional<mx::array> prior;
        if (*row.convolution)
            prior = metal::as_array(*row.convolution);
        const mx::Shape first{0, offsets[i], 0}, last{1, offsets[i + 1], int(hidden * streams)};
        auto result = convolve_ple(mx::slice(gated, first, last), mx::slice(normalized, first, last), weights, prior,
                                   int(dilation), metal::as_array(row.input).dtype(), row.checkpoints);
        outputs.push_back(metal::tensor(std::move(result.first)));
        history.push_back(metal::tensor(std::move(result.second)));
    }
    // Publish only after every row has constructed its recurrence successfully.
    for (std::size_t i = 0; i < rows.size(); ++i)
        *rows[i].convolution = std::move(history[i]);
    return outputs;
}

std::vector<PleTreeResult> ple_tree_batch(std::span<const PleTreeRow> rows, const PleWeights& weights,
                                          std::int64_t hidden, std::int64_t streams, std::int64_t dilation, double eps,
                                          const tensor::Tensor& packed_input, tensor::Tensor* packed_output,
                                          const tensor::Tensor& packed_embeddings) {
    if (rows.empty())
        return {};
    if (hidden <= 0 || streams <= 0 || hidden > std::numeric_limits<int>::max() / streams || dilation <= 0 ||
        weights.conv.dim() < 2 || weights.conv.size(-1) < 1 || weights.conv.size(-1) > 32 ||
        dilation > std::numeric_limits<int>::max() / 32)
        throw std::invalid_argument("invalid Metal PLE tree geometry");
    const int kernel = int(weights.conv.size(-1)), history = int((kernel - 1) * dilation);
    const int channels = int(hidden * streams);
    if (rows.size() > std::size_t(std::numeric_limits<int>::max() / std::max(16, history)))
        throw std::invalid_argument("Metal PLE tree batch is too large");
    std::vector<mx::array> inputs, embeddings, histories;
    std::vector<int> offsets{0}, taps;
    for (std::size_t lane = 0; lane < rows.size(); ++lane) {
        const auto& row = rows[lane];
        const auto depth = tree_depths(row.parents, 16, 8);
        if (!row.input.is_metal() || row.input.dim() != 3 || row.input.size(0) != 1 ||
            row.input.size(1) != int64_t(row.parents.size()) || row.input.size(2) != channels ||
            row.input.scalar_type() != rows.front().input.scalar_type() || !row.embeddings.is_metal() ||
            row.embeddings.dim() != 3 || row.embeddings.size(0) != 1 || row.embeddings.size(1) != row.input.size(1) ||
            row.embeddings.size(2) != weights.key.size(-1) || !row.convolution.is_metal() ||
            row.convolution.dim() != 3 || row.convolution.size(0) != 1 || row.convolution.size(1) != history ||
            row.convolution.size(2) != channels)
            throw std::invalid_argument("invalid independent Metal PLE tree row");
        const int first = offsets.back();
        for (int node = 0; node < int(row.parents.size()); ++node) {
            int ancestor = node;
            for (int tap = kernel - 1; tap >= 0; --tap) {
                const int distance = int((kernel - 1 - tap) * dilation);
                const int old = int(lane) * history + history + depth[node] - distance;
                taps.push_back(distance <= depth[node] ? first + ancestor : -1 - old);
                for (int step = 0; step < dilation && ancestor >= 0; ++step)
                    ancestor = row.parents[ancestor];
            }
            std::reverse(taps.end() - kernel, taps.end());
        }
        inputs.push_back(metal::as_array(row.input));
        embeddings.push_back(metal::as_array(row.embeddings));
        histories.push_back(metal::as_array(row.convolution));
        offsets.push_back(first + int(row.parents.size()));
    }
    const auto pack = [](const auto& values) {
        return values.size() == 1 ? values.front() : mx::concatenate(values, 1);
    };
    if (packed_input && (!packed_input.is_metal() || packed_input.dim() != 3 || packed_input.size(0) != 1 ||
                         packed_input.size(1) != offsets.back() || packed_input.size(2) != channels ||
                         packed_input.scalar_type() != rows.front().input.scalar_type()))
        throw std::invalid_argument("invalid packed Metal PLE tree input");
    if (packed_embeddings &&
        (!packed_embeddings.is_metal() || packed_embeddings.dim() != 3 || packed_embeddings.size(0) != 1 ||
         packed_embeddings.size(1) != offsets.back() || packed_embeddings.size(2) != weights.key.size(-1) ||
         packed_embeddings.scalar_type() != rows.front().embeddings.scalar_type()))
        throw std::invalid_argument("invalid packed Metal PLE tree embeddings");
    auto [gated, normalized] = project_ple(packed_input ? packed_input : metal::tensor(pack(inputs)),
                                           packed_embeddings ? packed_embeddings : metal::tensor(pack(embeddings)),
                                           weights, hidden, streams, eps);
    auto convolution = metal::tree_depthwise_conv_silu(normalized, metal::as_array(weights.conv), pack(histories),
                                                       mx::array(taps.data(), {offsets.back(), kernel}, mx::int32));
    auto output = mx::astype(gated + convolution, metal::as_array(rows.front().input).dtype());
    if (packed_output)
        *packed_output = metal::tensor(output);
    std::vector<PleTreeResult> result;
    for (std::size_t lane = 0; lane < rows.size(); ++lane) {
        const mx::Shape first{0, offsets[lane], 0}, last{1, offsets[lane + 1], channels};
        result.push_back(
            {metal::tensor(mx::slice(output, first, last)), metal::tensor(mx::slice(normalized, first, last))});
    }
    return result;
}

} // namespace tyloi::ops
