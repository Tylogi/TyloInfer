#include "engine/ops/ops.h"
#include "engine/ops/ffn.h"
#include "engine/backends/metal/ops/projection/projection.h"
#include "engine/state/recurrent/state.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/attention/attention.h"
#include "engine/backends/metal/ops/attention/kv.h"
#include "engine/backends/metal/ops/common/mlx_linear_attention.h"
#include "engine/backends/metal/ops/common/mlx_moe_ops.h"
#include "engine/backends/metal/native/encoded.h"
#include "backends/metal/runtime/mlx_tensor.h"
#include "engine/backends/metal/native/kernel_prepare.h"

#include <mlx/mlx.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace tyloi::ops {
namespace mx = mlx::core;
namespace {
using metal::as_array;
using metal::tensor;

mx::array narrow_last(const mx::array& x, int first, int count) {
    auto start = mx::Shape(x.ndim(), 0), stop = x.shape();
    start.back() = first;
    stop.back() = first + count;
    return mx::slice(x, start, stop);
}
} // namespace

static tensor::Tensor mlp_impl(const tensor::Tensor& input, std::span<const tensor::Tensor> weights,
                               const tensor::Tensor& down, MlpActivation activation, double limit) {
    if (weights.empty() || (activation != MlpActivation::relu_squared && weights.size() != 2))
        throw std::invalid_argument("invalid MLP projection weights");
    if (activation == MlpActivation::silu_gated && limit == 0)
        if (auto fused = metal::ops::project_ffn(input, weights, down))
            return std::move(*fused);
    if (activation == MlpActivation::silu_gated)
        return project(metal::ops::project_swiglu(input, weights, limit), down);
    auto gate = project(input, weights[0]);
    tensor::Tensor hidden;
    if (activation == MlpActivation::relu_squared)
        hidden = relu_squared(gate);
    else {
        auto up = project(input, weights[1]);
        if (activation == MlpActivation::gelu_gated)
            hidden = multiply(gelu(gate), up);
        else {
            if (limit > 0) {
                gate = clamp_max(cast(gate, tensor::kFloat32), limit);
                up = clamp(cast(up, tensor::kFloat32), -limit, limit);
            }
            hidden = multiply(silu(gate), up);
            if (limit > 0)
                hidden = cast(hidden, tensor::kFloat16);
        }
    }
    return project(hidden, down);
}
tensor::Tensor Ffn::dense(const tensor::Tensor& input, std::span<const tensor::Tensor> weights,
                          const tensor::Tensor& down, MlpActivation activation, double limit) {
    return mlp_impl(input, weights, down, activation, limit);
}
tensor::Tensor Ffn::bf16(const tensor::Tensor& value, std::span<const tensor::Tensor> weights,
                         const tensor::Tensor& down, MlpActivation activation, double limit) {
    return cast(mlp_impl(value, weights, down, activation, limit), tensor::kBFloat16);
}
tensor::Tensor Ffn::additive(const tensor::Tensor& value, std::span<const tensor::Tensor> weights,
                             const tensor::Tensor& down, MlpActivation activation, double limit,
                             std::span<const tensor::Tensor> extra, const tensor::Tensor& extra_down,
                             MlpActivation extra_activation, double extra_limit) {
    return add(Ffn::dense(value, weights, down, activation, limit),
               Ffn::dense(value, extra, extra_down, extra_activation, extra_limit));
}
std::optional<tensor::Tensor> Ffn::residual(const tensor::Tensor&, const tensor::Tensor&,
                                            std::span<const tensor::Tensor>, const tensor::Tensor&, MlpActivation,
                                            double, bool) {
    return std::nullopt;
}
std::optional<tensor::Tensor> Ffn::normalized(const tensor::Tensor& input, const tensor::Tensor& norm, double eps,
                                              double offset, std::span<const tensor::Tensor> weights,
                                              const tensor::Tensor& down, MlpActivation activation, double limit) {
    if (activation == MlpActivation::silu_gated && limit == 0)
        if (auto native = metal::ops::project_ffn(input, weights, down, norm, eps, offset))
            return native;
    return mlp_impl(rms_norm(input, norm, eps, offset, input.scalar_type()), weights, down, activation, limit);
}
std::optional<tensor::Tensor> Ffn::residual_rms(const tensor::Tensor& residual, const tensor::Tensor& value,
                                                const tensor::Tensor& norm, double eps, double offset,
                                                std::span<const tensor::Tensor> weights, const tensor::Tensor& down,
                                                MlpActivation activation, double limit) {
    auto sum = add_residual(residual, value);
    if (auto output = normalized(sum, norm, eps, offset, weights, down, activation, limit))
        return add_residual(sum, *output);
    return std::nullopt;
}
std::optional<std::vector<tensor::Tensor>> linear_shared(const tensor::Tensor&, std::span<const tensor::Tensor>,
                                                         const tensor::Tensor&, std::span<const tensor::Tensor>) {
    return std::nullopt;
}
tensor::Tensor silu_project(const tensor::Tensor& input, const tensor::Tensor& gate, const tensor::Tensor& weight) {
    return project(multiply(input, silu(gate)), weight);
}
tensor::Tensor sigmoid_project(const tensor::Tensor& input, const tensor::Tensor& gate, const tensor::Tensor& weight) {
    auto value = as_array(gate);
    if (gate.dim() == input.dim() + 1)
        value = mx::reshape(value, as_array(input).shape());
    return project(tensor(as_array(input) * mx::sigmoid(value)), weight);
}

tensor::Tensor axial_rope(const tensor::Tensor& input, const std::vector<std::int32_t>& positions, double theta) {
    if (input.dim() != 3 || input.size(0) <= 0 || input.size(2) <= 0 || input.size(2) % 4 != 0 ||
        positions.size() != static_cast<std::size_t>(input.size(0) * 2))
        throw std::invalid_argument("grid-ViT axial RoPE geometry mismatch");
    const auto tokens = input.size(0), width = input.size(2), half = width / 2;
    const auto frequencies = half / 2;
    std::vector<float> cosine(static_cast<std::size_t>(tokens * width));
    std::vector<float> sine(cosine.size());
    for (std::int64_t token = 0; token < tokens; ++token) {
        for (int axis = 0; axis < 2; ++axis) {
            const auto position = static_cast<float>(positions[static_cast<std::size_t>(token * 2 + axis)]);
            for (std::int64_t index = 0; index < frequencies; ++index) {
                const auto inverse =
                    std::pow(static_cast<float>(theta), -static_cast<float>(2 * index) / static_cast<float>(half));
                const auto angle = position * inverse;
                const auto column = axis * frequencies + index;
                for (int repeat = 0; repeat < 2; ++repeat) {
                    const auto offset = static_cast<std::size_t>(token * width + repeat * half + column);
                    cosine[offset] = std::cos(angle);
                    sine[offset] = std::sin(angle);
                }
            }
        }
    }
    const std::array<std::int64_t, 3> shape{tokens, 1, width};
    auto cos = metal::copy_from_host(cosine.data(), shape, tensor::kFloat32);
    auto sin = metal::copy_from_host(sine.data(), shape, tensor::kFloat32);
    auto source = mx::astype(as_array(input), mx::float32);
    auto halves = mx::split(source, 2, -1);
    auto rotated = mx::concatenate({-halves.at(1), halves.at(0)}, -1);
    return tensor(
        mx::contiguous(mx::astype(source * as_array(cos) + rotated * as_array(sin), as_array(input).dtype())));
}

tensor::Tensor segmented_attention(const tensor::Tensor& query, const tensor::Tensor& key, const tensor::Tensor& value,
                                   const std::vector<std::int32_t>& lengths) {
    if (query.dim() != 3 || key.dim() != 3 || value.dim() != 3 || query.size(0) != key.size(0) ||
        query.size(0) != value.size(0) || query.size(1) != key.size(1) || query.size(1) != value.size(1) ||
        query.size(2) != key.size(2) || query.size(2) != value.size(2) || query.size(0) <= 0 || query.size(1) <= 0 ||
        query.size(2) <= 0)
        throw std::invalid_argument("grid-ViT attention geometry mismatch");
    auto q = mx::astype(as_array(query), mx::float16);
    auto k = mx::astype(as_array(key), mx::float16);
    auto v = mx::astype(as_array(value), mx::float16);
    std::vector<mx::array> outputs;
    outputs.reserve(lengths.size());
    std::int64_t offset = 0;
    for (const auto length : lengths) {
        if (length <= 0 || offset + length > query.size(0))
            throw std::invalid_argument("grid-ViT attention segment is invalid");
        const auto segment = [offset, length](const mx::array& source) {
            auto part = mx::slice(source, {static_cast<int>(offset), 0, 0},
                                  {static_cast<int>(offset + length), source.shape(1), source.shape(2)});
            return mx::expand_dims(mx::transpose(part, {1, 0, 2}), 0);
        };
        auto attended = metal::scaled_dot_product_attention(
            segment(q), segment(k), segment(v), false,
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(query.size(2)))));
        outputs.push_back(mx::transpose(mx::squeeze(attended, 0), {1, 0, 2}));
        offset += length;
    }
    if (outputs.empty() || offset != query.size(0))
        throw std::invalid_argument("grid-ViT attention segments do not cover every patch");
    return tensor(mx::contiguous(outputs.size() == 1 ? outputs.front() : mx::concatenate(outputs, 0)));
}

tensor::Tensor add_residual(const tensor::Tensor& residual, const tensor::Tensor& value, ResidualMode) {
    return add(residual, cast(value, residual.scalar_type()));
}
tensor::Tensor residual_add(const tensor::Tensor& residual, const tensor::Tensor& value) {
    return add_residual(residual, value);
}
tensor::Tensor recurrent_add(const tensor::Tensor& residual, const tensor::Tensor& value) {
    return add_residual(residual, value);
}
std::array<tensor::Tensor, 2> residual_norm(const tensor::Tensor& residual, const tensor::Tensor& value,
                                            const tensor::Tensor& weight, double eps, double offset, bool bf16) {
    auto sum = add_residual(residual, value);
    return {sum, rms_norm(sum, weight, eps, offset, bf16 ? tensor::kBFloat16 : tensor::kFloat32)};
}
std::array<tensor::Tensor, 2> recurrent_norm(const tensor::Tensor& residual, const tensor::Tensor& value,
                                             const tensor::Tensor& weight, double eps, double offset) {
    auto sum = add_residual(residual, value);
    return {sum, rms_norm(sum, weight, eps, offset)};
}
std::optional<ResidualNorms> residual_norms(const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                                            const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                                            double) {
    return std::nullopt;
}

std::array<tensor::Tensor, 2> linear_gates(const tensor::Tensor& alpha, const tensor::Tensor& beta,
                                           const tensor::Tensor& bias, const tensor::Tensor& a_log) {
    auto result = metal::gated_delta_gates(as_array(alpha), as_array(beta), as_array(bias), -mx::exp(as_array(a_log)));
    return {tensor(std::move(result.gate)), tensor(std::move(result.beta))};
}
tensor::Tensor prepare_linear_decode_rows(std::span<const state::RecurrentView> rows, std::int64_t nk, std::int64_t nv,
                                          std::int64_t width, std::int64_t taps) {
    if (rows.size() < 2 || rows.size() > 65535 || width != 128 || taps != 4 || nk <= 0 || nv <= 0 || nv % nk ||
        nk > (INT32_MAX / width - nv) / 2)
        return {};
    auto prepared = std::make_shared<metal::RecurrentRows>();
    prepared->transposed = rows.front().transposed;
    const mx::Shape conv_shape{1, 3, int((2 * nk + nv) * width)};
    const mx::Shape state_shape{1, int(nv), int(width), int(width)};
    for (const auto& row : rows) {
        if (!row.convolution || !row.recurrent || !row.convolution.is_metal() || !row.recurrent.is_metal() ||
            row.transposed != prepared->transposed || as_array(row.convolution).shape() != conv_shape ||
            as_array(row.recurrent).shape() != state_shape || row.convolution.scalar_type() != tensor::kFloat32 ||
            row.recurrent.scalar_type() != tensor::kFloat32)
            return {};
        prepared->convolution.push_back(row.convolution);
        prepared->recurrent.push_back(row.recurrent);
    }
    return metal::recurrent_rows(std::move(prepared));
}
std::optional<LinearDecode> linear_decode(const tensor::Tensor& qkv, const tensor::Tensor& gate,
                                          const tensor::Tensor& alpha, const tensor::Tensor& beta,
                                          tensor::Tensor& convolution, tensor::Tensor& recurrent, tensor::Tensor&,
                                          const tensor::Tensor& conv_weight, const tensor::Tensor& dt_bias,
                                          const tensor::Tensor& a_log, const tensor::Tensor& norm,
                                          const tensor::Tensor& out_weight, std::int64_t nk, std::int64_t nv,
                                          std::int64_t width, double eps, bool transposed, bool tiled, bool verify,
                                          const tensor::Tensor& addresses, bool project_output) {
    if (!qkv || !qkv.is_metal() || qkv.dim() != 3 || qkv.size(0) < 1 || qkv.size(0) > 65535 || qkv.size(1) < 1 ||
        qkv.size(1) > 8 || width != 128 || nk <= 0 || nv <= 0 || nv % nk || nk > (INT32_MAX / width - nv) / 2 ||
        !conv_weight || conv_weight.numel() != (2 * nk + nv) * width * 4 || !convolution || !recurrent ||
        (verify ? qkv.size(1) < 2 : qkv.size(1) != 1))
        return std::nullopt;
    const auto rows = metal::recurrent_rows(addresses);
    if (addresses && (!rows || rows->convolution.size() != std::size_t(qkv.size(0)) || rows->transposed != transposed))
        return std::nullopt;
    const int batch = int(qkv.size(0));
    if (!rows && (convolution.size(0) != batch || recurrent.size(0) != batch))
        return std::nullopt;
    const auto lane = [](const mx::array& value, int row) {
        auto first = mx::Shape(value.ndim(), 0), last = value.shape();
        first[0] = row;
        last[0] = row + 1;
        return mx::slice(value, first, last);
    };
    auto parts = mx::split(as_array(qkv), mx::Shape{int(2 * nk * width)}, -1);
    std::vector<metal::MlxGatedDeltaDecodeInput> inputs;
    inputs.reserve(batch);
    for (int row = 0; row < batch; ++row)
        inputs.push_back({lane(parts[0], row), lane(parts[1], row), lane(as_array(gate), row),
                          lane(as_array(alpha), row), lane(as_array(beta), row),
                          rows ? as_array(rows->convolution[row]) : lane(as_array(convolution), row),
                          rows ? as_array(rows->recurrent[row]) : lane(as_array(recurrent), row)});
    const auto activation_type = as_array(gate).dtype();
    const auto* encoded_output = out_weight.representation<encoding::MetalTensor>();
    const auto* packed_output = encoded_output ? encoded_output->linear().gguf_weight_ref() : nullptr;
    const bool bf16_projection = project_output && qkv.size(1) == 1 && activation_type == mx::float16 &&
                                 packed_output && !packed_output->has_hadamard() && packed_output->native_weight_ref();
    auto decoded = metal::gated_delta_decode_steps(
        inputs, as_array(conv_weight), as_array(dt_bias), -mx::exp(as_array(a_log)), as_array(norm), int(nk), int(nv),
        int(width), float(eps), float(eps), true, tiled, bf16_projection ? mx::bfloat16 : activation_type, transposed,
        bf16_projection);
    std::vector<mx::array> output, conv, state, gates, betas;
    for (int row = 0; row < batch; ++row) {
        output.push_back(std::move(decoded[row].output));
        if (rows) {
            auto c = rows->convolution[row], s = rows->recurrent[row];
            metal::replace(c, std::move(decoded[row].convolution_state));
            metal::replace(s, std::move(decoded[row].recurrent_state));
        } else {
            conv.push_back(std::move(decoded[row].convolution_state));
            state.push_back(std::move(decoded[row].recurrent_state));
        }
        if (verify) {
            gates.push_back(std::move(*decoded[row].gate));
            betas.push_back(std::move(*decoded[row].beta));
        }
    }
    const auto joined = [](const std::vector<mx::array>& values) {
        return values.size() == 1 ? values.front() : mx::concatenate(values, 0);
    };
    if (!rows) {
        metal::replace(convolution, joined(conv));
        metal::replace(recurrent, joined(state));
    }
    auto value = tensor(joined(output));
    if (project_output)
        value = cast(project(value, out_weight), gate.scalar_type());
    return LinearDecode{std::move(value),
                        {},
                        {},
                        verify ? tensor(joined(gates)) : tensor::Tensor{},
                        verify ? tensor(joined(betas)) : tensor::Tensor{}};
}
std::vector<tensor::Tensor> project_group_rms(const tensor::Tensor& input, const tensor::Tensor& norm,
                                              std::span<const tensor::Tensor> weights, double eps, double offset,
                                              tensor::Tensor& normalized, std::span<ScaledProjection> scaled) {
    if (!scaled.empty())
        return {};
    return metal::ops::project_group_rms(input, norm, weights, eps, offset, normalized);
}
tensor::Tensor materialize(const ScaledProjection&) {
    throw std::logic_error("scaled projection materialization requires CUDA");
}
std::optional<LinearPrefill> linear_prefill(tensor::Tensor&, const tensor::Tensor&, const ScaledProjection&,
                                            const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                                            const tensor::Tensor&, const tensor::Tensor&, std::int64_t, std::int64_t,
                                            std::int64_t, double) {
    return std::nullopt;
}
std::optional<std::array<tensor::Tensor, 2>> linear_readout(const tensor::Tensor&, const tensor::Tensor&,
                                                            const ScaledProjection&, const tensor::Tensor&,
                                                            const tensor::Tensor&, const tensor::Tensor&,
                                                            const tensor::Tensor&, double, double) {
    return std::nullopt;
}
void linear_replay(tensor::Tensor&, tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&, std::int64_t, bool) {
    throw std::logic_error("recorded GDN replay requires CUDA");
}
bool linear_replay_prefix(tensor::Tensor& convolution, tensor::Tensor& recurrent, const tensor::Tensor& qk,
                          const tensor::Tensor& value, const tensor::Tensor& gate, const tensor::Tensor& beta,
                          const tensor::Tensor& weight, const tensor::Tensor& bias, std::int64_t keys,
                          std::int64_t values, std::int64_t key_width, std::int64_t value_width, double eps,
                          std::int64_t retained, bool transposed, bool tiled) {
    if (retained <= 0 || retained >= qk.size(1))
        return false;
    const metal::MlxGatedDeltaSpeculativeState journal{as_array(convolution),
                                                       as_array(recurrent),
                                                       as_array(qk),
                                                       as_array(value),
                                                       as_array(gate),
                                                       as_array(beta),
                                                       0,
                                                       int(qk.size(0)),
                                                       1,
                                                       int(qk.size(1))};
    const auto restored = metal::replay_gated_delta_speculative_prefix(
        journal, int(retained - 1), as_array(weight), int(keys), int(values), int(key_width), int(value_width),
        bias && bias.numel() ? std::optional(as_array(bias)) : std::nullopt, float(eps), transposed, tiled);
    metal::replace(convolution, restored.convolution_state);
    metal::replace(recurrent, restored.recurrent_state);
    return true;
}

void prepare_linear_kernels(const tensor::Tensor& conv_weight, const tensor::Tensor& dt_bias,
                            const tensor::Tensor& a_log, const tensor::Tensor& norm, const tensor::Tensor& output,
                            std::int64_t keys, std::int64_t values, std::int64_t width, double eps, bool tiled) {
    auto* preparation = metal::MlxKernelPreparation::current();
    if (!preparation || width != 128 || !output || keys <= 0 || values <= 0 || values % keys ||
        conv_weight.numel() != (2 * keys + values) * width * 4)
        return;
    preparation->collect([&] {
        const auto channels = int((2 * keys + values) * width);
        const auto make = [](mx::Shape shape, mx::Dtype type = mx::float32) { return tensor(mx::zeros(shape, type)); };
        for (const auto dtype : {mx::float16, mx::float32})
            for (const int lanes : {1, 2, 3, 4})
                for (const int tokens : {1, 2, 5, 8}) {
                    auto convolution = make({lanes, 3, channels});
                    auto recurrent = make({lanes, int(values), int(width), int(width)});
                    tensor::Tensor workspace;
                    auto qkv = make({lanes, tokens, channels});
                    const auto gate = make({lanes, tokens, int(values * width)}, dtype);
                    const auto alpha = make({lanes, tokens, int(values)}, dtype);
                    const auto decoded =
                        linear_decode(qkv, gate, alpha, alpha, convolution, recurrent, workspace, conv_weight, dt_bias,
                                      a_log, norm, output, keys, values, width, eps, false, tiled, tokens > 1);
                    if (!decoded)
                        continue;
                    preparation->add(as_array(decoded->output));
                    preparation->add(as_array(convolution));
                    preparation->add(as_array(recurrent));
                    if (lanes == 1 && tokens > 1) {
                        auto initial_conv = make({lanes, 3, channels});
                        auto initial_recurrent = make({lanes, int(values), int(width), int(width)});
                        const auto qk = slice(qkv, -1, 0, 2 * keys * width);
                        const auto value = slice(qkv, -1, 2 * keys * width, channels);
                        linear_replay_prefix(initial_conv, initial_recurrent, qk, value, decoded->gate, decoded->beta,
                                             conv_weight, {}, keys, values, width, width, eps, tokens - 1, false,
                                             tiled);
                        preparation->add(as_array(initial_conv));
                        preparation->add(as_array(initial_recurrent));
                    }
                }
    });
}
std::array<tensor::Tensor, 3> linear_conv(tensor::Tensor& state, const tensor::Tensor& input,
                                          const tensor::Tensor& value, const tensor::Tensor& weight,
                                          const tensor::Tensor& bias, std::int64_t nk, std::int64_t nv, std::int64_t dk,
                                          std::int64_t dv, double eps, bool) {
    const int qk_width = static_cast<int>(2 * nk * dk);
    const auto& x = as_array(input);
    auto qk = value.defined() ? x : narrow_last(x, 0, qk_width);
    auto v = value.defined() ? as_array(value) : narrow_last(x, qk_width, static_cast<int>(nv * dv));
    std::optional<mx::array> b;
    if (bias.defined() && bias.numel())
        b = as_array(bias);
    auto result =
        metal::linear_conv_qkv(as_array(state), qk, v, as_array(weight), static_cast<int>(nk), static_cast<int>(nv),
                               static_cast<int>(dk), static_cast<int>(dv), b, static_cast<float>(eps));
    metal::replace(state, std::move(result.state));
    return {tensor(std::move(result.query)), tensor(std::move(result.key)), tensor(std::move(result.value))};
}
tensor::Tensor linear_recur(const tensor::Tensor& q, const tensor::Tensor& k, const tensor::Tensor& v,
                            const tensor::Tensor& gate, const tensor::Tensor& beta, tensor::Tensor& state,
                            bool transposed, bool tiled) {
    auto result = metal::gated_delta_net(as_array(q), as_array(k), as_array(v), as_array(gate), as_array(beta),
                                         as_array(state), transposed, tiled);
    metal::replace(state, std::move(result.state));
    return tensor(std::move(result.output));
}

SelectedExperts topk(const tensor::Tensor& logits, std::int64_t count, const MoeRouting& routing,
                     const tensor::Tensor& bias) {
    std::optional<mx::array> b;
    if (bias.defined())
        b = as_array(bias);
    auto result =
        metal::moe_topk(as_array(logits), static_cast<int>(count), routing.activation == RouterActivation::sigmoid,
                        routing.activation == RouterActivation::sqrt_softplus, routing.normalize,
                        routing.delayed_softmax, b, std::nullopt, 1e-20f, static_cast<float>(routing.scale), false);
    return {metal::topk_ids(std::move(result.ids), logits.size(-1)), tensor(std::move(result.weights))};
}

SelectedExperts hash_route(const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&, double) {
    throw std::invalid_argument("Metal hash routing is unsupported");
}

tensor::Tensor norm_rope_kv(const AttentionInput&, const state::KvView&, const RopeTable&, const tensor::Tensor&,
                            const tensor::Tensor&, double, double) {
    return {};
}
tensor::Tensor rope_kv(const AttentionInput&, const state::KvView&, const RopeTable&) { return {}; }
std::pair<tensor::Tensor, tensor::Tensor> append_kv(state::KvView kv, const tensor::Tensor& key,
                                                    const tensor::Tensor& value, const tensor::Tensor& positions,
                                                    std::int64_t start, bool) {
    if (kv.ring)
        throw std::invalid_argument("Metal ring KV writes are unsupported");
    if (key.dim() != 4 || value.dim() != 4 || as_array(key).shape() != as_array(value).shape() ||
        key.size(0) != kv.batch || key.size(1) != kv.heads || key.size(3) != kv.head_dim)
        throw std::invalid_argument("Metal KV write geometry differs");
    const auto capacity = kv.paged() ? kv.page_table.size(1) * kv.page_size : kv.physical_key.size(2);
    if (start < 0 || start + key.size(2) > capacity)
        throw std::invalid_argument("Metal KV write exceeds capacity");
    auto next =
        kv.paged()
            ? metal::mlx_kv_append_paged(kv, as_array(key), as_array(value),
                                         as_array(positions.is_metal() ? positions : copy(positions, key.device())))
            : metal::mlx_kv_append(kv, as_array(key), as_array(value), static_cast<int>(start));
    metal::replace(kv.physical_key, std::move(next.first));
    metal::replace(kv.physical_value, std::move(next.second));
    auto visible = metal::mlx_kv_view(kv, static_cast<int>(start + key.size(2)));
    return {tensor(std::move(visible.first)), tensor(std::move(visible.second))};
}
tensor::Tensor attention(const tensor::Tensor& q, const tensor::Tensor& k, const tensor::Tensor& v,
                         const tensor::Tensor& mask, double scale) {
    std::optional<mx::array> m;
    if (mask.defined())
        m = as_array(mask);
    return tensor(metal::scaled_dot_product_attention(as_array(q), as_array(k), as_array(v), false,
                                                      static_cast<float>(scale), m));
}
AttentionResult attention(const AttentionInput& request, const state::KvView& kv, const AttentionConfig& config) {
    if (const auto prefix = request.bidirectional_prefix; prefix != 0) {
        const auto tokens = request.query.size(2);
        if (prefix < 1 || config.sliding || kv.ring || kv.quantization.enabled() || request.contiguous_tail ||
            request.attention_mask ||
            (request.cache_position == 0 ? prefix > tokens : prefix != request.cache_position))
            throw std::invalid_argument("unsupported bidirectional attention geometry");
        const auto& key = request.cache_position ? kv.visible_key : request.key;
        const auto& value = request.cache_position ? kv.visible_value : request.value;
        const auto scale = config.scale > 0 ? config.scale : 1.0 / std::sqrt(double(request.query.size(3)));
        const auto attend = [&](const tensor::Tensor& q, const tensor::Tensor& k, const tensor::Tensor& v) {
            return tensor(metal::scaled_dot_product_attention(as_array(q), as_array(k), as_array(v), false,
                                                              static_cast<float>(scale)));
        };
        if (request.cache_position || prefix == tokens)
            return {attend(request.query, key, value), false};
        const std::array output{
            attend(slice(request.query, 2, 0, prefix), slice(key, 2, 0, prefix), slice(value, 2, 0, prefix)),
            attend(slice(request.query, 2, prefix, tokens), key, value)};
        return {cat(output, 2), false};
    }
    if (kv.ring)
        throw std::invalid_argument("Metal ring KV attention is unsupported");
    const auto batch = static_cast<int>(request.query.size(0));
    const auto tokens = static_cast<int>(request.query.size(2));
    const auto length = static_cast<int>(kv.visible_key.size(2));
    if (request.sequential_kv && !config.sliding && !request.attention_mask && !request.sequence_lengths &&
        length == request.cache_position + tokens)
        return {tensor(metal::scaled_dot_product_attention(as_array(request.query), as_array(kv.visible_key),
                                                           as_array(kv.visible_value), tokens > 1,
                                                           static_cast<float>(config.scale))),
                false};
    auto positions = request.write_positions.device() == request.query.device()
                         ? request.write_positions
                         : copy(request.write_positions, request.query.device());
    auto qpos = as_array(cast(positions, tensor::kInt32));
    if (positions.dim() == 1)
        qpos = mx::reshape(qpos, {1, tokens, 1});
    else if (positions.dim() == 2)
        qpos = mx::reshape(qpos, {batch, tokens, 1});
    else
        throw std::invalid_argument("Metal attention write positions must have rank one or two");
    auto kpos = mx::reshape(mx::arange(0, length, 1, mx::int32), {1, 1, length});
    auto allowed = mx::less_equal(kpos, qpos);
    if (config.sliding) {
        if (config.window <= 0)
            throw std::invalid_argument("invalid sliding attention window");
        allowed = mx::logical_and(allowed, mx::greater_equal(kpos, qpos - mx::array(int(config.window - 1))));
    }
    if (request.sequence_lengths.defined()) {
        auto lengths = request.sequence_lengths.device() == request.query.device()
                           ? request.sequence_lengths
                           : copy(request.sequence_lengths, request.query.device());
        allowed = mx::logical_and(allowed,
                                  mx::less(kpos, mx::reshape(as_array(cast(lengths, tensor::kInt32)), {batch, 1, 1})));
    }
    if (request.attention_mask.defined()) {
        auto valid = request.attention_mask.device() == request.query.device()
                         ? request.attention_mask
                         : copy(request.attention_mask, request.query.device());
        if (valid.dim() != 2 || valid.size(0) != batch || valid.size(1) < length)
            throw std::invalid_argument("Metal attention mask must cover [batch, visible tokens]");
        auto m = slice(valid, 1, 0, length);
        allowed = mx::logical_and(allowed, mx::expand_dims(mx::not_equal(as_array(m), mx::array(0)), 1));
        allowed = mx::where(mx::any(allowed, -1, true), allowed, mx::array(true));
    }
    auto mask =
        mx::expand_dims(mx::where(allowed, mx::array(0.0f), mx::array(-std::numeric_limits<float>::infinity())), 1);
    mask = mx::astype(mask, as_array(request.query).dtype());
    return {tensor(metal::scaled_dot_product_attention(as_array(request.query), as_array(kv.visible_key),
                                                       as_array(kv.visible_value), false,
                                                       static_cast<float>(config.scale), mask)),
            false};
}
std::int64_t attention_parts(std::int64_t, tensor::Device) { return 1; }

} // namespace tyloi::ops
