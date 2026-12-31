#include "engine/ops/independent_hc.h"
#include "engine/ops/mhc.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/common/mlx_hyper_connection.h"
#include "backends/metal/runtime/mlx_tensor.h"
#include <mlx/mlx.h>

namespace tyloi::ops {
namespace mx = mlx::core;
void prepare_two_streams(const tensor::Tensor& function, const tensor::Tensor& bias, float scale, int iterations,
                         bool identity) {
    auto* preparation = metal::MlxKernelPreparation::current();
    if (!preparation)
        return;
    preparation->collect([&] {
        for (int lanes : {1, 2, 3, 4})
            for (int tokens = 1; tokens <= 8; ++tokens) {
                auto residual = metal::tensor(mx::zeros({lanes, tokens, 2, int(function.size(1) / 2)}, mx::float16));
                auto mix = mix_two_streams(residual, function, bias, scale, iterations, identity);
                preparation->add(metal::as_array(merge_two_streams(residual, mix.branch, mix)));
            }
    });
}
struct IndependentHc::Impl {
    mx::array function, scale, bias;
    IndependentHcConfig config;
    std::unique_ptr<metal::MlxHyperConnection> connection;
    Impl(const tensor::Tensor& f, const tensor::Tensor& s, const tensor::Tensor& b, IndependentHcConfig c)
        : function(metal::as_array(f)), scale(metal::as_array(s)), bias(metal::as_array(b)), config(c) {
        if (c.streams < 2 || function.ndim() != 2 || function.shape(1) % c.streams ||
            (scale.size() != 1 && scale.size() != 2) || function.shape(0) != c.streams * scale.size() ||
            bias.shape() != mx::Shape{function.shape(0)})
            throw std::invalid_argument("invalid independent hyper-connection weights");
        if (scale.size() == 2) {
            metal::MlxHyperConnectionConfig policy;
            policy.streams = c.streams;
            policy.norm_epsilon = c.epsilon;
            policy.gate_epsilon = c.gate_epsilon;
            policy.post_scale = c.post_scale;
            auto factors = mx::reshape(mx::broadcast_to(mx::reshape(scale, {2, 1}), {2, int(c.streams)}), {-1});
            connection = std::make_unique<metal::MlxHyperConnection>(function, bias, policy, factors);
        }
    }
    std::optional<metal::MlxHyperNorm> norm(const tensor::Tensor& weight) const {
        if (!weight)
            return std::nullopt;
        return metal::MlxHyperNorm(metal::as_array(weight), config.epsilon);
    }
};
IndependentHc::IndependentHc(const tensor::Tensor& f, const tensor::Tensor& s, const tensor::Tensor& b,
                             IndependentHcConfig c)
    : impl_(std::make_unique<Impl>(f, s, b, c)) {}
IndependentHc::~IndependentHc() = default;
IndependentHc::IndependentHc(IndependentHc&&) noexcept = default;
IndependentHc& IndependentHc::operator=(IndependentHc&&) noexcept = default;
void IndependentHc::prepare(const tensor::Tensor& norm, tensor::ScalarType dtype) const {
    auto* preparation = metal::MlxKernelPreparation::current();
    if (!preparation)
        return;
    preparation->collect([&] {
        const int streams = impl_->config.streams, width = impl_->function.shape(1) / streams;
        const auto type = dtype == tensor::kBFloat16 ? mx::bfloat16 : mx::float16;
        for (int rows : {1, 2, 3, 4, 8, 16, 32}) {
            auto residual = metal::tensor(mx::zeros({1, rows, streams, width}, type));
            auto mix = pre(residual, norm);
            preparation->add(metal::as_array(mix.branch));
            if (mix.post) {
                auto next = pre_after(residual, mix.branch, mix, norm);
                preparation->add(metal::as_array(next.second.branch));
                auto normalized = pre_after(residual, mix.branch, mix, norm, norm);
                preparation->add(metal::as_array(normalized.second.branch));
                preparation->add(metal::as_array(post(residual, mix.branch, mix)));
            }
        }
    });
}
IndependentHc::Result IndependentHc::pre(const tensor::Tensor& residual, const tensor::Tensor& weight) const {
    auto norm = impl_->norm(weight);
    const auto& x = metal::as_array(residual);
    if (impl_->connection) {
        auto result = impl_->connection->collapse(x, norm ? &*norm : nullptr, true);
        return {metal::tensor(std::move(result.branch)), metal::tensor(std::move(result.post))};
    }
    auto projected = metal::mlx_hyper_connection_decode_projection(x, impl_->function, impl_->config.epsilon);
    auto flat = mx::reshape(mx::astype(x, mx::float32), {x.shape(0), x.shape(1), -1});
    auto logits = projected ? *projected
                            : mx::matmul(mx::fast::rms_norm(flat, std::nullopt, impl_->config.epsilon),
                                         mx::transpose(impl_->function));
    auto gates = mx::sigmoid(logits * impl_->scale + impl_->bias) + mx::array(float(impl_->config.gate_epsilon));
    auto branch = mx::sum(mx::astype(x, mx::float32) * mx::expand_dims(gates, -1), 2);
    if (norm)
        branch = (*norm)(branch, x.dtype());
    return {metal::tensor(std::move(branch)), {}};
}
std::pair<tensor::Tensor, IndependentHc::Result>
IndependentHc::pre_after(const tensor::Tensor& residual, const tensor::Tensor& update, const Result& previous,
                         const tensor::Tensor& weight, const tensor::Tensor& update_weight) const {
    if (impl_->connection) {
        auto norm = impl_->norm(weight);
        auto update_norm = impl_->norm(update_weight);
        auto result = impl_->connection->expand_and_collapse(
            metal::as_array(residual), metal::as_array(update),
            {metal::as_array(update), metal::as_array(previous.post), std::nullopt}, norm ? &*norm : nullptr, true,
            update_norm ? &*update_norm : nullptr);
        return {metal::tensor(std::move(result.first)),
                {metal::tensor(std::move(result.second.branch)), metal::tensor(std::move(result.second.post))}};
    }
    auto next = post(residual, update, previous, update_weight, impl_->config.epsilon);
    return {next, pre(next, weight)};
}
tensor::Tensor IndependentHc::post(const tensor::Tensor& residual, const tensor::Tensor& update, const Result& previous,
                                   const tensor::Tensor& weight, double epsilon) {
    const auto& value = metal::as_array(update);
    const auto branch = weight ? metal::MlxHyperNorm(metal::as_array(weight), epsilon)(value) : value;
    return metal::tensor(metal::MlxHyperConnection::expand(metal::as_array(residual), branch,
                                                           {branch, metal::as_array(previous.post), std::nullopt}));
}
} // namespace tyloi::ops
