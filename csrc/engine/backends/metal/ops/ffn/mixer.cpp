#include "engine/ops/residual.h"

#include "engine/backends/metal/ops/ffn/projection.h"
#include "engine/backends/metal/ops/tensor.h"
#include "engine/backends/metal/native/allocation.h"
#include "engine/backends/metal/ops/gguf/native/mlx_native_gguf.h"
#include "backends/metal/models/flash_next/qwen4_ops.h"
#include "engine/backends/metal/native/kernel_prepare.h"

#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

namespace tyloi::ops {
namespace {

Residual::Result result(metal::MlxQwen4GatedResidualPre values) {
    return {metal::tensor(std::move(values.branch)), metal::tensor(std::move(values.residual)),
            values.injection ? metal::tensor(std::move(*values.injection)) : tensor::Tensor{}};
}

} // namespace

struct Residual::Impl {
    tensor::Tensor norm;
    metal::MlxLinear down, up;
    std::optional<metal::MlxLinear> injection;
    std::optional<std::array<metal::MlxNativeGgufWeight, 2>> native;
    std::optional<mlx::core::array> native_norm, native_injection;
    ResidualConfig config;

    Impl(ResidualWeights weights, ResidualConfig options)
        : norm(std::move(weights.norm)), down(metal::ffn_projection(weights.down)),
          up(metal::ffn_projection(weights.up)), config(options) {
        if (!config.target.is_metal() || config.hidden <= 0 || config.streams <= 1 || !std::isfinite(config.eps) ||
            config.eps <= 0 || !norm || !norm.is_metal() || norm.dim() != 1 ||
            norm.size(0) != config.hidden * config.streams || down.input_size() != config.hidden * config.streams ||
            up.input_size() != down.output_size() || up.output_size() != down.input_size() ||
            config.final == bool(weights.injection))
            throw std::invalid_argument("invalid Metal gated residual weights");
        if (weights.injection) {
            injection.emplace(metal::ffn_projection(weights.injection));
            if (injection->input_size() != down.input_size() || injection->output_size() != config.streams)
                throw std::invalid_argument("invalid Metal residual injection weights");
        }
        if ((config.native_hyper || (down.affine_weight_ref() && up.affine_weight_ref())) &&
            (config.hidden == 2560 ||
             (config.hidden == 2048 && config.native_hyper && config.norm_weight_offset == 1.0 &&
              down.output_size() == 256 && down.gguf_weight_ref() && up.gguf_weight_ref() &&
              (!injection || injection->gguf_weight_ref()))) &&
            config.streams == 4 && static_cast<float>(config.eps) == 1e-6f) {
            const auto convert = [](const metal::MlxLinear& value) -> std::optional<metal::MlxNativeGgufWeight> {
                if (const auto* dense = value.dense_weight_ref())
                    return metal::mlx_native_gguf_float(*dense);
                if (const auto* gguf = value.gguf_weight_ref(); gguf && gguf->native_weight_ref())
                    return *gguf->native_weight_ref();
                if (const auto* affine = value.affine_weight_ref(); affine && affine->native_weight_ref())
                    return *affine->native_weight_ref();
                return std::nullopt;
            };
            auto lower = convert(down), upper = convert(up);
            if (config.hidden == 2048 &&
                (!lower || !upper || !metal::mlx_native_gguf_q8_hyper_supported(*lower, *upper)))
                return;
            if (lower && upper &&
                (!injection || injection->dense_weight_ref() || injection->gguf_weight_ref() ||
                 injection->affine_weight_ref())) {
                native.emplace(std::array{*lower, *upper});
                native_norm.emplace(mlx::core::astype(metal::as_array(norm), mlx::core::float32) +
                                    mlx::core::array(1.f));
                if (injection) {
                    if (const auto* dense = injection->dense_weight_ref())
                        native_injection.emplace(mlx::core::astype(*dense, mlx::core::float32));
                    else if (const auto* gguf = injection->gguf_weight_ref())
                        native_injection.emplace(gguf->dequantize(mlx::core::float32));
                    else
                        native_injection.emplace(injection->affine_weight_ref()->dequantize(mlx::core::float32));
                }
                native_norm->eval();
                metal::AllocationScope::record(*native_norm);
                if (native_injection) {
                    native_injection->eval();
                    metal::AllocationScope::record(*native_injection);
                }
            }
        }
    }

    bool use_native(const mlx::core::array& value) const {
        const auto rows = value.size() / value.shape(-1);
        if (config.hidden == 2048)
            return native && rows >= 1 && rows <= metal::kQ8HyperMaxRows &&
                   (value.dtype() == mlx::core::bfloat16 || value.dtype() == mlx::core::float32);
        const bool single = down.affine_weight_ref() || (down.dense_weight_ref() && injection);
        const bool small = injection && injection->dense_weight_ref() && down.dense_weight_ref() &&
                           up.dense_weight_ref() && down.output_size() == 320 && rows <= 4;
        return native && !(small || (single && rows == 1));
    }

    metal::MlxQwen4GatedResidualPre pre(const mlx::core::array& value) const {
        if (use_native(value)) {
            auto values = metal::mlx_native_gguf_hyper(value, *native_norm, (*native)[0], (*native)[1],
                                                       native_injection ? &*native_injection : nullptr);
            std::optional<mlx::core::array> gate;
            if (native_injection) {
                auto shape = value.shape();
                shape.back() = static_cast<int>(config.streams);
                gate.emplace(mlx::core::reshape(values[1], shape));
                if (config.hidden == 2048)
                    gate = mlx::core::astype(*gate, value.dtype());
                else if (const auto* affine = down.affine_weight_ref())
                    gate = mlx::core::astype(*gate, affine->activation_dtype());
            }
            if (config.hidden == 2048)
                values[0] = mlx::core::astype(values[0], value.dtype());
            return {std::move(values[0]), value, std::move(gate)};
        }
        return finish(metal::qwen4_gated_residual_pre(value, metal::as_array(norm), down, up, injection, config.hidden,
                                                      config.streams, config.eps));
    }

    metal::MlxQwen4GatedResidualPre finish(metal::MlxQwen4GatedResidualPre values) const {
        if (config.hidden != 2048 && native && values.residual.size() > std::size_t(values.residual.shape(-1))) {
            values.branch = mlx::core::astype(values.branch, mlx::core::bfloat16);
            if (values.injection)
                values.injection = mlx::core::astype(*values.injection, mlx::core::float32);
        }
        return values;
    }
};

Residual::Residual() = default;
Residual::Residual(ResidualWeights weights, ResidualConfig config)
    : impl_(std::make_unique<Impl>(std::move(weights), config)) {
    if (auto* preparation = metal::MlxKernelPreparation::current())
        preparation->collect([&] {
            for (const auto dtype : {mlx::core::float16, mlx::core::bfloat16, mlx::core::float32})
                for (const auto rows : preparation->row_buckets()) {
                    const auto input =
                        metal::tensor(mlx::core::zeros({1, rows, int(config.hidden * config.streams)}, dtype));
                    if (config.final)
                        preparation->add(
                            metal::as_array(metal::ops::mean_groups(input, config.streams, tensor::kFloat32)));
                    auto mixed = pre(input);
                    preparation->add(metal::as_array(mixed.mixed));
                    if (mixed.gate) {
                        preparation->add(metal::as_array(mixed.gate));
                        preparation->add(metal::as_array(post(mixed.mixed, mixed.residual, mixed.gate)));
                        preparation->add(metal::as_array(pre_after(mixed.mixed, mixed.residual, mixed.gate).mixed));
                    }
                }
        });
}
Residual::~Residual() = default;
Residual::Residual(Residual&&) noexcept = default;
Residual& Residual::operator=(Residual&&) noexcept = default;

Residual::Result Residual::pre(const tensor::Tensor& input, ResidualRole) const {
    if (!impl_)
        throw std::logic_error("gated-residual operator is not initialized");
    return result(impl_->pre(metal::as_array(input)));
}

Residual::Result Residual::pre_after(const tensor::Tensor& input, const tensor::Tensor& residual,
                                     const tensor::Tensor& gate, ResidualRole) const {
    if (!impl_)
        throw std::logic_error("gated-residual operator is not initialized");
    if (impl_->use_native(metal::as_array(residual)))
        return result(impl_->pre(metal::qwen4_gated_residual_post(metal::as_array(input), metal::as_array(residual),
                                                                  metal::as_array(gate), impl_->config.streams)));
    return result(impl_->finish(metal::qwen4_gated_residual_pre_after(
        metal::as_array(input), metal::as_array(residual), metal::as_array(gate), metal::as_array(impl_->norm),
        impl_->down, impl_->up, impl_->injection, impl_->config.hidden, impl_->config.streams, impl_->config.eps)));
}

tensor::Tensor Residual::post(const tensor::Tensor& input, const tensor::Tensor& residual, const tensor::Tensor& gate,
                              const tensor::Tensor&) const {
    if (!impl_)
        throw std::logic_error("gated-residual operator is not initialized");
    return metal::tensor(metal::qwen4_gated_residual_post(metal::as_array(input), metal::as_array(residual),
                                                          metal::as_array(gate), impl_->config.streams));
}

bool Residual::can_chain(const tensor::Tensor& input) const {
    return impl_ && input && input.is_metal() && input.dim() >= 2 &&
           input.size(-1) == impl_->config.hidden * impl_->config.streams;
}

} // namespace tyloi::ops
