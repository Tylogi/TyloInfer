#pragma once

#include "engine/models/qwen4/ops.h"
#include "optimizations/qwen4/selection.h"

namespace tyloi::optimizations::qwen4 {

class Model final : public models::qwen4::Model {
public:
    std::string_view optimization_package() const noexcept override { return "qwen4"; }
    Tensor repeat_hidden(const Tensor& hidden, std::int64_t streams) const override;
    models::qwen4::LayerFactory layer_factory() const override;
private:
    // Fixed by layer_factory during model loading, including predictor layers.
    mutable Format format_ = Format::unsupported;
};

} // namespace tyloi::optimizations::qwen4
