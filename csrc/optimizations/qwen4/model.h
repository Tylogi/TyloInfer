#pragma once

#include "engine/models/qwen4/ops.h"

namespace tyloi::optimizations::qwen4 {

class Model final : public models::qwen4::Model {
public:
    std::string_view optimization_package() const noexcept override { return "qwen4"; }
    Tensor repeat_hidden(const Tensor& hidden, std::int64_t streams) const override;
    models::qwen4::LayerFactory layer_factory() const override;
};

} // namespace tyloi::optimizations::qwen4
