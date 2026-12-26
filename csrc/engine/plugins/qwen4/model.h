#pragma once

#include "engine/models/qwen4/ops.h"
#include "engine/models/qwen4_exp/ops.h"
#include "engine/plugins/qwen4/selection.h"

namespace tyloi::optimizations::qwen4 {

bool optimizations_enabled();
bool select_package(Device target);

class RoutedModel final : public models::qwen4_exp::Model {
  public:
    explicit RoutedModel(Device target) : target_(target) {}
    std::string_view optimization_package() const noexcept override { return active_ ? "qwen4" : ""; }
    models::qwen4_exp::LayerFactory layer_factory() const override;

  private:
    Device target_;
    mutable bool active_ = false;
};

class Model final : public models::qwen4::Model {
  public:
    std::string_view optimization_package() const noexcept override {
        return !source || format_ != Format::unsupported ? "qwen4" : "";
    }
    Tensor repeat_hidden(const Tensor& hidden, std::int64_t streams) const override;
    models::qwen4::LayerFactory layer_factory() const override;

  private:
    // Fixed by layer_factory during model loading, including predictor layers.
    mutable Format format_ = Format::unsupported;
};

} // namespace tyloi::optimizations::qwen4
