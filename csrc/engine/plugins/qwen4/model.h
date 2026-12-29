#pragma once

#include "engine/models/qwen4/model.h"
#include "engine/models/source/model.h"

namespace tyloi::optimizations::qwen4 {

enum class Format { unsupported, gguf, tq };

inline Format select_format(const ModelSource* source) {
    if (!source)
        return Format::unsupported;
    bool tq = false;
    for (const auto& tensor : source->tensors())
        tq |= tensor.dtype == "TQ";
    const bool gguf = source->metadata().contains("gguf_metadata");
    // An unknown or mixed source has no package contract.
    if (tq == gguf)
        return Format::unsupported;
    return gguf ? Format::gguf : Format::tq;
}

bool select_package(tensor::Device target);

class RoutedModel final : public models::qwen4::Model {
  public:
    explicit RoutedModel(tensor::Device target)
        : models::qwen4::Model(models::qwen4::Variant::preview), target_(target) {}
    std::string_view optimization_package() const noexcept override { return active_ ? "qwen4" : ""; }
    models::qwen4::LayerFactory layer_factory() const override;

  private:
    tensor::Device target_;
    mutable bool active_ = false;
};

class Model final : public models::qwen4::Model {
  public:
    std::string_view optimization_package() const noexcept override {
        return !source || format_ != Format::unsupported ? "qwen4" : "";
    }
    tensor::Tensor repeat_hidden(const tensor::Tensor& hidden, std::int64_t streams) const override;
    models::qwen4::LayerFactory layer_factory() const override;

  private:
    // Fixed by layer_factory during model loading, including predictor layers.
    mutable Format format_ = Format::unsupported;
};

} // namespace tyloi::optimizations::qwen4
