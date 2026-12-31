#include "engine/ops/independent_hc.h"
#include "engine/ops/mhc.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/kernels/ffn/independent_hc.h"
#include "engine/backends/cuda/ops/norm/launch.h"
namespace tyloi::ops {
void prepare_two_streams(const tensor::Tensor&, const tensor::Tensor&, float, int, bool) {}
struct IndependentHc::Impl {
    tensor::Tensor function, scale, bias;
    IndependentHcConfig config;
};
IndependentHc::IndependentHc(const tensor::Tensor& f, const tensor::Tensor& s, const tensor::Tensor& b,
                             IndependentHcConfig c)
    : impl_(std::make_unique<Impl>(Impl{f, s, b, c})) {}
IndependentHc::~IndependentHc() = default;
IndependentHc::IndependentHc(IndependentHc&&) noexcept = default;
IndependentHc& IndependentHc::operator=(IndependentHc&&) noexcept = default;
void IndependentHc::prepare(const tensor::Tensor&, tensor::ScalarType) const {}
IndependentHc::Result IndependentHc::pre(const tensor::Tensor& residual, const tensor::Tensor& norm) const {
    const auto& c = impl_->config;
    auto result = cuda::independent_hc_prepare(residual.dense(), impl_->function.dense(), impl_->scale.dense(),
                                               impl_->bias.dense(), c.epsilon, c.gate_epsilon, c.post_scale);
    if (norm)
        result.branch = rms_norm_cuda(result.branch, norm.dense(), c.epsilon);
    return {result.branch, result.post};
}
std::pair<tensor::Tensor, IndependentHc::Result>
IndependentHc::pre_after(const tensor::Tensor& residual, const tensor::Tensor& update, const Result& previous,
                         const tensor::Tensor& norm, const tensor::Tensor& update_norm) const {
    auto next = post(residual, update, previous, update_norm, impl_->config.epsilon);
    return {next, pre(next, norm)};
}
tensor::Tensor IndependentHc::post(const tensor::Tensor& residual, const tensor::Tensor& update, const Result& previous,
                                   const tensor::Tensor& update_norm, double epsilon) {
    auto branch = update_norm ? rms_norm_cuda(update.dense().contiguous(), update_norm.dense(), epsilon)
                                    .to(residual.scalar_type())
                                    .contiguous()
                              : update.dense();
    return cuda::independent_hc_merge(residual.dense(), branch, previous.post.dense());
}
} // namespace tyloi::ops
