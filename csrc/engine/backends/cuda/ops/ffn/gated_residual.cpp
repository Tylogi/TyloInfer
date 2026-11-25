#include "engine/ops/residual.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/ops/projection/quant_linear.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/gguf/residual.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/norm/rms.h"
#include "engine/tensor/encoding/ggml.h"
#include "engine/weights/encoding/fp8/tensor.h"
#include "engine/backends/cuda/kernels/attention/selected.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/native/allocation.h"
#include "engine/backends/cuda/kernels/ffn/residual/fused.h"
#include "engine/backends/cuda/kernels/projection/dense.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>
#include <stdexcept>

namespace tyloi::cuda {
class ResidualCore {
public:
    using DenseTensor = ::tyloi::DenseTensor;
    struct Result { DenseTensor mixed,residual,gate; };
    enum class Part { generic, final_down, final_up };
    struct Projection {
        ::tyloi::Tensor weight;
        DenseTensor right,promoted,prepared_right,up_group_coefficients;
        bool can_mix=false,can_activate=false;
        DenseTensor forward(const DenseTensor&) const;
        DenseTensor mix(const DenseTensor&,const DenseTensor&,int64_t) const;
        DenseTensor activate(const DenseTensor&,int64_t,bool) const;
        explicit operator bool() const { return weight.defined(); }
    };
    static Projection projection(::tyloi::Tensor, Part);
    ResidualCore(::tyloi::ops::ResidualWeights weights,::tyloi::ops::ResidualConfig config)
        : norm(std::move(weights.norm)), hidden(config.hidden),streams(config.streams),eps(config.eps),
          plain_norm_offset(config.norm_weight_offset),initialized_(true) {
        std::optional<MfqCudaGuard> guard;
        if (config.target.is_cuda()) guard.emplace(config.target);
        if (streams == 1 && !weights.down && !weights.up && !weights.injection) {
            if (!norm || norm.device() != config.target || norm.dim() != 1 || norm.size(0) != hidden ||
                norm.scalar_type() != kFloat32 || !norm.is_contiguous() || !std::isfinite(plain_norm_offset))
                throw std::invalid_argument("single-stream residual requires one F32 norm weight per hidden feature");
            return;
        }
        down=projection(std::move(weights.down),config.final?Part::final_down:Part::generic);
        up=projection(std::move(weights.up),config.final?Part::final_up:Part::generic);
        if(weights.injection.defined()) injection=projection(std::move(weights.injection),Part::generic);
    }
    Result pre(const DenseTensor&,::tyloi::ops::ResidualRole) const;
    Result pre_after(const DenseTensor&,const DenseTensor&,const DenseTensor&,::tyloi::ops::ResidualRole) const;
    DenseTensor post(const DenseTensor&,const DenseTensor&,const DenseTensor&,
                     const DenseTensor* destination = nullptr) const;
    bool can_fuse(const DenseTensor&) const;
private:
    ::tyloi::Tensor norm;
    Projection down,up,injection;
    int64_t hidden=0,streams=0;
    double eps=0;
    double plain_norm_offset = 0;
    bool initialized_=false;
    int64_t prefill_work_chunk(const DenseTensor&) const;
    template<class Project> Result bounded_pre(const DenseTensor&,int64_t,bool,Project) const;
    Result fused(const DenseTensor&,const DenseTensor&,const DenseTensor&,bool) const;
    Result prepare(const DenseTensor&,const DenseTensor&,::tyloi::ops::ResidualRole) const;
    static void mark(::tyloi::ops::ResidualRole role,const char* phase) {
        if(role==::tyloi::ops::ResidualRole::none || !::tyloi::cuda::options::mhc_timings())return;
        auto* window=DecodeWindow::recording();if(!window)return;
        const char* prefix=role==::tyloi::ops::ResidualRole::attention?"attention_mhc_":
            role==::tyloi::ops::ResidualRole::ffn?"ffn_mhc_":"final_mhc_";
        const auto name=std::string(prefix)+phase;
        if(role==::tyloi::ops::ResidualRole::final)window->mark(-1,name.c_str());
        else window->mark_current(name.c_str());
    }
};


ResidualCore::Projection ResidualCore::projection(::tyloi::Tensor weight, Part part) {
    const tyloi::cuda::AllocationScope weight_memory;
    const auto* payload = weight.implementation().get();
    if (!(dynamic_cast<const DenseTensor*>(payload) != nullptr ||
            dynamic_cast<const tyloi::NintTensor*>(payload) != nullptr ||
            dynamic_cast<const tyloi::encoding::TqTensor*>(payload) != nullptr ||
            dynamic_cast<const tyloi::GgmlQuantizedTensor*>(payload) != nullptr ||
            dynamic_cast<const tyloi::ChannelFp8Tensor*>(payload) != nullptr))
        throw std::runtime_error("unsupported floating residual projection");
    Projection result;
    result.weight = std::move(weight);
    if (dynamic_cast<const tyloi::encoding::TqTensor*>(payload) != nullptr) {
        result.can_mix = result.can_activate = true;
        return result;
    }
    if (dynamic_cast<const DenseTensor*>(payload) != nullptr) {
        const auto& options = Executor::current().residual_options();
        const auto& dense = payload_as<DenseTensor>(result.weight);
        result.right = dense.transpose(-1,-2);
        result.promoted = options.prepared_dense ? result.right.to(::tyloi::kFloat32) : DenseTensor{};
        const bool prepare_injection = options.dense_injection &&
            dense.scalar_type() == ::tyloi::kBFloat16 && dense.is_contiguous() &&
            dense.dim() == 2 && dense.size(0) > 0 && dense.size(0) <= 4;
        if (prepare_injection)
            result.prepared_right = result.promoted.defined() ? result.promoted : result.right.to(::tyloi::kFloat32);
        const auto vector_setting = ::tyloi::cuda::options::gr_dense_vector();
        if (prepare_injection && (!vector_setting || *vector_setting) &&
            !result.promoted.defined() && result.right.size(0) % 4 == 0)
            result.prepared_right = prepare_gr_dense_vector_right(result.prepared_right);
        const bool direct = dense.scalar_type() == ::tyloi::kBFloat16 && dense.is_contiguous();
        result.can_activate = direct && part != Part::final_up;
        result.can_mix = direct;
        return result;
    }
    if (result.weight.representation<tyloi::GgmlQuantizedTensor>()) {
        result.can_mix = true;
        return result;
    }
    if (result.weight.representation<tyloi::ChannelFp8Tensor>())
        return result;
#if TYLOINFER_ENABLE_MFQ_COMPAT
    result.can_mix = result.can_activate = result.weight.representation<tyloi::NintTensor>() != nullptr;
    const auto group_option = ::tyloi::cuda::options::gr_up_group_coefficients();
    const auto& nint = payload_as<tyloi::NintTensor>(result.weight);
    if (group_option && *group_option != '0' && nint.aligned_q8 && !nint.q8_zero &&
        nint.gs == 48 && nint.out == 10240 && nint.neuron_len == 320)
        result.up_group_coefficients = *group_option == '2' ? prepare_gr_up_packed_metadata(nint)
                                                           : prepare_gr_up_group_coefficients(nint);
    return result;
#else
    throw std::runtime_error("Legacy MFQ inference requires a compatibility build");
#endif
}

ResidualCore::DenseTensor ResidualCore::Projection::forward(const DenseTensor& input) const {
    auto& executor = Executor::current();
    const auto& options = executor.residual_options();
    if (weight.representation<tyloi::encoding::TqTensor>()) {
        return executor.profiler().measure("tq.residual", [&] {
            return executor.projector(Executor::current_ffn()).run(weight,
                input.scalar_type() == ::tyloi::kFloat16 ? input : input.to(::tyloi::kFloat32));
        });
    }
    if (const auto* gguf = weight.representation<tyloi::GgmlQuantizedTensor>())
        return ::tyloi::cuda::gguf::project(*gguf, input);
    if (weight.representation<tyloi::ChannelFp8Tensor>())
        return executor.projector(Executor::current_ffn()).run(weight, input);
    if (weight.representation<DenseTensor>()) {
        const auto dtype = input.scalar_type() == right.scalar_type() ? input.scalar_type() : ::tyloi::kFloat32;
        if (options.prepared_dense && promoted.defined() && dtype == ::tyloi::kFloat32)
            return ::tyloi::cuda::matmul(input.to(::tyloi::kFloat32), promoted);
        if (auto result = try_gr_bf16_prefill_projection_cuda(input, payload_as<DenseTensor>(weight));
                result.defined()) return result;
        return mfq_selected_attention::promoted_matmul(input, right);
    }
#if TYLOINFER_ENABLE_MFQ_COMPAT
    auto output = executor.profiler().measure("nint.float_projection", [&] {
        return nint_float_projection_cuda(payload_as<tyloi::NintTensor>(weight), input, true,
                                           options.native_input, options.fixed_group);
    });
    return input.scalar_type() == ::tyloi::kFloat16 ? output.to(::tyloi::kFloat16) : output;
#else
    throw std::runtime_error("Legacy MFQ inference requires a compatibility build");
#endif
}

ResidualCore::DenseTensor ResidualCore::Projection::mix(
        const DenseTensor& input, const DenseTensor& normalized, int64_t streams) const {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (const auto* nint = weight.representation<tyloi::NintTensor>()) {
        auto& executor = Executor::current();
        const auto& options = executor.residual_options();
        return executor.profiler().measure("nint.float_projection_mix", [&] {
            return nint_float_projection_mix_cuda(*nint, input, normalized, streams,
                options.native_input, options.fixed_group, options.compact_mix);
        });
    }
#endif
    if (const auto* packed = weight.representation<tyloi::encoding::TqTensor>()) {
        auto output = tq::residual_epilogue(*packed, input, normalized, streams, false);
        return output.defined() ? std::move(output) : mfq_qwen4_exp::gated_residual_mix(forward(input), normalized, streams);
    }
    if (const auto* packed = weight.representation<tyloi::GgmlQuantizedTensor>()) {
        auto output = gguf::residual_mix(*packed, input, normalized, streams);
        return output.defined() ? std::move(output) : mfq_qwen4_exp::gated_residual_mix(forward(input), normalized, streams);
    }
    if (weight.representation<tyloi::ChannelFp8Tensor>())
        return mfq_qwen4_exp::gated_residual_mix(forward(input), normalized, streams);
    const auto option = ::tyloi::cuda::options::gr_dense_bf16_direct();
    if (!option || *option)
        if (auto output = try_gr_bf16_up_mix_cuda(input, normalized, payload_as<DenseTensor>(weight), streams); output.defined())
            return output;
    return mfq_qwen4_exp::gated_residual_mix(forward(input), normalized, streams);
}

ResidualCore::DenseTensor ResidualCore::Projection::activate(
        const DenseTensor& input, int64_t streams, bool injection) const {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (const auto* nint = weight.representation<tyloi::NintTensor>()) {
        auto& executor = Executor::current();
        const auto& options = executor.residual_options();
        return executor.profiler().measure("nint.float_projection_activation", [&] {
            return nint_float_projection_activation_cuda(*nint, input, streams, injection, true,
                options.native_input, options.fixed_group);
        });
    }
#endif
    const auto option = ::tyloi::cuda::options::gr_dense_bf16_direct();
    if (const auto* packed = weight.representation<tyloi::encoding::TqTensor>()) {
        if (auto output = tq::residual_epilogue(*packed, input, {}, streams, injection); output.defined())
            return output;
    } else if ((!option || *option) && weight.representation<DenseTensor>()) {
        if (injection) {
            if (auto output = try_gr_bf16_injection_cuda(input, payload_as<DenseTensor>(weight), streams); output.defined())
                return output;
        } else if (auto output = try_gr_bf16_down_cuda(input, payload_as<DenseTensor>(weight), streams); output.defined())
            return output;
    }
    auto projected = forward(input);
    return injection ? mfq_qwen4_exp::gated_residual_injection(projected, streams)
                     : mfq_qwen4_exp::gated_residual_bottleneck(projected, streams);
}

int64_t ResidualCore::prefill_work_chunk(const DenseTensor& input)const {
    if(input.dim()!=3 || input.size(0)!=1)return 0;
    const auto option=::tyloi::cuda::options::gr_prefill_work_chunk();
    const int64_t chunk=option?*option:8192;
    // Chat framing just beyond 8k needs no large temporary-memory cut.
    // Avoid extra concatenation there; longer inputs use 8k work tiles.
    if(!option && input.size(1)<=9216)return 0;
    return chunk>=256 && input.size(1)>chunk?chunk:0;
}
template<class Project>
ResidualCore::Result ResidualCore::bounded_pre(const DenseTensor& input,int64_t chunk,bool reuse_input,Project project)const {
    const auto tokens=input.size(1);
    Result output;
    if(reuse_input)output.residual=input;
    for(int64_t begin=0;begin<tokens;) {
        auto count=std::min(chunk,tokens-begin);
        const auto tail=tokens-begin-count;
        // Both pieces must retain the main GR prefill kernels; a tiny
        // remainder selects different projection arithmetic.
        if(tail>0 && tail<128)count-=128-tail;
        auto part=project(begin,count);
        const auto append=[&](DenseTensor& destination,const DenseTensor& source) {
            if(!source.defined())return;
            if(!destination.defined()) {
                auto shape=source.sizes().vec();shape[1]=tokens;
                destination=::tyloi::cuda::empty(shape,source.options());
            }
            destination.narrow(1,begin,count).copy_(source);
        };
        append(output.mixed,part.mixed);
        if(!reuse_input)append(output.residual,part.residual);
        append(output.gate,part.gate);
        begin+=count;
    }
    return output;
}
bool ResidualCore::can_fuse(const DenseTensor& input)const {
    if(!initialized_)return false;
    const auto& options=Executor::current().residual_options();
#if TYLOINFER_ENABLE_MFQ_COMPAT
    const auto* down_nint = down.weight
        ? down.weight.representation<tyloi::NintTensor>() : nullptr;
    const auto* up_nint = up.weight
        ? up.weight.representation<tyloi::NintTensor>() : nullptr;
    if(!options.two_stage || !options.fused_projections ||
        !options.native_input || down_nint == nullptr || up_nint == nullptr ||
        streams<1 || streams>4 ||
        input.dim()<1 || input.size(-1)!=hidden*streams || input.numel()<hidden*streams ||
        input.numel()/(hidden*streams)>32 || !input.is_cuda() || !input.is_contiguous() ||
        (input.scalar_type()!=::tyloi::kFloat16 && input.scalar_type()!=::tyloi::kFloat32) ||
        !norm.dense().is_contiguous() || norm.dense().scalar_type()!=::tyloi::kFloat32)return false;
    const auto* injection_nint = injection.weight
        ? injection.weight.representation<tyloi::NintTensor>() : nullptr;
    const auto* injection_dense = injection.weight
        ? injection.weight.representation<DenseTensor>() : nullptr;
    if(injection_nint == nullptr && !(options.dense_injection && injection_dense &&
        injection_dense->is_contiguous() &&
        injection_dense->scalar_type()==::tyloi::kBFloat16))return false;
    const auto& w=*up_nint;
    const auto rows=input.numel()/(hidden*streams);
    const auto continuous=::tyloi::cuda::options::gr_continuous_two_stage();
    const bool cache_serial=Executor::current_ffn().batch_serial;
    if(rows>8 && (!cache_serial || (continuous && !*continuous)))
        return false;
    const auto batch=::tyloi::cuda::options::gr_batch_two_stage();
    if(rows>1 && batch && !*batch)return false;
    const bool selected=w.ng==1 || ((w.out+3)/4)*rows>=nint_float_projection_resident_blocks(input.get_device());
    const auto trace=::tyloi::cuda::options::trace_gr_dispatch();
    if(selected && trace && *trace) {
        static thread_local uint64_t seen[2]{};
        const int kind=input.scalar_type()==::tyloi::kFloat16?0:1;
        if(!(seen[kind]&(uint64_t(1)<<rows))) {
            seen[kind]|=uint64_t(1)<<rows;
            std::fprintf(stderr,"gr_two_stage rows=%lld half=%d continuous=%d\n",
                static_cast<long long>(rows),kind==0,int(cache_serial));
        }
    }
    return selected;
#else
    return false;
#endif
}
ResidualCore::Result ResidualCore::fused(const DenseTensor& input,const DenseTensor& residual,const DenseTensor& gate,bool after)const {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    const auto& injection_payload = injection.weight;
    const auto* injection_nint = injection_payload.representation<tyloi::NintTensor>();
    const auto* injection_dense = injection_payload.representation<DenseTensor>();
    auto result=gated_residual_two_stage_cuda(input,residual,gate,payload_as<DenseTensor>(norm),
        payload_as<tyloi::NintTensor>(down.weight),
        payload_as<tyloi::NintTensor>(up.weight),
        injection_nint,streams,eps,after,
        injection_dense ? *injection_dense : DenseTensor{},injection.prepared_right,nullptr,up.up_group_coefficients);
    return {std::move(result[0]),std::move(result[1]),std::move(result[2])};
#else
    throw std::runtime_error("Legacy MFQ inference requires a compatibility build");
#endif
}
ResidualCore::Result ResidualCore::pre(const DenseTensor &input,
    ::tyloi::ops::ResidualRole role) const {
    if (streams == 1 && !down) {
        if (!input.defined() || input.dim() == 0 || input.size(-1) != hidden || input.device() != norm.device())
            throw std::invalid_argument("single-stream residual input disagrees with its norm weight");
        const auto dtype = input.scalar_type();
        auto mixed = input.is_cuda() && (dtype == kFloat16 || dtype == kFloat32)
            ? grouped_rms_norm_cuda(input.contiguous(), norm.dense(), hidden, eps, plain_norm_offset)
            : cuda::ops::rms_norm(input, norm.dense(), eps, plain_norm_offset, dtype);
        return {std::move(mixed), input, {}};
    }
    if (const auto* down_weight = down.weight.representation<tyloi::GgmlQuantizedTensor>();
            down_weight && Executor::current().residual_options().fused_projections) {
        const auto* up_weight = up.weight.representation<tyloi::GgmlQuantizedTensor>();
        const auto* injection_weight = injection.weight.representation<tyloi::GgmlQuantizedTensor>();
        if (up_weight && injection_weight) {
            auto fused = ::tyloi::cuda::gguf::gated_residual_pre(
                input, payload_as<DenseTensor>(norm), *down_weight, *up_weight,
                *injection_weight, streams, eps);
            if (fused.size() == 3) {
                return {std::move(fused[0]), std::move(fused[1]), std::move(fused[2])};
            }
        }
    }
    if(const auto chunk=prefill_work_chunk(input))
        return bounded_pre(input,chunk,true,[&](int64_t begin,int64_t count) {
            return pre(input.narrow(1,begin,count),role);
        });
    if(can_fuse(input))return fused({},input,{},false);
    return prepare(input,{},role);
}
DenseTensor ResidualCore::post(const DenseTensor& input,const DenseTensor& residual,const DenseTensor& gate,
        const DenseTensor* destination) const {
    if (streams == 1 && !down) {
        if (!input.defined() || input.device() != residual.device() || input.sizes() != residual.sizes())
            throw std::invalid_argument("single-stream residual operands must share shape and device");
        return residual + input;
    }
    if(destination && mfq_qwen4_exp::try_gated_residual_post_out(input,residual,gate,*destination,streams))
        return *destination;
    return mfq_qwen4_exp::gated_residual_post(input,residual,gate,streams);
}
ResidualCore::Result ResidualCore::pre_after(const DenseTensor& input,
    const DenseTensor& residual,const DenseTensor& gate,::tyloi::ops::ResidualRole role) const {
    if (streams == 1 && !down) return pre(post(input, residual, gate), role);
    if (const auto* down_weight = down.weight.representation<tyloi::GgmlQuantizedTensor>();
            down_weight && Executor::current().residual_options().fused_projections &&
            Executor::current().residual_options().fused_post_norm) {
        const auto* up_weight = up.weight.representation<tyloi::GgmlQuantizedTensor>();
        const auto* injection_weight = injection.weight.representation<tyloi::GgmlQuantizedTensor>();
        if (up_weight && injection_weight) {
            auto fused = ::tyloi::cuda::gguf::gated_residual_pre(
                residual, payload_as<DenseTensor>(norm), *down_weight, *up_weight,
                *injection_weight, streams, eps, input, gate);
            if (fused.size() == 3)
                return {std::move(fused[0]), std::move(fused[1]), std::move(fused[2])};
        }
    }
    if(const auto chunk=prefill_work_chunk(residual))
        return bounded_pre(residual,chunk,false,[&](int64_t begin,int64_t count) {
            return pre_after(input.narrow(1,begin,count),residual.narrow(1,begin,count),
                gate.narrow(1,begin,count),role);
        });
    if(can_fuse(residual) && input.is_contiguous() && gate.is_contiguous() &&
        (input.scalar_type()==::tyloi::kFloat16 || input.scalar_type()==::tyloi::kFloat32) &&
        (gate.scalar_type()==::tyloi::kFloat16 || gate.scalar_type()==::tyloi::kFloat32))
        return fused(input,residual,gate,true);
    if (!initialized_)
        throw std::runtime_error("gated-residual operator is not initialized");
    const auto& options=Executor::current().residual_options();
    if(!options.fused_projections || !options.fused_post_norm) {
        return prepare(post(input,residual,gate),{},role);
    }
    if (!(input.size(-1)==hidden))
        throw std::runtime_error("gated-residual chained hidden width disagrees");
    mark(role,"begin");
    auto prepared=mfq_qwen4_exp::gated_residual_post_norm(input,residual,gate,payload_as<DenseTensor>(norm),streams,eps);
    return prepare(prepared[0],prepared[1],role);
}

ResidualCore::Result ResidualCore::prepare(
        const DenseTensor& input, const DenseTensor& prepared_norm, ::tyloi::ops::ResidualRole role) const {
    if (!(input.dim() >= 1 && hidden > 0 && streams > 0 &&
        input.size(-1) / streams == hidden && input.size(-1) % streams == 0 && initialized_ && down && up))
        throw std::runtime_error("gated-residual projection input dimensions disagree");
    const auto& options=Executor::current().residual_options();
    if(!prepared_norm.defined())mark(role,"begin");
    auto normalized = prepared_norm.defined()?prepared_norm:
        mfq_qwen4_exp::grouped_rms_norm(input, payload_as<DenseTensor>(norm), hidden, eps);
    mark(role,"norm");
    const bool fused=options.fused_projections;
    const bool epilogue=fused && options.fused_activation;
    const bool down_activated=epilogue && down.can_activate;
    DenseTensor low, gate;
    if (down_activated && injection.can_activate) {
        const auto direct = cuda::options::gr_dense_bf16_direct();
        const auto* injection_weight = injection.weight.representation<DenseTensor>();
        if ((!direct || *direct) && injection_weight) {
            std::vector<DenseTensor> projections;
            if (const auto* dense = down.weight.representation<DenseTensor>())
                projections = try_gr_bf16_down_injection_cuda(normalized, *dense, *injection_weight, streams);
            else if (const auto* packed = down.weight.representation<tyloi::encoding::TqTensor>())
                projections = tq::residual_down(*packed, normalized, *injection_weight, streams);
            if (!projections.empty()) {
                low = std::move(projections[0]);
                gate = std::move(projections[1]);
            }
        }
    }
    if (!low.defined()) low = down_activated?down.activate(normalized,streams,false):down.forward(normalized);
    mark(role,"down");
    if (gate.defined()) mark(role,"inject");
    if (!(low.dim() == input.dim() && low.size(-1) > 0))
        throw std::runtime_error("gated-residual bottleneck rank disagrees");
    if(!down_activated) {
        if(fused)low=mfq_qwen4_exp::gated_residual_bottleneck(low,streams);
        else {low=low/streams;low=low*::tyloi::cuda::sigmoid(low);}
    }
    mark(role,"bottleneck");
    auto mixed = [&] {
        if(fused && up.can_mix)return up.mix(low,normalized,streams);
        auto mixing=up.forward(low);
        if (!(mixing.sizes()==input.sizes()))
            throw std::runtime_error("gated-residual mixing shape disagrees");
        return mfq_qwen4_exp::gated_residual_mix(mixing,normalized,streams);
    }();
    mark(role,"up_mix");
    if (injection) {
        if (!gate.defined() && epilogue && injection.can_activate) {
            gate=injection.activate(normalized,streams,true);
            mark(role,"inject");
        } else if (!gate.defined()) {
            auto projected=injection.forward(normalized);
            mark(role,"inject");
            gate=fused?mfq_qwen4_exp::gated_residual_injection(projected,streams):
                2.0*::tyloi::cuda::sigmoid(projected/streams);
        }
        auto expected = input.sizes().vec();
        expected.back() = streams;
        if (!(gate.sizes().vec() == expected))
            throw std::runtime_error("gated-residual injection shape disagrees");
    }
    mark(role,"end");
    return {mixed, input, gate};
}


} // namespace tyloi::cuda

namespace tyloi::ops {
struct Residual::Impl {
    Device target;
    cuda::ResidualCore core;
    Impl(ResidualWeights weights, ResidualConfig config) : target(config.target), core(std::move(weights),config) {}
};
Residual::Residual() = default;
Residual::Residual(ResidualWeights weights, ResidualConfig config)
    : impl_(std::make_unique<Impl>(std::move(weights),config)) {}
Residual::~Residual() = default;
Residual::Residual(Residual&&) noexcept = default;
Residual& Residual::operator=(Residual&&) noexcept = default;
Residual::Result Residual::pre(const Tensor& input, ResidualRole role) const {
    Result output{Tensor{DenseTensor{}},Tensor{DenseTensor{}},Tensor{DenseTensor{}}};
    if (!impl_) throw std::logic_error("gated-residual operator is not initialized");
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda()) guard.emplace(impl_->target);
    auto result=impl_->core.pre(input.dense(),role);
    output.mixed.dense()=std::move(result.mixed);
    output.residual.dense()=std::move(result.residual);
    output.gate.dense()=std::move(result.gate);
    return output;
}
Residual::Result Residual::pre_after(const Tensor& input, const Tensor& residual, const Tensor& gate,
                                     ResidualRole role) const {
    Result output{Tensor{DenseTensor{}},Tensor{DenseTensor{}},Tensor{DenseTensor{}}};
    if (!impl_) throw std::logic_error("gated-residual operator is not initialized");
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda()) guard.emplace(impl_->target);
    auto result=impl_->core.pre_after(input.dense(),residual.dense(),gate.dense(),role);
    output.mixed.dense()=std::move(result.mixed);
    output.residual.dense()=std::move(result.residual);
    output.gate.dense()=std::move(result.gate);
    return output;
}
Tensor Residual::post(const Tensor& input, const Tensor& residual, const Tensor& gate,
                      const Tensor& destination) const {
    Tensor output{DenseTensor{}};
    if (!impl_) throw std::logic_error("gated-residual operator is not initialized");
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda()) guard.emplace(impl_->target);
    output.dense()=impl_->core.post(input.dense(),residual.dense(),gate.dense(),
        destination.representation<DenseTensor>());
    return output;
}
bool Residual::can_chain(const Tensor& input) const {
    if (!impl_) return false;
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda()) guard.emplace(impl_->target);
    return impl_->core.can_fuse(input.dense());
}
} // namespace tyloi::ops
