#include "optimizations/qwen4/model.h"
#include "optimizations/qwen4/repeat.h"
#include "optimizations/qwen4/router.h"
#include "optimizations/qwen4/residual.h"
#include "optimizations/qwen4/gate_up.h"
#include "optimizations/qwen4/down.h"
#include "engine/weights/moe/ggml_bank.h"
#include "engine/weights/moe/prepare/projection.h"
#include "engine/backends/cuda/ops/gguf/residual.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/kernels/projection/gguf/residual/residual.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <limits>
#include <stdexcept>

namespace tyloi::optimizations::qwen4 {
namespace {
bool router_input_supported(const Tensor& input, const Tensor& weight, std::int64_t projection_rows) {
    return input && weight && input.device().is_cuda() && input.device() == weight.device() &&
        input.dim() == 2 && weight.dim() == 2 && input.size(0) >= 1 && input.size(0) <= 8 &&
        (projection_rows <= 0 || input.size(0) <= projection_rows) &&
        input.size(1) == weight.size(1) && input.size(1) >= 1 && weight.size(0) >= 1 &&
        weight.size(0) <= std::numeric_limits<int>::max() && weight.size(1) <= std::numeric_limits<int>::max() &&
        (input.scalar_type() == kFloat16 || input.scalar_type() == kFloat32) && weight.scalar_type() == kFloat32 &&
        input.representation<DenseTensor>() && weight.representation<DenseTensor>() &&
        input.dense().is_contiguous() && weight.dense().is_contiguous();
}

models::qwen4_exp::Layer::RoutingInput project_router(const Tensor& input, const Tensor& weight) {
    const MfqCudaGuard guard(input.device());
    const bool half_input = input.scalar_type() == kFloat16;
    auto source = half_input ? input : ops::empty({input.size(0), input.size(1)}, input.options().dtype(kFloat16));
    auto output = ops::empty({input.size(0), weight.size(0)}, input.options().dtype(kFloat32));
    const auto stream = mfq_get_current_cuda_stream(input.dense().get_device());
    for (const auto& value : {input, source, weight, output}) mfq_cuda_record_stream(value.dense(), stream);
    router_projection_cuda(input.dense().data_ptr(), half_input, half_input ? nullptr : source.dense().data_ptr(),
        weight.dense().data_ptr<float>(), output.dense().data_ptr<float>(),
        int(input.size(0)), weight.size(0), input.size(1), stream.stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return {std::move(source), std::move(output)};
}

bool activation_mix(const GgmlQuantizedTensor& up, const DenseTensor& down,
        const DenseTensor& injection, const DenseTensor& normalized, std::int64_t streams,
        DenseTensor& mixed, DenseTensor& gate) {
    const auto rank=up.neuron_len,tokens=down.numel()/rank,hidden=up.out/streams;
    if(up.type!=GGML_TYPE_Q8_0 || rank<32 || rank%32 || rank>std::numeric_limits<int>::max() ||
        tokens<1 || tokens>8 || rank>std::numeric_limits<int>::max()/tokens ||
        (tokens>4 && rank/32>=64) ||
        (streams!=1 && streams!=2 && streams!=4))return false;
    const auto image=cuda::gguf::canonical_packed(up);
    const auto stream=mfq_get_current_cuda_stream(down.get_device());
    auto shape=normalized.sizes().vec();shape.back()=hidden;
    mixed=cuda::empty(shape,normalized.options());gate=cuda::empty_like(injection);
    for(const auto& value:{image,down,injection,normalized,mixed,gate})mfq_cuda_record_stream(value,stream);
    // Repeated activation preparation costs more at wider token windows.
    if(tokens<=2 && residual_activate_mix_q8_cuda(image.data_ptr(),up.row_bytes,int(hidden),int(rank),
            int(streams),int(tokens),down.data_ptr<float>(),injection.data_ptr<float>(),normalized.data_ptr<float>(),
            mixed.data_ptr<float>(),gate.data_ptr<float>(),stream.stream())) {
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();return true;
    }
    auto activation=cuda::empty({std::int64_t(tokens*cuda::gguf::q8_row_bytes(rank))},up.packed.options());
    mfq_cuda_record_stream(activation,stream);
    cuda::gguf::prepare_residual_activation(down.data_ptr<float>(),injection.data_ptr<float>(),
        tokens,rank,streams,activation.data_ptr(),gate.data_ptr<float>(),stream.stream());
    if(!residual_mix_q8_cuda(image.data_ptr(),up.row_bytes,int(hidden),int(rank),int(streams),int(tokens),
            activation.data_ptr(),normalized.data_ptr<float>(),mixed.data_ptr<float>(),stream.stream()))
        return false;
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();return true;
}

ops::ResidualResult prepare_residual(const ops::ResidualWeights& weights,std::int64_t streams,double eps,
        const Tensor& input,const Tensor& branch,const Tensor& prior_gate) {
    const auto* down=weights.down.representation<GgmlQuantizedTensor>();
    const auto* up=weights.up.representation<GgmlQuantizedTensor>();
    const auto* injection=weights.injection.representation<GgmlQuantizedTensor>();
    if(!down || !up || !injection || up->type!=GGML_TYPE_Q8_0 ||
            !input.representation<DenseTensor>() || !weights.norm.representation<DenseTensor>())return {};
    auto result=cuda::gguf::gated_residual_pre(input.dense(),weights.norm.dense(),*down,*up,*injection,streams,eps,
        branch.defined()?branch.dense():DenseTensor{},prior_gate.defined()?prior_gate.dense():DenseTensor{},
        activation_mix,8,residual_prepare_input_cuda);
    if(result.size()!=3)return {};
    return {Tensor{std::move(result[0])},Tensor{std::move(result[1])},Tensor{std::move(result[2])}};
}

DenseTensor project_expert_gate_up(const Tensor& gate, const Tensor& up, const Tensor& down,
        const DenseTensor& gate_addresses, const DenseTensor& up_addresses,
        const weights::ExpertRows& rows, const DenseTensor& gate_input, const DenseTensor& up_input) {
    const auto* g=gate.representation<GgmlExpertBank>();
    const auto* u=up.representation<GgmlExpertBank>();
    const auto* d=down.representation<GgmlExpertBank>();
    if(!g || !u || !d || rows.tokens<1 || rows.experts<1 ||
            rows.experts>std::numeric_limits<int>::max() || rows.routes<1 || rows.routes>65535/rows.tokens ||
            (rows.tokens>1 && !rows.device_groups.defined()))return {};
    const auto& gw=g->image;const auto& uw=u->image;const auto& dw=d->image;
    if((gw.type!=GGML_TYPE_Q4_K && gw.type!=GGML_TYPE_Q5_K) || uw.type!=gw.type ||
            gw.correction || uw.correction || gw.quad_storage_rows || uw.quad_storage_rows ||
            !cuda::gguf::supports_indexed_routed(dw) || cuda::gguf::original_input(dw) || dw.rotation ||
            gw.out<32 || gw.out%32 || gw.out>std::numeric_limits<int>::max() || gw.out!=uw.out ||
            gw.out!=dw.neuron_len || gw.neuron_len!=uw.neuron_len || gw.neuron_len<256 ||
            gw.neuron_len%256 || gw.neuron_len>std::numeric_limits<int>::max() ||
            !gate_input.is_cuda() || gate_input.scalar_type()!=kUInt8 || !gate_input.is_contiguous() ||
            gate_input.data_ptr()!=up_input.data_ptr() ||
            gate_input.nbytes()!=rows.tokens*cuda::gguf::q8_row_bytes(gw.neuron_len) ||
            !rows.device_ids.defined() || rows.device_ids.numel()!=rows.tokens*rows.routes ||
            gate_addresses.numel()!=rows.experts || up_addresses.numel()!=rows.experts)return {};
    const auto stream=cuda::current_stream(gate_input.get_device());
    const auto pairs=rows.tokens*rows.routes;
    auto hidden=cuda::empty({std::int64_t(pairs*cuda::gguf::q8_row_bytes(gw.out))},gate_input.options());
    DenseTensor output;
    // The larger fused tile wins for one or two tokens; wider windows keep
    // the projection tile small and run the Q8 epilogue separately.
    const bool fused=rows.tokens<=2;
    if(!fused)output=cuda::empty({2,pairs,gw.out},gate_input.options().dtype(kFloat32));
    for(const auto& value:{gate_input,up_input,gate_addresses,up_addresses,rows.device_ids,rows.device_groups,hidden,output})
        if(value.defined())value.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()),stream.lifetime());
    for(const auto* weight:{&gw,&uw})weight->record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()),stream.lifetime());
    auto* first=fused?nullptr:output.data_ptr<float>();
    auto* second=fused?nullptr:first+output.numel()/2;
    if(!gate_up_cuda(gw.type,gate_addresses.data_ptr<std::uint64_t>(),up_addresses.data_ptr<std::uint64_t>(),
            gw.row_bytes,uw.row_bytes,int(rows.experts),int(gw.out),int(gw.neuron_len),
            rows.device_ids.data_ptr<std::int64_t>(),rows.device_groups.defined()?rows.device_groups.data_ptr<cuda::RouteGroup>():nullptr,
            int(rows.tokens),int(rows.routes),gate_input.data_ptr(),first,second,fused?hidden.data_ptr():nullptr,stream.stream()))return {};
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    if(!fused)cuda::gguf::quantize_moe_hidden(first,second,pairs,gw.out,true,0,hidden.data_ptr(),stream.stream());
    return hidden;
}

bool project_expert_down(const Tensor& weight, const DenseTensor& addresses,
        const weights::ExpertRows& rows, const DenseTensor& input, DenseTensor& output, bool preserve) {
    const auto* bank=weight.representation<GgmlExpertBank>();
    if(!bank || rows.tokens<1 || rows.experts<1 ||
            rows.experts>std::numeric_limits<int>::max() || rows.routes<1 || rows.routes>65535/rows.tokens ||
            (rows.tokens>1 && !rows.device_groups.defined()))return false;
    const auto& image=bank->image;
    // Q6 single-row and wider Q8 windows favor the original projection tile.
    if((image.type==GGML_TYPE_Q6_K && rows.tokens==1) ||
            (image.type==GGML_TYPE_Q8_0 && rows.tokens>4) || image.correction || image.rotation || image.quad_storage_rows ||
            !cuda::gguf::supports_indexed_routed(image) || cuda::gguf::original_input(image) ||
            image.out<1 || image.out>std::numeric_limits<int>::max() || image.neuron_len<256 ||
            image.neuron_len%256 || image.neuron_len>std::numeric_limits<int>::max() ||
            !input.is_cuda() || input.scalar_type()!=kUInt8 || !input.is_contiguous() ||
            input.nbytes()!=rows.tokens*rows.routes*cuda::gguf::q8_row_bytes(image.neuron_len) ||
            output.scalar_type()!=kFloat32 || !output.is_contiguous() || output.device()!=input.device() ||
            output.numel()!=rows.tokens*rows.routes*image.out || !rows.device_ids.defined() ||
            rows.device_ids.numel()!=rows.tokens*rows.routes || addresses.numel()!=rows.experts)return false;
    const auto stream=cuda::current_stream(input.get_device());
    for(const auto& value:{input,output,addresses,rows.device_ids,rows.device_groups})
        if(value.defined())value.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()),stream.lifetime());
    image.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()),stream.lifetime());
    if(!down_cuda(image.type,addresses.data_ptr<std::uint64_t>(),image.row_bytes,int(rows.experts),int(image.out),
            int(image.neuron_len),rows.device_ids.data_ptr<std::int64_t>(),
            rows.device_groups.defined()?rows.device_groups.data_ptr<cuda::RouteGroup>():nullptr,
            int(rows.tokens),int(rows.routes),input.data_ptr(),output.data_ptr<float>(),preserve,stream.stream()))return false;
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();return true;
}

class Layer final : public models::qwen4_exp::Layer {
public:
    void configure_experts(ops::ExpertSpec& spec) const override {
        if(device.is_cuda())spec.down=project_expert_down;
        if(device.is_cuda() && spec.activation==ops::MlpActivation::silu_gated && spec.swiglu_limit==0)
            spec.gate_up=project_expert_gate_up;
    }
    void configure_residual(ops::ResidualConfig& config) const override {
        if(config.target.is_cuda() && !config.final)config.prepare=prepare_residual;
    }
    RoutingInput prepare_routing(const Tensor& input, const models::Moe& weights,
            std::int64_t projection_rows) const override {
        if (input && input.dim() >= 2 && input.size(-1) > 0 && input.scalar_type() == kFloat32 &&
                input.representation<DenseTensor>() && input.dense().is_contiguous() && !weights.gate_up.empty()) {
            auto flat = ops::reshape(input, {-1, input.size(-1)});
            if (router_input_supported(flat, weights.router, projection_rows) &&
                    ops::Ffn::input_type(weights.gate_up.front(), input.scalar_type()) == kFloat16)
                return project_router(flat, weights.router);
        }
        return models::qwen4_exp::Layer::prepare_routing(input, weights, projection_rows);
    }

    Tensor router_logits(const Tensor& input, const Tensor& weight,
            std::int64_t projection_rows) const override {
        if (!router_input_supported(input, weight, projection_rows) || input.scalar_type() != kFloat16)
            return models::qwen4_exp::Layer::router_logits(input, weight, projection_rows);
        return project_router(input, weight).logits;
    }
};
}

models::qwen4_exp::LayerFactory Model::layer_factory() const {
    return []() -> std::unique_ptr<models::qwen4_exp::Layer> { return std::make_unique<Layer>(); };
}

Tensor Model::repeat_hidden(const Tensor& hidden, std::int64_t streams) const {
    const auto* value = hidden.representation<DenseTensor>();
    if (!value || !hidden.device().is_cuda() || hidden.dim() != 3 ||
        !value->is_contiguous() || (hidden.scalar_type() != kFloat16 && hidden.scalar_type() != kFloat32))
        return models::qwen4_exp::Model::repeat_hidden(hidden, streams);
    if (streams <= 0 || hidden.size(-1) <= 0 ||
        hidden.numel() > std::numeric_limits<std::int64_t>::max() / streams ||
        hidden.size(-1) > std::numeric_limits<std::int64_t>::max() / streams)
        throw std::invalid_argument("invalid residual stream expansion geometry");
    const MfqCudaGuard guard(hidden.device());
    auto shape = value->sizes().vec();
    shape.back() *= streams;
    auto output = ops::empty(shape, hidden.options().dtype(kFloat16));
    const auto stream = mfq_get_current_cuda_stream(value->get_device());
    mfq_cuda_record_stream(*value, stream);
    mfq_cuda_record_stream(output.dense(), stream);
    repeat_hidden_cuda(value->data_ptr(), output.dense().data_ptr(), hidden.numel(),
        hidden.size(-1), streams, hidden.scalar_type() == kFloat16, stream.stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

} // namespace tyloi::optimizations::qwen4
