#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/kernels/mfq_cuda_linear_attention_ops.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/executor/decode_window.h"
#include "engine/models/qwen4_exp/model.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using ::tyloi::DenseTensor;
using tyloi::cuda::DecodeWindow;
using tyloi::cuda::GraphWarmupScope;
using tyloi::cuda::Graph;
using tyloi::cuda::Event;
using tyloi::cuda::default_context;
void equal(const Tensor& actual,const Tensor& expected,const char* label,double absolute,double relative) {
    const auto error=(actual-expected.to(actual.device())).abs().max().item<float>();
    const auto bound=absolute+relative*expected.to(actual.device()).abs().max().item<float>();
    if(!std::isfinite(error) || error>bound)throw std::runtime_error(label);
}
Tensor data(std::vector<int64_t> shape,int salt,float scale) {
    int64_t count=1;for(const auto d:shape)count*=d;
    std::vector<float> values(count);
    for(int64_t i=0;i<count;++i)values[i]=std::sin(float(i)*.173f+salt)*scale;
    return ::tyloi::cuda::tensor(values).reshape(shape).to(::tyloi::kCUDA);
}
#include "gdn_replay_model_test.h"
#include "gdn_replay_default_test.h"
#include "gdn_core_q8_test.h"
#include "gdn_prefill_columns_test.h"
#include "gdn_prefill_pipeline_test.h"
#include "gdn_output_warp_test.h"
void fp32_convolution() {
    for(int batch:{1,2})for(int tokens:{2,17,129})for(int width:{32,128,256})for(int taps:{2,4,8}) {
        const int nk=2,nv=6,channels=(2*nk+nv)*width;
        auto previous=data({batch,taps-1,channels},451,.1f),qkv=data({batch,tokens,channels},452,.2f);
        auto weight=data({channels,1,taps},453,.3f),bias=data({channels},454,.02f);
        auto prepared=linear_conv_qkv_prefill_cuda(previous,qkv.narrow(2,0,2*nk*width).contiguous(),
            qkv.narrow(2,2*nk*width,nv*width).contiguous(),weight,bias,nk,nv,width,width,1e-6);
        auto joined=::tyloi::cuda::cat({previous,qkv},1).contiguous();
        auto reference=ssm_conv_silu_cuda(joined,weight,bias,tokens);
        const auto normalized=[&](int offset) {
            auto x=reference.narrow(2,offset,nk*width).reshape({batch,tokens,nk,width}).permute({0,2,1,3});
            return x/::tyloi::cuda::clamp_min((x*x).sum(-1,true).sqrt(),1e-6);
        };
        equal(prepared[0],normalized(0),"FP32 fused convolution Q",2e-6,2e-5);
        equal(prepared[1],normalized(nk*width),"FP32 fused convolution K",2e-6,2e-5);
        equal(prepared[2],reference.narrow(2,2*nk*width,nv*width).reshape({batch,tokens,nv,width}).permute({0,2,1,3}),
            "FP32 fused convolution V",2e-6,2e-5);
        equal(prepared[3],joined.narrow(1,tokens,taps-1),"FP32 fused convolution state",0.,0.);
    }
    std::cout<<"GDN FP32 fused convolution Q/K/V/state PASS"<<std::endl;
}
void tiled_core_equivalence() {
    for(int width:{32,64,128})for(bool half:{false,true})for(bool transpose:{false,true}) {
        const int nk=2,nv=6,channels=(2*nk+nv)*width;
        const auto dtype=half?::tyloi::kFloat16: ::tyloi::kFloat32;
        std::vector<int64_t> columns;
        for(int part=0;part<2;++part)for(int h=0;h<nv;++h)for(int d=0;d<width;++d)
            columns.push_back((part*nk+h%nk)*width+d);
        for(int d=0;d<nv*width;++d)columns.push_back(2*nk*width+d);
        auto index=::tyloi::cuda::tensor(columns,::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kInt64)).to(::tyloi::kCUDA);
        auto conv=data({1,3,channels},461,.2f),expanded=conv.index_select(2,index).contiguous();
        auto state=data({1,nv,width,width},462,.03f),reference_state=state.clone();
        tyloi::cuda::qwen4_exp::Gdn restored({},nk,nv,width,4,1e-6,true,true,transpose,true,true,true,true,true);
        restored.restore_session(expanded,state);
        equal(restored.conv_state(),conv,"legacy tiled GDN prefix convolution restore",0.,0.);
        restored.restore_session(expanded,state,true);
        equal(restored.conv_state(),conv,"legacy tiled GDN prefix restore into graph storage",0.,0.);
        auto weight=data({channels,1,4},463,.3f),expanded_weight=weight.index_select(0,index).contiguous();
        auto bias=data({nv},464,.1f),a=data({nv},465,.1f),norm=data({width},466,.8f);
        auto workspace=::tyloi::cuda::zeros({1,nv,width+1},conv.options()),reference_workspace=workspace.clone();
        for(int step=0;step<5;++step) {
            auto qkv=data({1,1,channels},467+step,.3f).to(dtype);
            auto gate=data({1,1,nv*width},468+step,.2f).to(dtype);
            auto alpha=data({1,1,nv},469+step,.2f).to(dtype),beta=data({1,1,nv},470+step,.2f).to(dtype);
            const auto expected=gdn_decode_core_cuda(qkv.index_select(2,index).contiguous(),gate,alpha,beta,
                expanded,reference_state,expanded_weight,bias,a,norm,nv,nv,width,1e-6,1e-6,true,half,transpose,reference_workspace,true);
            const auto actual=gdn_decode_core_cuda(qkv,gate,alpha,beta,conv,state,weight,bias,a,norm,
                nk,nv,width,1e-6,1e-6,true,half,transpose,workspace,true,{},true);
            const auto bits=[](const Tensor& x,const Tensor& y) {
                const auto xc=x.cpu().contiguous(),yc=y.cpu().contiguous();
                if(xc.nbytes()!=yc.nbytes() || std::memcmp(xc.data_ptr(),yc.data_ptr(),xc.nbytes()))
                    throw std::runtime_error("compact tiled GDN differs from expanded reference");
            };
            bits(actual[0],expected[0]);bits(actual[2],expected[2]);
            bits(actual[1].index_select(2,index).contiguous(),expected[1]);
            if(actual[1].data_ptr()!=conv.data_ptr())conv.copy_(actual[1]);
            if(expected[1].data_ptr()!=expanded.data_ptr())expanded.copy_(expected[1]);
        }
    }
    std::cout<<"Compact tiled GDN matches expanded decode/state/conv over repeated steps PASS"<<std::endl;
}
namespace attention_ops=tyloi::cuda::attention_ops;
Tensor composed_gdn_output(const Tensor& attended,const Tensor& projection,const Tensor& weight,
    double eps,bool silu_gate,bool output_half) {
    const auto batch=attended.size(0),heads=attended.size(1),tokens=attended.size(2),width=attended.size(3);
    auto z=projection.reshape({batch,tokens,heads,width}).permute({0,2,1,3}).to(::tyloi::kFloat32);
    auto gate=::tyloi::cuda::sigmoid(z);if(silu_gate)gate=z*gate;
    auto normalized=attention_ops::rms_norm(attended,weight,eps)*gate;
    return normalized.permute({0,2,1,3}).reshape({batch,tokens,heads*width})
        .to(output_half?::tyloi::kFloat16: ::tyloi::kFloat32);
}
void gdn_output_case() {
    int cases=0;
    for(int width:{17,32,64,128,129,320})for(int tokens:{1,3,8,35})
        for(auto gate_dtype:{::tyloi::kFloat16,::tyloi::kFloat32})for(bool silu:{false,true})for(bool half:{false,true}) {
        const int batch=tokens==3?2:1,heads=48;
        auto attended=data({batch,heads,tokens,width},132,.17f).to(::tyloi::kFloat32);
        auto projection=data({batch,tokens,heads*width},133,88.f).to(gate_dtype);
        auto weight=data({width},134,1.3f).to(::tyloi::kFloat32);
        const double eps=half?1e-6:0.013456789123;
        auto output=gdn_rms_norm_gate_cuda(attended,projection,weight,eps,silu,half);
        equal(output,composed_gdn_output(attended,projection,weight,eps,silu,half),"GDN fused RMSNorm/gate/layout",half?1e-5f:2e-6f,half?1e-3f:2e-6f);
        if(output.scalar_type()!=(half?::tyloi::kFloat16: ::tyloi::kFloat32) || !output.is_contiguous())
            throw std::runtime_error("GDN fused output dtype/layout changed");
        ++cases;
    }
    for(int tokens:{1,3,8})for(auto dtype:{::tyloi::kFloat16,::tyloi::kFloat32}) {
        auto attended=data({1,48,tokens,128},141,.00013f).to(::tyloi::kFloat32);
        auto projection=data({1,tokens,48*128},142,14.f).to(dtype);
        auto weight=data({128},143,1.1f).to(::tyloi::kFloat32);
        Tensor output;DecodeWindow window(mfq_current_cuda_stream());
        window.capture([&]{output=gdn_rms_norm_gate_cuda(attended,projection,weight,1e-6,true,true);},[]{},[&]{output={};});
        for(int replay=0;replay<3;++replay) {
            attended.copy_(replay==1?::tyloi::cuda::zeros_like(attended):data(attended.sizes().vec(),144+replay,replay==2?.17f:.00013f).to(::tyloi::kFloat32));
            projection.copy_(data(projection.sizes().vec(),147+replay,88.f).to(dtype));
            window.run();equal(output,composed_gdn_output(attended,projection,weight,1e-6,true,true),
                "GDN changing-input fused output graph",1e-5f,1e-3f);++cases;
        }
    }
    std::cout<<"GDN fused output FP32 reference cases="<<cases<<" PASS\n";
}
void packed_convolution(bool focused=false) {
    for(int batch:{1,2})for(int tokens:{2,3,4,17,129,513})for(int width:{17,32,64,65,128,129,256})
    for(bool stable:{false,true})for(auto dtype:{::tyloi::kFloat16,::tyloi::kFloat32})for(auto gate_type:{::tyloi::kFloat16,::tyloi::kFloat32}) {
        if(focused && !(batch==2 && tokens==513 && (width==17 || width==129) && dtype==::tyloi::kFloat32 && gate_type==::tyloi::kFloat16))continue;
        const int nk=2,nv=6,taps=4,channels=(2*nk+nv)*width;
        auto previous=data({batch,taps-1,channels},471,.1f);
        auto projected=data({batch,tokens,channels+17},472,.2f).to(dtype).narrow(2,0,channels);
        auto weight=data({channels,1,taps},473,.3f),dt=data({nv},474,.1f),a=data({nv},475,.1f);
        auto alpha=data({batch,tokens,nv+7},476,.2f).to(gate_type).narrow(2,0,nv);
        auto beta=data({batch,tokens,nv+7},477,.2f).to(gate_type).narrow(2,0,nv);
        const auto expected=linear_conv_qkv_prefill_cuda(previous,projected.narrow(2,0,2*nk*width).contiguous(),
            projected.narrow(2,2*nk*width,nv*width).contiguous(),weight,::tyloi::cuda::empty({0},previous.options()),nk,nv,width,width,1e-6);
        const auto gates=linear_gate_beta_cuda(alpha.to(::tyloi::kFloat32).contiguous(),beta.to(::tyloi::kFloat32).contiguous(),dt,a,stable);
        const auto actual=linear_conv_qkv_gate_prefill_cuda(previous,projected,weight,alpha,beta,dt,a,nk,nv,width,1e-6,stable);
        for(int i=0;i<4;++i)equal(actual[i],expected[i],"packed prefill convolution/QK/state",2e-6,2e-5);
        for(int i=0;i<2;++i)equal(actual[i+4],gates[i],"packed prefill decay/beta",2e-6,2e-5);
        if(dtype==::tyloi::kFloat32) {
            auto product=projected.to(::tyloi::kFloat16);
            auto host=product.to(::tyloi::kCPU,::tyloi::kFloat32).contiguous();
            auto rows=::tyloi::cuda::empty({batch*tokens},::tyloi::TensorOptions{}.device(::tyloi::kCPU).dtype(::tyloi::kInt32));
            auto columns=::tyloi::cuda::empty({channels},rows.options());
            for(int r=0;r<batch*tokens;++r)rows.data_ptr<int32_t>()[r]=(r%7)-3;
            for(int c=0;c<channels;++c)columns.data_ptr<int32_t>()[c]=(c%9)-4;
            for(int r=0;r<batch*tokens;++r)for(int c=0;c<channels;++c)
                host.data_ptr<float>()[r*channels+c]=std::ldexp(host.data_ptr<float>()[r*channels+c],
                    rows.data_ptr<int32_t>()[r]+columns.data_ptr<int32_t>()[c]);
            const auto restored=linear_conv_qkv_gate_prefill_cuda(previous,host.to(::tyloi::kCUDA),weight,alpha,beta,dt,a,nk,nv,width,1e-6,stable);
            const auto scaled=linear_conv_qkv_gate_scaled_prefill_cuda(previous,product,rows.to(::tyloi::kCUDA),columns.to(::tyloi::kCUDA),
                weight,alpha,beta,dt,a,nk,nv,width,1e-6,stable);
            for(int i=0;i<6;++i)equal(scaled[i],restored[i],"scaled prefill restoration/conv/norm/gates/state",0,0);
        }
    }
    std::cout<<"Packed GDN prefill f16/f32 + strided QKV/gates PASS"<<std::endl;
}
void cold_state_case() {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::qwen4_exp;
    constexpr int hidden=64,nk=2,nv=6;
    for(int width:{32,64,128})for(int batch:{1,2})for(auto dtype:{::tyloi::kFloat16,::tyloi::kFloat32}) {
        const auto linear=[&](int in,int out,int salt) -> Linear {
            auto weight=data({out,in},salt,.03f).to(dtype);
            return [weight](CudaExecutionContext&,const DenseTensor& x) {
                return ::tyloi::cuda::matmul(x.to(weight.scalar_type()),weight.transpose(-1,-2));
            };
        };
        const auto options=::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
        const int channels=(2*nk+nv)*width;
        const GdnWeights weights{linear(hidden,channels,620),linear(hidden,nv*width,621),
            linear(hidden,nv,622),linear(hidden,nv,623),linear(nv*width,hidden,624),
            data({channels,4},625,.02f),::tyloi::cuda::zeros({nv},options),::tyloi::cuda::zeros({nv},options),::tyloi::cuda::ones({width},options)};
        Gdn cold(weights,nk,nv,width,4,1e-6,true),warm(weights,nk,nv,width,4,1e-6,true);
        CudaExecutionContext execution;
        auto input=data({batch,1,hidden},626,.2f).to(dtype);
        warm.forward_chunk(execution,input,true);warm.reset(true);
        equal(cold.forward_chunk(execution,input,true),warm.forward_chunk(execution,input,true),
            "cold and retained GDN first-token output differ",0,0);
        const auto a=cold.graph_state(),b=warm.graph_state();
        for(int i=0;i<2;++i)equal(*a[i],*b[i],"cold and retained GDN first-token state differs",0,0);
    }
    std::cout<<"GDN cold/retained first-token output and state: 12 exact cases PASS\n";
}
void recurrent_workspace_case() {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::qwen4_exp;
    constexpr int hidden=64,nk=1,nv=2,width=32,channels=(2*nk+nv)*width;
    CudaExecutionContext execution;
    const auto linear=[](int in,int out,int salt) -> Linear {
        auto weight=data({out,in},salt,.03f);
        return [weight](CudaExecutionContext&,const DenseTensor& x) {
            return ::tyloi::cuda::matmul(x.to(weight.scalar_type()),weight.transpose(-1,-2));
        };
    };
    const auto options=::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    const GdnWeights weights{linear(hidden,channels,610),linear(hidden,nv*width,611),
        linear(hidden,nv,612),linear(hidden,nv,613),linear(nv*width,hidden,614),
        data({channels,4},615,.02f),::tyloi::cuda::zeros({nv},options),::tyloi::cuda::zeros({nv},options),::tyloi::cuda::ones({width},options)};
    const auto context=default_context(mfq_current_cuda_device());
    const auto stream=mfq_current_cuda_stream();
    for(int tokens:{1,4,17})for(bool requested_storage:{false,true}) {
        Gdn actual(weights,nk,nv,width,4,1e-6,true),reference(weights,nk,nv,width,4,1e-6,true);
        if(requested_storage)actual.initialize_request_cache();
        const auto input=data({1,tokens,hidden},616,.2f);
        if(tokens==1) {
            reference.forward_chunk(execution,input,true);
            reference.reset(true);
        }
        const auto expected=reference.forward_chunk(execution,input,true);
        auto backing=::tyloi::cuda::empty({2<<20},options.dtype(::tyloi::kUInt8));
        context->begin_workspace_loan({{backing.data_ptr(),backing.nbytes()}},stream);
        {
            const auto output=actual.forward_chunk(execution,input,true);
            equal(output,expected,"borrowed GDN output changed",0,0);
        }
        if(context->workspace_live_bytes())throw std::runtime_error("GDN retained borrowed recurrent storage");
        context->end_workspace_loan();backing.fill_(0);
        const auto a=actual.graph_state(),b=reference.graph_state();
        equal(*a[0],*b[0],"returned workspace changed GDN convolution",0,0);
        equal(*a[1],*b[1],"returned workspace changed GDN recurrence",0,0);
        const auto next=data({1,1,hidden},617,.2f);
        equal(actual.forward_chunk(execution,next,true),reference.forward_chunk(execution,next,true),
            "GDN continuation after workspace return changed",0,0);
    }
    std::cout<<"GDN persistent state survives borrowed workspace return: 6 cases PASS\n";
}
int main(int argc,char** argv) {
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess || count==0)return 77;
    try {
        cold_state_case();
        recurrent_workspace_case();
        if(argc==2 && std::string(argv[1])=="--recurrent-workspace-check")return 0;
        const auto context=tyloi::cuda::default_context(mfq_current_cuda_device());
        const auto stream=mfq_current_cuda_stream();context->begin_graph_pool(stream);
        struct ReleasePool {
            std::shared_ptr<tyloi::cuda::Context> context;cudaStream_t stream;
            ~ReleasePool(){context->end_graph_pool(stream);}
        } pool{context,stream};
        if(argc==2 && std::string(argv[1])=="--packed-prefill-memcheck"){packed_convolution(true);return 0;}
        if(argc==2 && std::string(argv[1])=="--packed-prefill-check"){packed_convolution();return 0;}
        if(argc==2 && std::string(argv[1])=="--gdn-replay-check"){gdn_replay_checkpoint_case();return 0;}
        if(argc==2 && std::string(argv[1])=="--gdn-output-warp-check"){gdn_output_warp_case(false);return 0;}
        if(argc==2 && std::string(argv[1])=="--gdn-keyhead-check"){gdn_prefill_keyhead_case(false);return 0;}
        if(argc==2 && std::string(argv[1])=="--gdn-keyhead-focused-check"){gdn_prefill_keyhead_case(false,true);return 0;}
        if(argc==2 && std::string(argv[1])=="--gdn-output-warp-bench"){gdn_output_warp_case(true);return 0;}
        if(argc==2 && std::string(argv[1])=="--gdn-prepared-replay-check"){gdn_prepared_replay_default_case();return 0;}
        if(argc==2 && std::string(argv[1])=="--gdn-core-q8-check"){gdn_core_q8_case();return 0;}
        if(argc==3 && std::string(argv[1])=="--gdn-core-q8-bench"){gdn_core_q8_benchmark(std::stoi(argv[2]));return 0;}
        if(argc==3 && std::string(argv[1])=="--gdn-replay-batch-bench"){gdn_replay_batch_benchmark(std::stoi(argv[2]));return 0;}
        if(argc==3 && std::string(argv[1])=="--gdn-recorded-update-bench"){gdn_recorded_update_benchmark(std::stoi(argv[2]));return 0;}
        gdn_output_case();packed_convolution();gdn_core_q8_case();
        tiled_core_equivalence();
        fp32_convolution();
        gdn_prefill_keyhead_case(argc==2 && std::string(argv[1])=="--bench");
        if(argc==1) {gdn_prefill_staged_case(false);gdn_prefill_columns_case();}
        return 0;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
