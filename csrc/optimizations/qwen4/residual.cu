#include "dependent.cuh"
#include "residual.h"
#include "engine/weights/encoding/gguf_quant.h"
#include "ggml-cuda/common.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/decode.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/dot/dot.cuh"
#include "engine/backends/cuda/kernels/warp_sums.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/quantize.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/residual/residual_prepare.cuh"
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"
#include <climits>
#include <stdexcept>

namespace tyloi::optimizations::qwen4 {
bool residual_prepare_input_cuda(const float* residual,const void* branch,bool half_branch,
        const void* injection,bool half_injection,const float* norm,
        std::int64_t tokens,std::int64_t hidden,std::int64_t streams,float eps,
        float* updated,float* normalized,void* native_q8,cudaStream_t stream) {
    tyloi::cuda::gguf::residual_detail::launch_residual_input<true>(residual,branch,half_branch,
        injection,half_injection,norm,tokens,hidden,streams,eps,updated,normalized,native_q8,stream,dependent_enabled());
    return true;
}
namespace {
// Singleton HC: preload only immutable Up fragments before waiting for Down.
// The four fragment sums, eight-lane tree and ordered stream mix are unchanged.
template<bool Injection>
__global__ void activate_mix_q8_prefetched(const unsigned char* packed,std::uint64_t stride, const float* down, const float* injection,const float* normalized,float* output,float* gate){
    constexpr int Warps=8;
    using F=tyloi::cuda::gguf::PreparedDot<GGML_TYPE_Q8_0>;
    cuda::dependent_release();
    const int lane=threadIdx.x, local=lane%8, sid=lane/8, row=blockIdx.x*Warps+threadIdx.y, tid=threadIdx.y*32+lane;
    const auto* w=packed+size_t(sid*2048+row)*stride;
    typename F::Weight weights[4];
    #pragma unroll
    for(int p=0;p<4;++p){int i=local+p*8;weights[p]=F::load(w,i/4,2*(i%4));}
    cuda::dependent_wait();
    __shared__ block_q8_1 input[8];
    for(int i=tid;i<256;i+=32*Warps){float v=__fdiv_rn(down[i],4.f);tyloi::cuda::gguf::store_q8<true,false>(__fmul_rn(v,1.f/(1.f+expf(-v))),i,input);}
    if constexpr(Injection)if(blockIdx.x==0 && tid<4){float v=__fdiv_rn(injection[tid],4.f);gate[tid]=__fmul_rn(2.f,1.f/(1.f+expf(-v)));}
    __syncthreads();
    float partial[4];
    #pragma unroll
    for(int p=0;p<4;++p)partial[p]=0.f+F::apply(weights[p],input+(local+p*8)/4);
    float values[1]{(partial[0]+partial[2])+(partial[1]+partial[3])};
    float sum=cuda::warp_sums::reduce<1,8>(values,local),value=0;
    if(local==0)value=__fmul_rn(1.f/(1.f+expf(-sum)),normalized[sid*2048+row]);
    float mixed=0;
    #pragma unroll
    for(int s=0;s<4;++s){float v=__shfl_sync(0xffffffffu,value,s*8);if(lane==0)mixed=__fadd_rn(mixed,v);}
    if(lane==0)output[row]=mixed/4;
}

template<int M, int Streams, int Warps = 4, class Value = float, bool Whole = (M > 4)>
__device__ __forceinline__ void mix_q8_body(const std::uint8_t* packed, std::uint64_t stride,
        int hidden, int rank, const block_q8_1* input, const Value* normalized, Value* output) {
    using F = std::conditional_t<Whole, tyloi::cuda::gguf::WholeQ8Prepared,
        tyloi::cuda::gguf::PreparedDot<GGML_TYPE_Q8_0>>;
    constexpr int Lanes = 32 / Streams;
    constexpr int Capacity = tyloi::cuda::warp_sums::capacity(M);
    const int row = int(blockIdx.x) * Warps + int(threadIdx.y);
    if (row >= hidden) return;
    const int lane = int(threadIdx.x), local = lane % Lanes, sid = lane / Lanes;
    const auto* weight = packed + (std::int64_t(sid) * hidden + row) * stride;
    float partial[Streams][M]{};
    // Retain the original fragment grouping while making independent stream
    // projections visible to the compiler throughout the dot-product loop.
    #pragma unroll
    for (int p = 0; p < Streams; ++p) {
        for (int i = local + p * Lanes; i < rank / F::qk * F::parts; i += 32) {
            const int block = i / F::parts, part = F::step * (i % F::parts);
            const auto decoded = F::load(weight, block, part);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const auto* activation = input + m * (rank / 32) + block;
                if constexpr (Whole)
                    partial[p][m] += F::apply_activation(decoded, F::load_activation(activation, 0));
                else partial[p][m] += F::apply(decoded, activation);
            }
        }
    }
    float values[Capacity]{};
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        if constexpr (Streams == 1) values[m] = partial[0][m];
        if constexpr (Streams == 2) values[m] = partial[0][m] + partial[1][m];
        if constexpr (Streams == 4)
            values[m] = (partial[0][m] + partial[2][m]) + (partial[1][m] + partial[3][m]);
    }
    const float sum = tyloi::cuda::warp_sums::reduce<Capacity, Lanes>(values, local);
    const int token = tyloi::cuda::warp_sums::index<Capacity, Lanes>(local);
    const int owner = tyloi::cuda::warp_sums::owner<Capacity, Lanes>(token);
    float value = 0;
    if (local == owner && token < M) {
        const auto at = std::int64_t(token) * hidden * Streams + sid * hidden + row;
        const Value projected = Value(sum);
        const Value gate = Value(1.f / (1.f + expf(-float(projected))));
        value = float(Value(__fmul_rn(float(gate), float(normalized[at]))));
    }
    float mixed = 0;
    #pragma unroll
    for (int s = 0; s < Streams; ++s) {
        const float contribution = __shfl_sync(0xffffffffu, value, s * Lanes + owner);
        if (lane == owner && token < M) mixed = __fadd_rn(mixed, contribution);
    }
    if (lane == owner && token < M) output[std::int64_t(token) * hidden + row] = Value(mixed / Streams);
}
template<int M,int Streams,int Warps=8>
__global__ void activate_mix_q8_half(const std::uint8_t* packed,std::uint64_t stride,int hidden,int rank,
        const __half* down,const __half* injection,const __half* normalized,__half* output,__half* gate) {
    cuda::dependent_release();
    cuda::dependent_wait();
    extern __shared__ unsigned char shared[];
    auto* input=reinterpret_cast<block_q8_1*>(shared);
    const int thread=int(threadIdx.y)*32+int(threadIdx.x);
    for(int i=thread;i<M*rank;i+=32*Warps) {
        const __half value=__half(__fdiv_rn(float(down[i]),float(Streams)));
        const __half sigmoid=__half(1.f/(1.f+expf(-float(value))));
        const __half activated=__half(__fmul_rn(float(value),float(sigmoid)));
        tyloi::cuda::gguf::store_q8<true,false>(float(activated),i,input);
    }
    if(blockIdx.x==0)for(int i=thread;i<M*Streams;i+=32*Warps) {
        const __half value=__half(__fdiv_rn(float(injection[i]),float(Streams)));
        const __half sigmoid=__half(1.f/(1.f+expf(-float(value))));
        gate[i]=__half(__fmul_rn(2.f,float(sigmoid)));
    }
    __syncthreads();
    // The half path replaces a dense projection. Match its switch from
    // fragment sums to complete Q8 dots before rounding the sigmoid input.
    using Dot=tyloi::cuda::gguf::PreparedDot<GGML_TYPE_Q8_0>;
    if(M>4 || (M>1 && rank/Dot::qk*Dot::parts>=64))
        mix_q8_body<M,Streams,Warps,__half,true>(packed,stride,hidden,rank,input,normalized,output);
    else
        mix_q8_body<M,Streams,Warps,__half,false>(packed,stride,hidden,rank,input,normalized,output);
}
template<int M, int Streams>
__global__ void mix_q8(const std::uint8_t* packed,std::uint64_t stride,int hidden,int rank,
        const block_q8_1* input,const float* normalized,float* output) {
    cuda::dependent_release();
    cuda::dependent_wait();
    mix_q8_body<M,Streams,2>(packed,stride,hidden,rank,input,normalized,output);
}
template<int M,int Streams,int Warps=8,bool Injection=true>
__global__ void activate_mix_q8(const std::uint8_t* packed,std::uint64_t stride,int hidden,int rank,
        const float* down,const float* injection,const float* normalized,float* output,float* gate) {
    cuda::dependent_release();
    cuda::dependent_wait();
    extern __shared__ unsigned char shared[];
    auto* input=reinterpret_cast<block_q8_1*>(shared);
    const int thread=int(threadIdx.y)*32+int(threadIdx.x);
    for(int i=thread;i<M*rank;i+=32*Warps) {
        const float value=__fdiv_rn(down[i],float(Streams));
        tyloi::cuda::gguf::store_q8<true,false>(__fmul_rn(value,1.f/(1.f+expf(-value))),i,input);
    }
    if constexpr(Injection)if(blockIdx.x==0)for(int i=thread;i<M*Streams;i+=32*Warps) {
        const float value=__fdiv_rn(injection[i],float(Streams));
        gate[i]=__fmul_rn(2.f,1.f/(1.f+expf(-value)));
    }
    __syncthreads();
    mix_q8_body<M,Streams,Warps>(packed,stride,hidden,rank,input,normalized,output);
}
}

bool residual_mix_q8_cuda(const void* weight, std::uint64_t stride, int hidden, int rank,
        int streams, int tokens, const void* activation, const float* normalized,
        float* output, cudaStream_t stream) {
    if (hidden < 1 || rank < 32 || rank % 32 || tokens < 1 || tokens > 8 || rank > INT_MAX / tokens ||
        // Wider windows use the generic whole-block dot's single-warp reduction.
        (tokens > 4 && rank / 32 >= 64) ||
        (streams != 1 && streams != 2 && streams != 4) ||
        stride < std::uint64_t(rank / 32) * sizeof(block_q8_0)) return false;
    const auto launch = [&]<int M, int Streams>() {
        const auto kernel = mix_q8<M, Streams>;
        launch_dependent(kernel,unsigned((hidden - 1) / 2 + 1), dim3(32, 2), 0, stream,
            static_cast<const std::uint8_t*>(weight), stride, hidden, rank,
            static_cast<const block_q8_1*>(activation), normalized, output);
        if (tyloi::cuda::dispatch_trace::enabled()) tyloi::cuda::dispatch_trace::record(stream,
            "qwen4_package_gr_mix", reinterpret_cast<const void*>(kernel),
            "M=" + std::to_string(M) + " streams=" + std::to_string(Streams) + " rank=" + std::to_string(rank));
    };
    const auto dispatch = [&]<int M>() {
        if (streams == 1) launch.template operator()<M, 1>();
        else if (streams == 2) launch.template operator()<M, 2>();
        else launch.template operator()<M, 4>();
    };
    if (tokens == 1) dispatch.template operator()<1>();
    else if (tokens == 2) dispatch.template operator()<2>();
    else if (tokens == 3) dispatch.template operator()<3>();
    else if (tokens == 4) dispatch.template operator()<4>();
    else if (tokens == 5) dispatch.template operator()<5>();
    else if (tokens == 6) dispatch.template operator()<6>();
    else if (tokens == 7) dispatch.template operator()<7>();
    else dispatch.template operator()<8>();
    return true;
}
}

namespace tyloi::optimizations::qwen4 {
bool residual_activate_mix_q8_half_cuda(const void* weight,std::uint64_t stride,int hidden,int rank,
        int streams,int tokens,const void* down,const void* injection,const void* normalized,
        void* output,void* gate,cudaStream_t stream) {
    if(hidden<1 || rank<32 || rank%32 || tokens<1 || tokens>8 || rank>INT_MAX/tokens ||
        (tokens>1 && rank/32>=64) ||
        (streams!=1 && streams!=2 && streams!=4) || stride<std::uint64_t(rank/32)*sizeof(block_q8_0))return false;
    const auto bytes=std::uint64_t(tokens)*(rank/32)*sizeof(block_q8_1);
    const auto launch=[&]<int M,int Streams>() {
        const auto kernel=activate_mix_q8_half<M,Streams>;
        cudaFuncAttributes attributes{};
        const auto status=cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(kernel));
        if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
        if(bytes>std::size_t(attributes.maxDynamicSharedSizeBytes))return false;
        launch_dependent(kernel,unsigned((hidden-1)/8+1),dim3(32,8),std::size_t(bytes),stream,
            static_cast<const std::uint8_t*>(weight),stride,hidden,rank,
            static_cast<const __half*>(down),static_cast<const __half*>(injection),static_cast<const __half*>(normalized),
            static_cast<__half*>(output),static_cast<__half*>(gate));
        if(cuda::dispatch_trace::enabled())cuda::dispatch_trace::record(stream,"qwen4_package_gr_half_mix",
            reinterpret_cast<const void*>(kernel),"M="+std::to_string(M)+" streams="+std::to_string(Streams));
        return true;
    };
    const auto dispatch=[&]<int M>() {
        if(streams==1)return launch.template operator()<M,1>();
        if(streams==2)return launch.template operator()<M,2>();
        return launch.template operator()<M,4>();
    };
    if(tokens==1)return dispatch.template operator()<1>();
    if(tokens==2)return dispatch.template operator()<2>();
    if(tokens==3)return dispatch.template operator()<3>();
    if(tokens==4)return dispatch.template operator()<4>();
    if(tokens==5)return dispatch.template operator()<5>();
    if(tokens==6)return dispatch.template operator()<6>();
    if(tokens==7)return dispatch.template operator()<7>();
    return dispatch.template operator()<8>();
}
template<bool Injection>
bool launch_activate_mix_q8(const void* weight,std::uint64_t stride,int hidden,int rank,
        int streams,int tokens,const float* down,const float* injection,const float* normalized,
        float* output,float* gate,cudaStream_t stream) {
    if(hidden<1 || rank<32 || rank%32 || tokens<1 || tokens>8 || rank>INT_MAX/tokens ||
        (tokens>4 && rank/32>=64) ||
        (streams!=1 && streams!=2 && streams!=4) || stride<std::uint64_t(rank/32)*sizeof(block_q8_0))return false;
    if(tokens==1 && hidden==2048 && rank==256 && streams==4) {
        const auto kernel=activate_mix_q8_prefetched<Injection>;
        launch_dependent(kernel,256,dim3(32,8),0,stream,
            static_cast<const unsigned char*>(weight),stride,down,injection,normalized,output,gate);
        if(tyloi::cuda::dispatch_trace::enabled())tyloi::cuda::dispatch_trace::record(stream,
            "qwen4_package_gr_mix_prefetched",reinterpret_cast<const void*>(kernel),
            "M=1 hidden=2048 rank=256 streams=4");
        return true;
    }
    const auto bytes=std::uint64_t(tokens)*(rank/32)*sizeof(block_q8_1);
    const auto launch=[&]<int M,int Streams>() {
        const auto kernel=activate_mix_q8<M,Streams,8,Injection>;
        cudaFuncAttributes attributes{};
        const auto status=cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(kernel));
        if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
        if(bytes>std::size_t(attributes.maxDynamicSharedSizeBytes))return false;
        launch_dependent(kernel,unsigned((hidden-1)/8+1),dim3(32,8),std::size_t(bytes),stream,
            static_cast<const std::uint8_t*>(weight),stride,hidden,rank,down,injection,normalized,output,gate);
        if(tyloi::cuda::dispatch_trace::enabled())tyloi::cuda::dispatch_trace::record(stream,
            "qwen4_package_gr_activate_mix",reinterpret_cast<const void*>(kernel),
            "M="+std::to_string(M)+" streams="+std::to_string(Streams)+" rank="+std::to_string(rank));
        return true;
    };
    const auto dispatch=[&]<int M>() {
        if(streams==1)return launch.template operator()<M,1>();
        if(streams==2)return launch.template operator()<M,2>();
        return launch.template operator()<M,4>();
    };
    if(tokens==1)return dispatch.template operator()<1>();
    if(tokens==2)return dispatch.template operator()<2>();
    if(tokens==3)return dispatch.template operator()<3>();
    if(tokens==4)return dispatch.template operator()<4>();
    if(tokens==5)return dispatch.template operator()<5>();
    if(tokens==6)return dispatch.template operator()<6>();
    if(tokens==7)return dispatch.template operator()<7>();
    return dispatch.template operator()<8>();
}
bool residual_activate_mix_q8_cuda(const void* weight,std::uint64_t stride,int hidden,int rank,
        int streams,int tokens,const float* down,const float* injection,const float* normalized,
        float* output,float* gate,cudaStream_t stream) {
    return launch_activate_mix_q8<true>(weight,stride,hidden,rank,streams,tokens,
        down,injection,normalized,output,gate,stream);
}
bool residual_finalize_q8_cuda(const void* weight,std::uint64_t stride,int hidden,int rank,
        int streams,int tokens,const float* down,const float* normalized,float* output,cudaStream_t stream) {
    return launch_activate_mix_q8<false>(weight,stride,hidden,rank,streams,tokens,
        down,nullptr,normalized,output,nullptr,stream);
}
}
