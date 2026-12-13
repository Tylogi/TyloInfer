// Derived from prefill_keyhead.inc (Strata, MIT); keep its FP32 arithmetic.
// Four 32-row partial sums share a warp, eliminating per-token CTA barriers.
// Four padding floats per row group keep shared vector loads in separate banks.
// PTX f32x2 (SM100+) preserves separate IEEE FP32 lanes and rn rounding.
// https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-fma
__device__ __forceinline__ float2 gdn_prefill_update2(float decay,float2 state,float2 key,float delta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float2 result;
    asm("{ .reg .b64 d,s,k,b,p,r;\n"
        "mov.b64 d, {%2,%2}; mov.b64 s, {%3,%4}; mov.b64 k, {%5,%6}; mov.b64 b, {%7,%7};\n"
        "mul.rn.f32x2 p,k,b; fma.rn.f32x2 r,d,s,p; mov.b64 {%0,%1},r; }"
        : "=f"(result.x),"=f"(result.y)
        : "f"(decay),"f"(state.x),"f"(state.y),"f"(key.x),"f"(key.y),"f"(delta));
    return result;
#else
    return make_float2(fmaf(decay,state.x,key.x*delta),fmaf(decay,state.y,key.y*delta));
#endif
}

template<int Values,bool Transposed,bool Tiled,bool Prepared,bool FullHeads=false,int Columns=16>
__global__ __launch_bounds__(Columns*4) void gdn_prefill_warp_kernel(
    const float* __restrict__ q,const float* __restrict__ k,const float* __restrict__ v,
    const float* __restrict__ gate,const float* __restrict__ beta,const float* __restrict__ input_state,
    float* __restrict__ output,float* __restrict__ output_state,int Hq,int Hv,int T) {
    constexpr int D=128,CB=Columns,RG=4,RPG=D/RG,TB=16,NT=CB*RG;
    __shared__ __align__(16) float sq[2][TB][D+16],sk[2][TB][D+16],sv[2][TB][Values][CB];
    __shared__ float sg[2][TB][Values],sb[2][TB][Values];
    const int ratio=Hv/Hq,groups=(ratio+Values-1)/Values;
    const int group=blockIdx.x%groups,bh=blockIdx.x/groups,hq=bh%Hq,b=bh/Hq;
    const int tid=threadIdx.x,rg=(tid%32)/8,c=(tid/32)*8+tid%8,col=blockIdx.y*CB+c;
    int head[Values];float state[Values][RPG];
    #pragma unroll
    for(int j=0;j<Values;++j) {
        const int vi=group*Values+j;
        head[j]=(FullHeads || vi<ratio)?(Tiled?hq+vi*Hq:hq*ratio+vi):-1;
        #pragma unroll
        for(int r=0;r<RPG;++r) {
            const int row=rg*RPG+r;
            const auto index=std::size_t(b*Hv+head[j])*D*D+(Transposed?col*D+row:row*D+col);
            state[j][r]=(FullHeads || head[j]>=0) && input_state?input_state[index]:0.f;
        }
    }
    const auto stage=[&](int tile) {
        const int bb=tile&1,t0=tile*TB;
        for(int p=tid;p<TB*2*(D/4);p+=NT) {
            const int i=p/(2*(D/4)),w=p%(2*(D/4)),key=w/(D/4),row=w%(D/4)*4;
            if(t0+i<T)gdn_prefill_cp16(key?&sk[bb][i][row+(row/RPG)*4]:&sq[bb][i][row+(row/RPG)*4],
                (key?k:q)+(std::size_t(b*Hq+hq)*T+t0+i)*D+row);
        }
        for(int p=tid;p<TB*Values*(CB/4);p+=NT) {
            const int i=p/(Values*(CB/4)),j=p/(CB/4)%Values,cc=p%(CB/4)*4;
            if(t0+i<T && (FullHeads || head[j]>=0))gdn_prefill_cp16(&sv[bb][i][j][cc],
                v+(std::size_t(b*Hv+head[j])*T+t0+i)*D+blockIdx.y*CB+cc);
        }
        for(int p=tid;p<2*TB*Values;p+=NT) {
            const int is_beta=p/(TB*Values),i=p/Values%TB,j=p%Values;
            if(t0+i<T && (FullHeads || head[j]>=0))gdn_prefill_cp4(is_beta?&sb[bb][i][j]:&sg[bb][i][j],
                (is_beta?beta:gate)+std::size_t(b*Hv+head[j])*T+t0+i);
        }
    };
    const int tiles=(T+TB-1)/TB;
    if(tiles)stage(0);gdn_prefill_cp_commit();
    for(int tile=0;tile<tiles;++tile) {
        if(tile+1<tiles)stage(tile+1);
        gdn_prefill_cp_commit();gdn_prefill_cp_wait();__syncthreads();
        const int bb=tile&1,count=min(TB,T-tile*TB);
        // Seed the recurrence once per tile. Keep the following key used by
        // the lookahead dot in registers for the next state update.
        float key[RPG],following_kv[Values]={};
        #pragma unroll
        for(int r=0;r<RPG;r+=4) {
            const float4 value=*reinterpret_cast<const float4*>(&sk[bb][0][rg*(RPG+4)+r]);
            key[r]=value.x;key[r+1]=value.y;key[r+2]=value.z;key[r+3]=value.w;
        }
        #pragma unroll
        for(int r=0;r<RPG;++r)
            #pragma unroll
            for(int j=0;j<Values;++j)following_kv[j]=fmaf(state[j][r],key[r],following_kv[j]);
        #pragma unroll 8
        for(int i=0;i<TB;++i) {
            if(i>=count)break;
            float decay[Values],delta[Values],out[Values]={};
            #pragma unroll
            for(int j=0;j<Values;++j)decay[j]=(!FullHeads && head[j]<0)?0.f:Prepared?sg[bb][i][j]:expf(sg[bb][i][j]);
            #pragma unroll
            for(int j=0;j<Values;++j) {
                const float kv=following_kv[j];
                const float dot=__shfl_sync(0xffffffffu,kv,tid%8)+__shfl_sync(0xffffffffu,kv,8+tid%8)+__shfl_sync(0xffffffffu,kv,16+tid%8)+__shfl_sync(0xffffffffu,kv,24+tid%8);
                delta[j]=(!FullHeads && head[j]<0)?0.f:(sv[bb][i][j][c]-decay[j]*dot)*sb[bb][i][j];
            }
            // This token's output and the following token's state/key product
            // consume the same updated state. Interleave their independent FMA
            // chains while preserving each original 32-row accumulation order.
            #pragma unroll
            for(int j=0;j<Values;++j)following_kv[j]=0.f;
            #pragma unroll
            for(int r0=0;r0<RPG;r0+=4) {
                const float4 queries=*reinterpret_cast<const float4*>(&sq[bb][i][rg*(RPG+4)+r0]);
                const float query_values[4]={queries.x,queries.y,queries.z,queries.w};
                const float4 next_key=i+1<count ? *reinterpret_cast<const float4*>(&sk[bb][i+1][rg*(RPG+4)+r0]) : make_float4(0.f,0.f,0.f,0.f);
                const float next_values[4]={next_key.x,next_key.y,next_key.z,next_key.w};
                #pragma unroll
                for(int pair=0;pair<2;++pair) {
                    const int r=r0+pair*2;
                    #pragma unroll
                    for(int j=0;j<Values;++j) {
                        const auto value=gdn_prefill_update2(decay[j],make_float2(state[j][r],state[j][r+1]),
                            make_float2(key[r],key[r+1]),delta[j]);
                        state[j][r]=value.x;state[j][r+1]=value.y;
                    }
                    key[r]=next_values[pair*2];key[r+1]=next_values[pair*2+1];
                    #pragma unroll
                    for(int k=0;k<2;++k) {
                        const int ri=pair*2+k;
                        #pragma unroll
                        for(int j=0;j<Values;++j) {
                            out[j]=fmaf(state[j][r+k],query_values[ri],out[j]);
                            following_kv[j]=fmaf(state[j][r+k],next_values[ri],following_kv[j]);
                        }
                    }
                }
            }
            #pragma unroll
            for(int j=0;j<Values;++j) {
                const float result=__shfl_sync(0xffffffffu,out[j],tid%8)+__shfl_sync(0xffffffffu,out[j],8+tid%8)+__shfl_sync(0xffffffffu,out[j],16+tid%8)+__shfl_sync(0xffffffffu,out[j],24+tid%8);
                if(rg==j && (FullHeads || head[j]>=0))output[(std::size_t(b*Hv+head[j])*T+tile*TB+i)*D+col]=
                    result*(1.f/sqrtf(float(D)));
            }
        }
        // The next stage reuses this tile's buffer. All warps must finish
        // reading it before any warp submits the next cp.async writes.
        __syncthreads();
    }
    #pragma unroll
    for(int j=0;j<Values;++j)if(FullHeads || head[j]>=0) {
        #pragma unroll
        for(int r=0;r<RPG;++r) {
            const int row=rg*RPG+r;
            output_state[std::size_t(b*Hv+head[j])*D*D+(Transposed?col*D+row:row*D+col)]=state[j][r];
        }
    }
}
