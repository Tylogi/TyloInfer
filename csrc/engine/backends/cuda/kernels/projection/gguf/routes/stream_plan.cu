#include <cuda_runtime.h>
#include "stream_plan.cuh"
#include "../../../kernel_dispatch_trace.h"
#include "../../../system_ready.cuh"
#include <stdexcept>
namespace tyloi::cuda::gguf {
namespace {
__device__ __forceinline__ void wait_ready(const std::uint32_t* ready) {
    tyloi::cuda::detail::wait_system_ready(ready);
}
__device__ __forceinline__ std::int64_t stream_id(const StreamPlanSnapshot& plan, std::int64_t slot) {
    return plan.ids32 ? plan.ids32[slot] : plan.ids[slot];
}
template<bool ResidentBypass>
__global__ void snapshot_stream_plan_kernel(StreamPlanSnapshot p,ResidentStreamPlan resident) {
    __shared__ stream_plan_detail::Header header;
    if constexpr(ResidentBypass) {
        if(!threadIdx.x)wait_ready(resident.ready);
        __syncthreads();
        bool missing=(!resident.expert_ready && !resident.addresses) ||
            (p.addresses && !p.ids && !p.ids32) || (p.mapped_addresses && !p.addresses) ||
            (!p.ids && !p.ids32 && !resident.route_ids) || p.experts<=0 ||
            p.selected_slots<=0 || p.cpu_slots || p.device_slots || p.slots ||
            (p.cancelled && *reinterpret_cast<const volatile std::uint32_t*>(p.cancelled));
        if(!missing)for(auto slot=std::int64_t(threadIdx.x);slot<p.selected_slots;slot+=blockDim.x) {
            const auto expert=resident.route_ids?resident.route_ids[slot]:stream_id(p,slot);
            if(expert<0 || expert>=p.experts){missing=true;break;}
            if(resident.expert_ready) {
                missing |= !static_cast<const volatile std::uint8_t*>(resident.expert_ready)[expert];
            } else {
                const auto* addresses=reinterpret_cast<const volatile std::uint64_t*>(resident.addresses);
                for(int role=0;role<3;++role)if(!addresses[role*p.experts+expert])missing=true;
            }
        }
        if(!__syncthreads_or(missing)) {
            // All three projections are already owned by the resident pass.
            // Publish an empty streamed pass without reading a CPU packet
            // which may still describe the preceding replay.
            if(!threadIdx.x) {
                auto* output=static_cast<std::uint64_t*>(p.snapshot);
                for(int word=0;word<4;++word)output[word]=0;
                if(p.device_groups)p.device_groups[0].count=0;
            }
            if(p.addresses)for(auto slot=std::int64_t(threadIdx.x);slot<p.selected_slots;slot+=blockDim.x) {
                const auto expert=stream_id(p,slot);bool first=expert>=0 && expert<p.experts;
                for(std::int64_t previous=0;first && previous<slot;++previous)first=stream_id(p,previous)!=expert;
                if(first)for(int role=0;role<p.address_tables;++role)p.addresses[role*p.experts+expert]=0;
            }
            __syncthreads();
            if(!threadIdx.x) {
                __threadfence_system();
                if(resident.gate_up_done)*reinterpret_cast<volatile std::uint32_t*>(resident.gate_up_done)=1;
                if(resident.down_done)*reinterpret_cast<volatile std::uint32_t*>(resident.down_done)=1;
                __threadfence_system();
            }
            return;
        }
    }
    if(!threadIdx.x) {
        wait_ready(p.ready);
        const bool cancelled=p.ready && *reinterpret_cast<const volatile std::uint32_t*>(p.ready)!=1;
        stream_plan_detail::read_header(p,header,cancelled);
    }
    __syncthreads();
    // Pointer consumers share the copy packet's cancellation status.
    if(threadIdx.x>=32 && p.mapped_addresses) {
        for(auto slot=std::int64_t(threadIdx.x-32);slot<p.selected_slots;slot+=blockDim.x-32) {
            const auto expert=stream_id(p,slot);bool first=expert>=0 && expert<p.experts;
            for(std::int64_t i=0;first && i<slot;++i)first=stream_id(p,i)!=expert;
            if(first)for(int role=0;role<p.address_tables;++role)
                p.addresses[role*p.experts+expert]=header.abort?0:p.mapped_addresses[role*p.experts+expert];
        }
    }
    stream_plan_detail::copy_payload(p,header);
}
}
void snapshot_stream_plan(const StreamPlanSnapshot& p,cudaStream_t stream) {
    snapshot_stream_plan_kernel<false><<<1,256,0,stream>>>(p,{});
    const auto status=cudaGetLastError();if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
    if(dispatch_trace::enabled())dispatch_trace::record(stream,"gguf_stream_plan_snapshot",
        reinterpret_cast<const void*>(snapshot_stream_plan_kernel<false>),"wait_and_metadata=1 address_snapshot="+
        std::to_string(p.mapped_addresses!=nullptr)+" launches=1");
}
void snapshot_stream_plan(const StreamPlanSnapshot& p,const ResidentStreamPlan& resident,cudaStream_t stream) {
    snapshot_stream_plan_kernel<true><<<1,256,0,stream>>>(p,resident);
    const auto status=cudaGetLastError();if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
    if(dispatch_trace::enabled())dispatch_trace::record(stream,"gguf_stream_plan_snapshot",
        reinterpret_cast<const void*>(snapshot_stream_plan_kernel<true>),"resident_only_bypass=1 wait_on_miss=1 address_tables="+
        std::to_string(p.mapped_addresses?p.address_tables:0)+" launches=1");
}
}
