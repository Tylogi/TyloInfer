#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"
#include "engine/backends/cuda/kernels/system_ready.cuh"
#include "engine/backends/cuda/kernels/shared_storage.cuh"
#include <cuda_fp16.h>
#include <cstdlib>
#include <algorithm>
#include <stdexcept>

namespace tyloi::cuda {
namespace {
__device__ void publish_host_flag(std::uint32_t* flag) {
    // Aligned stores also work on mapped host memory without native PCIe
    // atomics. A read-modify-write exchange requires that extra capability.
    detail::store_system_release(flag,1u);
}
__global__ void export_routes(const __half* input, const std::int32_t* routes,
        float* host_input, std::int32_t* host_routes, std::uint32_t* ready,
        int input_count, int route_count) {
    const auto total = static_cast<long long>(input_count) + route_count;
    for (auto item = static_cast<long long>(threadIdx.x); item < total; item += blockDim.x) {
        if (item < input_count) host_input[item] = __half2float(input[item]);
        else host_routes[item - input_count] = routes[item - input_count];
    }
    // The block barrier orders every producer before lane zero's system
    // release store, which publishes the payload to the host.
    __syncthreads();
    if (!threadIdx.x) publish_host_flag(ready);
}
template<bool Timed=false>
__global__ void await_host(const std::uint32_t* ready,std::uint64_t* waited_until=nullptr) {
    auto* observed = reinterpret_cast<const volatile std::uint32_t*>(ready);
    if constexpr(Timed) {
        const bool pending=!*observed;
        unsigned long long now=0;
        if(pending)asm volatile("mov.u64 %0, %%globaltimer;":"=l"(now));
        *reinterpret_cast<volatile std::uint64_t*>(waited_until)=now;
        __threadfence_system();
        if(!pending)return;
    }
    detail::wait_system_ready(ready);
    if constexpr(Timed) {
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;":"=l"(now));
        *reinterpret_cast<volatile std::uint64_t*>(waited_until)=now;
        __threadfence_system();
    }
}
__global__ void snapshot_payload(const std::uint32_t* ready, const std::uint64_t* source,
        std::uint64_t* destination, std::size_t words) {
    __shared__ bool published;
    if (!threadIdx.x) {
        detail::wait_system_ready(ready);
        published = detail::load_system_acquire(ready) == 1;
    }
    __syncthreads();
    for (std::size_t word = threadIdx.x; word < words; word += blockDim.x)
        destination[word] = published ? source[word] : 0;
}
__global__ void notify_host(std::uint32_t* ready) {
    publish_host_flag(ready);
}
__global__ void await_plan(const std::uint32_t* ready,const std::int32_t* host_kind,
        std::int32_t* device_kind,int experts,const std::uint32_t* host_abort,std::uint32_t* device_abort) {
    if(!threadIdx.x) {
        detail::wait_system_ready(ready);
        *device_abort=*reinterpret_cast<const volatile std::uint32_t*>(host_abort);
    }
    __syncthreads();
    for(int expert=threadIdx.x;expert<experts;expert+=blockDim.x)
        device_kind[expert]=reinterpret_cast<const volatile std::int32_t*>(host_kind)[expert];
}
__global__ void select_expert_slots(const std::uint64_t* pointers,int maps,int experts,
        const std::int32_t* kinds,const std::uint32_t* cancelled) {
    const auto count=static_cast<long long>(maps)*experts;
    for(auto index=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;index<count;
            index+=static_cast<long long>(blockDim.x)*gridDim.x) {
        const int expert=static_cast<int>(index%experts);
        const auto* p=pointers+(index/experts)*6;
        const auto* resident=reinterpret_cast<const std::int32_t*>(p[0]);
        const auto* owner=reinterpret_cast<const std::int32_t*>(p[1]);
        const auto* staged=reinterpret_cast<const std::int32_t*>(p[2]);
        auto* resident_output=reinterpret_cast<std::int32_t*>(p[3]);
        auto* staged_output=reinterpret_cast<std::int32_t*>(p[4]);
        auto* retained_output=reinterpret_cast<std::int32_t*>(p[5]);
        const auto aborted = *cancelled;
        const auto kind = kinds[expert];
        resident_output[expert] = !aborted && kind == 1 ? resident[expert] : -1;
        staged_output[expert] = !aborted && kind == 2 && owner[expert] >= 0 && resident[expert] < 0 ? staged[expert] : -1;
        retained_output[expert] = !aborted && kind == 2 ? resident[expert] : -1;
    }
}
__global__ void select_nvq_pool(const std::uint64_t* pointers, int pool_count, int experts,
        std::int32_t* pool_output, std::int32_t* slot_output) {
    const int expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert >= experts) return;
    pool_output[expert] = slot_output[expert] = -1;
    for (int pool = 0; pool < pool_count; ++pool) {
        const auto slot = reinterpret_cast<const std::int32_t*>(pointers[pool])[expert];
        if (slot < 0) continue;
        pool_output[expert] = pool;
        slot_output[expert] = slot;
    }
}
__global__ void classify_resident(const std::uint64_t* pointers,int gate_maps,int up_maps,int down_maps,
        int experts,std::int32_t* kinds,std::uint32_t* cancelled) {
    const int expert=blockIdx.x*blockDim.x+threadIdx.x;
    if(!expert)*cancelled=0;
    if(expert>=experts)return;
    const int counts[3]={gate_maps,up_maps,down_maps};
    bool complete=true;
    int offset=0;
    for(int projection=0;projection<3;++projection) {
        bool resident=false;
        for(int map=offset;map<offset+counts[projection];++map) {
            const auto* slots=reinterpret_cast<const std::int32_t*>(pointers[map*6]);
            resident=resident || slots[expert]>=0;
        }
        complete=complete && resident;
        offset+=counts[projection];
    }
    kinds[expert]=complete?1:0;
}
__device__ __forceinline__ void scatter_wire_body(const std::uint8_t* wire,const std::uint32_t* cancelled,int phase) {
    if(*reinterpret_cast<const volatile std::uint32_t*>(cancelled))return;
    const auto* header=reinterpret_cast<const std::uint64_t*>(wire);
    const auto count=header[0];if(!count)return;
    const auto* descriptors=header+4;
    const auto stride=static_cast<std::uint64_t>(blockDim.x)*gridDim.x*16;
    const auto begin=phase==2?header[3]:header[1];
    const auto end=phase==1?header[3]:header[2];
    for(auto offset=begin+(static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x)*16;
            offset<end;offset+=stride) {
        std::uint64_t low=0,high=count;
        while(low<high) {
            const auto middle=(low+high)/2;
            if(descriptors[middle*3+1]<=offset)low=middle+1;else high=middle;
        }
        if(!low)continue;
        const auto* copy=descriptors+(low-1)*3;
        const auto within=offset-copy[1];const auto bytes=copy[2];if(within>=bytes)continue;
        auto* output=reinterpret_cast<std::uint8_t*>(copy[0])+within;
        const auto address=reinterpret_cast<std::uint64_t>(output);
        if(bytes-within>=16 && (reinterpret_cast<std::uint64_t>(wire+offset)&15)==0 && (address&3)==0) {
            const auto value=*reinterpret_cast<const uint4*>(wire+offset);
            if((address&15)==0)*reinterpret_cast<uint4*>(output)=value;
            else if((address&7)==0) {
                auto* words=reinterpret_cast<uint2*>(output);words[0]=make_uint2(value.x,value.y);words[1]=make_uint2(value.z,value.w);
            } else {
                auto* words=reinterpret_cast<uint32_t*>(output);words[0]=value.x;words[1]=value.y;words[2]=value.z;words[3]=value.w;
            }
        } else for(std::uint64_t byte=0;byte<16 && within+byte<bytes;++byte)output[byte]=wire[offset+byte];
    }
}
template<bool AwaitPublication>
__global__ void snapshot_mapped(const uint64_t* source,const uint32_t* signal,
        uint64_t* destination,uint64_t capacity) {
    __shared__ uint64_t count;
    __shared__ uint32_t abort;
    if(!threadIdx.x) {
        if constexpr(AwaitPublication) {
            detail::wait_system_ready(signal);
            abort=detail::load_system_acquire(signal)!=1;
        } else abort=*reinterpret_cast<const volatile uint32_t*>(signal)!=0;
        count=source[0];
        const bool empty_packet=count==~uint64_t(0);
        if(empty_packet)count=0;
        abort=abort || count>capacity;
        destination[0]=abort?0:count;
        destination[1]=source[1];destination[2]=abort?1u:empty_packet?2u:0u;destination[3]=!abort && empty_packet;
    }
    __syncthreads();
    if(abort)return;
    for(uint64_t word=threadIdx.x;word<count*4;word+=blockDim.x)
        destination[4+word]=source[4+word];
}
template<int Phase=-1>
__global__ void copy_mapped(const uint64_t* header,const uint32_t* cancelled) {
    // Host control reads cost a PCIe transaction. Share one snapshot per block
    // instead of issuing a volatile mapped read from every copy thread.
    __shared__ uint32_t abort;
    __shared__ uint64_t count,total,split;
    if(!threadIdx.x) {
        abort=*reinterpret_cast<const volatile uint32_t*>(cancelled);
        count=header[0];total=header[1];
        if constexpr(Phase>=0){split=min(header[3],total);if constexpr(Phase==0)total=split;}
    }
    __syncthreads();
    if(abort || !count)return;
    const auto* fields=reinterpret_cast<const MoeMappedCopyDescriptor*>(header+4);
    const auto stride=uint64_t(blockDim.x)*gridDim.x*16;
    const auto phase_begin=Phase==1?split:0;
    // Keep the descriptor-aligned copy grid when a split falls inside a
    // vector. The first vector masks its already-copied Gate/Up bytes.
    const auto grid_begin=phase_begin&~uint64_t(15);
    // Only the Gate/Up phase starts at a split; the other phases copy every byte.
    const auto active=[&](uint64_t at){return Phase==1?at>=split:true;};
    for(auto offset=grid_begin+(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)*16;offset<total;offset+=stride) {
        uint64_t low=0,high=count;
        while(low<high) {
            const auto middle=(low+high)/2;
            if(fields[middle].offset<=offset)low=middle+1;else high=middle;
        }
        if(!low)continue;
        const auto& field=fields[low-1];const auto within=offset-field.offset;
        if(within>=field.bytes)continue;
        auto* output=reinterpret_cast<uint8_t*>(field.destination)+within;
        const auto* input=reinterpret_cast<const uint8_t*>(field.source)+within;
        const auto address=reinterpret_cast<uint64_t>(output);
        if(active(offset) && field.bytes-within>=16 && total-offset>=16 && (reinterpret_cast<uint64_t>(input)&15)==0 && (address&3)==0) {
            const auto value=*reinterpret_cast<const uint4*>(input);
            if((address&15)==0)*reinterpret_cast<uint4*>(output)=value;
            else if((address&7)==0) {
                auto* words=reinterpret_cast<uint2*>(output);
                words[0]=make_uint2(value.x,value.y);words[1]=make_uint2(value.z,value.w);
            } else {
                auto* words=reinterpret_cast<uint32_t*>(output);
                words[0]=value.x;words[1]=value.y;words[2]=value.z;words[3]=value.w;
            }
        } else for(uint64_t byte=0;byte<16 && within+byte<field.bytes && offset+byte<total;++byte)
            if(active(offset+byte))output[byte]=input[byte];
    }
}
__global__ void await_plan_snapshot(const uint32_t* ready,const uint32_t* host_abort,uint32_t* device_abort,
        const uint64_t* table,uint64_t* snapshot,uint64_t capacity,
        const uint64_t* host_descriptors,uint64_t* device_descriptors,uint64_t descriptor_capacity) {
    __shared__ uint64_t count;
    __shared__ uint64_t descriptor_words;
    __shared__ uint32_t abort;
    if(!threadIdx.x) {
        while(!detail::load_system_acquire(ready) &&
                !detail::load_system_acquire(host_abort))detail::system_wait_pause();
        abort=*reinterpret_cast<const volatile uint32_t*>(host_abort);
        count=abort?0:table[0];
        const bool empty_packet=count==~uint64_t(0);
        if(empty_packet)count=0;
        abort|=count>capacity;
        descriptor_words=abort || !host_descriptors?0:table[2];
        abort|=descriptor_words>descriptor_capacity;
        *device_abort=abort;snapshot[0]=abort?0:count;snapshot[1]=abort?0:table[1];
        snapshot[2]=abort?1u:empty_packet?2u:0u;snapshot[3]=!abort && empty_packet;
    }
    __syncthreads();if(abort)return;
    for(uint64_t word=threadIdx.x;word<count*4;word+=blockDim.x)snapshot[4+word]=table[4+word];
    // This wait follows GU arithmetic and hidden quantization. Replacing the
    // views here cannot race their reads, and Down sees its final addresses
    // only after the host's independent Down-ready publication.
    for(uint64_t vector=threadIdx.x;vector<descriptor_words/2;vector+=blockDim.x)
        reinterpret_cast<uint4*>(device_descriptors)[vector]=reinterpret_cast<const uint4*>(host_descriptors)[vector];
    if(!threadIdx.x && (descriptor_words&1))device_descriptors[descriptor_words-1]=host_descriptors[descriptor_words-1];
}
__global__ void scatter_wire(const std::uint8_t* wire,const std::uint32_t* cancelled,int phase) {
    scatter_wire_body(wire,cancelled,phase);
}
template<bool DeviceSnapshot>
__global__ void scatter_wire_and_loan(const uint8_t* wire,const uint64_t* loan,uint64_t capacity,
        const uint32_t* cancelled,int phase) {
    // The existing cancel load also suppresses stale wire for an empty plan.
    // Snapshot word 2 is a copy-only guard (abort=1, empty=2); the independent
    // expert cancellation flag retains its original 0/1 meaning. Nonempty
    // packets need neither another control load nor a new CTA barrier.
    scatter_wire_body(wire,DeviceSnapshot?reinterpret_cast<const uint32_t*>(loan+2):cancelled,phase);
    __shared__ uint64_t count;
    __shared__ uint32_t abort;
    __shared__ SharedStorage<MoeMappedCopyDescriptor> descriptor_storage;
    auto& field=*descriptor_storage.data();
    if(!threadIdx.x) {
        abort=*reinterpret_cast<const volatile uint32_t*>(cancelled);
        count=abort?0:loan[0];abort|=count>capacity;
    }
    __syncthreads();if(abort)return;
    if(!count)return;
    // The CPU's phase-ready publication protects this immutable table until
    // the next layer publishes routes. Read each descriptor once per CTA,
    // without a separate device snapshot and copy kernel.
    const auto* fields=reinterpret_cast<const uint64_t*>(loan+4);
    for(uint64_t index=blockIdx.x%count;index<count;index+=gridDim.x) {
        if(threadIdx.x<4)reinterpret_cast<uint64_t*>(&field)[threadIdx.x]=fields[index*4+threadIdx.x];
        __syncthreads();
        const auto stripes=count>gridDim.x?uint64_t(1):(gridDim.x-1-index)/count+1;
        const auto start=uint64_t(blockIdx.x)/count*blockDim.x*16;
        const auto stride=stripes*blockDim.x*16;
        for(auto within=start+uint64_t(threadIdx.x)*16;within<field.bytes;within+=stride) {
            auto* output=reinterpret_cast<uint8_t*>(field.destination)+within;
            const auto* input=reinterpret_cast<const uint8_t*>(field.source)+within;
            const auto address=reinterpret_cast<uint64_t>(output);
            if(field.bytes-within>=16 && !(reinterpret_cast<uint64_t>(input)&15) && !(address&3)) {
                const auto value=*reinterpret_cast<const uint4*>(input);
                if(!(address&15))*reinterpret_cast<uint4*>(output)=value;
                else if(!(address&7)) {
                    auto* words=reinterpret_cast<uint2*>(output);words[0]=make_uint2(value.x,value.y);words[1]=make_uint2(value.z,value.w);
                }else {
                    auto* words=reinterpret_cast<uint32_t*>(output);words[0]=value.x;words[1]=value.y;words[2]=value.z;words[3]=value.w;
                }
            }else for(uint64_t byte=0;byte<16 && within+byte<field.bytes;++byte)output[byte]=input[byte];
        }
        __syncthreads();
    }
}
template<int Phase=-1>
__global__ void copy_mapped_ranges(const uint64_t* header,const uint32_t* cancelled) {
    __shared__ uint32_t abort;
    __shared__ uint64_t count,total,split;
    if(!threadIdx.x) {
        abort=*reinterpret_cast<const volatile uint32_t*>(cancelled);
        count=header[0];total=header[1];
        if constexpr(Phase>=0){split=min(header[3],total);if constexpr(Phase==0)total=split;}
    }
    __syncthreads();if(abort || !count)return;
    const auto* fields=reinterpret_cast<const MoeMappedCopyDescriptor*>(header+4);
    // Assign contiguous byte ranges to CTAs. Each field is looked up once,
    // and its pointers stay in registers throughout the copy loop. Descriptor
    // offsets are 16-byte aligned by both the expert and KV producers.
    const auto tile_bytes=uint64_t(blockDim.x)*16;
    const auto phase_begin=Phase==1?split:0;
    const auto range_bytes=(total-phase_begin+tile_bytes*gridDim.x-1)/(tile_bytes*gridDim.x)*tile_bytes;
    const auto begin=phase_begin+uint64_t(blockIdx.x)*range_bytes;
    const auto end=begin+range_bytes<total?begin+range_bytes:total;
    if(begin>=end)return;
    uint64_t low=0,high=count;
    while(low<high) {const auto middle=(low+high)/2;
        if(fields[middle].offset<=begin)low=middle+1;else high=middle;}
    for(auto index=low?low-1:0;index<count;++index) {
        const auto field=fields[index];if(field.offset>=end)break;
        const auto first=field.offset>begin?field.offset:begin;
        const auto limit=field.offset+field.bytes<end?field.offset+field.bytes:end;
        for(auto offset=first+uint64_t(threadIdx.x)*16;offset<limit;offset+=tile_bytes) {
                const auto within=offset-field.offset;
                auto* output=reinterpret_cast<uint8_t*>(field.destination)+within;
                const auto* input=reinterpret_cast<const uint8_t*>(field.source)+within;
                const auto address=reinterpret_cast<uint64_t>(output);
                if(field.bytes-within>=16 && limit-offset>=16 && (reinterpret_cast<uint64_t>(input)&15)==0 && (address&3)==0) {
                    const auto value=*reinterpret_cast<const uint4*>(input);
                    if((address&15)==0)*reinterpret_cast<uint4*>(output)=value;
                    else if((address&7)==0) {
                        auto* words=reinterpret_cast<uint2*>(output);
                        words[0]=make_uint2(value.x,value.y);words[1]=make_uint2(value.z,value.w);
                    }else {
                        auto* words=reinterpret_cast<uint32_t*>(output);
                        words[0]=value.x;words[1]=value.y;words[2]=value.z;words[3]=value.w;
                    }
                }else for(uint64_t byte=0;byte<16 && within+byte<field.bytes && offset+byte<limit;++byte)output[byte]=input[byte];
        }
    }
}
// %globaltimer is a device-wide nanosecond clock (PTX SM 3.0+). The CUDA
// backend's supported targets meet that instruction requirement.
__global__ void stamp_clock(std::uint64_t* clock) {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    *clock=value;
}
__global__ void plan_nvq_routes(const std::uint64_t* pointers,int pools,int experts,
        const std::int32_t* ids,int pairs,std::int32_t* plan) {
    const int pair=threadIdx.x,lane=pair&31,warp=pair>>5;
    int pool=-1,local=-1;
    if(pair<pairs) {
        const int expert=ids[pair];
        if(static_cast<unsigned>(expert)<static_cast<unsigned>(experts))
            for(int p=0;p<pools;++p) {
                const int slot=reinterpret_cast<const std::int32_t*>(pointers[p])[expert];
                if(slot>=0){pool=p;local=slot;}
            }
        plan[1+pair]=pool;
        plan[1+pairs+pair]=local;
    }
    const unsigned mask=__ballot_sync(0xffffffffu,pair<pairs && pool>=0);
    __shared__ int warp_counts[32];
    if(!lane)warp_counts[warp]=__popc(mask);
    __syncthreads();
    int prefix=0;
    for(int w=0;w<warp;++w)prefix+=warp_counts[w];
    if(pair<pairs && pool>=0)
        plan[1+2*pairs+prefix+__popc(mask&((1u<<lane)-1))]=pair;
    if(!pair) {
        int count=0;
        for(int w=0;w<int(blockDim.x)/32;++w)count+=warp_counts[w];
        plan[0]=count;
    }
}
__global__ void scatter_expert_results(const __half* resident, const __half* staged,
        const std::uint16_t* host, const std::int32_t* routes, const std::int32_t* kinds,
        __half* output, int entries, int width) {
    const auto count = static_cast<long long>(entries) * width;
    const auto stride = static_cast<long long>(blockDim.x) * gridDim.x;
    for (auto index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            index < count; index += stride) {
        const auto kind = kinds[routes[index / width]];
        if (kind == 1) output[index] = resident[index];
        else if (kind == 2) output[index] = staged[index];
        else output[index] = __ushort_as_half(reinterpret_cast<const volatile std::uint16_t*>(host)[index]);
    }
}
}
void moe_publish_routes(const void* input, const std::int32_t* ids, float* host_input,
        std::int32_t* host_ids, std::uint32_t* ready, int n, int k, cudaStream_t stream) {
    const int threads=n?256:k<=32?32:k<=64?64:k<=128?128:256;
    export_routes<<<1, threads, 0, stream>>>(static_cast<const __half*>(input), ids,
        host_input, host_ids, ready, n, k);
}
void wait_mapped_flag(const std::uint32_t* flag,cudaStream_t stream,std::uint64_t* waited_until) {
    if(waited_until)await_host<true><<<1,1,0,stream>>>(flag,waited_until);
    else await_host<false><<<1,1,0,stream>>>(flag);
}
void wait_mapped_plan(const std::uint32_t* flag,const std::int32_t* host_kind,std::int32_t* device_kind,
        int experts,const std::uint32_t* host_abort,std::uint32_t* device_abort,cudaStream_t stream) {
    await_plan<<<1,experts ? 256 : 1,0,stream>>>(flag,host_kind,device_kind,experts,host_abort,device_abort);
}
void snapshot_mapped_payload(const std::uint32_t* ready, const void* source, void* destination,
        std::size_t bytes, cudaStream_t stream) {
    if (!source || !destination || !bytes || bytes % sizeof(std::uint64_t))
        throw std::invalid_argument("invalid mapped payload geometry");
    snapshot_payload<<<1,128,0,stream>>>(ready, static_cast<const std::uint64_t*>(source),
        static_cast<std::uint64_t*>(destination), bytes / sizeof(std::uint64_t));
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void signal_mapped_flag(std::uint32_t* flag, cudaStream_t stream) {
    notify_host<<<1, 1, 0, stream>>>(flag);
}
void moe_stamp_clock(std::uint64_t* clock,cudaStream_t stream) {
    stamp_clock<<<1,1,0,stream>>>(clock);
}
void moe_update_dispatch_maps(const std::uint64_t* pointers,int maps,int experts,
        const std::int32_t* kind,const std::uint32_t* abort,cudaStream_t stream) {
    const auto count=static_cast<long long>(maps)*experts;
    if(count)select_expert_slots<<<static_cast<unsigned>((count+255)/256),256,0,stream>>>(
        pointers,maps,experts,kind,abort);
}
void moe_update_nvq_maps(const std::uint64_t* maps, int pools, int experts,
        std::int32_t* pool, std::int32_t* local, cudaStream_t stream) {
    if (experts) select_nvq_pool<<<(experts + 255) / 256, 256, 0, stream>>>(maps, pools, experts, pool, local);
}
void moe_classify_resident(const std::uint64_t* pointers,int gate_maps,int up_maps,int down_maps,
        int experts,std::int32_t* kind,std::uint32_t* abort,cudaStream_t stream) {
    if(experts)classify_resident<<<(experts+255)/256,256,0,stream>>>(
        pointers,gate_maps,up_maps,down_maps,experts,kind,abort);
}
void moe_plan_nvq_routes(const std::uint64_t* maps,int pools,int experts,const std::int32_t* ids,
        int pairs,std::int32_t* plan,cudaStream_t stream) {
    plan_nvq_routes<<<1,unsigned((pairs+31)/32*32),0,stream>>>(maps,pools,experts,ids,pairs,plan);
}
cudaError_t moe_wire_launch_geometry(int* blocks,int* threads) {
    return cudaOccupancyMaxPotentialBlockSize(blocks,threads,scatter_wire,0,0);
}
cudaError_t moe_mapped_copy_launch_geometry(int* blocks,int* threads) {
    return cudaOccupancyMaxPotentialBlockSize(blocks,threads,copy_mapped<-1>,0,0);
}
void moe_snapshot_mapped(const void* table,const uint32_t* signal,void* snapshot,
        uint64_t capacity,cudaStream_t stream,bool await_publication) {
    const auto* source=static_cast<const uint64_t*>(table);
    auto* target=static_cast<uint64_t*>(snapshot);
    if(await_publication) snapshot_mapped<true><<<1,256,0,stream>>>(source,signal,target,capacity);
    else snapshot_mapped<false><<<1,256,0,stream>>>(source,signal,target,capacity);
}
void moe_copy_mapped(const void* table,const uint32_t* cancelled,int blocks,int threads,cudaStream_t stream) {
    const auto* option=tyloi::cuda::env_lookup("TYLOINFER_MOE_COPY_RANGES");
    const bool ranges=!option || option[0]=='1';
    const auto function=ranges?copy_mapped_ranges<-1>:copy_mapped<-1>;
    function<<<blocks,ranges?std::min(threads,256):threads,0,stream>>>(static_cast<const uint64_t*>(table),cancelled);
    if(dispatch_trace::enabled())dispatch_trace::record(stream,"moe_mapped_copy",
        reinterpret_cast<const void*>(function),"contiguous_ranges="+std::to_string(ranges));
}
void moe_copy_mapped_phase(const void* table,const uint32_t* cancelled,int blocks,int threads,int phase,cudaStream_t stream) {
    const auto* option=tyloi::cuda::env_lookup("TYLOINFER_MOE_COPY_RANGES");
    const auto launch=[&]<int Phase>() {
        const void* function=nullptr;
        if(option && option[0]=='1') {
            copy_mapped_ranges<Phase><<<blocks,std::min(threads,256),0,stream>>>(static_cast<const uint64_t*>(table),cancelled);
            function=reinterpret_cast<const void*>(copy_mapped_ranges<Phase>);
        }else {
            copy_mapped<Phase><<<blocks,threads,0,stream>>>(static_cast<const uint64_t*>(table),cancelled);
            function=reinterpret_cast<const void*>(copy_mapped<Phase>);
        }
        if(tyloi::cuda::dispatch_trace::enabled())tyloi::cuda::dispatch_trace::record(stream,
            "gguf_expert_copy_phase",function,"phase="+std::to_string(Phase)+" blocks="+std::to_string(blocks));
    };
    if(phase==0)launch.template operator()<0>();
    else if(phase==1)launch.template operator()<1>();
    else throw std::invalid_argument("mapped expert copy phase must be Gate/Up or Down");
}
void moe_scatter_wire_phase(const void* wire,const std::uint32_t* cancelled,int blocks,int threads,int phase,cudaStream_t stream) {
    scatter_wire<<<blocks,threads,0,stream>>>(static_cast<const std::uint8_t*>(wire),cancelled,phase);
}
void moe_scatter_wire_and_loan_phase(const void* wire,const void* loan,uint64_t capacity,
        const uint32_t* cancelled,int blocks,int threads,int phase,cudaStream_t stream,bool device_snapshot) {
    if(device_snapshot)scatter_wire_and_loan<true><<<blocks,std::min(threads,256),0,stream>>>(static_cast<const uint8_t*>(wire),
        static_cast<const uint64_t*>(loan),capacity,cancelled,phase);
    else scatter_wire_and_loan<false><<<blocks,std::min(threads,256),0,stream>>>(static_cast<const uint8_t*>(wire),
        static_cast<const uint64_t*>(loan),capacity,cancelled,phase);
}
void wait_mapped_plan_snapshot(const uint32_t* ready,const uint32_t* host_abort,uint32_t* device_abort,
        const void* table,void* snapshot,uint64_t capacity,cudaStream_t stream,
        const void* host_descriptors,void* device_descriptors,uint64_t descriptor_capacity) {
    await_plan_snapshot<<<1,capacity<=256?32:128,0,stream>>>(ready,host_abort,device_abort,static_cast<const uint64_t*>(table),
        static_cast<uint64_t*>(snapshot),capacity,static_cast<const uint64_t*>(host_descriptors),
        static_cast<uint64_t*>(device_descriptors),descriptor_capacity);
}
void moe_scatter_wire(const void* wire,const std::uint32_t* cancelled,int blocks,int threads,cudaStream_t stream) {
    scatter_wire<<<blocks,threads,0,stream>>>(static_cast<const std::uint8_t*>(wire),cancelled,0);
}
void moe_merge_results(const void* hot, const void* transfer, const void* cpu,
        const std::int32_t* ids, const std::int32_t* kind, void* out,
        int entries, int width, cudaStream_t stream) {
    const auto blocks = static_cast<unsigned>((static_cast<long long>(entries) * width + 255) / 256);
    if (blocks) scatter_expert_results<<<blocks, 256, 0, stream>>>(
        static_cast<const __half*>(hot), static_cast<const __half*>(transfer),
        static_cast<const std::uint16_t*>(cpu), ids, kind, static_cast<__half*>(out), entries, width);
}
}
