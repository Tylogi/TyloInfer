#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/routed_copy.h"
#include "engine/backends/cuda/executor/graph/routed_resident.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/weights/tq/cache.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/moe/routed_groups.h"
#include "engine/weights/moe/prepare/prefill_uploads.h"
#include "engine/backends/cuda/ops/projection/tq/layout.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "components/error.h"
#include "env.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/ops/projection/quant_linear.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <climits>
#include <cstring>
#include <cstdio>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>


bool tq_graph_supports_tokens(std::int64_t tokens)noexcept {
#if CUDART_VERSION >= 11060
    return tokens>0;
#else
    return tokens==1;
#endif
}

namespace {

using Phase = tyloi::weights::RoutedPhase;

std::size_t tq_resident_plan_bytes(std::size_t slots, std::int64_t rows) {
    return slots * (rows == 1 ? 3 * sizeof(TrellisProjectionView) : 2 * sizeof(TrellisIndexedProjectionJob));
}

struct TqGraphJobPlane {
    std::size_t offset = 0;
    unsigned capacity = 0, count = 0;
    int tile = 0, kind = 0;
};

std::pair<std::array<TqGraphJobPlane, 13>, std::size_t> tq_graph_plan(
        std::size_t slots, int tokens, bool wide) {
    std::array<TqGraphJobPlane, 13> planes{};
    std::size_t bytes = 0;
    const auto route_bytes = slots * sizeof(std::int64_t);
    for (int i = 0; i < int(planes.size()); ++i) {
        auto& plane = planes[i];
        // GU1..4, GU8, Down1..4, Down5..8, in execution order.
        plane.kind = i < 4 ? 0 : i == 4 ? 1 : i < 9 ? 2 : 3;
        plane.tile = i < 4 ? i + 1 : i == 4 ? 8 : i - 4;
        plane.offset = bytes;
        plane.capacity = plane.tile > tokens || ((plane.kind == 1 || plane.kind == 3) && !wide)
            ? 0 : unsigned(slots / plane.tile);
        const auto entry = plane.kind == 1 ? sizeof(TrellisIndexedWidePairJob)
            : plane.kind == 3 ? sizeof(TrellisIndexedWideProjectionJob) : sizeof(TrellisIndexedProjectionJob);
        if (plane.capacity > (std::size_t(INT64_MAX) - route_bytes - bytes) / entry)
            throw std::overflow_error("TQ graph plan size exceeds tensor limits");
        bytes += plane.capacity * entry;
    }
    return {planes, bytes};
}

bool tq_graph_mapped(int device, std::size_t slots, ::tyloi::ScalarType type) {
    int can_map = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device));
    const auto* option = tyloi::cuda::env_lookup("TYLOINFER_TQ_GRAPH_MAPPED_ROUTES");
    return can_map && (type == ::tyloi::kInt32 || type == ::tyloi::kInt64) &&
        slots <= (type == ::tyloi::kInt64 ? INT_MAX / 2 : INT_MAX) && (!option || option[0] != '0');
}

std::size_t tq_graph_upload_bytes(const TqMoeBanks& banks, std::size_t slots, int device, bool mapped) {
#if CUDART_VERSION >= 11060
    if (!mapped || !tyloi::cuda::default_context(device)->supports_async_allocations()) return 0;
    std::vector<std::int64_t> experts(banks.gate->experts);
    std::iota(experts.begin(), experts.end(), std::int64_t{0});
    const auto maximum = std::min(slots, experts.size());
    const auto bytes = banks.gate->cache->peak_expert_bytes(
        {banks.gate->source_id, banks.up->source_id, banks.down->source_id}, experts);
    if (maximum && bytes && bytes <= std::size_t(INT64_MAX) / maximum) return maximum * bytes;
#else
    (void)banks; (void)slots; (void)device; (void)mapped;
#endif
    return 0;
}

struct TqGraphLease {
    std::array<std::vector<::tyloi::encoding::TqTensor>, 3> weights;
    std::vector<std::int64_t> experts;
    std::vector<std::shared_ptr<void>> upload_sources;
    tyloi::cuda::RoutedCopyStream copy;
    void clear() {
        for (auto& weight : weights) weight.clear();
        experts.clear();
        upload_sources.clear();
    }
};
const char tq_graph_lease_identity=0;
struct TqMoeGraphStage {
    std::array<std::shared_ptr<const tyloi::TqBank>,3> banks;
    std::shared_ptr<TqGraphLease> lease;
    tyloi::cuda::RoutedGraphWorkspace& replay;
    MfqCudaStream stream;
    std::unique_ptr<tyloi::cuda::HostBuffer> host_ids;
    std::unique_ptr<tyloi::cuda::DecodeWindow::Signal> ready, down_ready;
    std::array<::tyloi::DenseTensor,3> views;
    ::tyloi::DenseTensor input,ids,weights,hidden,pairs,result,plan,route_snapshot;
    ::tyloi::DenseTensor resident_slots;
    std::optional<tyloi::cuda::RoutedGraphResident> resident_table;
    tyloi::cuda::RoutedGraphWait admission;
    std::optional<tyloi::cuda::RoutedCopyPacket> gate_up_copy, down_copy;
    std::optional<tyloi::cuda::Event> copy_start;
    ::tyloi::ScalarType route_dtype;
    void* mapped_routes=nullptr;
    std::vector<int64_t> widened_routes;
    int routes,type,tokens;
    std::size_t slots=0,route_bytes=0,plan_bytes=0;
    bool wide=false,resident=false;
    std::array<TqGraphJobPlane,13> planes{};
    struct KernelChunk {int plane;std::size_t first,segment;unsigned capacity;cudaGraphNode_t node;};
    std::vector<KernelChunk> kernels;
    TqMoeGraphStage(TqExec& exec,const TqMoeBanks& b,const ::tyloi::DenseTensor& source,int count,::tyloi::ScalarType route_type,
                   std::shared_ptr<TqGraphLease> l, tyloi::cuda::DecodeWindow& window)
        :banks{b.gate,b.up,b.down},lease(std::move(l)),replay(tyloi::cuda::RoutedGraphWorkspace::of(window)),
         stream(mfq_get_current_cuda_stream(source.get_device())),
         route_dtype(route_type),
         routes(count),type(tq_detail::dtype(source.scalar_type())),tokens(int(source.size(0))) {
        slots=std::size_t(tokens)*routes;
        if(slots>INT_MAX)throw std::overflow_error("TQ graph route count exceeds plan limits");
        input=::tyloi::cuda::empty_like(source);
        ids=::tyloi::cuda::empty({tokens,count},source.options().dtype(::tyloi::kInt64));
        weights=::tyloi::cuda::empty({tokens,count},source.options().dtype(::tyloi::kFloat32));
        hidden=::tyloi::cuda::empty({int64_t(slots),b.up->out},source.options());
        pairs=::tyloi::cuda::empty({tokens,count,b.down->out},source.options());
        result=::tyloi::cuda::empty({tokens,b.down->out},source.options());
        if(tokens<=TqMoeBanks::resident_view_rows && count<=32 && banks[0]->experts<=INT_MAX) {
            for(int role=0;role<3;++role)views[role]=banks[role]->cache->resident_views(
                banks[role]->source_id,source.get_device());
            resident=std::all_of(views.begin(),views.end(),[](const auto& view){return view.defined();});
            if(resident) {
                plan=::tyloi::cuda::empty({int64_t(2*slots*sizeof(TrellisIndexedProjectionJob))},
                    source.options().dtype(::tyloi::kUInt8));
                return;
            }
        }
        route_bytes=slots*sizeof(int64_t);
        const bool map = tq_graph_mapped(source.get_device(), slots, route_dtype);
        if (const auto bytes = tq_graph_upload_bytes(b, slots, source.get_device(), map)) {
            try {
                replay.upload.reserve(bytes, source.options());
                auto gate = window.signal();
                down_ready = window.signal();
                ready = std::move(gate);
            } catch (const MfqResourceExhausted&) {}
        }
        if (ready) {
            const auto host = ::tyloi::TensorOptions{}.device(::tyloi::kCPU).pinned_memory(true);
            try {
                lease->copy.initialize(source.get_device());
                lease->copy.reserve_plan(source, 2 * slots);
                gate_up_copy.emplace(host, 2 * slots);
                down_copy.emplace(host, slots);
                copy_start.emplace();
            } catch (const MfqResourceExhausted&) {
                gate_up_copy.reset();
                down_copy.reset();
                copy_start.reset();
            }
        }
        if(tokens>1 || ready) {
            wide=type==0 && exec.get(source.get_device())->indexed_mma();
            auto [layout, bytes] = tq_graph_plan(slots, tokens, wide);
            planes = layout;
            plan_bytes = bytes;
            plan=::tyloi::cuda::empty({static_cast<int64_t>(plan_bytes)},source.options().dtype(::tyloi::kUInt8));
            kernels.reserve(planes.size()*((slots+65534)/65535));
        }
        if (ready && banks[0]->experts <= INT_MAX && routes <= 65535 &&
                std::ranges::none_of(views, [](const auto& view) { return view.defined(); }) &&
                std::ranges::all_of(banks, [&](const auto& bank) { return bank->cache == banks[0]->cache; })) {
            constexpr auto view_bytes = std::int64_t(sizeof(TrellisProjectionView));
            try {
                auto selected = ::tyloi::cuda::empty({std::int64_t(tq_resident_plan_bytes(slots, tokens))},
                    source.options().dtype(::tyloi::kUInt8));
                resident_table.emplace(banks[0]->experts, 3 * view_bytes, true);
                resident_slots = std::move(selected);
            } catch (const MfqResourceExhausted&) {}
        }
        // The first cache line is the publication flag. Int64 IDs are copied
        // as two int32 words, preserving their full range without narrowing.
        host_ids=std::make_unique<tyloi::cuda::HostBuffer>(64+route_bytes+plan_bytes,map);
        if(map)TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&mapped_routes,host_ids->data(),0));
        if(mapped_routes) {
            route_snapshot=::tyloi::cuda::empty({tokens,count},source.options().dtype(route_dtype));
            if(route_dtype==::tyloi::kInt32)widened_routes.resize(slots);
        }
        if(tokens==1 && !ready)for(int role=0;role<3;++role)views[role]=banks[role]->cache->views(
            banks[role]->source_id,nullptr,{},source.get_device());
        tyloi::cuda::charge_tensor_host_bytes(host_ids->size());
    }
    void reset_routes() {
        if(!mapped_routes)return;
        *static_cast<volatile uint32_t*>(host_ids->data())=0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    void reset_copies() {
        if (!copy_start) return;
        gate_up_copy->reset();
        down_copy->reset();
    }
    void record_copies() {
        if (!copy_start) return;
        const auto producer = stream.stream();
        copy_start->record(producer);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(lease->copy.owner.stream(), copy_start->get(), 0));
        gate_up_copy->record(*ready, lease->copy);
        down_copy->record(*down_ready, lease->copy);
    }
    void* route_data()const {return static_cast<uint8_t*>(host_ids->data())+64;}
    void publish_routes(const ::tyloi::DenseTensor& current,bool views,const int64_t* device_ids) {
        if(!mapped_routes) {
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(route_data(),device_ids,route_bytes,cudaMemcpyDeviceToHost,stream.stream()));
            return;
        }
        reset_routes();
        const auto* source=&current;
        if(!views || !current.is_contiguous()){route_snapshot.copy_(current);source=&route_snapshot;}
        tyloi::cuda::moe_publish_routes(nullptr,reinterpret_cast<const int32_t*>(source->data_ptr()),nullptr,
            reinterpret_cast<int32_t*>(static_cast<uint8_t*>(mapped_routes)+64),
            static_cast<uint32_t*>(mapped_routes),0,int(slots*(route_dtype==::tyloi::kInt64?2:1)),stream.stream());
        TYLOINFER_CUDA_CHECK(cudaGetLastError());
    }
    ~TqMoeGraphStage() {
        if(!host_ids)return;
        // The D2H destination belongs to this stage, rather than the tensor
        // allocator. A window destroys its graphs before releasing the stage.
        int previous=0;const bool restore=cudaGetDevice(&previous)==cudaSuccess;
        (void)cudaSetDevice(stream.device());(void)cudaStreamSynchronize(stream.stream());
        tyloi::cuda::tensor_host_bytes.fetch_sub(host_ids->size());
        if(restore)(void)cudaSetDevice(previous);
    }
    std::array<std::uint64_t, 3> sources() const {
        return {banks[0]->source_id, banks[1]->source_id, banks[2]->source_id};
    }
    std::shared_ptr<void> retain_residency(tyloi::cuda::DecodeWindow& window) {
        auto* cache = banks[0]->cache.get();
        auto reader = replay.retain(*cache);
        admission.bind(window, replay, cache->graph_upload(stream.device(), sources()));
        if (resident_table)
            cache->refresh_resident(sources(), stream.device(),
                resident_table->views<TrellisProjectionView>(), resident_table->snapshot);
        return reader;
    }
    void compute_resident_slots(const void* input_values, const int64_t* device_ids,
            float limit, tyloi::cuda::DecodeWindow& window) {
        if (tokens > 1) {
            compute_resident_indexed(input_values, device_ids, limit, window);
            return;
        }
        const auto experts = banks[0]->experts;
        auto* selected = resident_slots.data_ptr<TrellisProjectionView>();
        const auto native = stream.stream();
        const auto* mapped_resident = resident_table->mapped_views<TrellisProjectionView>();
        tq_detail::status(mfq_tq_snapshot_resident_slots(mapped_resident, mapped_resident + experts,
            mapped_resident + 2 * experts, resident_table->mapped_ready(), device_ids, selected, routes, int(experts),
            native, resident_table->mapped_upload_ready()));
        tq_detail::status(mfq_tq_resident_slot_swiglu(selected, selected + routes, input_values, hidden.data_ptr(),
            routes, int(banks[1]->out), type, limit, native));
        window.mark_current("resident_gate_up_end");
        tq_detail::status(mfq_tq_resident_slot_down(selected + 2 * routes, hidden.data_ptr(), pairs.data_ptr(),
            routes, int(banks[2]->out), int(banks[1]->out), type, native));
        window.mark_current("resident_down_end");
    }
    void compute_resident_indexed(const void* input_values,const int64_t* device_ids,float limit,
                                  tyloi::cuda::DecodeWindow& window) {
        const auto* mapped = resident_table ? resident_table->mapped_views<TrellisProjectionView>() : nullptr;
        const auto expert_count = banks[0]->experts;
        const auto view = [&](int role) {
            return mapped ? mapped + role * expert_count : views[role].data_ptr<TrellisProjectionView>();
        };
        auto* gate_up = (mapped ? resident_slots : plan).data_ptr<TrellisIndexedProjectionJob>();
        auto* down=gate_up+slots;
        const int tile=std::min(tokens,4);
        const auto native=stream.stream();
        if (!mapped) pairs.zero_();
        tq_detail::status(mfq_tq_prepare_resident_indexed(
            view(0),view(1),view(2),device_ids,gate_up,down,int(slots),routes,int(expert_count),
            int(banks[0]->input),int(banks[1]->out),int(banks[2]->out),tile,native,
            mapped ? resident_table->mapped_ready() : nullptr,
            mapped ? resident_table->mapped_upload_ready() : nullptr));
        tq_detail::status(mfq_tq_indexed_swiglu(gate_up,input_values,hidden.data_ptr(),
            int(slots),int(banks[1]->out),type,tile,limit,native));
        window.mark_current(mapped ? "resident_gate_up_end" : "gate_up_end");
        tq_detail::status(mfq_tq_indexed(down,hidden.data_ptr(),pairs.data_ptr(),
            int(slots),int(banks[2]->out),type,tile,native));
        if (mapped) window.mark_current("resident_down_end");
    }
    void wait_routes() {
        if (mapped_routes) tyloi::cuda::wait_route_publication(
            static_cast<const uint32_t*>(host_ids->data()), stream.stream());
        else TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    }
    std::span<const int64_t> routes_cpu() const {
        if (mapped_routes && route_dtype == ::tyloi::kInt32) return widened_routes;
        return {static_cast<const int64_t*>(route_data()), slots};
    }
    void load(tyloi::cuda::DecodeWindow* window=nullptr, int tile=0, int tiles=1, int row_offset=0) {
        const MfqCudaStreamGuard guard(stream);
        const auto transfer = window && ready ? window->transfer_scope() : nullptr;
        TqCache::UploadArena arena{replay.upload.device, 0, replay.upload.host};
        arena.packet = &replay.upload;
        if (window) {
            auto* slots = replay.begin_upload_tile({banks[0].get(), banks[1].get(), banks[2].get()},
                0, tile, tiles, row_offset, tokens);
            if (ready && slots) arena.slots = &(*slots)[0];
        }
        auto* copy = transfer && copy_start ? &*gate_up_copy : nullptr;
        if (copy) {
            arena.record_copy = [&](const void* source, void* destination, std::size_t bytes,
                                    std::shared_ptr<void> owner) {
                copy->append(source, destination, bytes, nullptr);
                if (owner) lease->upload_sources.push_back(std::move(owner));
            };
        }
        if(mapped_routes && route_dtype==::tyloi::kInt32)
            std::copy_n(static_cast<const int32_t*>(route_data()),slots,widened_routes.data());
        std::vector<int64_t> unique;
        std::vector<std::vector<int64_t>> grouped;
        tyloi::weights::group_routed_experts(routes_cpu(),banks[0]->experts,unique,
            tokens==1 && !ready?nullptr:&grouped);
        if (auto* profile = tyloi::cuda::routed_replay_profile)
            profile->record_routes(banks[0].get(), slots, unique);
        if (window && resident_table) {
            std::vector<int64_t> hits;
            tyloi::weights::partition_resident_experts(unique, hits,
                [&](int64_t expert) { return resident_table->snapshot.ready(expert); }, &grouped);
            if (!hits.empty()) banks[0]->cache->touch_resident(sources(), stream.device(), hits);
        }
        // The next route publication follows the previous layer's last read.
        // Each window keeps only the currently routed layer's images alive.
        if (arena.slots) {
            arena.previous_experts = lease->experts;
            lease->upload_sources.clear();
        } else lease->clear();
        banks[0]->cache->prepare_graph_layer(sources(), unique, stream.device(),
            ready ? &arena : nullptr, window != nullptr, lease->weights, [&](Phase phase) {
            if (!transfer) return;
            if (phase == Phase::gate_up) {
                const auto jobs = tq_ops::make_indexed_jobs(lease->weights[0], lease->weights[1], {},
                    grouped, 0, routes, banks[0]->input, banks[1]->out, banks[2]->out, wide, tokens);
                write_jobs(jobs, 0, 5);
                // The mapped job snapshot follows this publication. With no
                // DMA or pending producer, its host release is sufficient.
                ready->publish(!arena.pending, true);
                arena.pending = false;
                if (copy) copy = &*down_copy;
            } else {
                const auto jobs = tq_ops::make_indexed_jobs({}, {}, lease->weights[2],
                    grouped, 0, routes, banks[0]->input, banks[1]->out, banks[2]->out, wide, tokens);
                write_jobs(jobs, 5, int(planes.size()));
                down_ready->publish(!arena.pending, true);
            }
        });
        if (arena.slots) lease->experts = std::move(unique);
        if (tokens == 1 && !ready) {
            for (std::size_t role = 0; role < banks.size(); ++role) {
                const auto& bank = *banks[role];
                const auto table = bank.cache->views(bank.source_id, unique.data(), lease->weights[role], stream.device());
                if (table.data_ptr() != views[role].data_ptr())
                    throw std::logic_error("TQ graph view table address changed");
            }
            return;
        }
        if (!transfer) {
            const auto jobs = tq_ops::make_indexed_jobs(lease->weights[0], lease->weights[1], lease->weights[2],
                grouped, 0, routes, banks[0]->input, banks[1]->out, banks[2]->out, wide, tokens);
            write_jobs(jobs, 0, int(planes.size()));
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(plan.data_ptr(), plan_data(), plan_bytes,
                cudaMemcpyHostToDevice, stream.stream()));
        }
        if(window && !ready)for(const auto& kernel:kernels) {
            const auto count=kernel.first>=planes[kernel.plane].count?0:
                unsigned(std::min<std::size_t>(kernel.capacity,planes[kernel.plane].count-kernel.first));
            window->set_kernel_rows(kernel.segment,kernel.node,count);
        }
        if(window && wide && tyloi::cuda::env_lookup("TYLOINFER_TQ_PROFILE_CACHE")) {
            unsigned mask=0,jobs=0;
            for(int i=9;i<int(planes.size());++i)if(planes[i].count){mask|=1u<<planes[i].tile;jobs+=planes[i].count;}
            if(planes[4].count)mask|=1u<<16;
            static std::atomic<unsigned> seen{0};
            if(mask & ~seen.fetch_or(mask,std::memory_order_relaxed))
                std::fprintf(stderr,"tq_indexed_dispatch mode=graph dtype=%d tokens=%d wide_jobs=%u gu8_jobs=%u reuse_mask=%u plan_bytes=%zu\n",
                    type,tokens,jobs,planes[4].count,mask,plan_bytes);
        }
    }

    std::uint8_t* plan_data() const {
        return static_cast<std::uint8_t*>(route_data()) + route_bytes;
    }

    void write_jobs(const tq_ops::IndexedJobs& jobs, int first, int last) {
        auto* packet = plan_data();
        const auto offset = planes[first].offset;
        const auto end = last == int(planes.size()) ? plan_bytes : planes[last].offset;
        std::memset(packet + offset, 0, end - offset);
        for(int i=first;i<last;++i) {
            auto& plane=planes[i];
            const auto fill=[&](const auto& jobs) {
                if(jobs.size()>plane.capacity)throw std::overflow_error("TQ graph job count exceeds prepared plan");
                plane.count=unsigned(jobs.size());
                if(!jobs.empty())std::memcpy(packet+plane.offset,jobs.data(),jobs.size()*sizeof(jobs[0]));
            };
            if(plane.kind==0)fill(jobs.gate_up[plane.tile-1]);
            else if(plane.kind==1)fill(jobs.wide_gate_up);
            else if(plane.kind==2)fill(jobs.down[plane.tile-1]);
            else fill(jobs.wide[plane.tile-5]);
        }
    }
    void join_indexed(Phase phase) {
        if (!ready) return;
        const auto* payload = static_cast<const std::byte*>(mapped_routes) + 64 + route_bytes;
        const auto offset = planes[5].offset;
        if (phase == Phase::gate_up) ready->snapshot(payload, plan.data_ptr(), offset);
        else down_ready->snapshot(payload + offset, plan.data_ptr<std::byte>() + offset, plan_bytes - offset);
        if (copy_start) {
            const auto& copy = phase == Phase::gate_up ? *gate_up_copy : *down_copy;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), copy.done.get(), 0));
        }
    }
    void indexed(Phase phase,float limit,tyloi::cuda::DecodeWindow& window,bool recording,const void* input_values) {
#if CUDART_VERSION >= 11060
        const int begin = phase == Phase::gate_up ? 0 : 5;
        const int end = phase == Phase::gate_up ? 5 : int(planes.size());
        if (recording && begin == 0) kernels.clear();
        for (int i = begin; i < end; ++i) {
            const auto& plane=planes[i];
            for(std::size_t first=0;first<plane.capacity;first+=65535) {
                const auto capacity=unsigned(std::min<std::size_t>(65535,plane.capacity-first));
                const auto active=first>=plane.count?0:
                    unsigned(std::min<std::size_t>(capacity,plane.count-first));
                const auto count=recording?capacity:std::max(1u,active);
                const auto* address=plan.data_ptr<std::uint8_t>()+plane.offset;
                const auto* jobs=reinterpret_cast<const TrellisIndexedProjectionJob*>(address)+first;
                if(plane.kind==0)tq_detail::status(mfq_tq_indexed_swiglu(jobs,input_values,hidden.data_ptr(),int(count),
                    int(banks[1]->out),type,plane.tile,limit,stream.stream()));
                else if(plane.kind==1)tq_detail::status(mfq_tq_indexed_wide_swiglu(
                    reinterpret_cast<const TrellisIndexedWidePairJob*>(address)+first,
                    input_values,hidden.data_ptr(),int(count),int(banks[1]->out),type,plane.tile,limit,stream.stream()));
                else if(plane.kind==2)tq_detail::status(mfq_tq_indexed(jobs,hidden.data_ptr(),pairs.data_ptr(),int(count),
                    int(banks[2]->out),type,plane.tile,stream.stream()));
                else tq_detail::status(mfq_tq_indexed_wide(reinterpret_cast<const TrellisIndexedWideProjectionJob*>(address)+first,
                    hidden.data_ptr(),pairs.data_ptr(),int(count),int(banks[2]->out),type,plane.tile,stream.stream()));
                if(recording && !ready) {
                    cudaStreamCaptureStatus capture;const cudaGraphNode_t* dependencies=nullptr;std::size_t n=0;
                    // CUDA 13 folded the versioned capture queries into the unversioned API
                    // and added an edge-data output before the dependency count.
#if CUDART_VERSION >= 13000
                    TYLOINFER_CUDA_CHECK(cudaStreamGetCaptureInfo(stream.stream(),&capture,nullptr,nullptr,&dependencies,nullptr,&n));
#else
                    TYLOINFER_CUDA_CHECK(cudaStreamGetCaptureInfo_v2(stream.stream(),&capture,nullptr,nullptr,&dependencies,&n));
#endif
                    if(capture!=cudaStreamCaptureStatusActive || n!=1)throw std::logic_error("TQ kernel capture has no unique node");
                    kernels.push_back({i,first,window.segments()-1,capacity,dependencies[0]});
                }
            }
        }
#else
        (void)phase;(void)limit;(void)window;(void)recording;(void)input_values;
        throw std::runtime_error("multi-token TQ graph plan updates require CUDA11.6 or newer");
#endif
    }
};
::tyloi::DenseTensor tq_graph_forward(TqExec& exec,const TqMoeBanks& banks,const ::tyloi::DenseTensor& source,const ::tyloi::DenseTensor& ids,
        const ::tyloi::DenseTensor& weights,float limit,tyloi::cuda::DecodeWindow& window,
        int row_offset,int row_total,bool independent,bool prefill,bool observe) {
    window.mark_current("expert_begin");
    auto lease=window.workspace<TqGraphLease>(&tq_graph_lease_identity,[]{return std::make_shared<TqGraphLease>();});
    using Stages = tyloi::cuda::RoutedGraphStages<tyloi::TqBank, TqMoeGraphStage>;
    static const char identity{};
    auto stages = window.workspace<Stages>(&identity, [] { return std::make_shared<Stages>(); });
    auto& stage = (*stages)[banks.up.get()][{tyloi::cuda::Executor::current_ffn().tile, 0}];
    if (!stage)
        stage = std::make_shared<TqMoeGraphStage>(exec, banks, source, int(ids.size(1)), ids.scalar_type(), lease, window);
    if(stage->banks[0]!=banks.gate || stage->banks[1]!=banks.up || stage->banks[2]!=banks.down ||
       stage->routes!=ids.size(1) || stage->input.sizes()!=source.sizes() || stage->input.scalar_type()!=source.scalar_type() ||
       stage->route_dtype!=ids.scalar_type())
        throw std::invalid_argument("TQ graph stage geometry changed");
    const bool views=::tyloi::cuda::options::window_input_views() && source.is_contiguous() &&
        ids.is_contiguous() && weights.is_contiguous() && weights.scalar_type()==::tyloi::kFloat32;
    if(tyloi::cuda::env_lookup("TYLOINFER_TQ_PROFILE_CACHE")) {
        const unsigned mode=(stage->mapped_routes?(stage->route_dtype==::tyloi::kInt32?1u:2u):4u)|
            (views?8u:0u)|(stage->resident_table?16u:0u);
        static std::atomic<unsigned> seen{0};const unsigned bit=1u<<mode;
        if(!(seen.fetch_or(bit,std::memory_order_relaxed)&bit))
            std::fprintf(stderr,"tq_graph_handoff mapped_routes=%d route_bits=%d input_views=%d fixed_upload=%d mixed_slots=%d\n",
                int(stage->mapped_routes!=nullptr),stage->route_dtype==::tyloi::kInt32?32:64,int(views),
                int(bool(stage->ready)),int(bool(stage->resident_table)));
    }
    if(!views){stage->input.copy_(source);stage->weights.copy_(weights);}
    const int64_t* device_ids=nullptr;
    if(views && ids.scalar_type()==::tyloi::kInt64)device_ids=ids.data_ptr<int64_t>();
    else if((stage->tokens==1 && !stage->ready) || !stage->mapped_routes || stage->resident_table) {
        stage->ids.copy_(ids);device_ids=stage->ids.data_ptr<int64_t>();
    }
    const auto* input_values=views?source.data_ptr():stage->input.data_ptr();
    const auto reduce = [&] {
        window.mark_current("down_end");
        tq_detail::status(mfq_tq_weighted_reduce(stage->pairs.data_ptr(),
            views ? weights.data_ptr<float>() : stage->weights.data_ptr<float>(), stage->result.data_ptr(),
            stage->tokens,stage->routes,int(banks.down->out),stage->type,stage->stream.stream()));
        window.mark_current("hot_end");
        return stage->result;
    };
    if(stage->resident) {
        window.mark_current("hot_begin");
        stage->compute_resident_indexed(input_values,device_ids,limit,window);
        return reduce();
    }
    cudaStreamCaptureStatus capture;
    TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stage->stream.stream(),&capture));
    const bool recording = capture == cudaStreamCaptureStatusActive;
    stage->admission.record(window, stage->replay, recording);
    stage->publish_routes(ids,views,device_ids);
    window.mark_current("cpu_wait_begin");
    if (stage->copy_start) window.prepare_branch_stream(lease->copy.owner, lease->copy.pool);
    const auto [tile, tiles] = [&] {
        const auto& mode = tyloi::cuda::Executor::current_ffn();
        return std::pair{mode.tile, mode.tiles};
    }();
    auto task = tyloi::cuda::routed_graph_task(stage.get(), {stage->ready.get(), stage->down_ready.get()},
        [stage] {
            stage->replay.reset_upload_tiles();
            stage->reset_routes();
            stage->reset_copies();
        },
        [lease] { lease->clear(); },
        [stage, row_offset, row_total, independent, prefill, observe] {
            if (observe) stage->banks[0]->cache->observe_routes(stage->sources(), stage->routes_cpu(),
                stage->tokens, row_offset, row_total, stage->stream.device(), independent, prefill);
        }, [stage, &window] { return stage->retain_residency(window); });
    tyloi::cuda::prepare_routed_graph(window, capture != cudaStreamCaptureStatusNone,
        stage->mapped_routes != nullptr, bool(stage->ready),
        std::move(task), [stage] { stage->wait_routes(); },
        [stage] { stage->wait_routes(); stage->load(); }, [stage, &window, tile, tiles, row_offset] {
            stage->admission.routes_published();
            stage->load(&window, tile, tiles, row_offset);
        });
    if (stage->ready) stage->pairs.zero_();
    if (recording) stage->record_copies();
    const bool indexed = stage->tokens > 1 || bool(stage->ready);
    window.mark_current("hot_begin");
    return tyloi::cuda::execute_routed_moe([&] {
            if (stage->resident_table && recording)
                stage->compute_resident_slots(input_values, device_ids, limit, window);
        }, [&](Phase phase) {
            if (recording) stage->join_indexed(phase);
        }, [&] {
            if (indexed) stage->indexed(Phase::gate_up, limit, window, recording, input_values);
            else tq_detail::status(mfq_tq_routed_swiglu(
                reinterpret_cast<const TrellisProjectionView*>(stage->views[0].data_ptr()),
                reinterpret_cast<const TrellisProjectionView*>(stage->views[1].data_ptr()),device_ids,
                input_values,stage->hidden.data_ptr(),stage->routes,int(banks.up->out),stage->type,limit,stage->stream.stream()));
            window.mark_current("gate_up_end");
        }, [&] {
            if (indexed) stage->indexed(Phase::down, limit, window, recording, input_values);
            else tq_detail::status(mfq_tq_routed_down(
                reinterpret_cast<const TrellisProjectionView*>(stage->views[2].data_ptr()),
                device_ids,stage->hidden.data_ptr(),stage->pairs.data_ptr(),stage->routes,
                int(banks.down->out),int(banks.up->out),stage->type,stage->stream.stream()));
        }, reduce);
}
}

void TqMoeBanks::graph_requirements(tyloi::Device device, std::int64_t rows,
        std::int64_t routes, std::size_t tiles, tyloi::cuda::RoutedGraphRequirements& result) const {
    using namespace tyloi;
    constexpr auto element = sizeof(std::uint16_t);
    constexpr auto view_bytes = sizeof(TrellisProjectionView);
    const auto slots = static_cast<std::size_t>(rows * routes);
    const auto host = Device(kCPU);
    const auto add = [&](Device target, std::size_t bytes) { result.add(target, bytes, tiles); };
    add(device, std::size_t(rows) * (gate->input + down->out) * element);
    add(device, slots * ((up->out + down->out) * element + sizeof(std::int64_t) + sizeof(float)));
    const std::array banks{gate, up, down};
    const auto has_view = [&](const auto& bank) {
        return bank->cache->resident_views(bank->source_id, device.index).defined();
    };
    const bool view_geometry = rows <= resident_view_rows && routes <= 32 && gate->experts <= INT_MAX;
    if (view_geometry && std::ranges::all_of(banks, has_view)) {
        add(device, 2 * slots * sizeof(TrellisIndexedProjectionJob));
        return;
    }
    const bool mapped = tq_graph_mapped(device.index, slots, kInt32);
    const auto images = tq_graph_upload_bytes(*this, slots, device.index, mapped);
    result.peak_images = std::max(result.peak_images, images);
    if (images) {
        add(host, cuda::moe_copy_packet_bytes(2 * slots) + cuda::moe_copy_packet_bytes(slots));
        add(device, cuda::moe_copy_packet_bytes(2 * slots));
        for (const auto& [target, bytes] : cuda::DecodeWindow::fixed_growth(device, false, false, 2))
            add(target, bytes);
    }
    const auto plan_bytes = rows > 1 || images
        ? tq_graph_plan(slots, int(rows), cuda::Executor::current().tq()->get(device.index)->indexed_mma()).second : 0;
    add(host, 64 + slots * sizeof(std::int64_t) + plan_bytes);
    add(device, plan_bytes);
    if (mapped) add(device, slots * sizeof(std::int32_t));
    if (rows == 1 && !images) add(device, 3 * std::size_t(gate->experts) * view_bytes);
    if (images && gate->experts <= INT_MAX && routes <= 65535 &&
            (!view_geometry || std::ranges::none_of(banks, has_view))) {
        const auto experts = std::size_t(gate->experts);
        const auto readiness = (experts * (3 * view_bytes + 1) + 7) & ~std::size_t{7};
        add(host, readiness + experts * sizeof(std::uint64_t));
        add(device, tq_resident_plan_bytes(slots, rows));
    }
}

::tyloi::DenseTensor TqMoeBanks::forward(TqExec& exec,::tyloi::DenseTensor input_value,::tyloi::DenseTensor ids,
        ::tyloi::DenseTensor weights,float limit,CudaProfiler* profiler,std::int64_t expert_begin,std::int64_t expert_end,
        std::int64_t row_offset,std::int64_t row_total,bool independent,bool prefill)const {
    const auto phase=[&](const char* name,auto&& operation) {
        return profiler?profiler->measure(name,operation):operation();
    };
    if(!gate || !up || !down || !gate->cache || !up->cache || !down->cache ||
       gate->cache!=up->cache || gate->cache!=down->cache ||
       gate->experts!=up->experts || up->experts!=down->experts ||
       gate->input!=up->input || gate->out!=up->out || down->input!=up->out ||
       ids.dim()!=2 || ids.size(1)<1 || ids.size(1)>INT_MAX || input_value.dim()!=2 ||
       !input_value.is_cuda() || weights.device()!=input_value.device() ||
       input_value.size(0)!=ids.size(0) || input_value.size(1)!=up->input ||
       weights.sizes().vec()!=ids.sizes().vec() || !std::isfinite(limit) || limit<0)
        throw std::invalid_argument("invalid TQ three-bank MoE geometry");
    if(expert_end==-1)expert_end=gate->experts;
    if(expert_begin<0 || expert_end<expert_begin || expert_end>gate->experts)
        throw std::invalid_argument("invalid TQ expert ownership range");
    const bool partitioned=expert_begin!=0 || expert_end!=gate->experts;
    const bool observe=!partitioned && slices.empty();
    const auto tokens=ids.size(0),routes=ids.size(1),hidden=up->out,width=down->out;
    if(row_total==0)row_total=tokens;
    if(row_offset<0 || row_total<0 || row_total>INT_MAX || row_offset>row_total || tokens>row_total-row_offset)
        throw std::invalid_argument("invalid TQ packed route row coordinates");
    if(tokens>INT_MAX || hidden>INT_MAX || width>INT_MAX || up->input>INT_MAX)
        throw std::overflow_error("TQ MoE activation dimensions exceed CUDA limits");
    const auto source=input_value.contiguous();
    const MfqCudaGuard guard(source.get_device());
    if(auto* window=tyloi::cuda::DecodeWindow::recording();!partitioned && window && tq_graph_supports_tokens(tokens) && ids.device()==source.device())
        return tq_graph_forward(exec,*this,source,ids,weights,limit,*window,
            int(row_offset),int(row_total),independent,prefill,observe);
    auto result=::tyloi::cuda::empty({tokens,width},source.options());
    if(!tokens)return result;
    const auto type=tq_detail::dtype(source.scalar_type());
    const auto coefficients=weights.to(::tyloi::kFloat32).contiguous();
    // Exactly one route readback for all three banks, independent of the
    // number of selected tokens and their expert reuse pattern.
    // Router output is normally int32. Widen this tiny ID list on CPU after
    // the readback, avoiding a GPU allocation/conversion before every wait.
    const auto host=phase("tq.moe.routes",[&] {return exec.get(source.get_device())->routes(ids);});
    std::vector<std::int64_t> unique;
    std::vector<std::vector<std::int64_t>> slots;
    tyloi::weights::group_routed_experts(host,up->experts,unique,&slots,expert_begin,expert_end);
    if(observe)gate->cache->observe_routes(
        {gate->source_id,up->source_id,down->source_id},host,int(tokens),
        int(row_offset),int(row_total),source.get_device(),independent,prefill);
    if(unique.empty())return ::tyloi::cuda::zeros({tokens,width},source.options());
    // Choose GEMM by each expert's actual token count. A long prompt can
    // still have many sparsely selected experts that belong in indexed jobs.
    std::size_t long_groups=0;
    for(std::size_t i=0;i<unique.size();++i)if(slots[i].size()>=std::size_t(tq_detail::gemm_min_tokens(source.scalar_type()))) {
        std::swap(unique[i],unique[long_groups]);std::swap(slots[i],slots[long_groups]);++long_groups;
    }
    const auto resources=exec.get(source.get_device());
    auto* blas=&resources->blas();
    const auto context=tyloi::cuda::default_context(source.get_device());
    const auto free_bytes=[&] {
        return phase("tq.moe.capacity",[&] { return context->available_memory(); });
    };
    const std::array source_banks{gate->source_id,up->source_id,down->source_id};
    std::size_t prefill_groups=0;
    if(type==0 && width==up->input && hidden<=INT_MAX/2) {
        // Batch up to two 128-token reuse tiles to amortize expert dispatch.
        // Larger groups retain GEMM, which decodes each weight tile once.
        for(std::size_t i=0;i<long_groups;++i)if(slots[i].size()<=256) {
            std::swap(unique[i],unique[prefill_groups]);std::swap(slots[i],slots[prefill_groups]);++prefill_groups;
        }
    }
    auto pairs=partitioned?::tyloi::cuda::zeros({tokens,routes,width},source.options()): ::tyloi::cuda::empty({tokens,routes,width},source.options());
    auto flat_pairs=pairs.reshape({tokens*routes,width});
    if(prefill_groups) {
        // Similar token counts share a compute tile. A frequently selected
        // expert must not force padding every sparse expert to its capacity.
        std::vector<std::pair<int64_t,std::vector<int64_t>>> sorted;
        sorted.reserve(prefill_groups);
        for(std::size_t i=0;i<prefill_groups;++i)sorted.emplace_back(unique[i],std::move(slots[i]));
        std::stable_sort(sorted.begin(),sorted.end(),[](const auto& a,const auto& b){return a.second.size()>b.second.size();});
        std::size_t selected_slots=0;
        for(std::size_t i=0;i<prefill_groups;++i) {
            unique[i]=sorted[i].first;slots[i]=std::move(sorted[i].second);selected_slots+=slots[i].size();
        }
        const auto stream=mfq_get_current_cuda_stream(source.get_device());
        resources->retain(stream);
        std::size_t gemm_groups=0;
        while(gemm_groups<prefill_groups &&
            (tokens>32 || !resources->prefill_mma() || slots[gemm_groups].size()>128))++gemm_groups;
        const bool compact_gemm=gemm_groups && resources->prefill_mma();
        const auto job_bytes=(prefill_groups*sizeof(TrellisPrefillMoeJob)+15)&~std::size_t(15);
        const auto bounds_offset=job_bytes+selected_slots*sizeof(int64_t);
        const auto plan_bytes=bounds_offset+(prefill_groups+1)*sizeof(int64_t);
        TqPrefillPlanLease lease{resources->prefill_plan(plan_bytes),stream.stream()};
        auto* host_bytes=static_cast<std::uint8_t*>(lease.plan->host.data_ptr());
        auto* device_bytes=static_cast<std::uint8_t*>(lease.plan->device.data_ptr());
        auto* host_slots=reinterpret_cast<int64_t*>(host_bytes+job_bytes);
        auto* bounds=reinterpret_cast<int64_t*>(host_bytes+bounds_offset);
        bounds[0]=0;
        for(std::size_t i=0;i<prefill_groups;++i) {
            std::memcpy(host_slots+bounds[i],slots[i].data(),slots[i].size()*sizeof(int64_t));
            bounds[i+1]=bounds[i]+slots[i].size();
        }
        TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(device_bytes+job_bytes,host_slots,plan_bytes-job_bytes,
            cudaMemcpyHostToDevice,stream.stream()));
        const auto available=free_bytes();
        const auto max_width=std::uint64_t(std::max(up->input,hidden));
        const auto output_width=std::uint64_t(std::max(up->input,2*hidden));
        const auto max_capacity=(slots[0].size()+15)&~std::size_t(15);
        const auto minimum_activations=max_capacity*(gemm_groups?2*max_width+4*output_width:4*max_width+2*hidden)+32;
        std::uint64_t useful_activations=gemm_groups?
            max_capacity*(2*max_width+4*output_width)*std::min<std::size_t>(16,gemm_groups)+32:0;
        if(gemm_groups<prefill_groups) {
            const auto short_capacity=(slots[gemm_groups].size()+15)&~std::size_t(15);
            const auto useful=short_capacity*(4*max_width+2*hidden)*(prefill_groups-gemm_groups)+32;
            useful_activations=std::max(useful_activations,useful);
        }
        const auto activation_budget=std::max<std::uint64_t>(minimum_activations,
            std::min<std::uint64_t>({std::uint64_t(gemm_groups?64:16)<<20,available/16,useful_activations}));
        auto activations=::tyloi::cuda::empty({static_cast<int64_t>(activation_budget)},source.options().dtype(::tyloi::kUInt8));
        ::tyloi::DenseTensor decoded;
        cublasHandle_t blas=nullptr;
        if(gemm_groups) {
            const auto useful=4*std::uint64_t(up->input)*hidden*std::min<std::size_t>(16,gemm_groups);
            const auto bytes=std::max<std::uint64_t>(max_width*2,
                std::min<std::uint64_t>({std::uint64_t(128)<<20,available/16,useful}));
            decoded=::tyloi::cuda::empty({static_cast<int64_t>(bytes)},source.options().dtype(::tyloi::kUInt8));
            if(!compact_gemm)blas=resources->get();
        }
        const auto image_per_expert=gate->cache->peak_expert_bytes(source_banks,{unique.data(),prefill_groups});
        // Image leases and compute scratch have independent live budgets.
        // Account for allocated scratch before admitting compressed misses.
        const auto admission = [&]() -> std::size_t {
            if (!prefill) return 0;
            std::vector<std::size_t> route_counts(up->experts);
            for (std::size_t i = 0; i < unique.size(); ++i) route_counts[unique[i]] = slots[i].size();
            return gate->cache->refine_startup_prefill(source_banks, {unique.data(), prefill_groups},
                source.get_device(), route_counts, tokens);
        }();
        const auto image_available = free_bytes();
        const auto image_batch=tyloi::weights::routed_prefill_group_capacity(
            prefill_groups,image_per_expert,image_available);
        tyloi::weights::PrefillExpertUploads transfers(stream);
        const auto& transfer=transfers.stream();
        std::size_t stage_count = 1;
        auto stream_waves = [&](std::size_t first, std::size_t available) {
            const auto remaining = prefill_groups - first;
            tyloi::weights::PrefillExpertUploads::Waves waves;
            if (!gate->cache->resident_views(gate->source_id, source.get_device()).defined())
                waves = transfers.reserve_waves(remaining, tyloi::weights::routed_prefill_group_capacity(
                    remaining, image_per_expert, transfers.scratch_capacity(available)),
                    image_per_expert, available, source.options());
            auto ends = tyloi::weights::routed_prefill_group_ends(
                {slots.data() + first, remaining}, waves.experts ? waves.experts : image_batch);
            for (auto& end : ends) end += first;
            stage_count = waves.buffers ? waves.buffers
                : (ends.size() > 1 && image_per_expert <= available / 2 ? transfers.max_buffers : 1);
            return ends;
        };
        auto group_ends = admission
            ? tyloi::weights::routed_prefill_group_ends({slots.data(), admission}, image_batch)
            : stream_waves(0, image_available);
        if(tyloi::cuda::env_lookup("TYLOINFER_TQ_PROFILE_CACHE"))std::fprintf(stderr,
            "tq_prefill_moe jobs=%zu gemm_jobs=%zu scratch=%lld decoded=%lld image_batch=%zu\n",
            prefill_groups,gemm_groups,static_cast<long long>(activations.numel()),
            static_cast<long long>(decoded.defined()?decoded.numel():0),image_batch);
        struct Stage {
            std::array<std::vector<::tyloi::encoding::TqTensor>,3> banks;
            tyloi::cuda::Event gate_up,down;
        };
        std::array<Stage,transfers.max_buffers> stages;
        std::size_t group=0;
        std::size_t begin=0;
        for (std::size_t wave = 0; begin < prefill_groups;) {
            if (wave == group_ends.size()) {
                // Do not claim transient storage before the startup groups
                // have consumed their newly released resident capacity.
                group_ends = stream_waves(begin, free_bytes());
                wave = 0;
            }
            const auto end = group_ends[wave++];
            const auto count=end-begin;
            const auto slot=group++%stage_count;
            auto& stage=stages[slot];
            if(!stage.banks[0].empty()) {
                transfers.wait_until_consumed(slot);
                stage.banks={};
            }
            TqCache::UploadArena stage_arena{transfers.begin(slot)};
            auto* arena=stage_arena.image.defined()?&stage_arena:nullptr;
            phase("tq.moe.weights",[&] {
                const MfqCudaStreamGuard guard(transfer);
                stage.banks[0]=gate->cache->get(gate->source_id,unique.data()+begin,count,source.get_device(),arena);
                stage.banks[1]=up->cache->get(up->source_id,unique.data()+begin,count,source.get_device(),arena);
                stage.gate_up.record(transfer.stream());
                stage.banks[2]=down->cache->get(down->source_id,unique.data()+begin,count,source.get_device(),arena);
                stage.down.record(transfer.stream());
                return 0;
            });
            const auto& banks=stage.banks;
            for(const auto& bank:banks)for(const auto& image:bank)
                image.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()),stream.lifetime());
            for(std::size_t i=0;i<count;++i) {
                const auto index=begin+i;
                const TrellisPrefillMoeJob job{tyloi::cuda::tq::view(banks[0][i]),tyloi::cuda::tq::view(banks[1][i]),tyloi::cuda::tq::view(banks[2][i]),
                    bounds[index],static_cast<int>(slots[index].size())};
                std::memcpy(host_bytes+index*sizeof(job),&job,sizeof(job));
            }
            const auto offset=begin*sizeof(TrellisPrefillMoeJob);
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(device_bytes+offset,host_bytes+offset,count*sizeof(TrellisPrefillMoeJob),
                cudaMemcpyHostToDevice,stream.stream()));
            TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(),stage.gate_up.get(),0));
            for(std::size_t tile=begin;tile<begin+count;) {
                const bool gemm=tile<gemm_groups;
                const auto capacity=(slots[tile].size()+15)&~std::size_t(15);
                const auto bytes_per_row=gemm?2*max_width+4*output_width:4*max_width+2*hidden;
                const auto act_limit=gemm?activation_budget:std::min<std::uint64_t>(activation_budget,std::uint64_t(16)<<20);
                const auto rows=(act_limit-std::min<std::uint64_t>(32,act_limit))/bytes_per_row;
                auto by_activations=std::size_t(rows/capacity);
                if(gemm && compact_gemm) {
                    const auto last=std::upper_bound(bounds+tile+1,bounds+end+1,bounds[tile]+rows);
                    by_activations=last-(bounds+tile+1);
                }
                auto tile_count=std::min<std::size_t>({begin+count-tile,65535,
                    std::max<std::size_t>(1,by_activations)});
                if(gemm) {
                    // Bound independent GEMMs while keeping full weight tiles
                    // when possible; larger matrices still use row tiling.
                    const auto full_tile=4*std::uint64_t(up->input)*hidden;
                    tile_count=std::min<std::size_t>({tile_count,gemm_groups-tile,16,
                        std::max<std::uint64_t>(1,decoded.nbytes()/full_tile)});
                }
                const auto* plan=reinterpret_cast<const TrellisPrefillMoeJob*>(device_bytes+tile*sizeof(TrellisPrefillMoeJob));
                const auto* device_slots=reinterpret_cast<const int64_t*>(device_bytes+job_bytes);
                if(gemm && compact_gemm)phase("tq.moe.prefill_gemm",[&] {
                    const auto* device_bounds=reinterpret_cast<const int64_t*>(device_bytes+bounds_offset)+tile;
                    tq_detail::status(mfq_tq_prefill_moe_compact(plan,device_slots,device_bounds,
                        source.data_ptr(),pairs.data_ptr(),static_cast<int>(tile_count),static_cast<int>(capacity),
                        bounds[tile],bounds[tile+tile_count]-bounds[tile],static_cast<int>(up->input),
                        static_cast<int>(hidden),static_cast<int>(routes),limit,decoded.data_ptr(),decoded.nbytes(),
                        activations.data_ptr(),activations.nbytes(),stage.down.get(),stream.stream()));
                    return 0;
                });
                else if(gemm)phase("tq.moe.prefill_gemm",[&] {tq_detail::status(mfq_tq_prefill_moe_gemm(plan,device_slots,
                    source.data_ptr(),pairs.data_ptr(),static_cast<int>(tile_count),static_cast<int>(capacity),
                    static_cast<int>(up->input),static_cast<int>(hidden),static_cast<int>(routes),limit,
                    decoded.data_ptr(),decoded.nbytes(),activations.data_ptr(),activations.nbytes(),blas,stage.down.get(),stream.stream()));return 0;});
                else phase("tq.moe.prefill",[&] {tq_detail::status(mfq_tq_prefill_moe(plan,device_slots,
                    source.data_ptr(),pairs.data_ptr(),static_cast<int>(tile_count),static_cast<int>(capacity),
                    static_cast<int>(up->input),static_cast<int>(hidden),static_cast<int>(routes),limit,
                    activations.data_ptr(),activations.nbytes(),stage.down.get(),stream.stream()));return 0;});
                tile+=tile_count;
            }
            transfers.finish(slot);
            if (end < prefill_groups) transfers.submit_compute();
            begin=end;
        }
    }
    if(prefill_groups<long_groups) {
        // Long prefill gathers one expert's rows and uses the ordinary
        // multi-token/GEMM kernels. Only one compressed expert and bounded
        // decoded tiles need to be live, regardless of the prompt length.
        for(std::size_t index=prefill_groups;index<long_groups;++index) {
            const auto expert=unique[index];
            const auto g=gate->cache->get(gate->source_id,&expert,1,source.get_device());
            const auto u=up->cache->get(up->source_id,&expert,1,source.get_device());
            const auto d=down->cache->get(down->source_id,&expert,1,source.get_device());
            tq_ops::run_long_expert(g[0],u[0],d[0],slots[index],routes,
                source,flat_pairs,blas,limit);
        }
    }
    if(long_groups<unique.size()) {
        auto activated=::tyloi::cuda::empty({tokens,routes,hidden},source.options());
        const auto per_expert=gate->cache->peak_expert_bytes(source_banks,
            {unique.data()+long_groups,unique.size()-long_groups});
        for(std::size_t begin=long_groups;begin<unique.size();) {
            const auto count=tyloi::weights::routed_prefill_group_capacity(
                unique.size()-begin,per_expert,free_bytes());
            const auto banks=phase("tq.moe.weights",[&] {
                return std::array<std::vector<::tyloi::encoding::TqTensor>,3>{
                    gate->cache->get(gate->source_id,unique.data()+begin,count,source.get_device()),
                    up->cache->get(up->source_id,unique.data()+begin,count,source.get_device()),
                    down->cache->get(down->source_id,unique.data()+begin,count,source.get_device())};
            });
            const auto& g=banks[0];const auto& u=banks[1];const auto& d=banks[2];
            if(tokens==1 && unique.size()==static_cast<std::size_t>(routes)) {
                // Preserve the tuned single-vector geometry. Each selected
                // expert gets one slot, with no multi-token dummy work.
                const auto tables=phase("tq.moe.views",[&] {
                    return std::array<::tyloi::DenseTensor,3>{
                        gate->cache->views(gate->source_id,unique.data()+begin,g,source.get_device()),
                        up->cache->views(up->source_id,unique.data()+begin,u,source.get_device()),
                        down->cache->views(down->source_id,unique.data()+begin,d,source.get_device())};
                });
                const auto& gp=tables[0];const auto& upp=tables[1];const auto& dp=tables[2];
                const auto route_ids=ids.to(source.device()).to(::tyloi::kInt64).contiguous();
                const auto element=source.element_size();
                auto* h=static_cast<std::uint8_t*>(activated.data_ptr())+begin*hidden*element;
                auto* p=static_cast<std::uint8_t*>(pairs.data_ptr())+begin*width*element;
                phase("tq.moe.gu",[&] {tq_detail::status(mfq_tq_routed_swiglu(reinterpret_cast<const TrellisProjectionView*>(gp.data_ptr()),
                    reinterpret_cast<const TrellisProjectionView*>(upp.data_ptr()),route_ids.data_ptr<int64_t>()+begin,
                    source.data_ptr(),h,static_cast<int>(count),static_cast<int>(hidden),type,limit,mfq_current_cuda_stream()));return 0;});
                phase("tq.moe.down",[&] {tq_detail::status(mfq_tq_routed_down(reinterpret_cast<const TrellisProjectionView*>(dp.data_ptr()),
                    route_ids.data_ptr<int64_t>()+begin,h,p,static_cast<int>(count),static_cast<int>(width),
                    static_cast<int>(hidden),type,mfq_current_cuda_stream()));return 0;});
            }else {
                tq_ops::run_indexed(g,u,d,slots,begin,routes,source,activated,pairs,
                    limit,type==0 && resources->indexed_mma());
            }
            begin+=count;
        }
    }
    phase("tq.moe.reduce",[&] {tq_detail::status(mfq_tq_weighted_reduce(pairs.data_ptr(),coefficients.data_ptr<float>(),result.data_ptr(),
        static_cast<int>(tokens),static_cast<int>(routes),static_cast<int>(width),type,mfq_current_cuda_stream()));return 0;});
    return result;
}

TqMoeBanks tq_banks(::tyloi::Tensor gate,
                    ::tyloi::Tensor up,
                    ::tyloi::Tensor down) {
    TqMoeBanks result;
    result.gate = std::dynamic_pointer_cast<const tyloi::TqBank>(gate.implementation());
    result.up = std::dynamic_pointer_cast<const tyloi::TqBank>(up.implementation());
    result.down = std::dynamic_pointer_cast<const tyloi::TqBank>(down.implementation());
    const auto* owner = result.up ? result.up.get() : result.gate ? result.gate.get() : result.down.get();
    if (!owner) return result;
    result.slices = owner->slices;
    for (const auto& bank : {result.gate, result.up, result.down}) {
        if (!bank) continue;
        if (bank->slices.size() != result.slices.size())
            throw std::invalid_argument("TQ expert parallel slices differ");
        for (std::size_t i = 0; i < result.slices.size(); ++i) {
            const auto& a = bank->slices[i];
            const auto& b = result.slices[i];
            if (a.device != b.device || a.begin != b.begin || a.end != b.end)
                throw std::invalid_argument("TQ expert parallel slices differ");
        }
    }
    return result;
}
