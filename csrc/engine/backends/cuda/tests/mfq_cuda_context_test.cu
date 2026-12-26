#include "context.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "components/error.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/native/context.h"

#include <cuda_runtime_api.h>

#include <array>
#include <cassert>
#include <thread>
#include <limits>
#include <cstdint>
#include <memory>
#include <cstdlib>
#include <iostream>
#include <string>
#include <stdexcept>

int graph_retirement_contract_case() {
    using tyloi::cuda::detail::extract_retired_record;
    using tyloi::cuda::detail::GraphPoolRetirement;
    using tyloi::cuda::detail::retire_graph_pool;
    {
        using tyloi::cuda::FailedGraphRetirement;
        using tyloi::cuda::Stream;
        using tyloi::cuda::StreamHandle;
        std::weak_ptr<int> old_owner, new_owner, tail_owner;
        const auto record = [](std::weak_ptr<int>& weak) {
            auto result = std::make_unique<FailedGraphRetirement>();
            auto owner = std::make_shared<int>(1);
            weak = owner;
            // A CPU lifetime alias exercises the real record's stream owner
            // without constructing a CUDA Stream or querying a GPU.
            result->participants.emplace_back(StreamHandle(0, nullptr, std::shared_ptr<Stream>(owner, nullptr)),
                                              nullptr);
            return result;
        };
        auto head = record(old_owner);
        head->next = record(tail_owner);
        auto* completed = head.get();
        auto incoming = record(new_owner);
        incoming->next = std::move(head);
        head = std::move(incoming); // Deterministic prepend during the old fence.
        auto retired = extract_retired_record(head, completed);
        if (!retired || retired.get() != completed || retired->next || !head || !head->next || old_owner.expired() ||
            new_owner.expired() || tail_owner.expired())
            throw std::runtime_error("graph retirement discarded a concurrently prepended record");
        if (extract_retired_record(head, completed))
            throw std::runtime_error("completed graph record was extracted twice");
        retired.reset();
        if (!old_owner.expired() || new_owner.expired() || tail_owner.expired())
            throw std::runtime_error("graph retirement released an unretired record's owner");
        head.reset();
        if (!new_owner.expired() || !tail_owner.expired())
            throw std::runtime_error("graph retirement list lost a retained stream owner");
    }
    for (int failure_at : {1, 2, 3}) {
        GraphPoolRetirement state;
        int first = 0, second = 0;
        state.allocations[4096] = {&first, &second};
        int charged = 8192, free_calls = 0, sync_calls = 0, failures = 0;
        bool fail = true;
        std::exception_ptr cause;
        const auto release = [&](void* pointer) {
            ++free_calls;
            if (fail && free_calls == failure_at)
                throw std::runtime_error("injected free rejection");
            ++*static_cast<int*>(pointer);
        };
        const auto sync = [&] {
            ++sync_calls;
            if (fail && failure_at == 3)
                throw std::runtime_error("injected retirement fence failure");
        };
        const auto account = [&](const auto& blocks) {
            for (const auto& [bytes, pointers] : blocks)
                charged -= int(bytes * pointers.size());
        };
        const auto failure = [&](std::exception_ptr error) {
            ++failures;
            if (!cause)
                cause = error;
        };
        if (retire_graph_pool(state, release, sync, account, failure) || charged != 8192 || failures != 1 || !cause)
            throw std::runtime_error("failed graph retirement threw or released unconfirmed charge");
        const auto submitted = state.submitted;
        if (submitted != std::size_t(failure_at == 1 ? 0 : failure_at == 2 ? 1 : 2))
            throw std::runtime_error("graph retirement lost the accepted-free cursor");
        fail = false;
        if (!retire_graph_pool(state, release, sync, account, failure) || charged || first != 1 || second != 1)
            throw std::runtime_error("graph retirement retried an accepted free or lost its charge");
        const auto completed_calls = free_calls;
        if (!retire_graph_pool(state, release, sync, account, failure) || charged || free_calls != completed_calls ||
            first != 1 || second != 1 || failures != 1)
            throw std::runtime_error("completed graph retirement freed or accounted twice");
        try {
            std::rethrow_exception(cause);
        } catch (const std::runtime_error& error) {
            if (std::string(error.what()).find("injected") == std::string::npos)
                throw;
        }
    }
    std::cout << "graph_retirement_contract failure_cursor=PASS completion_charge=PASS repeated_drain=PASS\n";
    return 0;
}

int graph_retirement_context_case(bool foreign_capture = false) {
    using namespace tyloi::cuda;
    auto context = std::make_shared<Context>(0);
    if (!context->supports_async_allocations()) {
        std::cout << "graph_retirement_context SKIP: async graph pool required\n";
        return 77;
    }
    ContextSet contexts{{0, context}};
    ContextGuard owner(contexts);
    const auto stream = context->stream().get();
    StreamGuard active(StreamHandle(0, stream));
    const auto baseline = context->memory_stats().allocated;
    auto output = std::make_unique<Buffer>(context, 4096);
    auto backing = std::make_shared<Buffer>(context, 8192);
    std::weak_ptr<Buffer> loan_backing = backing;
    context->begin_workspace_loan({{backing->data(), backing->size()}}, stream, backing);
    auto loan_slice = std::make_unique<Buffer>(context, 1024);
    backing.reset();
    context->retire_workspace_loan();
    Graph target;
    target.prepare_memory();
    {
        Buffer scratch(context, 8192);
    }
    target.capture_begin();
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(output->data(), 0x37, output->size(), stream));
    target.capture_end();
    target.replay();
    context->stream().synchronize();
    struct Owner final : FailedContextOwner {
        std::unique_ptr<Buffer> output;
        std::unique_ptr<HostBuffer> host = std::make_unique<HostBuffer>(4096);
        std::shared_ptr<int> marker = std::make_shared<int>(7);
        std::unique_ptr<Buffer> loan_slice;
    };
    auto retained = std::make_unique<Owner>();
    retained->output = std::move(output);
    retained->loan_slice = std::move(loan_slice);
    std::weak_ptr<int> marker = retained->marker;
    auto healthy = std::make_shared<Context>(0);
    ContextSet other{{0, healthy}};
    Graph pending;
    pending.capture_begin_shared();
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(retained->output->data(), 0x19, 4, stream));
    if (foreign_capture) {
        cudaGraph_t ended = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamEndCapture(stream, &ended));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphDestroy(ended));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    }
    const auto charged = context->memory_stats().allocated;
    const auto first = std::make_exception_ptr(Error("injected new-window Event creation failure"));
    context->retain_failed_graph({}, first);
    context->retain_failed_owner(std::move(retained), first);
    // Check the graph's captured owner, even when TLS now names a healthy
    // context for the same device.
    bool refused = false;
    {
        ContextGuard changed(other);
        try {
            target.replay();
        } catch (const Error& error) {
            refused = std::string(error.what()).find("new-window Event") != std::string::npos;
        }
    }
    if (!refused)
        throw std::runtime_error("retained graph replay checked the wrong Context");
    target.reset(); // Retains graph/exec handles; cannot terminate or free them.
    pending.reset();
    if (context->memory_stats().allocated != charged || marker.expired() || loan_backing.expired() ||
        !context->has_failed_retirements())
        throw std::runtime_error("failed Context released unconfirmed graph or output charge");
    bool original = false;
    if (foreign_capture) {
        bool refused_foreign = false;
        try {
            context->drain_graph_retirements();
        } catch (const Error& error) {
            refused_foreign = std::string(error.what()).find("another graph") != std::string::npos;
        }
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        if (!refused_foreign || status != cudaStreamCaptureStatusActive || marker.expired() ||
            context->memory_stats().allocated != charged || loan_backing.expired() ||
            !context->has_failed_retirements())
            throw std::runtime_error("failed retirement ended a foreign capture or released its owners");
        cudaGraph_t ended = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamEndCapture(stream, &ended));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphDestroy(ended));
    }
    try {
        context->drain_graph_retirements();
    } catch (const Error& error) {
        original = std::string(error.what()).find("new-window Event") != std::string::npos;
    }
    if (!original || context->has_graph_pool(stream) || context->memory_stats().allocated != baseline ||
        !marker.expired() || !loan_backing.expired() || context->has_failed_retirements())
        throw std::runtime_error("checked retirement lost its first cause or failed to release completed storage");
    try {
        context->drain_graph_retirements();
    } catch (const Error&) {
    }
    if (context->memory_stats().allocated != baseline)
        throw std::runtime_error("repeated checked retirement debited storage twice");
    bool allocate_refused = false;
    try {
        (void)context->allocate(4, stream);
    } catch (const Error&) {
        allocate_refused = true;
    }
    if (!allocate_refused)
        throw std::runtime_error("failed Context resumed GPU allocation after cleanup");
    std::cout << "graph_retirement_context retained_target=PASS actual_owner=PASS charge=PASS first_cause=PASS "
                 "foreign_capture="
              << foreign_capture << '\n';
    return 0;
}

int memory_limit_cases() {
    constexpr auto mib = std::size_t(1024) * 1024;
    auto first = std::make_shared<tyloi::cuda::Context>(0);
    auto second = std::make_shared<tyloi::cuda::Context>(0);
    tyloi::cuda::StreamGuard active(tyloi::cuda::StreamHandle(0, first->stream().get()));
    assert(first->memory_stats().limit == 1024 * mib);
    assert(first->memory_stats().allocated == 0);
    {
        tyloi::cuda::Buffer model(first, 48 * mib);
        {
            tyloi::cuda::Buffer cache(second, 16 * mib);
            bool rejected = false;
            try {
                tyloi::cuda::Buffer overflow(first, first->memory_stats().limit);
            } catch (const tyloi::ResourceExhausted& error) {
                rejected = std::string(error.what()).find("VRAM limit exceeded") != std::string::npos;
            }
            assert(rejected && second->memory_stats().allocated == 64 * mib);
        }
        assert(first->memory_stats().allocated == 48 * mib);
        const auto stream = first->stream().get();
        first->begin_graph_pool(stream);
        void* warmed = nullptr;
        {
            tyloi::cuda::GraphWarmupScope warm(first, stream);
            tyloi::cuda::Buffer workspace(first, 16 * mib);
            warmed = workspace.data();
        }
        // Released tensors still own their warmed graph allocations.
        assert(second->memory_stats().allocated == 64 * mib);
        first->begin_graph_capture(stream);
        {
            tyloi::cuda::Buffer reuse(first, 16 * mib);
            assert(reuse.data() == warmed && first->memory_stats().allocated == 64 * mib);
        }
        first->end_graph_capture(stream);
        bool retained_rejected = false;
        try {
            tyloi::cuda::Buffer overflow(second, second->memory_stats().limit);
        } catch (const tyloi::ResourceExhausted&) {
            retained_rejected = true;
        }
        assert(retained_rejected && first->memory_stats().allocated == 64 * mib);
        first->end_graph_pool(stream);
        assert(second->memory_stats().allocated == 48 * mib);
    }
    first->stream().synchronize();
    second->stream().synchronize();
    assert(first->memory_stats().allocated == 0 && first->memory_stats().peak == 64 * mib);
    std::cout << "cuda_memory_limit_cases=5 limit_bytes=" << first->memory_stats().limit
              << " peak_bytes=" << first->memory_stats().peak << " allocated_after_release=0\n";
    return 0;
}

int memory_pool_reuse_case() {
    auto context = std::make_shared<tyloi::cuda::Context>(0);
    tyloi::cuda::StreamGuard active(tyloi::cuda::StreamHandle(0, context->stream().get()));
    if (!context->supports_async_allocations())
        throw std::runtime_error("async allocator required");
    const auto limit = context->memory_stats().limit, baseline = context->local_memory_usage();
    if (limit <= baseline + 128 * 1024 * 1024)
        throw std::runtime_error("insufficient test memory budget");
    const auto retained = (limit - baseline) * 3 / 4;
    cudaMemPool_t pool = nullptr;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, 0));
    std::uint64_t old_threshold = 0, keep = ~std::uint64_t(0);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &old_threshold));
    struct Restore {
        cudaMemPool_t pool;
        std::uint64_t threshold;
        ~Restore() {
            cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
            cudaMemPoolTrimTo(pool, 0);
        }
    } restore{pool, old_threshold};
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep));
    {
        tyloi::cuda::Buffer released(context, retained);
    }
    context->stream().synchronize();
    std::uint64_t reserved = 0, used = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
    if (reserved < retained || used != 0 || context->memory_stats().allocated != 0)
        throw std::runtime_error("test did not retain an idle allocator pool");
#ifdef _WIN32
    if (context->local_memory_usage() + retained <= limit)
        throw std::runtime_error("test did not exercise the WDDM pool accounting boundary");
#endif
    {
        tyloi::cuda::Buffer reused(context, retained);
        context->stream().synchronize();
    }
    context->stream().synchronize();
    if (context->memory_stats().allocated != 0)
        throw std::runtime_error("pool reuse leaked an allocation");
    std::cout << "cuda_memory_pool_reuse retained_bytes=" << reserved << " allocation_bytes=" << retained << " PASS\n";
    return 0;
}

int memory_telemetry_case() {
    constexpr auto mib = std::size_t(1024) * 1024;
    auto context = std::make_shared<tyloi::cuda::Context>(0);
    const auto stream = context->stream().get();
    tyloi::cuda::StreamGuard active(tyloi::cuda::StreamHandle(0, stream));
    context->begin_graph_pool(stream);
    void* retained = nullptr;
    {
        tyloi::cuda::GraphWarmupScope warm(context, stream);
        tyloi::cuda::Buffer graph(context, 16 * mib);
        retained = graph.data();
    }
    {
        tyloi::cuda::Buffer temporary(context, 32 * mib);
    }
    context->stream().synchronize();
    if (context->memory_stats().allocated != 16 * mib || context->resident_memory_usage() < 16 * mib)
        throw std::runtime_error("memory telemetry lost retained graph allocations");
    context->reclaim_idle_memory();
    context->begin_graph_capture(stream);
    {
        tyloi::cuda::Buffer replay(context, 16 * mib);
        if (replay.data() != retained)
            throw std::runtime_error("memory reclamation freed live graph storage");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(replay.data(), 0, replay.size(), stream));
    }
    context->end_graph_capture(stream);
    context->stream().synchronize();
    context->end_graph_pool(stream);
    context->reclaim_idle_memory();
    if (context->memory_stats().allocated != 0)
        throw std::runtime_error("memory reclamation leaked graph storage");
    std::cout << "cuda_memory_telemetry retained_graph_reuse=PASS allocated_after_release=0\n";
    return 0;
}

int graph_pool_isolation_case() {
    constexpr auto mib = std::size_t(1024) * 1024;
    auto context = std::make_shared<tyloi::cuda::Context>(0);
    auto observer = std::make_shared<tyloi::cuda::Context>(0);
    if (!context->supports_async_allocations()) {
        std::cout << "cuda_graph_pool_isolation SKIP: async graph pool required\n";
        return 77;
    }
    const auto stream = context->stream().get();
    tyloi::cuda::StreamGuard active(tyloi::cuda::StreamHandle(0, stream));
    tyloi::cuda::Buffer resident(context, 16 * mib);
    context->stream().synchronize();
    // Ordinary allocations use this Context's own pool, independently of
    // CUDA's device-default pool and the shared graph scratch pool.
    const auto ordinary_pool = context->memory_pool();
    std::uint64_t baseline = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(ordinary_pool, cudaMemPoolAttrUsedMemCurrent, &baseline));
    context->begin_graph_pool(stream);
    {
        tyloi::cuda::Buffer outside_capture(context, 8 * mib);
        context->stream().synchronize();
        std::uint64_t ordinary = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(ordinary_pool, cudaMemPoolAttrUsedMemCurrent, &ordinary));
        if (ordinary < baseline + 8 * mib)
            throw std::runtime_error("ordinary request storage entered the graph scratch pool");
    }
    std::unique_ptr<tyloi::cuda::Buffer> persistent;
    void* warmed = nullptr;
    {
        tyloi::cuda::GraphWarmupScope warm(context, stream);
        persistent = std::make_unique<tyloi::cuda::Buffer>(context, 32 * mib);
        tyloi::cuda::Buffer scratch(context, 16 * mib);
        warmed = scratch.data();
    }
    context->stream().synchronize();
    std::uint64_t current = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(ordinary_pool, cudaMemPoolAttrUsedMemCurrent, &current));
    const auto [used, reserved] = observer->pool_memory_stats();
    if (current != baseline || used < baseline + 48 * mib || reserved < used)
        throw std::runtime_error("graph pages were mixed with resident weights or omitted across contexts");
    context->reclaim_idle_memory();
    context->begin_graph_capture(stream);
    {
        tyloi::cuda::Buffer reuse(context, 16 * mib);
        if (reuse.data() != warmed)
            throw std::runtime_error("private graph pool lost warmed storage");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(reuse.data(), 0, reuse.size(), stream));
    }
    context->end_graph_capture(stream);
    context->stream().synchronize();
    context->end_graph_pool(stream);
    // Persistent request workspaces can outlive a membership change.
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(persistent->data(), 0x35, 4, stream));
    std::uint32_t value = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(&value, persistent->data(), 4, cudaMemcpyDeviceToHost, stream));
    context->stream().synchronize();
    if (value != 0x35353535 || context->memory_stats().allocated != 48 * mib)
        throw std::runtime_error("retiring graph pages damaged a persistent request workspace");
    persistent.reset();
    context->reclaim_idle_memory();
    if (context->memory_stats().allocated != 16 * mib)
        throw std::runtime_error("private graph pool leaked its allocation budget");
    for (int i = 0; i < 128; ++i) {
        context->begin_graph_pool(stream);
        {
            tyloi::cuda::GraphWarmupScope warmup(context, stream);
            persistent = std::make_unique<tyloi::cuda::Buffer>(context, mib);
        }
        context->end_graph_pool(stream);
        persistent.reset();
        context->stream().synchronize();
    }
    context->reclaim_idle_memory();
    if (context->memory_stats().allocated != 16 * mib)
        throw std::runtime_error("retired graph pools leaked after repeated captures");
    std::cout << "cuda_graph_pool_isolation ordinary_pool_isolated=PASS shared_telemetry=PASS persistent_lifetime=PASS "
                 "repeated_pools=128\n";
    return 0;
}

int resident_allocation_case() {
    constexpr auto mib = std::size_t(1024) * 1024;
    auto context = std::make_shared<tyloi::cuda::Context>(0);
    const auto stream = context->stream().get();
    tyloi::cuda::StreamGuard active(tyloi::cuda::StreamHandle(0, stream));
    context->reclaim_idle_memory();
    cudaMemPool_t temporary_pool = nullptr;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&temporary_pool, 0));
    const auto temporary_used = [&] {
        std::uint64_t used = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(temporary_pool, cudaMemPoolAttrUsedMemCurrent, &used));
        return used;
    };
    const auto baseline = temporary_used();
    std::unique_ptr<tyloi::cuda::Buffer> resident;
    {
        tyloi::cuda::ResidentAllocationScope load;
        resident = std::make_unique<tyloi::cuda::Buffer>(context, 16 * mib);
        context->stream().synchronize();
        if (temporary_used() != baseline || context->pool_memory_stats().first < baseline + 16 * mib)
            throw std::runtime_error("resident allocation entered the temporary pool");
        {
            tyloi::cuda::ResidentAllocationScope temporary(false);
            tyloi::cuda::Buffer dynamic(context, 8 * mib);
            context->stream().synchronize();
            if (temporary_used() < baseline + 8 * mib)
                throw std::runtime_error("nested allocation scope did not restore the async path");
        }
        tyloi::cuda::Buffer nested(context, 4 * mib);
        context->stream().synchronize();
        if (context->memory_stats().allocated != 20 * mib)
            throw std::runtime_error("resident allocation budget is incorrect");
    }
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(resident->data(), 0x39, 4, stream));
    std::uint32_t value = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(&value, resident->data(), 4, cudaMemcpyDeviceToHost, stream));
    context->stream().synchronize();
    resident.reset();
    context->reclaim_idle_memory();
    if (value != 0x39393939 || context->memory_stats().allocated)
        throw std::runtime_error("resident storage or stream-ordered release is invalid");
    std::cout << "cuda_resident_allocation pool_isolation=PASS nested_scope=PASS async_release=PASS\n";
    return 0;
}

int pinned_recovery_contract_case() {
    using namespace tyloi::cuda;
    const auto require = [](bool value) {
        if (!value)
            throw std::runtime_error("pinned recovery control contract failed");
    };
    const auto maximum = std::numeric_limits<std::size_t>::max();
    require(pinned_headroom_shortage(32, 64, 8, 8) == 0);
    require(pinned_headroom_shortage(48, 64, 16, 8) == 8);
    require(pinned_headroom_shortage(80, 64, 16, 8) == 40);
    require(pinned_headroom_shortage(80, 64, maximum, 8) == maximum);
    require(!pinned_allocation_scope_active());
    {
        const PinnedAllocationScope outer(0, nullptr, [](std::size_t n) { return n; });
        require(pinned_allocation_scope_active());
        {
            const PinnedAllocationScope nested(0, nullptr, [](std::size_t n) { return n * 2; });
            const PinnedReclaimPause pause;
            require(reclaim_pinned_allocation(7) == 0);
        }
        require(pinned_allocation_scope_active());
        bool inherited = true;
        std::thread worker([&] { inherited = pinned_allocation_scope_active(); });
        worker.join();
        require(!inherited);
    }
    require(!pinned_allocation_scope_active());
    std::cout << "pinned recovery overflow/nesting/pause/thread isolation PASS\n";
    return 0;
}

int transferred_workspace_case() {
    using namespace tyloi::cuda;
    auto lender = std::make_shared<Context>(0);
    auto borrower = std::make_shared<Context>(0);
    auto backing = std::make_shared<Buffer>(lender, 8192);
    if (!lender->owned_memory_usage() || borrower->owned_memory_usage())
        throw std::runtime_error("per-context accounting included another model's storage");
    const auto charged = borrower->memory_stats().allocated;
    std::weak_ptr<Buffer> retained = backing;
    lender->begin_workspace_loan({{backing->data(), backing->size()}}, lender->stream().get(), backing);
    backing.reset();
    std::exception_ptr failed;
    std::thread request([&] {
        try {
            ContextSet contexts{{0, borrower}};
            ContextGuard owner(contexts);
            StreamGuard stream(StreamHandle(0, borrower->stream().get()));
            lender->transfer_workspace_loan(*borrower, borrower->stream().get(), true);
            if (lender->workspace_loan_active() || borrower->transient_workspace_available() != 8192)
                throw std::runtime_error("transferred workspace was not available to its new owner");
            {
                ResidentAllocationScope resident;
                Buffer allocation(borrower, 4096);
                if (!borrower->owns_workspace_allocation(allocation.data()) ||
                    borrower->memory_stats().allocated != charged)
                    throw std::runtime_error("request state escaped its temporary workspace");
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaMemsetAsync(allocation.data(), 0x2a, allocation.size(), borrower->stream().get()));
                bool refused = false;
                try {
                    borrower->transfer_workspace_loan(*lender, lender->stream().get());
                } catch (const Error&) {
                    refused = true;
                }
                if (!refused)
                    throw std::runtime_error("workspace transfer accepted live request state");
                borrower->stream().synchronize();
            }
            borrower->stream().synchronize();
            if (borrower->transient_workspace_available() != 8192)
                throw std::runtime_error("request retirement leaked temporary workspace");
        } catch (...) {
            failed = std::current_exception();
        }
    });
    request.join();
    if (failed)
        std::rethrow_exception(failed);
    borrower->transfer_workspace_loan(*lender, lender->stream().get());
    if (lender->workspace_touched_regions().empty() || lender->transient_workspace_available())
        throw std::runtime_error("workspace return lost write tracking or retained request allocation policy");
    lender->end_workspace_loan();
    lender->stream().synchronize();
    if (!retained.expired() || lender->workspace_loan_active() || borrower->workspace_loan_active())
        throw std::runtime_error("workspace return retained its backing");
    std::cout << "transferred_workspace owner=PASS state=PASS live_refusal=PASS write_tracking=PASS release=PASS\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--pinned-recovery-contract")
        return pinned_recovery_contract_case();
    if (argc == 2 && std::string(argv[1]) == "--graph-retirement-contract")
        return graph_retirement_contract_case();
    int devices = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetDeviceCount(&devices));
    if (devices == 0) {
        return 77;
    }
    if (argc == 2 && std::string(argv[1]) == "--graph-retirement") {
        try {
            const auto first = graph_retirement_context_case();
            return first ? first : graph_retirement_context_case(true);
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc == 2 && std::string(argv[1]) == "--memory-limit")
        return memory_limit_cases();
    if (argc == 2 && std::string(argv[1]) == "--transferred-workspace") {
        try {
            return transferred_workspace_case();
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc == 2 && std::string(argv[1]) == "--memory-pool-reuse")
        return memory_pool_reuse_case();
    if (argc == 2 && std::string(argv[1]) == "--memory-telemetry")
        return memory_telemetry_case();
    if (argc == 2 && std::string(argv[1]) == "--graph-pool-isolation") {
        try {
            return graph_pool_isolation_case();
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc == 2 && std::string(argv[1]) == "--resident-allocation") {
        try {
            return resident_allocation_case();
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }

    auto context = std::make_shared<tyloi::cuda::Context>(0);
    tyloi::cuda::Buffer device(context, sizeof(std::uint32_t) * 4);
    tyloi::cuda::HostBuffer host(sizeof(std::uint32_t) * 4);
    auto* values = static_cast<std::uint32_t*>(host.data());
    values[0] = 1;
    values[1] = 2;
    values[2] = 3;
    values[3] = 4;

    TYLOINFER_NATIVE_CUDA_CHECK(
        cudaMemcpyAsync(device.data(), host.data(), host.size(), cudaMemcpyHostToDevice, context->stream().get()));
    tyloi::cuda::Event copied;
    copied.record(context->stream().get());
    copied.synchronize();
    assert(copied.ready());

    values[0] = 0;
    values[1] = 0;
    values[2] = 0;
    values[3] = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(
        cudaMemcpyAsync(host.data(), device.data(), host.size(), cudaMemcpyDeviceToHost, context->stream().get()));
    context->stream().synchronize();
    assert(values[0] == 1);
    assert(values[1] == 2);
    assert(values[2] == 3);
    assert(values[3] == 4);

    context->trim();
}
