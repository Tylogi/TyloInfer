#include "engine/weights/loader.h"
#include "routed_expert_cases.h"
#include "engine/error.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gguf_storage_fixture.h"
#include "routed_unique_coverage_cases.h"
#include "engine/ops/ffn.h"
#include "engine/residency.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <cuda.h>


namespace tyloi::cuda::test {
namespace routed_decode_budget_detail {

using routed_coverage_fixture::check;
using routed_coverage_fixture::metric;

weights::CachePolicy decode_budget_policy(std::optional<std::size_t> workspace = 0) {
    weights::CachePolicy policy;
    policy.host_cache_bytes = 32u << 20;
    policy.workspace_bytes = workspace;
    return policy;
}

struct MemoryLimit {
    std::shared_ptr<cuda::Context> context;
    std::size_t previous;
    explicit MemoryLimit(tensor::Device device)
        : context(cuda::default_context(device.index)), previous(context->memory_stats().limit) {}
    ~MemoryLimit() { context->set_memory_limit(previous); }
};

void budget_phase(tensor::Device device, const char* phase) {
    const auto context = cuda::default_context(device.index);
    const auto stats = context->memory_stats();
    const auto [used, reserved] = context->pool_memory_stats();
    std::cerr << "decode_budget phase=" << phase << " local=" << context->local_memory_usage()
              << " resident=" << context->resident_memory_usage() << " owned=" << stats.allocated
              << " limit=" << stats.limit << " pool_used=" << used << " pool_reserved=" << reserved << std::endl;
}

void transition_coverage(tensor::Device device) {
    using routed_coverage_fixture::Fixture;
    Fixture f(device, 3, 6, 9, 5);
    // First fill the two GPU groups, then discard only their RAM mirrors.
    // The remaining three groups occupy RAM without displacing GPU identities.
    for (int expert = 0; expert < 2; ++expert) {
        f.verify(expert, true);
        f.observe(expert);
    }
    f.cache->reclaim_duplicates(SIZE_MAX);
    check(f.cache->resident_bytes() == 6 * Fixture::bytes && metric(*f.cache, "ram_expert_payload_bytes") == 0,
          "decode transition fixture did not create two unique GPU groups");
    for (int expert = 2; expert < 5; ++expert) {
        f.verify(expert);
        f.observe(expert);
    }
    check(f.cache->resident_bytes() == 6 * Fixture::bytes &&
              metric(*f.cache, "ram_expert_payload_bytes") == 9 * Fixture::bytes,
          "decode transition fixture did not fill two GPU/three RAM groups");
    f.covered();
    const auto reads = metric(*f.cache, "ssd_expert_read_count");
    const auto budget = f.cache->budget();
    f.cache->restore_decode(device, 0, false);
    f.covered();
    for (int expert = 0; expert < 5; ++expert)
        f.verify(expert);
    check(metric(*f.cache, "ssd_expert_read_count") == reads && f.cache->budget() == budget &&
              f.cache->resident_bytes() <= budget,
          "decode transition reread an expert already covered by the two GPU/three RAM groups");
}

// No encoding is needed to check ownership, source recovery and admission.
// Different projection byte sizes must still form one complete expert.
struct ByteLayer {
    static constexpr std::array<std::size_t, 3> payload{256, 512, 768};
    static constexpr std::size_t charge = 256 + 512 + 768;
    struct Reads {
        std::array<std::atomic_size_t, 3> count{};
        std::atomic<int> fail_role{-1}, fail_expert{-1};
    };
    tensor::Device device;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::shared_ptr<Reads> reads = std::make_shared<Reads>();
    std::array<std::shared_ptr<weights::RoutedExpertBank>, 3> owners;
    std::array<const weights::RoutedExpertBank*, 3> roles{};
    std::int64_t experts;

    ByteLayer(tensor::Device target, std::shared_ptr<weights::RoutedExpertCache> storage, int layer, int count)
        : device(target), cache(std::move(storage)), experts(count) {
        constexpr std::array<const char*, 3> names{"gate", "up", "down"};
        for (std::size_t role = 0; role < owners.size(); ++role) {
            auto bank = std::make_shared<weights::RoutedExpertBank>();
            bank->cache = cache;
            bank->target = device;
            bank->layer = layer;
            bank->experts = experts;
            bank->expert_bytes = payload[role];
            bank->name = "model.block." + std::to_string(layer) + ".mlp.experts." + names[role] + ".weight";
            bank->source_id = cache->register_source(
                bank,
                [state = reads, role, count](std::uint64_t offset, std::byte* output, std::size_t length) {
                    const auto bytes = payload[role], total = count * bytes;
                    if (offset > total || length > total - offset)
                        throw std::out_of_range("decode budget source range");
                    ++state->count[role];
                    if (state->fail_role == int(role) && state->fail_expert == int(offset / bytes)) {
                        state->fail_role = -1;
                        throw std::runtime_error("decode budget second projection read failed");
                    }
                    for (std::size_t i = 0; i < length; ++i)
                        output[i] = value(role, (offset + i) / bytes, (offset + i) % bytes);
                },
                {});
            roles[role] = bank.get();
            owners[role] = std::move(bank);
        }
    }
    static std::byte value(std::size_t role, std::size_t expert, std::size_t byte) {
        return std::byte((expert * 37 + role * 19 + byte * 11) & 255);
    }
    std::array<std::size_t, 3> read_counts() const {
        return {reads->count[0].load(), reads->count[1].load(), reads->count[2].load()};
    }
    void verify(std::int64_t expert, bool admit = false) {
        for (std::size_t role = 0; role < roles.size(); ++role) {
            auto images = cache->prepare(*roles[role], {&expert, 1}, nullptr, admit);
            images.wait();
            const auto host = images.images.at(0).cpu();
            check(host.nbytes() == payload[role], "decode budget image size changed");
            for (std::size_t i = 0; i < payload[role]; ++i)
                check(host.data_ptr<std::byte>()[i] == value(role, expert, i),
                      "decode budget recovery changed encoded bytes");
            images.wait_for_uploads();
            images.retire();
        }
    }
    void observe(int expert) {
        auto ids = cuda::full({16, 1}, expert, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt32));
        cache->observe_routes(roles, ids, 0, 16, false, 0, 1);
    }
    std::vector<std::uint64_t> addresses() const {
        weights::RoutedResidentSnapshot snapshot;
        std::vector<std::uint64_t> result(roles.size() * experts);
        cache->refresh_resident(roles, result, snapshot);
        return result;
    }
};

void lazy_admission(tensor::Device device) {
    auto cache = std::make_shared<weights::RoutedExpertCache>(4 * ByteLayer::charge, 32 * ByteLayer::charge, 0);
    ByteLayer first(device, cache, 0, 16), second(device, cache, 1, 16);
    first.verify(0, true);
    first.observe(0);
    const auto first_reads = first.read_counts(), second_reads = second.read_counts();
    const auto first_addresses = first.addresses();
    auto transferred = cache->streamed_bytes();
    cache->restore_decode(device, 0, false);
    check(first.read_counts() == first_reads && second.read_counts() == second_reads &&
              cache->streamed_bytes() == transferred && cache->resident_bytes() == ByteLayer::charge &&
              cache->budget() == 4 * ByteLayer::charge && first.addresses() == first_addresses,
          "partial layer history preloaded cold experts, moved live images or narrowed the shared cap");
    second.verify(0, true);
    second.observe(0);
    const auto second_addresses = second.addresses();
    transferred = cache->streamed_bytes();
    cache->restore_decode(device, 0, false);
    check(cache->streamed_bytes() == transferred && cache->resident_bytes() == 2 * ByteLayer::charge &&
              first.addresses() == first_addresses && second.addresses() == second_addresses,
          "decode boundary rebuilt the previously admitted layer images");

    // Speculative consumers cannot install the new expert themselves. The
    // accepted heat must admit its complete group into unused shared capacity.
    const std::array<std::uint8_t, 16> accepted{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    std::array<std::size_t, 3> read_before_admission{};
    constexpr std::uint64_t residency_interval = 4;
    for (std::uint64_t window = 0; window < residency_interval; ++window) {
        cache->begin_routes(16);
        first.verify(15);
        first.observe(15);
        cache->commit_routes(accepted, true);
        if (!window)
            read_before_admission = first.read_counts();
        cache->admit_routes(device, 0);
    }
    transferred = cache->streamed_bytes();
    first.verify(15);
    first.verify(0);
    second.verify(0);
    check(cache->streamed_bytes() == transferred && first.read_counts() == read_before_admission &&
              cache->resident_bytes() == 3 * ByteLayer::charge,
          "empty shared capacity rejected a complete accepted expert or displaced an existing group");
    check(cache->resident_bytes() <= cache->budget(), "lazy admission exceeded the shared cache cap");
    const auto reads = first.read_counts(), other_reads = second.read_counts();
    const auto before = first.addresses(), other_before = second.addresses();
    cache->restore_decode(device, 0, false);
    cache->restore_decode(device, 0, false);
    check(cache->streamed_bytes() == transferred && first.read_counts() == reads &&
              second.read_counts() == other_reads && first.addresses() == before && second.addresses() == other_before,
          "repeated decode preparation reread sources or rebuilt valid shared images");
}

void recovery_retry(tensor::Device device) {
    auto cache = std::make_shared<weights::RoutedExpertCache>(2 * ByteLayer::charge, 1, 0);
    ByteLayer layer(device, cache, 0, 4);
    // Register the complete group before eviction so displaced recovery owns
    // all three roles. RAM cannot retain even one encoded image.
    layer.observe(0);
    layer.observe(1);
    layer.verify(0, true);
    layer.verify(1, true);
    check(metric(*cache, "ram_expert_payload_bytes") == 0, "retry fixture retained an unexpected RAM source");
    cache->resize(ByteLayer::charge, true);
    const auto kept = layer.addresses();
    const std::int64_t missing = kept[0] ? 1 : 0, resident = 1 - missing;
    for (std::size_t role = 0; role < 3; ++role)
        check(!kept[role * layer.experts + missing] && kept[role * layer.experts + resident],
              "retry fixture did not evict exactly one complete expert");
    const auto resident_bytes = cache->resident_bytes();
    cache->resize(2 * ByteLayer::charge);
    layer.reads->fail_role = 1;
    layer.reads->fail_expert = int(missing);
    const auto reads = layer.read_counts();
    bool rejected = false;
    try {
        cache->restore_decode(device, 0, true);
    } catch (const std::runtime_error& error) {
        rejected = std::string_view(error.what()) == "decode budget second projection read failed";
    }
    const auto failed_reads = layer.read_counts();
    check(rejected && failed_reads[0] == reads[0] + 1 && failed_reads[1] == reads[1] + 1 && failed_reads[2] == reads[2],
          "partial recovery did not propagate the second source failure");
    check(cache->resident_bytes() == resident_bytes && cache->budget() == 2 * ByteLayer::charge &&
              layer.addresses() == kept,
          "failed recovery published a partial expert, lost the old resident or consumed its retry capacity");
    cache->restore_decode(device, 0, true);
    const auto transferred = cache->streamed_bytes();
    const auto recovered_reads = layer.read_counts();
    layer.verify(missing);
    layer.verify(resident);
    check(cache->resident_bytes() == 2 * ByteLayer::charge && cache->streamed_bytes() == transferred &&
              layer.read_counts() == recovered_reads,
          "recovery retry left a role missing or reread an admitted expert");
    const auto restored = layer.addresses();
    for (std::size_t role = 0; role < 3; ++role)
        check(restored[role * layer.experts + resident] == kept[role * layer.experts + resident],
              "recovery retry moved the unaffected resident allocation");
}

// The Loader registers one public cache owner. GGUF supplies only encoded
// bytes and projection math; all budgets below enter Cache/RoutedExpertCache.
struct Loaded {
    static constexpr int width = 256;
    tensor::Device device;
    gguf_storage_test::Source source;
    Residency owner;
    std::array<tensor::Tensor, 2> gate_up;
    tensor::Tensor down;
    std::array<const weights::RoutedExpertBank*, 3> banks{};
    std::shared_ptr<weights::RoutedExpertCache> cache;
    int experts;
    std::size_t configured_budget;
    explicit Loaded(tensor::Device target, int count, std::size_t budget = 16 << 20)
        : device(target), experts(count), configured_budget(budget) {
        constexpr std::array<const char*, 3> roles{"gate", "up", "down"};
        for (const auto* role : roles)
            source.add("model.block.0.mlp.experts." + std::string(role) + ".weight", {count, width, width},
                       GGML_TYPE_Q8_0);
        owner.begin_load();
        owner.configure(configured_budget, decode_budget_policy(), false, {});
        auto loader = tyloi::weights::Loader(source, owner, {}, {.target = target});
        for (std::size_t role = 0; role < 3; ++role) {
            auto weight = loader.experts("model.block.0.mlp.experts." + std::string(roles[role]) + ".weight", true, 0,
                                         roles[role]);
            if (role < 2)
                gate_up[role] = std::move(weight);
            else
                down = std::move(weight);
        }
        banks = {weights::expert_images(gate_up[0], device), weights::expert_images(gate_up[1], device),
                 weights::expert_images(down, device)};
        check(banks[0] && banks[1] && banks[2], "decode budget Loader omitted its public image provider");
        cache = banks[0]->cache;
        check(cache == banks[1]->cache && cache == banks[2]->cache,
              "decode budget Loader created different cache owners for one expert group");
        owner.finalize();
    }
    tensor::DenseTensor run(const tensor::DenseTensor& input, const tensor::DenseTensor& ids,
                            const tensor::DenseTensor& scores) {
        weights::ExpertBatch batch(gate_up, down, tensor::Tensor(ids), 0, input.size(0));
        return ::tyloi::ops::Ffn::combine(
                   ::tyloi::ops::Ffn::routed(tensor::Tensor(input), tensor::Tensor(scores), batch, {}),
                   tensor::Tensor(scores), {})
            .dense();
    }
    tensor::DenseTensor reference(const tensor::DenseTensor& input, const tensor::DenseTensor& ids,
                                  const tensor::DenseTensor& scores) {
        const auto project = cuda::Executor::current().projector(cuda::Executor::current_ffn());
        const auto gate = project.run(gate_up[0], input, ids), up = project.run(gate_up[1], input, ids);
        // Routed FFN uses sigmoid_product: sigmoid, Gate multiplication and
        // Up multiplication each materialize in the projection dtype. Keep
        // these independent operations separate from the fused activation.
        const auto hidden = ((gate * cuda::sigmoid(gate)) * up).contiguous();
        return moe_weighted_reduce_cuda(project.run(down, hidden, ids), scores);
    }
    void check_result(const tensor::DenseTensor& actual, const tensor::DenseTensor& input,
                      const tensor::DenseTensor& ids, const tensor::DenseTensor& scores) {
        check_expected(actual, reference(input, ids, scores));
    }
    void check_expected(const tensor::DenseTensor& actual, const tensor::DenseTensor& reference) {
        // Validation must not allocate a new GPU pool page while the test is
        // intentionally reserving its remaining GPU capacity for the graph.
        const auto expected = reference.cpu().to(tensor::kFloat32);
        const auto value = actual.cpu().to(tensor::kFloat32);
        check(value.sizes() == expected.sizes(), "decode budget FFN output shape differs");
        float error = 0, peak = 0;
        for (std::int64_t i = 0; i < value.numel(); ++i) {
            const auto a = value.data_ptr<float>()[i], e = expected.data_ptr<float>()[i];
            check(std::isfinite(a) && std::isfinite(e), "decode budget FFN produced nonfinite values");
            error = std::max(error, std::abs(a - e));
            peak = std::max(peak, std::abs(e));
        }
        // Preserve the old decode-budget sequential Gate/Up/Down tolerance.
        if (error >= 1e-5f + peak * 1e-4f)
            std::cerr << "decode_budget numerical error=" << error << " peak=" << peak
                      << " actual_dtype=" << int(actual.scalar_type()) << '\n';
        check(error < 1e-5f + peak * 1e-4f, "decode budget changed Gate/Up/Down or routing weights");
    }
    std::vector<std::uint64_t> addresses() const {
        weights::RoutedResidentSnapshot snapshot;
        std::vector<std::uint64_t> result(3 * experts);
        cache->refresh_resident(banks, result, snapshot);
        return result;
    }
};

void reusable_pool_budget(tensor::Device device) {
    budget_phase(device, "reusable.begin");
    Loaded f(device, 4);
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
    auto input = cuda::full({1, Loaded::width}, .0001, options);
    auto ids = cuda::zeros({1, 1}, options.dtype(tensor::kInt32));
    auto scores = cuda::ones({1, 1}, options.dtype(tensor::kFloat32));
    f.check_result(f.run(input, ids, scores), input, ids, scores);
    const auto context = cuda::default_context(device.index);
    std::vector<tensor::DenseTensor> fragments;
    {
        const cuda::RoutedWeightAllocationScope resident;
        for (int i = 0; i < 128; ++i)
            fragments.push_back(cuda::empty({65536}, options.dtype(tensor::kUInt8)));
    }
    context->reclaim_idle_memory();
    CUmemoryPool handle = nullptr;
    if (cuPointerGetAttribute(&handle, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                              CUdeviceptr(reinterpret_cast<std::uintptr_t>(fragments.front().data_ptr()))) !=
            CUDA_SUCCESS ||
        !handle) {
        std::cout << "SKIP shared reusable expert pages: allocations have no CUDA async pool\n";
        return;
    }
    for (std::size_t i = 1; i < fragments.size(); i += 2)
        fragments[i] = {};
    context->reclaim_idle_memory();
    const MemoryLimit restore(device);
    budget_phase(device, "reusable.before_limit");
    context->set_memory_limit(std::max(context->resident_memory_usage(), context->memory_stats().allocated) +
                              (1 << 20));
    std::uint64_t used = 0, reserved = 0;
    const auto pool = reinterpret_cast<cudaMemPool_t>(handle);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    const auto reusable = reserved - std::min(reserved, used);
    const auto available = context->available_memory();
    if (reusable <= available) {
        std::cout << "SKIP shared reusable expert pages: driver returned fragmented idle pages\n";
        return;
    }
    const auto resident = f.cache->resident_bytes(), before = f.owner.budget();
    check(resident > 0, "reusable pool fixture has no resident expert");
    budget_phase(device, "reusable.reserve");
    f.owner.workspace(available / 2);
    check(f.owner.budget() >= std::min(before, resident + std::size_t(reusable)),
          "workspace reservation discarded reusable expert pool capacity");
    check(context->available_routed_weight_memory(available / 2) >= reusable &&
              context->available_memory() >= available / 2,
          "public routed headroom ignored reusable pages or consumed the compute reserve");
    context->set_memory_limit(restore.previous);
    budget_phase(device, "reusable.restored_reference");
    f.check_result(f.run(input, ids, scores), input, ids, scores);
}

void foreign_idle_restore(tensor::Device device, cuda::Executor& executor, bool automatic) {
    constexpr std::size_t workspace = 2 << 20, idle_bytes = 64 << 20, spare = 1 << 20;
    constexpr std::size_t ceiling = 8 << 20;
    // The production Graph boundary keeps a 700 MiB driver reserve. Leave the
    // context just below that reserve while the foreign pool owns idle pages;
    // releasing those pages then gives the automatic routed budget room to
    // grow during the boundary's common prepare path.
    constexpr std::size_t driver_headroom = 700u << 20;
    const MemoryLimit restore(device);
    Loaded f(device, 128, 3 << 20);
    f.owner.prepare(Residency::Stage::loaded, device, &f.source);
    f.cache->resize(0, false);
    const auto context = cuda::default_context(device.index);
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kUInt8);
    tensor::DenseTensor scratch;
    cuda::DecodeWindow graph(mfq_current_cuda_stream());
    gguf_storage_test::capture_window(graph, [&] { scratch = cuda::full({4096}, 53, options); }, [&] { scratch = {}; });
    graph.retain_result(scratch);
    graph.run();
    executor.drain();
    context->reclaim_idle_memory();
    const auto* address = scratch.data_ptr();
    const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
    const auto reserve = automatic ? driver_headroom - spare : workspace + spare;
    context->set_memory_limit(live + idle_bytes + reserve);
    auto released = cuda::empty({std::int64_t(idle_bytes)}, options);
    CUmemoryPool handle = nullptr;
    if (cuPointerGetAttribute(&handle, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                              CUdeviceptr(reinterpret_cast<std::uintptr_t>(released.data_ptr()))) != CUDA_SUCCESS ||
        !handle) {
        std::cout << "SKIP foreign idle restore: allocations have no CUDA async pool\n";
        return;
    }
    struct Threshold {
        cudaMemPool_t pool;
        std::uint64_t previous = 0;
        explicit Threshold(cudaMemPool_t value) : pool(value) {
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &previous));
            auto retain = std::numeric_limits<std::uint64_t>::max();
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &retain));
        }
        ~Threshold() { (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &previous); }
    } threshold(reinterpret_cast<cudaMemPool_t>(handle));
    released = {};
    context->stream().synchronize();
    std::uint64_t used = 0, reserved = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(threshold.pool, cudaMemPoolAttrUsedMemCurrent, &used));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(threshold.pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    check(reserved >= used && reserved - used >= idle_bytes,
          "foreign idle restore did not retain its real released allocator pages");
    const auto policy = automatic ? decode_budget_policy(std::nullopt) : decode_budget_policy(workspace);
    f.owner.configure(automatic ? 0 : ceiling, policy, false, {});
    f.owner.finalize();
    if (automatic)
        f.cache->resize(3 << 20, false);
    const auto available = context->available_memory();
    const auto headroom = context->available_routed_weight_memory(automatic ? driver_headroom : workspace);
    const auto resident = f.cache->resident_bytes(), before = f.owner.budget();
    const auto target = automatic ? f.cache->cache_demand() : std::min(ceiling, f.cache->cache_demand());
    check(available >= workspace && resident < target && headroom < target - resident,
          "foreign idle restore did not isolate the already-sufficient compute reserve from missing routed space");
    const auto allocated = context->memory_stats().allocated;
    check(f.owner.restore_graph_residency(device, workspace), "foreign idle restore omitted the common Graph boundary");
    const auto after = f.owner.budget();
    if (automatic)
        check(after > before && after > resident + headroom,
              "Graph boundary stranded free pages in a foreign allocator despite an incomplete expert budget");
    check(after <= target && (!automatic || after == target),
          "foreign idle restore exceeded its explicit ceiling or did not recover its available auto budget");
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(threshold.pool, cudaMemPoolAttrUsedMemCurrent, &used));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(threshold.pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    check(reserved - std::min(reserved, used) < idle_bytes && scratch.data_ptr() == address &&
              context->memory_stats().allocated >= allocated,
          "foreign idle restore discarded live Graph storage or failed to release unused pool pages");
    scratch.fill_(0);
    graph.run();
    executor.drain();
    const auto actual = scratch.cpu();
    check(scratch.data_ptr() == address &&
              std::all_of(actual.data_ptr<std::uint8_t>(), actual.data_ptr<std::uint8_t>() + actual.nbytes(),
                          [](auto byte) { return byte == 53; }),
          "foreign idle restore changed a retained Graph address or replay result");
}

void late_fixed_admission_shortage(tensor::Device device, cuda::Executor& executor) {
    Loaded f(device, 64, 12 << 20);
    f.owner.prepare(Residency::Stage::loaded, device, &f.source);
    const auto context = cuda::default_context(device.index);
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kUInt8);
    cuda::DecodeWindow graph(mfq_current_cuda_stream());
    tensor::DenseTensor output;
    gguf_storage_test::capture_window(
        graph, [&] { output = cuda::full({4 << 20}, 53, options); }, [&] { output = {}; });
    graph.retain_result(output);
    graph.run();
    executor.drain();
    context->reclaim_idle_memory();
    const auto* output_address = output.data_ptr();
    const auto resident = f.cache->resident_bytes();
    check(resident > (1 << 20), "late fixed admission fixture has no reclaimable expert backing");
    const MemoryLimit restore(device);
    const auto live =
        std::max({context->resident_memory_usage(), context->memory_stats().allocated, context->local_memory_usage()});
    check(live < SIZE_MAX - (1 << 20), "late fixed admission fixture limit overflows");
    const auto limit = live + (1 << 20);
    context->set_memory_limit(limit);
    const auto required = context->available_memory() + (1 << 20);
    context->set_memory_limit(restore.previous);
    // The ordinary boundary sample fits. Only the final sample observes the
    // smaller process allowance; the helper must retry actual expert eviction.
    check(f.owner.reserve_graph_residency(device, 0, required), "late fixed admission fixture did not initially fit");
    const auto reads = f.source.reads->size();
    int samples = 0, reclaims = 0;
    const auto available = weights::detail::finish_routed_graph_reservation(
        required,
        [&] {
            if (!samples++)
                context->set_memory_limit(limit);
            return context->available_memory();
        },
        [&] { context->reclaim_idle_memory(); },
        [&] {
            ++reclaims;
            f.cache->reclaim_device(device, required, true);
        });
    check(reclaims == 1 && available >= required && f.cache->resident_bytes() < resident &&
              f.source.reads->size() == reads && context->memory_stats().allocated <= limit,
          "final Graph shortage skipped revocable expert backing, reread sources or exceeded its limit");
    output.fill_(0);
    graph.run();
    executor.drain();
    const auto actual = output.cpu();
    check(output.data_ptr() == output_address &&
              std::all_of(actual.data_ptr<std::uint8_t>(), actual.data_ptr<std::uint8_t>() + actual.nbytes(),
                          [](auto byte) { return byte == 53; }),
          "late fixed admission eviction changed a retained Graph address or replay output");

    // Hold the remaining expert views. Neither an allocator trim nor another
    // reclaim is allowed to treat those live storage aliases as free memory.
    std::vector<weights::RoutedImages> held;
    const auto addresses = f.addresses();
    for (int expert = 0; expert < f.experts; ++expert)
        for (std::size_t role = 0; role < f.banks.size(); ++role)
            if (addresses[role * f.experts + expert]) {
                const std::int64_t id = expert;
                auto images = f.cache->prepare(*f.banks[role], {&id, 1}, nullptr, false);
                images.wait();
                held.push_back(std::move(images));
            }
    context->reclaim_idle_memory();
    const auto blocked_required = context->available_memory() + (1 << 20);
    const auto kept = f.cache->resident_bytes();
    reclaims = 0;
    const auto blocked = weights::detail::finish_routed_graph_reservation(
        blocked_required, [&] { return context->available_memory(); }, [&] { context->reclaim_idle_memory(); },
        [&] {
            ++reclaims;
            f.cache->reclaim_device(device, blocked_required, true);
        });
    check(reclaims == 1 && blocked < blocked_required && f.cache->resident_bytes() == kept &&
              f.addresses() == addresses && output.data_ptr() == output_address,
          "unreclaimable final Graph shortage retried without bound or discarded live storage aliases");
    graph.run();
    executor.drain();
}

void fixed_admission_ceiling(tensor::Device device, cuda::Executor& executor) {
    Loaded f(device, 4, 1 << 20);
    f.owner.prepare(Residency::Stage::loaded, device, &f.source);
    // The only remaining GPU owners are live Graph/storage allocations;
    // optional expert eviction cannot satisfy the later shortage.
    f.cache->resize(0, false);
    const auto context = cuda::default_context(device.index);
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kUInt8);
    cuda::DecodeWindow graph(mfq_current_cuda_stream());
    graph.reserve_routed_upload(4096, device);
    tensor::DenseTensor output;
    gguf_storage_test::capture_window(
        graph, [&] { output = cuda::full({4 << 20}, 53, options); }, [&] { output = {}; });
    graph.retain_result(output);
    graph.run();
    executor.drain();
    context->reclaim_idle_memory();
    check(f.owner.reserve_graph_residency(device, 0, 8192), "ordinary fixed Graph admission was skipped");
    graph.reserve_routed_upload(8192, device);
    executor.drain();
    context->reclaim_idle_memory();
    const auto packet = graph.routed_upload();
    const auto* device_packet = packet->device.data_ptr();
    const auto* host_packet = packet->host.data_ptr();
    const auto* output_address = output.data_ptr();
    const MemoryLimit restore(device);
    const auto allocated = context->memory_stats().allocated;
    const auto live = std::max(context->resident_memory_usage(), allocated);
    constexpr std::size_t spare = 1 << 20;
    check(live <= SIZE_MAX - spare && allocated > 1, "fixed admission fixture memory limit overflows");
    const auto limit = live + spare;
    context->set_memory_limit(limit);
    // Smaller than both the device and process capacity, but larger than
    // all space obtainable without destroying a still-owned allocation.
    const auto pending = limit - allocated + 1;
    const auto memory = executor.memory(std::array{device}).front();
    check(pending < limit && pending < memory.total && context->available_memory() < pending,
          "fixed admission fixture did not isolate an unreclaimable live-storage shortage");
    const auto reads = f.source.reads->size();
    bool refused = false;
    try {
        (void)f.owner.reserve_graph_residency(device, 0, pending);
    } catch (const engine::GraphMemoryBudgetExceeded& error) {
        const auto message = std::string_view(error.what());
        refused = message.starts_with("insufficient CUDA Graph residency:") &&
                  message.find("required=") != message.npos && message.find("available=") != message.npos &&
                  message.find("pending=") != message.npos;
    }
    check(refused && packet->device.data_ptr() == device_packet && packet->host.data_ptr() == host_packet &&
              packet->device.nbytes() == 8192 && packet->host.nbytes() == 8192 && output.data_ptr() == output_address &&
              f.source.reads->size() == reads && context->memory_stats().allocated <= limit,
          "failed fixed Graph admission spent unavailable space, replaced live storage or reread experts");
    output.fill_(0);
    graph.run();
    executor.drain();
    const auto actual = output.cpu();
    check(output.data_ptr() == output_address &&
              std::all_of(actual.data_ptr<std::uint8_t>(), actual.data_ptr<std::uint8_t>() + actual.nbytes(),
                          [](auto byte) { return byte == 53; }),
          "refused fixed Graph admission invalidated a retained Graph or its output");
    context->set_memory_limit(restore.previous);
    check(f.owner.reserve_graph_residency(device, 0, 8192), "fixed Graph admission could not retry after refusal");
    graph.run();
    executor.drain();
}

void planned_upload(tensor::Device device, cuda::Executor& executor) {
    Loaded f(device, 48, 3 << 20);
    f.owner.prepare(Residency::Stage::loaded, device, &f.source);
    const auto addresses = f.addresses();
    std::vector<std::int64_t> cold;
    for (int expert = 0; expert < f.experts && cold.size() < 2; ++expert) {
        if (!addresses[expert] && !addresses[f.experts + expert] && !addresses[2 * f.experts + expert])
            cold.push_back(expert);
    }
    check(cold.size() == 2, "planned upload fixture requires two nonresident experts");

    const auto peak = [&](std::int64_t rows) {
        cuda::RoutedGraphRequirements requirements;
        check(cuda::routed_graph_requirements(f.gate_up, f.down, std::nullopt, device, rows, 1, 1, &requirements) &&
                  requirements.peak_images > 0,
              "planned upload scenario has no routed staging requirements");
        return requirements.peak_images;
    };

    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
    const auto small = peak(1), large = peak(2);
    check(large > small, "planned upload fixture does not exercise growth");
    cuda::DecodeWindow head(mfq_current_cuda_stream()), tail(mfq_current_cuda_stream());
    head.reserve_routed_upload(0, device);
    const auto packet = head.routed_upload();
    check(!packet->host.defined() && !packet->device.defined(), "empty plan reserved upload memory");
    head.reserve_routed_upload(small, device);
    auto old_device = packet->device;
    auto old_host = packet->host;
    auto input = cuda::full({1, Loaded::width}, .0001, options);
    auto ids = cuda::full({1, 1}, cold[0], options.dtype(tensor::kInt32));
    auto scores = cuda::ones({1, 1}, options.dtype(tensor::kFloat32));
    auto output = cuda::empty_like(input);
    const auto* output_address = output.data_ptr();
    gguf_storage_test::capture_window(head, [&] { output.copy_(f.run(input, ids, scores)); });
    for (auto& [_, stage] : cuda::RoutedGraphRegistry::of(head).layers)
        stage->pcie_fraction = 1.0;
    check(packet->device.data_ptr() == old_device.data_ptr() && packet->host.data_ptr() == old_host.data_ptr() &&
              packet->device.nbytes() == small && packet->host.nbytes() == small,
          "first capture replaced its admitted upload allocation");
    const auto before_first = f.cache->streamed_bytes();
    head.run();
    check(f.cache->streamed_bytes() > before_first, "first Graph did not exercise its upload allocation");

    tail.share_pool(head);
    check(tail.routed_upload() == packet, "Graph variants do not share a routed upload owner");
    tail.reserve_routed_upload(large, device);
    const auto* grown_host = packet->host.data_ptr();
    const auto* grown_device = packet->device.data_ptr();
    check(grown_host != old_host.data_ptr() && grown_device != old_device.data_ptr() &&
              packet->host.nbytes() == large && packet->device.nbytes() == large,
          "larger admitted variant did not grow both upload buffers");
    old_device = {};
    old_host = {};
    auto tail_input = cuda::full({2, Loaded::width}, .0002, options);
    auto tail_ids = cuda::full({2, 1}, cold[0], options.dtype(tensor::kInt32));
    tail_ids.select(0, 1).fill_(cold[1]);
    auto tail_scores = cuda::ones({2, 1}, options.dtype(tensor::kFloat32));
    auto tail_output = cuda::empty_like(tail_input);
    gguf_storage_test::capture_window(tail, [&] { tail_output.copy_(f.run(tail_input, tail_ids, tail_scores)); });
    for (auto& [_, stage] : cuda::RoutedGraphRegistry::of(tail).layers)
        stage->pcie_fraction = 1.0;
    head.reserve_routed_upload(small, device);
    check(packet->device.data_ptr() == grown_device && packet->host.data_ptr() == grown_host,
          "capture or smaller reservation replaced the grown upload allocation");
    tail.run();

    input.fill_(.00015);
    ids.fill_(cold[1]);
    const auto before_replay = f.cache->streamed_bytes();
    head.run();
    executor.drain();
    check(output.data_ptr() == output_address && f.cache->streamed_bytes() > before_replay,
          "retained Graph did not replay its changed route through the grown allocation");
    f.check_result(output, input, ids, scores);
    f.check_result(tail_output, tail_input, tail_ids, tail_scores);
}

void workspace_budget(tensor::Device device, cuda::Executor& executor, bool before_first_replay = false) {
    budget_phase(device, "workspace.begin");
    constexpr std::size_t installed_reserve = 700u << 20, pending_upload = 256 << 10;
    // Unlike the reusable-pool case, this graph must stage a partial resident
    // set. A full bank is correctly pinned for the graph's entire lifetime.
    Loaded f(device, 48, 3 << 20);
    if (before_first_replay)
        f.owner.configure(f.configured_budget, decode_budget_policy(std::nullopt), false, {});
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
    auto input = cuda::full({1, Loaded::width}, .0001, options);
    auto ids = cuda::zeros({1, 1}, options.dtype(tensor::kInt32));
    auto tail_ids = cuda::full({1, 1}, 47, options.dtype(tensor::kInt32));
    auto scores = cuda::ones({1, 1}, options.dtype(tensor::kFloat32));
    const auto context = cuda::default_context(device.index);
    if (const auto physical = cuda::physical_device_memory_stats(device.index))
        check(physical->total > 0 && physical->free <= physical->total && physical->used <= physical->total,
              "driver-wide VRAM accounting returned invalid sizes");
    f.owner.prepare(Residency::Stage::loaded, device, &f.source);
    budget_phase(device, "workspace.loaded");
    check(f.cache->cache_demand() > f.owner.budget() && f.cache->resident_view_availability(f.banks) ==
                                                            weights::RoutedExpertCache::ResidentViewAvailability::none,
          "workspace fixture unexpectedly fits a complete fixed-view expert bank");
    auto output = cuda::empty_like(input), tail_output = cuda::empty_like(input);
    cuda::DecodeWindow graph(mfq_current_cuda_stream()), tail_graph(mfq_current_cuda_stream());
    gguf_storage_test::capture_window(graph, [&] { output.copy_(f.run(input, ids, scores)); });
    gguf_storage_test::capture_window(tail_graph, [&] { tail_output.copy_(f.run(input, tail_ids, scores)); });
    budget_phase(device, "workspace.captured");
    graph.run();
    if (!before_first_replay)
        tail_graph.run();
    executor.drain();
    f.check_result(output, input, ids, scores);
    if (!before_first_replay)
        f.check_result(tail_output, input, tail_ids, scores);
    // Price the retained graphs, not extra eager-oracle work, against the low
    // cap. Keep independent sequential references on CPU for every changed
    // activation and route that will be replayed under that cap.
    std::array<tensor::DenseTensor, 3> head_reference, tail_reference;
    for (int step = 0; step < 3; ++step) {
        input.fill_(.0001 + .00003 * step);
        ids.fill_(step);
        tail_ids.fill_(47 - step);
        head_reference[step] = f.reference(input, ids, scores).cpu();
        tail_reference[step] = f.reference(input, tail_ids, scores).cpu();
    }
    executor.drain();
    context->reclaim_idle_memory();
    const auto before = f.addresses();
    std::map<const void*, std::size_t> backings;
    weights::RoutedResidentSnapshot storage_snapshot;
    f.cache->visit_resident(f.banks, storage_snapshot, [&](auto, auto, const tensor::DenseTensor* image) {
        if (image)
            backings.emplace(image->storage()->base, image->storage()->bytes);
    });
    const auto resident_before = f.cache->resident_bytes(), lendable_before = f.cache->lendable_bytes(device);
    check(resident_before > (1 << 20) && lendable_before > (1 << 20),
          "workspace fixture has no releasable expert backing");
    const MemoryLimit restore(device);
    constexpr std::size_t shortfall = 1 << 20;
    const auto spare = before_first_replay ? installed_reserve - shortfall : 4u << 20;
    budget_phase(device, "workspace.before_limit");
    const auto pressure_limit = std::max(context->resident_memory_usage(), context->memory_stats().allocated) + spare;
    context->set_memory_limit(pressure_limit);
    const auto available = context->available_memory();
    const auto requested = before_first_replay ? installed_reserve + pending_upload : available + shortfall;
    check(available < requested, "workspace fixture did not create physical memory pressure");
    budget_phase(device, "workspace.reserve");
    const auto* head_address = output.data_ptr();
    const auto* tail_address = tail_output.data_ptr();
    std::optional<Residency::Routes> pending;
    if (before_first_replay) {
        pending.emplace();
        pending->begin(f.owner, 1);
        const auto cache_budget = f.owner.budget();
        const auto reads = f.source.reads->size();
        const auto bytes = f.cache->streamed_bytes();
        const auto refill = metric(*f.cache, "gguf_decode_residency_restored_bytes");
        check(f.owner.reserve_graph_residency(device, 0, pending_upload), "reserve-only Graph boundary was skipped");
        check(f.owner.budget() <= cache_budget && f.source.reads->size() == reads &&
                  f.cache->streamed_bytes() == bytes &&
                  metric(*f.cache, "gguf_decode_residency_restored_bytes") == refill,
              "reserve-only Graph boundary grew or refilled expert residency");
        bool still_pending = false;
        try {
            Residency::Routes second;
            second.begin(f.owner, 1);
        } catch (const std::logic_error& error) {
            still_pending = std::string_view(error.what()) == "speculative routes already pending";
        }
        check(still_pending, "reserve-only Graph boundary consumed pending speculative routes");
    } else {
        f.owner.workspace(requested);
    }
    budget_phase(device, "workspace.reserved");
    check(context->available_memory() >= requested, "shared workspace pressure did not release physical expert pages");
    check(f.cache->resident_bytes() < resident_before && f.cache->lendable_bytes(device) < lendable_before,
          "workspace pressure retained every revocable expert image");
    if (backings.size() > 1)
        check(f.cache->resident_bytes() > 0, "small workspace pressure discarded every independent expert segment");
    const auto after = f.addresses();
    for (std::size_t i = 0; i < after.size(); ++i)
        check(!after[i] || after[i] == before[i], "workspace reclamation rebuilt an unaffected resident image");
    // Two independently retained graphs must survive physical cache shrink.
    // Vary both activation and selected expert; compare every replay with its
    // independently computed sequential projection oracle.
    for (int step = 0; step < 3; ++step) {
        std::cerr << "decode_budget replay_step=" << step << std::endl;
        budget_phase(device, "workspace.fill");
        input.fill_(.0001 + .00003 * step);
        ids.fill_(step);
        tail_ids.fill_(47 - step);
        budget_phase(device, "workspace.graph_head");
        graph.run();
        budget_phase(device, "workspace.graph_tail");
        tail_graph.run();
        executor.drain();
        if (pending) {
            const std::array<std::uint8_t, 1> accepted{1};
            pending->resolve(accepted);
            pending.reset();
        }
        check(output.data_ptr() == head_address && tail_output.data_ptr() == tail_address,
              "physical expert reclamation changed a retained Graph address");
        budget_phase(device, "workspace.compare_head");
        f.check_expected(output, head_reference[step]);
        budget_phase(device, "workspace.compare_tail");
        f.check_expected(tail_output, tail_reference[step]);
    }
    budget_phase(device, "workspace.restore");
    context->set_memory_limit(restore.previous);
    if (before_first_replay)
        check(f.owner.restore_graph_residency(device, 0), "resolved Graph boundary did not restore residency");
    else
        f.owner.prepare(Residency::Stage::decode, device, nullptr, 0);
    check(f.cache->resident_bytes() > 0 && f.cache->resident_bytes() <= f.owner.budget() &&
              f.owner.budget() <= f.configured_budget,
          "decode refill ignored its configured cache ceiling");
    for (int expert = 0; expert < f.experts; ++expert) {
        ids.fill_(expert);
        graph.run();
        executor.drain();
        f.check_result(output, input, ids, scores);
    }
    const auto addresses = f.addresses();
    const auto reads = f.source.reads->size();
    const auto transferred = f.cache->streamed_bytes();
    f.owner.prepare(Residency::Stage::decode, device, nullptr, 0);
    f.owner.prepare(Residency::Stage::decode, device, nullptr, SIZE_MAX);
    check(f.source.reads->size() == reads && f.cache->streamed_bytes() == transferred && f.addresses() == addresses &&
              f.cache->resident_bytes() <= f.owner.budget(),
          "repeated or saturated decode reserve rebuilt images, reread the source or exceeded its budget");
    graph.run();
    tail_graph.run();
    executor.drain();
    f.check_result(output, input, ids, scores);
    f.check_result(tail_output, input, tail_ids, scores);
}

} // namespace routed_decode_budget_detail

// Existing public tests cover unique RAM/GPU copies, held-image eviction,
// overwritten loans, resized caps and displaced checkpoint recovery. This
// helper adds the missing decode-boundary and physical-allocation regressions.
void verify_routed_decode_budget(cuda::Executor& executor) {
    using namespace routed_decode_budget_detail;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    transition_coverage(device);
    lazy_admission(device);
    recovery_retry(device);
    std::cout << "Shared decode RAM coverage, lazy complete-expert admission and partial-source retry PASS\n";
    reusable_pool_budget(device);
    foreign_idle_restore(device, executor, true);
    foreign_idle_restore(device, executor, false);
    late_fixed_admission_shortage(device, executor);
    fixed_admission_ceiling(device, executor);
    planned_upload(device, executor);
    workspace_budget(device, executor);
    workspace_budget(device, executor, true);
    executor.drain();
    std::cout << "Shared decode partial-history/lazy admission, source-failure retry, reusable pages and physical "
                 "workspace/Graph budget PASS\n";
}

} // namespace tyloi::cuda::test
