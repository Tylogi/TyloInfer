#include "qsa_tq_cache_cases.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq_capability.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>

namespace qsa_tq_cache_runtime {

void check_attention_capability_errors() {
    using tyloinfer::qsa::detail::MmaCapability;
    using tyloinfer::qsa::detail::query_mma_capability;
    struct Api {
        int calls = 0, fail_at = 0, cleared = 0, current_device = 0, major = 8, ptx = 80, limit = 65536, blocks = 3;
        std::size_t local = 0;
        cudaError_t failure = cudaErrorMemoryAllocation;
        cudaError_t next() { return ++calls == fail_at ? failure : cudaSuccess; }
        cudaError_t device(int* value) {
            *value = current_device;
            return next();
        }
        cudaError_t attribute(int* value, cudaDeviceAttr attribute, int) {
            *value = attribute == cudaDevAttrComputeCapabilityMajor         ? major
                     : attribute == cudaDevAttrMaxSharedMemoryPerBlockOptin ? limit
                                                                            : 16;
            return next();
        }
        cudaError_t function(cudaFuncAttributes* value, const void*) {
            value->localSizeBytes = local;
            value->ptxVersion = ptx;
            return next();
        }
        cudaError_t dynamic_shared(const void*, int) { return next(); }
        cudaError_t occupancy(int* value, const void*, int) {
            *value = blocks;
            return next();
        }
        void clear_unsupported() { ++cleared; }
    };
    const auto probe = [](MmaCapability& cache, Api& api) {
        return query_mma_capability(cache, api, nullptr, 1024, 8, true, true);
    };
    // Each actual query can fail, including device selection and occupancy.
    // The next call must retry the production helper rather than a cached false.
    for (int failed = 1; failed <= 7; ++failed) {
        MmaCapability cache;
        Api api;
        api.fail_at = failed;
        if (probe(cache, api) != cudaErrorMemoryAllocation || cache.device != -1 || api.cleared)
            throw std::runtime_error("QSA capability swallowed or cached a temporary query failure");
        api.fail_at = 0;
        if (probe(cache, api) != cudaSuccess || !cache.available || cache.resident_blocks != 3 ||
            cache.multiprocessors != 16)
            throw std::runtime_error("QSA capability did not recover after a temporary query failure");
        const int calls = api.calls;
        if (probe(cache, api) != cudaSuccess || api.calls != calls + 1)
            throw std::runtime_error("QSA capability failed to cache its completed successful query");
    }
    for (int rejection = 0; rejection < 7; ++rejection) {
        MmaCapability cache;
        Api api;
        if (rejection == 0)
            api.major = 7;
        if (rejection == 1)
            api.limit = 512;
        if (rejection == 2)
            api.local = 4;
        if (rejection == 3)
            api.blocks = 1;
        if (rejection == 4) {
            api.fail_at = 5;
            api.failure = cudaErrorNoKernelImageForDevice;
        }
        if (rejection == 5) {
            api.fail_at = 5;
            api.failure = cudaErrorInvalidDeviceFunction;
        }
        if (rejection == 6)
            api.ptx = 70;
        if (probe(cache, api) != cudaSuccess || cache.device != 0 || cache.available ||
            api.cleared != (rejection == 4 || rejection == 5))
            throw std::runtime_error("QSA capability mishandled a completed resource/image rejection");
        const int calls = api.calls;
        if (probe(cache, api) != cudaSuccess || api.calls != calls + 1)
            throw std::runtime_error("QSA capability did not cache a stable rejection");
    }
    MmaCapability cache;
    Api api;
    if (probe(cache, api) != cudaSuccess || !cache.available)
        throw std::runtime_error("QSA capability fixture failed");
    api.current_device = 1;
    api.fail_at = api.calls + 5;
    api.failure = cudaErrorLaunchFailure;
    if (probe(cache, api) != cudaErrorLaunchFailure || cache.device != 0 || !cache.available || api.cleared)
        throw std::runtime_error("QSA capability cleared an execution failure or poisoned the other device's cache");
    api.fail_at = 0;
    if (probe(cache, api) != cudaSuccess || cache.device != 1 || !cache.available)
        throw std::runtime_error("QSA capability did not retry device-specific failure");
    for (int ptx : {60, 70}) {
        MmaCapability wmma;
        Api image;
        image.ptx = ptx;
        if (query_mma_capability(wmma, image, nullptr, 1024, 7, false, false) != cudaSuccess ||
            wmma.available != (ptx == 70))
            throw std::runtime_error("QSA WMMA capability ignored its compiled virtual architecture");
    }
}

int planned_attention_partitions(int queries, int heads, int kv_heads, int padded, int count, bool fp16, bool fp16_math,
                                 bool snapshots) {
    int parts = 0;
    const auto error = tyloinfer::qsa::tq_attention_partitions(queries, heads, kv_heads, padded, count, fp16, fp16_math,
                                                               &parts, snapshots);
    if (error)
        throw std::runtime_error(cudaGetErrorString(cudaError_t(error)));
    return parts;
}

void check_attention_partitions() {
    namespace tq = tyloinfer::qsa;
    int cases = 0;
    for (int width : {256, 512, 1024})
        for (int ratio : {2, 4, 6, 8, 12, 24})
            for (int queries : {1, 2, 3, 4, 8, 9, 64})
                for (int count : {1, 3, 7, 65, 129, 513}) {
                    const int heads = 3 * ratio;
                    const int exact = planned_attention_partitions(queries, heads, 3, width, count, false, false);
                    if (exact != std::min(queries > 8 ? 4 : 64, count))
                        throw std::runtime_error("FP32 partition fallback changed");
                    const int single = planned_attention_partitions(1, heads, 3, width, count, true, false);
                    for (bool snapshots : {false, true}) {
                        const int half =
                            planned_attention_partitions(queries, heads, 3, width, count, true, false, snapshots);
                        const int allowed =
                            planned_attention_partitions(queries, heads, 3, width, count, false, true, snapshots);
                        if (half != allowed || half <= 0 || half > std::min(count, 128))
                            throw std::runtime_error("QSA partition bounds/math mismatch");
                        if (queries > 8 && half != std::min(4, count))
                            throw std::runtime_error("Prefill partitions changed");
                        if (!snapshots && queries <= 8 && half > single)
                            throw std::runtime_error("More queries increased partition storage");
                        ++cases;
                    }
                }
    int invalid = 123;
    if (tq::tq_attention_partitions(0, 6, 2, 256, 513, true, false, &invalid) != int(cudaErrorInvalidValue) ||
        invalid ||
        tq::tq_attention_partitions(1, 5, 2, 256, 513, true, false, &invalid) != int(cudaErrorInvalidValue) ||
        tq::tq_attention_partitions(1, 6, 2, 255, 513, true, false, &invalid) != int(cudaErrorInvalidValue))
        throw std::runtime_error("Invalid QSA partition geometry accepted");
    std::cerr << "adaptive QSA resource partition bounds, FP32 fallback, all head widths and query counts PASS cases="
              << cases << '\n';
}

void check_mass_observation() {
    namespace tq = tyloinfer::qsa;
    constexpr int queries = 2, padded = 256, parts = 4;
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    const auto bytes = f.dtype(::tyloi::kUInt8);
    const std::vector<int64_t> positions{9, 111};
    auto pos = ::tyloi::cuda::tensor(positions, f.dtype(::tyloi::kInt64));
    for (const auto [width, count] : {std::pair{17, 37}, std::pair{32, 515}, std::pair{256, 37}})
        for (int heads : {1, 3, 10, 24}) {
            const int blocks = 2 * count;
            const int kv_heads = heads == 10 ? 2 : 1;
            auto payload = ::tyloi::cuda::ones({4 * kv_heads * padded}, f.dtype(::tyloi::kFloat16));
            std::vector<tq::TqBlockView> views(blocks);
            for (auto& view : views) {
                view.key = view.value = static_cast<const uint8_t*>(payload.data_ptr());
                view.key_bits = view.value_bits = 0;
            }
            std::vector<tq::SelectedBlock> selected(queries * count);
            std::vector<float> expected_hits(blocks), expected_mass(blocks);
            for (int q = 0; q < queries; ++q) {
                int denominator = 0;
                for (int slot = 0; slot < count; ++slot) {
                    auto& b = selected[q * count + slot];
                    b.id = slot % 7 == 0 ? -1 : 2 * slot;
                    b.token_mask = slot % 5 == 0 ? 5u : 15u;
                    if (slot == count - 1) {
                        b.id = 2;
                        b.token_mask = 15;
                    }
                    for (int t = 0; t < 4; ++t)
                        if (b.id >= 0 && (b.token_mask & (1u << t)) && b.id * 4 + t <= positions[q])
                            ++denominator;
                }
                for (int slot = 0; slot < count; ++slot) {
                    const auto b = selected[q * count + slot];
                    int visible = 0;
                    for (int t = 0; t < 4; ++t)
                        if (b.id >= 0 && (b.token_mask & (1u << t)) && b.id * 4 + t <= positions[q])
                            ++visible;
                    if (visible) {
                        expected_hits[b.id] += 1;
                        expected_mass[b.id] += float(visible) / denominator;
                    }
                }
            }
            const auto upload = [&](const auto& values) {
                auto host =
                    ::tyloi::cuda::empty({int64_t(values.size() * sizeof(values[0]))}, bytes.device(::tyloi::kCPU));
                if (!host.data_ptr() || !values.data())
                    throw std::runtime_error("QSA upload fixture has no storage");
                std::memcpy(host.data_ptr(), values.data(), size_t(host.numel()));
                return host.to(::tyloi::kCUDA);
            };
            auto table = upload(views), selection = upload(selected);
            auto query = ::tyloi::cuda::zeros({queries, heads, width}, f), signs = ::tyloi::cuda::ones({padded}, f),
                 relative = ::tyloi::cuda::zeros({65536}, f.dtype(::tyloi::kFloat16));
            auto output = ::tyloi::cuda::empty_like(query),
                 rotated = ::tyloi::cuda::empty({queries * heads * padded}, f);
            auto partial = ::tyloi::cuda::empty({queries * heads * parts * padded}, f),
                 stats = ::tyloi::cuda::empty({queries * heads * parts * 2}, f);
            auto block_mass = ::tyloi::cuda::empty({queries * heads * count}, f),
                 norm = ::tyloi::cuda::empty({queries * heads}, f);
            auto hits = ::tyloi::cuda::zeros({blocks}, f), mass = ::tyloi::cuda::zeros({blocks}, f);
            auto packed =
                width % 32
                    ? ::tyloi::DenseTensor{}
                    : ::tyloi::cuda::empty({int64_t(tyloi::cuda::gguf::q8_row_bytes(queries * heads * width))}, bytes);
            ::tyloi::DenseTensor reference, packed_reference;
            for (bool observe_mass : {true, false}) {
                hits.zero_();
                mass.zero_();
                const int status = tq::tq_sparse_attention(
                    query.data_ptr(), signs.data_ptr<float>(), signs.data_ptr<float>(),
                    static_cast<const uint16_t*>(relative.data_ptr()),
                    static_cast<const tq::TqBlockView*>(table.data_ptr()),
                    static_cast<const tq::SelectedBlock*>(selection.data_ptr()), pos.data_ptr<int64_t>(),
                    output.data_ptr(), rotated.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(),
                    observe_mass ? block_mass.data_ptr<float>() : nullptr,
                    observe_mass ? norm.data_ptr<float>() : nullptr, hits.data_ptr<float>(),
                    observe_mass ? mass.data_ptr<float>() : nullptr, queries, heads, kv_heads, width, padded, count,
                    parts, heads * width, width, mfq_current_cuda_stream(), false, nullptr, false, false, 0, 0, false,
                    false, false, packed.defined() ? packed.data_ptr() : nullptr);
                if (status)
                    throw std::runtime_error(cudaGetErrorString(cudaError_t(status)));
                auto actual_hits = hits.cpu(), actual_mass = mass.cpu();
                for (int b = 0; b < blocks; ++b)
                    if (actual_hits.data_ptr<float>()[b] != expected_hits[b] ||
                        std::abs(actual_mass.data_ptr<float>()[b] - (observe_mass ? expected_mass[b] : 0.f)) > 2e-6)
                        throw std::runtime_error("QSA history mass differs from uniform causal reference");
                auto result = output.cpu();
                if (observe_mass)
                    reference = result;
                else if (!reference.data_ptr() || !result.data_ptr() || reference.nbytes() != result.nbytes() ||
                         std::memcmp(reference.data_ptr(), result.data_ptr(), result.nbytes()) != 0)
                    throw std::runtime_error("Selection-only observation changed attention output");
                if (packed.defined()) {
                    auto actual = packed.cpu();
                    if (observe_mass)
                        packed_reference = actual;
                    else if (!packed_reference.data_ptr() || !actual.data_ptr() ||
                             packed_reference.nbytes() != actual.nbytes() ||
                             std::memcmp(packed_reference.data_ptr(), actual.data_ptr(), actual.nbytes()) != 0)
                        throw std::runtime_error("Selection-only observation changed Q8 attention output");
                }
            }
        }
    std::cerr << "adaptive QSA history head reduction, partial masks, invalid/future and duplicate blocks PASS\n";
}
void check_selected_blocks() {
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    int cases = 0;
    using Pair = std::pair<int, uint32_t>;
    const auto test = [&](int pools, int pool, int budget, const std::vector<int64_t>& position, int pattern) {
        const int count = std::min(pools, budget / pool), columns = budget + pool - 1,
                  slots = (columns + pool - 1) / pool, rows = int(position.size());
        std::vector<float> input(rows * pools);
        for (int i = 0; i < int(input.size()); ++i)
            input[i] = pattern == 0   ? std::sin(float(i) * .31f)
                       : pattern == 1 ? float((i * 17) % 7)
                       : pattern == 2 ? (i & 1 ? -0.f : 0.f)
                       : i % 7 == 0   ? std::numeric_limits<float>::infinity()
                       : i % 11 == 0  ? -std::numeric_limits<float>::infinity()
                                      : float(i % 3);
        auto scores = ::tyloi::cuda::tensor(input, options).reshape({1, rows, pools});
        auto positions = ::tyloi::cuda::tensor(position, options.dtype(::tyloi::kInt64));
        auto old = mfq_qwen4_exp::live_topk_selected_tokens(scores, positions, pool, count, budget).cpu().contiguous();
        auto blocks =
            mfq_qwen4_exp::live_topk_selected_blocks(scores, positions, pool, count, budget).cpu().contiguous();
        for (int row = 0; row < rows; ++row) {
            std::vector<Pair> expected, actual;
            for (int slot = 0; slot < slots; ++slot) {
                int id = -1;
                uint32_t mask = 0;
                for (int t = 0; t < pool && slot * pool + t < columns; ++t) {
                    const int token = old.data_ptr<int32_t>()[row * columns + slot * pool + t];
                    if (token >= 0) {
                        id = token / pool;
                        mask |= 1u << (token % pool);
                    }
                }
                if (id >= 0 && mask)
                    expected.emplace_back(id, mask);
                const auto* x = blocks.data_ptr<int32_t>() + (row * slots + slot) * 2;
                if (x[0] >= 0 && x[1])
                    actual.emplace_back(x[0], uint32_t(x[1]));
            }
            std::sort(expected.begin(), expected.end());
            std::sort(actual.begin(), actual.end());
            if (actual != expected) {
                std::cerr << "Mismatch pools=" << pools << " pool=" << pool << " budget=" << budget
                          << " pattern=" << pattern << " row=" << row << " pos=" << position[row]
                          << " expected=" << expected.size() << " actual=" << actual.size() << std::endl;
                std::vector<Pair> missing, extra;
                std::set_difference(expected.begin(), expected.end(), actual.begin(), actual.end(),
                                    std::back_inserter(missing));
                std::set_difference(actual.begin(), actual.end(), expected.begin(), expected.end(),
                                    std::back_inserter(extra));
                for (int i = 0; i < int(std::min(std::size_t(8), missing.size())); ++i)
                    std::cerr << " missing " << missing[i].first << ":" << missing[i].second;
                for (int i = 0; i < int(std::min(std::size_t(8), extra.size())); ++i)
                    std::cerr << " extra " << extra[i].first << ":" << extra[i].second;
                std::cerr << std::endl;
                throw std::runtime_error("threshold top-k set differs from original sorted token selection");
            }
            if (count <= 1024) {
                expected.clear();
                const auto p = position[row];
                const int available = std::min(pools, int((p + 1) / pool));
                if (p + 1 <= budget) {
                    for (int id = 0; int64_t(id) * pool <= p; ++id) {
                        const int n = int(std::min(int64_t(pool), p + 1 - int64_t(id) * pool));
                        expected.emplace_back(id, n == 32 ? 0xffffffffu : (1u << n) - 1);
                    }
                } else {
                    std::vector<int> ranked(available);
                    for (int i = 0; i < available; ++i)
                        ranked[i] = i;
                    std::stable_sort(ranked.begin(), ranked.end(),
                                     [&](int a, int b) { return input[row * pools + a] > input[row * pools + b]; });
                    for (int i = 0; i < count; ++i)
                        expected.emplace_back(ranked[i], pool == 32 ? 0xffffffffu : (1u << pool) - 1);
                    if ((p + 1) % pool)
                        expected.emplace_back(int((p + 1) / pool), (1u << int((p + 1) % pool)) - 1);
                }
                std::sort(expected.begin(), expected.end());
                if (actual != expected)
                    throw std::runtime_error("threshold selected set differs from independent CPU stable sort");
            }
        }
        ++cases;
    };
    for (int pattern : {0, 1, 2, 3})
        for (int pool : {1, 4, 8, 32})
            for (int pools : {1, 129, 4096, 8193})
                for (int budget : {4, 32, 2048, 6144}) {
                    if (budget % pool)
                        continue;
                    std::vector<int64_t> position;
                    for (int64_t p : {0, 1, 2, 3, 31, 32, 2047, 2048, 2050, 2051, 12289})
                        position.push_back(std::min(p, int64_t(pool) * pools - 1));
                    test(pools, pool, budget, position, pattern);
                }
    // Exercise both sides of every per-thread threshold storage capacity.
    for (int pools : {257, 511, 513, 1024, 1025, 2048, 2049})
        for (int pattern : {0, 1})
            for (int budget : {32, 2048})
                test(pools, 4, budget, {int64_t(pools) * 4 - 1}, pattern);
    for (int pools : {65536, 262144})
        for (int pattern : {0, 1})
            test(pools, 4, 2048, {int64_t(pools) * 4 - 2}, pattern);
    for (int pattern : {0, 1, 2, 3})
        test(8193, 4, 4096, {32770}, pattern);
    struct SelectionMode {
        static const char* name() { return "TYLOINFER_QSA_LIVE_TOPK"; }
        std::optional<std::string> saved = tyloi::cuda::env_value(name());
        ~SelectionMode() {
            if (saved)
                tyloi::cuda::env_set(name(), saved->c_str());
            else
                tyloi::cuda::env_clear(name());
        }
    } selection_mode;
    const auto test_workspace = [&](int rows, int pools, std::array<std::size_t, 4> expected, bool known) {
        constexpr int pool = 4, count = 512, budget = count * pool;
        const auto workspace = mfq_qwen4_exp::live_topk_selected_blocks_workspace(rows, pools, count);
        if (workspace.known != known || workspace.allocations != expected ||
            workspace.bytes() != expected[0] + expected[1] + expected[2] + expected[3])
            throw std::runtime_error("selected-block TopK candidate memory differs from its live rounds");
        const auto scores = tyloi::cuda::zeros({1, rows, pools}, options);
        // Equal scores near the tail exercise tie ordering and partial causal blocks.
        const auto end = int64_t(pools) * pool;
        const auto positions = tyloi::cuda::arange(end - rows, end, options.dtype(tyloi::kInt64));
        const auto dynamic = mfq_qwen4_exp::live_topk_selected_blocks(scores, positions, pool, count, budget);
        constexpr int guard = alignof(std::int32_t);
        const auto bytes = static_cast<int64_t>(dynamic.nbytes());
        const auto storage = tyloi::cuda::full({bytes + guard * 2}, 173, options.dtype(tyloi::kUInt8));
        const auto out = storage.narrow(0, guard, bytes);
        const auto selected = mfq_qwen4_exp::live_topk_selected_blocks(scores, positions, pool, count, budget, out);
        if (selected.data_ptr() != out.data_ptr() || selected.sizes() != dynamic.sizes() ||
            selected.scalar_type() != tyloi::kInt32 ||
            std::memcmp(selected.cpu().data_ptr(), dynamic.cpu().data_ptr(), dynamic.nbytes()) != 0)
            throw std::runtime_error("TopK changed selected blocks or ignored its preallocated output");
        const auto checked = storage.cpu();
        for (int i = 0; i < guard; ++i)
            if (checked.data_ptr<std::uint8_t>()[i] != 173 ||
                checked.data_ptr<std::uint8_t>()[bytes + guard + i] != 173)
                throw std::runtime_error("TopK wrote outside its borrowed output view");
        ++cases;
    };
    tyloi::cuda::env_set(SelectionMode::name(), "1");
    test_workspace(1, 4096, {}, true);
    test_workspace(97, 4097, {397312, 794624, 0, 0}, true);
    test_workspace(96, 65536, {3145728, 6291456, 393216, 786432}, true);
    test_workspace(192, 65611, {6684672, 13369344, 1179648, 2359296}, true);
    tyloi::cuda::env_set(SelectionMode::name(), "0");
    test_workspace(2, 4097, {}, false);
    std::cout << "threshold top-k independent CPU/reference sets,stable ties,signed zero,Inf,causal "
                 "tail,multi-stage,1M context PASS cases="
              << cases << std::endl;
}

} // namespace qsa_tq_cache_runtime
