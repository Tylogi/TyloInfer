#include <limits>
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq_capability.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/hy4_flash/attention.h"
#include "engine/backends/cuda/ops/attention/kv/storage.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/state/kv/offload.h"
#include "engine/state/kv/qsa/session.h"
#include "engine/ops/ops.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>

template <class Forward> void capture(tyloi::cuda::DecodeWindow& window, Forward forward) {
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            forward();
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (!warm)
            break;
        recording->pause();
        recording->resume();
    }
    recording->complete();
}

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
                                 bool snapshots = false) {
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
                else if (std::memcmp(reference.data_ptr(), result.data_ptr(), result.nbytes()))
                    throw std::runtime_error("Selection-only observation changed attention output");
                if (packed.defined()) {
                    auto actual = packed.cpu();
                    if (observe_mass)
                        packed_reference = actual;
                    else if (std::memcmp(packed_reference.data_ptr(), actual.data_ptr(), actual.nbytes()))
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

void set_directory(const std::string& path) {
#ifdef _WIN32
    _putenv_s("TYLOINFER_QSA_TQ_DIRECTORY", path.c_str());
    _putenv_s("TYLOINFER_QSA_TQ_BUDGET_BYTES", "0");
#else
    setenv("TYLOINFER_QSA_TQ_DIRECTORY", path.c_str(), 1);
    setenv("TYLOINFER_QSA_TQ_BUDGET_BYTES", "0", 1);
#endif
}
void check(int heads, int width, bool gated = false, bool half = false, bool ssd = true) {
    constexpr int kv_heads = 2, index_width = 13;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    tyloi::cuda::QsaTqCache cache(64, heads, kv_heads, width, 3, index_width, 32, options, ssd);
    std::vector<float> source(20 * kv_heads * width);
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = std::sin(float(i) * .13f) * .04f;
    auto values = ::tyloi::cuda::tensor(source, options).reshape({1, 20, kv_heads, width});
    if (half) {
        auto strided = ::tyloi::cuda::zeros({1, 20, kv_heads, 2 * width}, options.dtype(::tyloi::kFloat16))
                           .narrow(3, width, width);
        strided.copy_(values);
        values = strided;
    }
    const auto append = [&](int start, int count) {
        auto q =
            ::tyloi::cuda::zeros({1, heads, count, width}, options.dtype(half ? ::tyloi::kFloat16 : ::tyloi::kFloat32));
        auto v = values.narrow(1, start, count);
        auto raw = ::tyloi::cuda::zeros({1, count, index_width}, options),
             iq = ::tyloi::cuda::zeros({1, count, 3, index_width}, options);
        auto positions =
            ::tyloi::cuda::arange(start, start + count, options.dtype(::tyloi::kInt64)).reshape({1, count});
        auto gate = gated ? ::tyloi::cuda::full({1, count, heads, 2 * width}, 1.5,
                                                options.dtype(half ? ::tyloi::kFloat16 : ::tyloi::kFloat32))
                                .narrow(3, width, width)
                          : ::tyloi::DenseTensor{};
        auto destination = ::tyloi::cuda::empty({1, count, heads * width},
                                                options.dtype(half ? ::tyloi::kFloat16 : ::tyloi::kFloat32));
        auto output = cache
                          .forward(
                              q, v, v, iq, raw, positions,
                              [&](const auto& x, const auto&) {
                                  return ::tyloi::cuda::zeros({1, x.size(1) / 4, index_width}, options);
                              },
                              false, gate, destination)
                          .to(::tyloi::kCPU, ::tyloi::kFloat32)
                          .contiguous();
        double error_energy = 0, source_energy = 0;
        for (int row = 0; row < count; ++row)
            for (int h = 0; h < heads; ++h)
                for (int d = 0; d < width; ++d) {
                    double expected = 0, energy = 0;
                    for (int token = 0; token <= start + row; ++token) {
                        const double x = source[(token * kv_heads + h / (heads / kv_heads)) * width + d];
                        expected += x;
                        energy += x * x;
                    }
                    expected /= start + row + 1;
                    energy /= start + row + 1;
                    if (gated) {
                        const auto scale = 1. / (1. + std::exp(-1.5));
                        expected *= scale;
                        energy *= scale * scale;
                    }
                    const auto actual = output.data_ptr<float>()[(row * heads + h) * width + d];
                    const double difference = actual - expected;
                    error_energy += difference * difference;
                    source_energy += energy;
                    // Affine8 is approximate. Check its aggregate error and bound
                    // outliers while independently checking token/head/causal layout.
                    if (!std::isfinite(actual) || std::abs(difference) > 1e-3) {
                        std::cerr << "reference mismatch width=" << width << " append=" << start << '+' << count
                                  << " row=" << row << " head=" << h << " channel=" << d << " expected=" << expected
                                  << " actual=" << actual << '\n';
                        throw std::runtime_error("adaptive QSA differs from causal uniform-attention reference");
                    }
                }
        // Normalize by input energy: a uniform mean can nearly cancel while
        // its Affine8 reconstruction still has the expected quantization noise.
        if (error_energy > 1e-4 * std::max(source_energy, 1e-30))
            throw std::runtime_error("adaptive QSA uniform-attention NMSE exceeds the Affine8 tolerance");
        if (cache.position() != start + count)
            throw std::runtime_error("adaptive QSA append position mismatch");
    };
    append(0, 5);
    append(5, 6);
    // This restores part of an older, completed block from its SSD original.
    cache.truncate(3);
    append(3, 4);
    cache.reset();
    append(0, 3);
    append(3, 1);
    cache.wait();
    std::cout << "adaptive QSA causal attention, pending block, SSD partial rollback and reset PASS heads=" << heads
              << " width=" << width << " gated=" << gated << " fp16_strided=" << half << '\n';
}
void check_pending_graph(int heads, int width, bool ssd = true, bool wrap = false, bool nonzero = false) {
    constexpr int kh = 2, iw = 13;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    const auto half = options.dtype(::tyloi::kFloat16);
    const int length = wrap ? 160 : 20;
    tyloi::cuda::QsaTqCache cache(wrap ? 256 : 64, heads, kh, width, 3, iw, wrap ? 256 : 32, options, ssd);
    std::vector<float> source(length * kh * width);
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = std::sin(float(i) * .13f) * .04f;
    auto values = ::tyloi::cuda::tensor(source, options).reshape({1, length, kh, width});
    auto q = ::tyloi::cuda::zeros({1, heads, 1, width}, half);
    std::vector<float> query(heads * width, 0.f);
    if (nonzero) {
        for (int i = 0; i < int(query.size()); ++i)
            query[i] = 4.f * std::sin(float(i) * .283f + .7f);
        q.copy_(::tyloi::cuda::tensor(query, options).reshape({1, heads, 1, width}));
        auto rounded = q.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
        std::copy_n(rounded.data_ptr<float>(), query.size(), query.begin());
    }
    auto v = ::tyloi::cuda::zeros({1, 1, kh, 2 * width}, half).narrow(3, width, width);
    auto raw = ::tyloi::cuda::zeros({1, 1, iw}, options), iq = ::tyloi::cuda::zeros({1, 1, 3, iw}, options);
    auto positions = ::tyloi::cuda::zeros({1, 1}, options.dtype(::tyloi::kInt64));
    auto gate = ::tyloi::cuda::full({1, 1, heads, 2 * width}, 1.5, half).narrow(3, width, width);
    auto destination = ::tyloi::cuda::empty({1, 1, heads * width}, half);
    const auto pool = [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, options); };
    tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
    int replays = 0;
    const auto append = [&](int start, int count) {
        for (int token = start; token < start + count; ++token) {
            v.copy_(values.narrow(1, token, 1));
            positions.copy_(
                ::tyloi::cuda::tensor(std::vector<int64_t>{token}, options.dtype(::tyloi::kInt64)).reshape({1, 1}));
            if (auto kind = cache.device_graph_kind(1)) {
                if (kind != 1)
                    throw std::runtime_error("QSA block completion changed the single-token graph kind");
                cache.prepare_decode(true);
                if (!window.valid())
                    capture(window,
                            [&] { cache.forward_pending_graph(q, v, v, iq, raw, positions, gate, destination, pool); });
                if (window.segments() != 1)
                    throw std::runtime_error("pending QSA graph retained a host boundary");
                window.run();
                cache.advance_graph(1);
                ++replays;
            } else {
                cache.forward(q, v, v, iq, raw, positions, pool, false, gate, destination);
            }
            auto actual = destination.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
            double error = 0, energy = 0;
            const double scale = 1. / (1. + std::exp(-1.5));
            for (int h = 0; h < heads; ++h) {
                std::vector<double> weights(token + 1, 1.);
                double denominator = token + 1;
                if (nonzero) {
                    double peak = -1e100;
                    for (int t = 0; t <= token; ++t) {
                        double score = 0;
                        for (int d = 0; d < width; ++d)
                            score += query[h * width + d] * source[(t * kh + h / (heads / kh)) * width + d];
                        weights[t] = score / std::sqrt(double(width));
                        peak = std::max(peak, weights[t]);
                    }
                    denominator = 0;
                    for (auto& weight : weights) {
                        weight = std::exp(weight - peak);
                        denominator += weight;
                    }
                }
                for (int d = 0; d < width; ++d) {
                    double expected = 0;
                    for (int t = 0; t <= token; ++t) {
                        const double x = source[(t * kh + h / (heads / kh)) * width + d];
                        expected += weights[t] * x;
                        energy += weights[t] * x * x * scale * scale / denominator;
                    }
                    expected *= scale / denominator;
                    const double difference = actual.data_ptr<float>()[h * width + d] - expected;
                    error += difference * difference;
                    if (!std::isfinite(difference) || std::abs(difference) > 1e-3)
                        throw std::runtime_error("pending QSA graph differs from causal reference at token " +
                                                 std::to_string(token));
                }
            }
            if (error > 1e-4 * std::max(energy, 1e-30) || cache.position() != token + 1)
                throw std::runtime_error("pending QSA graph changed tail precision or position");
        }
    };
    // One graph handles every phase, including completed blocks and warmups.
    append(0, 11);
    cache.truncate(5);
    append(5, 7);
    // Verification can resize its own small-row arena while this graph is
    // retained. The next ordinary decode must keep its captured addresses.
    cache.reset();
    auto many_q = ::tyloi::cuda::zeros({1, heads, 6, width}, half);
    auto many_raw = ::tyloi::cuda::zeros({1, 6, iw}, options), many_iq = ::tyloi::cuda::zeros({1, 6, 3, iw}, options);
    cache.forward(many_q, values.narrow(1, 0, 6), values.narrow(1, 0, 6), many_iq, many_raw,
                  ::tyloi::cuda::arange(0, 6, positions.options()).reshape({1, 6}), pool);
    append(6, 6);
    cache.reset();
    append(0, 8);
    if (wrap) {
        append(8, 132);
        cache.truncate(129);
        append(129, 7);
    }
    cache.wait();
    std::cerr << "adaptive QSA single-segment graph reuse, archive boundaries, rollback and reset PASS heads=" << heads
              << " width=" << width << " replays=" << replays << '\n';
}
void check_batch_graph(int heads, int width, int bits) {
    const auto* saved = tyloi::cuda::env_lookup("TYLOINFER_QSA_RAM_KV_BITS");
    const std::string previous = saved ? saved : "";
    const auto setting = [](const std::string& value) {
#ifdef _WIN32
        _putenv_s("TYLOINFER_QSA_RAM_KV_BITS", value.c_str());
#else
        if (value.empty())
            unsetenv("TYLOINFER_QSA_RAM_KV_BITS");
        else
            setenv("TYLOINFER_QSA_RAM_KV_BITS", value.c_str(), 1);
#endif
    };
    setting(std::to_string(bits));
    constexpr int maximum = 512, kh = 2, iw = 13;
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32),
               h = f.dtype(::tyloi::kFloat16);
    tyloi::cuda::QsaTqCache cache(maximum, heads, kh, width, 3, iw, 64, f, false),
        reference(maximum, heads, kh, width, 3, iw, 64, f, false);
    struct Inputs {
        ::tyloi::DenseTensor q, k, v, iq, raw, positions, absolute, gate, out;
    };
    std::map<int, Inputs> inputs;
    std::map<std::pair<int, int>, std::unique_ptr<tyloi::cuda::DecodeWindow>> windows;
    const auto pool = [&](const auto& x, const auto& starts) {
        if (starts.dim() != 3 || starts.size(0) != 3)
            throw std::runtime_error("QSA archive discarded MRoPE axes");
        auto shift = starts.to(::tyloi::kFloat32).sum(0).reshape({1, starts.size(-1), 1}) * .0001;
        return x.reshape({1, x.size(1) / 4, 4, iw}).mean(2) + shift;
    };
    for (int n = 1; n <= 8; ++n) {
        auto& x = inputs[n];
        x.q = ::tyloi::cuda::zeros({1, heads, n, width}, h);
        x.k = ::tyloi::cuda::zeros({1, n, kh, width}, h);
        x.v = ::tyloi::cuda::zeros_like(x.k);
        x.iq = ::tyloi::cuda::zeros({1, n, 3, iw}, f);
        x.raw = ::tyloi::cuda::zeros({1, n, iw}, f);
        x.positions = ::tyloi::cuda::zeros({1, n}, f.dtype(::tyloi::kInt64));
        x.absolute = ::tyloi::cuda::zeros({3, 1, n}, f.dtype(::tyloi::kInt64));
        x.gate = ::tyloi::cuda::full({1, n, heads, width}, .7, h);
        x.out = ::tyloi::cuda::empty({1, n, heads * width}, h);
    }
    int position = 0, replays = 0;
    const auto append = [&](int n, int iteration, bool graph) {
        auto& x = inputs.at(n);
        std::vector<float> k(n * kh * width), v(k.size()), q(n * heads * width), raw(n * iw), iq(n * 3 * iw);
        for (std::size_t i = 0; i < k.size(); ++i) {
            k[i] = .1f * std::sin(float(i + position * kh * width) * .13f + iteration * .07f);
            v[i] = .1f * std::cos(float(i + position * kh * width) * .17f + iteration * .11f);
        }
        for (std::size_t i = 0; i < q.size(); ++i)
            q[i] = std::sin(float(i) * .023f + iteration * .07f);
        for (std::size_t i = 0; i < raw.size(); ++i)
            raw[i] = std::sin(float(i) * .071f + position * .13f);
        for (std::size_t i = 0; i < iq.size(); ++i)
            iq[i] = std::cos(float(i) * .093f + position * .17f);
        x.k.copy_(::tyloi::cuda::tensor(k, f).reshape(x.k.sizes()));
        x.v.copy_(::tyloi::cuda::tensor(v, f).reshape(x.v.sizes()));
        x.q.copy_(::tyloi::cuda::tensor(q, f).reshape(x.q.sizes()));
        x.raw.copy_(::tyloi::cuda::tensor(raw, f).reshape(x.raw.sizes()));
        x.iq.copy_(::tyloi::cuda::tensor(iq, f).reshape(x.iq.sizes()));
        x.positions.copy_(::tyloi::cuda::arange(position, position + n, x.positions.options()).reshape({1, n}));
        for (int axis = 0; axis < 3; ++axis)
            x.absolute.narrow(0, axis, 1).copy_((x.positions + axis * 7).reshape({1, 1, n}));
        auto expected = reference.forward(x.q, x.k, x.v, x.iq, x.raw, x.absolute, pool, false, x.gate)
                            .to(::tyloi::kCPU, ::tyloi::kFloat32)
                            .contiguous();
        if (graph && iteration == 6) {
            cache.prepare_decode_tokens(n, true);
            cache.forward_pending_graph(x.q, x.k, x.v, x.iq, x.raw, x.positions, x.gate, x.out, pool, x.absolute);
            graph = false; // Abandon a warmup that already crossed block boundaries.
        }
        if (graph) {
            const int kind = cache.device_graph_kind(n);
            if (!kind)
                throw std::runtime_error("RAM batch graph dispatch was not enabled");
            cache.prepare_decode_tokens(n, true);
            auto& window = windows[{n, kind}];
            if (!window)
                window = std::make_unique<tyloi::cuda::DecodeWindow>(mfq_current_cuda_stream());
            if (!window->valid())
                capture(*window, [&] {
                    cache.forward_pending_graph(x.q, x.k, x.v, x.iq, x.raw, x.positions, x.gate, x.out, pool,
                                                x.absolute);
                });
            if (window->segments() != 1)
                throw std::runtime_error("RAM batch graph retained a CPU boundary");
            window->run();
            cache.advance_graph(n);
            ++replays;
        } else
            cache.forward(x.q, x.k, x.v, x.iq, x.raw, x.absolute, pool, false, x.gate, x.out);
        auto actual = x.out.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
        double error = 0, energy = 0, maximum_error = 0;
        for (int64_t i = 0; i < actual.numel(); ++i) {
            const double a = actual.data_ptr<float>()[i], b = expected.data_ptr<float>()[i], d = a - b;
            error += d * d;
            energy += b * b;
            maximum_error = std::max(maximum_error, std::abs(d));
        }
        if (!std::isfinite(error) || maximum_error > .002 || error > 5e-4 * std::max(energy, 1e-30))
            throw std::runtime_error("RAM batch graph parity failure: M=" + std::to_string(n) +
                                     " position=" + std::to_string(position) + " max=" + std::to_string(maximum_error) +
                                     " nmse=" + std::to_string(error / std::max(energy, 1e-30)));
        position += n;
        if (cache.position() != position)
            throw std::runtime_error("RAM batch graph changed the token timeline");
    };
    append(3, 0, false);
    for (int i = 0; i < 48; ++i) {
        if (i == 17) {
            position -= 5;
            cache.truncate(position);
            reference.truncate(position);
        }
        if (i == 32) {
            position = 0;
            cache.reset();
            reference.reset();
        }
        append(i % 8 + 1, i + 1, true);
    }
    while (position < maximum)
        append(std::min(8, maximum - position), 49 + position, true);
    if (cache.device_graph_kind(1))
        throw std::runtime_error("RAM graph exceeded its final context position");
    cache.wait();
    reference.wait();
    setting(previous);
    std::cerr << "adaptive QSA M1..8 single-segment graph parity/phase/warmup/rollback/reset PASS heads=" << heads
              << " width=" << width << " bits=" << bits << " replays=" << replays << '\n';
}

void check_canonical_parity() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    namespace tq = tyloinfer::qsa;
    constexpr int heads = 2, index_width = 13;
    const auto f = TensorOptions{}.device(Device{kCUDA, mfq_current_cuda_device()}).dtype(kFloat32);
    const auto h = f.dtype(kFloat16), bytes = f.dtype(kUInt8);
    const auto checked = [](int error) {
        if (error)
            throw std::runtime_error(cudaGetErrorString(cudaError_t(error)));
    };
    struct FloatDifference {
        int64_t bits = 0;
        double maximum = 0;
    };
    const auto float_difference = [](const float* a, const float* b, int64_t count) {
        FloatDifference result;
        for (int64_t i = 0; i < count; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
                throw std::runtime_error("Nonfinite value in QSA canonical parity measurement");
            uint32_t x, y;
            std::memcpy(&x, a + i, sizeof(x));
            std::memcpy(&y, b + i, sizeof(y));
            result.bits += x != y;
            result.maximum = std::max(result.maximum, std::abs(double(a[i]) - double(b[i])));
        }
        return result;
    };
    int cases = 0;
    int64_t differing_image_pairs = 0, raw_mode_differences = 0;
    const std::array<const char*, 3> labels{"A_m1_finalize", "B_fused_affine8", "C_batch_modes_finalize"};
    std::cout << std::setprecision(9) << "QSA canonical parity input=FP16 canonical=Affine8 heads=" << heads << '\n';
    for (const int width : {128, 256, 257, 512, 1024})
        for (int pattern = 0; pattern < 2; ++pattern) {
            const int padded = width <= 256 ? 256 : width <= 512 ? 512 : 1024, rows = heads * 4 * (padded / 256);
            const int meta = (3 * rows + 3) & ~3, image_bytes = meta + 256 * rows;
            const int64_t elements = int64_t(rows) * 256;
            std::vector<float> input(4 * heads * width), signs(padded);
            for (std::size_t i = 0; i < input.size(); ++i) {
                const float amplitude = pattern ? std::ldexp(1.f, int((i * 7) % 25) - 12) : .37f;
                input[i] = amplitude * std::sin(float(i) * .137f + .31f);
            }
            const auto keys = gpu::tensor(input, f).to(h).reshape({4, heads, width});
            for (std::size_t i = 0; i < input.size(); ++i) {
                const float amplitude = pattern ? std::ldexp(1.f, int((i * 11 + 3) % 25) - 12) : .43f;
                input[i] = amplitude * std::cos(float(i) * .193f + .17f);
            }
            const auto values = gpu::tensor(input, f).to(h).reshape({4, heads, width});
            // The batch append stages FP16 model operands in FP32 without further
            // rounding. Every encoder below sees these same logical input values.
            const auto raw_keys = keys.to(f), raw_values = values.to(f);
            for (int d = 0; d < padded; ++d)
                signs[d] = d % 3 ? 1.f : -1.f;
            const auto ks = gpu::tensor(signs, f);
            for (int d = 0; d < padded; ++d)
                signs[d] = d % 5 ? -1.f : 1.f;
            const auto vs = gpu::tensor(signs, f);
            const auto positions = gpu::arange(4, f.dtype(kInt64));
            for (int phase = 0; phase < 4; ++phase) {
                const auto context = "width=" + std::to_string(width) + " padded=" + std::to_string(padded) +
                                     " pattern=" + (pattern ? "mixed_exponent" : "smooth") +
                                     " seed=" + (phase ? "restored" : "continuous") + " phase=" + std::to_string(phase);
                std::array<DenseTensor, 3> images, destinations;
                for (int i = 0; i < 3; ++i) {
                    images[i] = gpu::zeros({2 * image_bytes}, bytes);
                    destinations[i] = gpu::empty({int64_t(sizeof(tq::TqBlockView))}, bytes);
                    checked(tq::tq_initialize_destinations(images[i].data_ptr<uint8_t>(),
                                                           destinations[i].data_ptr<tq::TqBlockView>(), image_bytes, 1,
                                                           mfq_current_cuda_stream()));
                }
                auto tail_k = gpu::zeros({4, heads, width}, f), tail_v = gpu::zeros_like(tail_k);
                auto tail_i = gpu::zeros({4, index_width}, f);
                auto rotated_k = gpu::zeros({4, heads, padded}, f), rotated_v = gpu::zeros_like(rotated_k);
                auto a_k = gpu::empty({elements}, f), a_v = gpu::empty_like(a_k);
                auto c_k = gpu::empty_like(a_k), c_v = gpu::empty_like(a_k);
                auto pending_k = gpu::empty({elements}, h), pending_v = gpu::empty_like(pending_k);
                auto live_views = gpu::empty({int64_t(sizeof(tq::TqBlockView))}, bytes);
                auto archive = gpu::empty({2 * image_bytes + 8 * index_width}, bytes);
                if (phase) {
                    // Match restore_session: raw FP32 tails cross the host boundary,
                    // then prepare_modes reconstructs the saved token rotations.
                    tail_k.narrow(0, 0, phase).copy_(raw_keys.narrow(0, 0, phase).to(kCPU));
                    tail_v.narrow(0, 0, phase).copy_(raw_values.narrow(0, 0, phase).to(kCPU));
                    checked(tq::tq_prepare_modes(tail_k.data_ptr(), tail_v.data_ptr(), false, ks.data_ptr<float>(),
                                                 vs.data_ptr<float>(), a_k.data_ptr<float>(), a_v.data_ptr<float>(),
                                                 pending_k.data_ptr<uint16_t>(), pending_v.data_ptr<uint16_t>(), phase,
                                                 heads, width, padded, mfq_current_cuda_stream(),
                                                 rotated_k.data_ptr<float>(), rotated_v.data_ptr<float>()));
                }
                for (int token = phase; token < 4; ++token) {
                    checked(tq::tq_append_pending(
                        keys.data_ptr<uint16_t>() + int64_t(token) * heads * width,
                        values.data_ptr<uint16_t>() + int64_t(token) * heads * width,
                        tail_i.data_ptr<float>() + token * index_width, true, true, false,
                        positions.data_ptr<int64_t>() + token, tail_k.data_ptr<float>(), tail_v.data_ptr<float>(),
                        tail_i.data_ptr<float>(), rotated_k.data_ptr<float>(), rotated_v.data_ptr<float>(),
                        ks.data_ptr<float>(), vs.data_ptr<float>(), pending_k.data_ptr<uint16_t>(),
                        pending_v.data_ptr<uint16_t>(), live_views.data_ptr<tq::TqBlockView>(), heads, width, padded,
                        index_width, width, width, mfq_current_cuda_stream(), a_k.data_ptr<float>(),
                        a_v.data_ptr<float>()));
                }
                const auto finalize = [&](const DenseTensor& k, const DenseTensor& v, int path) {
                    checked(tq::tq_finalize_pending(k.data_ptr<float>(), v.data_ptr<float>(), tail_i.data_ptr<float>(),
                                                    destinations[path].data_ptr<tq::TqBlockView>(),
                                                    live_views.data_ptr<tq::TqBlockView>(),
                                                    positions.data_ptr<int64_t>() + 3, archive.data_ptr<uint8_t>(),
                                                    rows, index_width, 1, mfq_current_cuda_stream(), true));
                };
                finalize(a_k, a_v, 0);
                checked(tq::tq_prepare_affine8(raw_keys.data_ptr(), raw_values.data_ptr(), false, ks.data_ptr<float>(),
                                               vs.data_ptr<float>(), images[1].data_ptr<uint8_t>(),
                                               images[1].data_ptr<uint8_t>() + image_bytes, 4, heads, width, padded,
                                               mfq_current_cuda_stream()));
                checked(tq::tq_prepare_modes(raw_keys.data_ptr(), raw_values.data_ptr(), false, ks.data_ptr<float>(),
                                             vs.data_ptr<float>(), c_k.data_ptr<float>(), c_v.data_ptr<float>(),
                                             nullptr, nullptr, 4, heads, width, padded, mfq_current_cuda_stream()));
                finalize(c_k, c_v, 2);

                auto view_host = gpu::empty({int64_t(3 * sizeof(tq::TqBlockView))}, bytes.device(kCPU));
                for (int i = 0; i < 3; ++i)
                    view_host.data_ptr<tq::TqBlockView>()[i] = {images[i].data_ptr<uint8_t>(),
                                                                images[i].data_ptr<uint8_t>() + image_bytes, 254, 254};
                const auto views = view_host.to(bytes), relative = gpu::zeros({1}, h);
                auto decoded_k = gpu::empty({3, elements}, f), decoded_v = gpu::empty_like(decoded_k);
                checked(tq::tq_decode_modes(views.data_ptr<tq::TqBlockView>(), decoded_k.data_ptr<float>(),
                                            decoded_v.data_ptr<float>(), relative.data_ptr<uint16_t>(), 3, heads,
                                            padded, mfq_current_cuda_stream()));
                const auto decoded_k_host = decoded_k.to(kCPU), decoded_v_host = decoded_v.to(kCPU);
                const std::array<DenseTensor, 2> a_modes{a_k.to(kCPU), a_v.to(kCPU)},
                    c_modes{c_k.to(kCPU), c_v.to(kCPU)};
                const std::array<DenseTensor, 3> encoded{images[0].to(kCPU), images[1].to(kCPU), images[2].to(kCPU)};
                for (int kind = 0; kind < 2; ++kind) {
                    const auto raw =
                        float_difference(a_modes[kind].data_ptr<float>(), c_modes[kind].data_ptr<float>(), elements);
                    raw_mode_differences += raw.bits;
                    if (raw.bits)
                        std::cout << "canonical_raw_modes " << context << " kind=" << (kind ? "V" : "K")
                                  << " pair=A:C elements=" << elements << " differing_float_words=" << raw.bits
                                  << " max_abs=" << raw.maximum << '\n';
                    for (int a = 0; a < 3; ++a)
                        for (int b = a + 1; b < 3; ++b) {
                            const auto* x = encoded[a].data_ptr<uint8_t>() + kind * image_bytes;
                            const auto* y = encoded[b].data_ptr<uint8_t>() + kind * image_bytes;
                            int byte_diff = 0, scale_diff = 0, zero_diff = 0, code_diff = 0, first = -1;
                            for (int at = 0; at < image_bytes; ++at)
                                if (x[at] != y[at]) {
                                    ++byte_diff;
                                    if (first < 0)
                                        first = at;
                                }
                            for (int row = 0; row < rows; ++row) {
                                scale_diff += x[2 * row] != y[2 * row] || x[2 * row + 1] != y[2 * row + 1];
                                zero_diff += x[2 * rows + row] != y[2 * rows + row];
                            }
                            for (int at = meta; at < image_bytes; ++at)
                                code_diff += x[at] != y[at];
                            const auto* decoded = (kind ? decoded_v_host : decoded_k_host).data_ptr<float>();
                            const auto difference =
                                float_difference(decoded + a * elements, decoded + b * elements, elements);
                            differing_image_pairs += byte_diff != 0;
                            if (byte_diff || difference.bits)
                                std::cout << "canonical_images " << context << " kind=" << (kind ? "V" : "K")
                                          << " pair=" << labels[a] << ':' << labels[b] << " bytes=" << image_bytes
                                          << " differing_bytes=" << byte_diff << " scale_rows=" << scale_diff
                                          << " zero_rows=" << zero_diff << " codes=" << code_diff
                                          << " first_byte=" << first
                                          << " decoded_mode_differing_words=" << difference.bits
                                          << " decoded_max_abs=" << difference.maximum << '\n';
                        }
                }
                ++cases;
            }
        }
    if (differing_image_pairs || raw_mode_differences)
        throw std::runtime_error("QSA block encoding depends on append or restore order");
    std::cout << "QSA canonical parity PASS cases=" << cases << '\n';
}

void check_pending_commit() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    namespace tq = tyloinfer::qsa;
    constexpr int heads = 2, query_heads = 6, iw = 37, slots = 3, tokens = 16;
    const auto f = TensorOptions{}.device(Device{kCUDA, mfq_current_cuda_device()}).dtype(kFloat32);
    const auto bytes = f.dtype(kUInt8), h = f.dtype(kFloat16);
    const auto checked = [](int error) {
        if (error)
            throw std::runtime_error(cudaGetErrorString(cudaError_t(error)));
    };
    const auto exact = [](const DenseTensor& a, const DenseTensor& b, const char* name) {
        const auto x = a.to(kCPU), y = b.to(kCPU);
        if (x.nbytes() != y.nbytes() || std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()))
            throw std::runtime_error(std::string("QSA fused pending commit differs: ") + name);
    };
    for (int width : {17, 128, 256, 257, 512, 1024})
        for (bool input_half : {false, true})
            for (bool image_half : {false, true})
                for (bool rotate_query : {false, true}) {
                    const int padded = width <= 256   ? 256
                                       : width <= 512 ? 512
                                                      : 1024,
                              rows = heads * 4 * (padded / 256);
                    const int image_bytes = image_half ? rows * 512 : ((3 * rows + 3) & ~3) + 256 * rows;
                    std::vector<float> values(std::max(query_heads * width, 4 * iw));
                    for (std::size_t i = 0; i < values.size(); ++i)
                        values[i] = std::sin(float(i) * .13f) * std::ldexp(1.f, int(i % 17) - 8);
                    auto input = gpu::tensor(values, f).to(input_half ? h : f);
                    std::vector<float> signs(padded);
                    for (int i = 0; i < padded; ++i)
                        signs[i] = i % 3 ? 1.f : -1.f;
                    const auto ks = gpu::tensor(signs, f);
                    for (int i = 0; i < padded; ++i)
                        signs[i] = i % 5 ? 1.f : -1.f;
                    const auto vs = gpu::tensor(signs, f);
                    auto position = gpu::zeros({1}, f.dtype(kInt64));
                    struct State {
                        DenseTensor tail_k, tail_v, tail_i, rotated_k, rotated_v, km, vm, pk, pv, views, image,
                            destinations, archive, query;
                    } state[2];
                    for (auto& s : state) {
                        s.tail_k = gpu::zeros({4, heads, width}, f);
                        s.tail_v = gpu::zeros_like(s.tail_k);
                        s.tail_i = gpu::zeros({4, iw}, f);
                        s.rotated_k = gpu::zeros({4, heads, padded}, f);
                        s.rotated_v = gpu::zeros_like(s.rotated_k);
                        s.km = gpu::zeros({rows * 256}, f);
                        s.vm = gpu::zeros_like(s.km);
                        s.pk = gpu::zeros({rows * 256}, h);
                        s.pv = gpu::zeros_like(s.pk);
                        s.views = gpu::zeros({int64_t(tokens / 4 * sizeof(tq::TqBlockView))}, bytes);
                        s.image = gpu::zeros({2 * slots * image_bytes}, bytes);
                        s.destinations = gpu::empty({int64_t(slots * sizeof(tq::TqBlockView))}, bytes);
                        s.archive = gpu::zeros({2 * image_bytes + 8 * iw}, bytes);
                        s.query = gpu::zeros({query_heads * padded}, f);
                        checked((image_half ? tq::tq_initialize_fp16_destinations : tq::tq_initialize_destinations)(
                            s.image.data_ptr<uint8_t>(), s.destinations.data_ptr<tq::TqBlockView>(), image_bytes, slots,
                            mfq_current_cuda_stream()));
                    }
                    gpu::DecodeWindow window[2]{gpu::DecodeWindow(mfq_current_cuda_stream()),
                                                gpu::DecodeWindow(mfq_current_cuda_stream())};
                    const auto execute = [&](int path) {
                        auto& s = state[path];
                        const tq::PendingQuery query{input.data_ptr(), s.query.data_ptr<float>(), query_heads, width,
                                                     input_half};
                        const tq::PendingCommit commit{s.destinations.data_ptr<tq::TqBlockView>(),
                                                       s.archive.data_ptr<uint8_t>(), slots};
                        checked(tq::tq_append_pending(
                            input.data_ptr(), input.data_ptr(), input.data_ptr(), input_half, input_half, input_half,
                            position.data_ptr<int64_t>(), s.tail_k.data_ptr<float>(), s.tail_v.data_ptr<float>(),
                            s.tail_i.data_ptr<float>(), s.rotated_k.data_ptr<float>(), s.rotated_v.data_ptr<float>(),
                            ks.data_ptr<float>(), vs.data_ptr<float>(), s.pk.data_ptr<uint16_t>(),
                            s.pv.data_ptr<uint16_t>(), s.views.data_ptr<tq::TqBlockView>(), heads, width, padded, iw,
                            width, width, mfq_current_cuda_stream(), s.km.data_ptr<float>(), s.vm.data_ptr<float>(),
                            rotate_query ? &query : nullptr, path ? commit : tq::PendingCommit{}));
                        if (!path)
                            checked(tq::tq_finalize_pending(
                                s.km.data_ptr<float>(), s.vm.data_ptr<float>(), s.tail_i.data_ptr<float>(),
                                s.destinations.data_ptr<tq::TqBlockView>(), s.views.data_ptr<tq::TqBlockView>(),
                                position.data_ptr<int64_t>(), s.archive.data_ptr<uint8_t>(), rows, iw, slots,
                                mfq_current_cuda_stream(), true));
                    };
                    for (int token = 0; token < tokens; ++token) {
                        for (std::size_t i = 0; i < values.size(); ++i)
                            values[i] = std::sin(float(i) * .13f + float(token) * .71f) *
                                        std::ldexp(1.f, int((i + token) % 17) - 8);
                        input.copy_(gpu::tensor(values, f).to(input_half ? h : f));
                        position.fill_(int64_t(token));
                        for (int path = 0; path < 2; ++path) {
                            if (!window[path].valid())
                                capture(window[path], [&] { execute(path); });
                            window[path].run();
                        }
                        for (auto member : {&State::tail_k, &State::tail_v, &State::tail_i, &State::rotated_k,
                                            &State::rotated_v, &State::km, &State::vm, &State::pk, &State::pv,
                                            &State::image, &State::archive, &State::query})
                            exact(state[0].*member, state[1].*member, "payload");
                        for (int path = 0; path < 2; ++path) {
                            const auto host = state[path].views.to(kCPU);
                            const auto view = host.data_ptr<tq::TqBlockView>()[token / 4];
                            const auto* key =
                                token % 4 == 3
                                    ? state[path].image.data_ptr<uint8_t>() + 2 * ((token / 4) % slots) * image_bytes
                                    : reinterpret_cast<const uint8_t*>(state[path].pk.data_ptr<uint16_t>());
                            const auto* value =
                                token % 4 == 3 ? key + image_bytes
                                               : reinterpret_cast<const uint8_t*>(state[path].pv.data_ptr<uint16_t>());
                            const unsigned bits = token % 4 == 3 && !image_half ? 254 : 0;
                            if (view.key != key || view.value != value || view.key_bits != bits ||
                                view.value_bits != bits)
                                throw std::runtime_error("QSA pending commit published the wrong image");
                        }
                    }
                }
    std::cout << "QSA fused pending commit payloads, queries, ring slots and graph replays PASS\n";
}

void check_causal_pending_views() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    namespace tq = tyloinfer::qsa;
    constexpr int heads = 2, staged = 12, blocks = 8, count = 6, index_width = 13;
    const auto f = TensorOptions{}.device(Device{kCUDA, mfq_current_cuda_device()}).dtype(kFloat32);
    const auto h = f.dtype(kFloat16), bytes = f.dtype(kUInt8);
    const auto checked = [](int error) {
        if (error)
            throw std::runtime_error(cudaGetErrorString(cudaError_t(error)));
    };
    const auto upload = [&](const auto& values) {
        auto host = gpu::empty({int64_t(values.size() * sizeof(values[0]))}, bytes.device(kCPU));
        std::memcpy(host.data_ptr(), values.data(), host.nbytes());
        return host.to(bytes);
    };
    const auto exact = [](const DenseTensor& actual, const DenseTensor& expected, const std::string& context) {
        const auto host = actual.to(kCPU).contiguous();
        if (host.sizes() != expected.sizes() || host.nbytes() != expected.nbytes() ||
            std::memcmp(host.data_ptr(), expected.data_ptr(), host.nbytes()))
            throw std::runtime_error(context);
    };
    int cases = 0, prefixes = 0;
    for (const int width : {17, 257, 769}) {
        const int padded = width <= 256 ? 256 : width <= 512 ? 512 : 1024;
        const int64_t image_elements = int64_t(heads) * 4 * padded;
        std::vector<float> input(staged * heads * width), key_signs(padded), value_signs(padded);
        for (std::size_t i = 0; i < input.size(); ++i) {
            const int row = int(i) / (heads * width);
            input[i] = (row % 4 == 3 ? 11.f : .3f) * std::sin(float(i) * .137f + .31f) + .000123f;
        }
        const auto keys = gpu::tensor(input, f).reshape({staged, heads, width});
        for (std::size_t i = 0; i < input.size(); ++i)
            input[i] = .7f * std::cos(float(i) * .193f) + input[i] * .11f;
        const auto values = gpu::tensor(input, f).reshape({staged, heads, width});
        for (int d = 0; d < padded; ++d) {
            key_signs[d] = (d % 3) ? 1.f : -1.f;
            value_signs[d] = (d % 5) ? -1.f : 1.f;
        }
        const auto ks = gpu::tensor(key_signs, f), vs = gpu::tensor(value_signs, f);
        const auto positions = gpu::arange(4, 4 + staged, f.dtype(kInt64));
        const auto raw_index = gpu::zeros({index_width}, f);
        auto payload = gpu::zeros({8 * blocks * 16}, bytes);
        for (int phase = 0; phase < 4; ++phase)
            for (int tokens = 2; tokens <= 8; ++tokens) {
                auto tail_k = gpu::zeros({4, heads, width}, f), tail_v = gpu::zeros_like(tail_k);
                auto tail_i = gpu::zeros({4, index_width}, f);
                auto rotated_k = gpu::zeros({4, heads, padded}, f), rotated_v = gpu::zeros_like(rotated_k);
                auto pending_k = gpu::empty({image_elements}, h), pending_v = gpu::empty_like(pending_k);
                auto reference_views = gpu::zeros({int64_t(blocks * sizeof(tq::TqBlockView))}, bytes);
                const bool half_query = (phase & 1) != 0;
                const auto queries = (half_query ? values.to(kFloat16) : values).reshape({heads, staged, width});
                auto reference_q = gpu::empty({staged, heads, padded}, f), rotated_q = gpu::empty_like(reference_q);
                const auto append = [&](int row) {
                    const tq::PendingQuery q{queries.narrow(1, row, 1).data_ptr(),
                                             reference_q.data_ptr<float>() + int64_t(row) * heads * padded, heads,
                                             queries.stride(0), half_query};
                    checked(tq::tq_append_pending(
                        keys.data_ptr<float>() + int64_t(row) * heads * width,
                        values.data_ptr<float>() + int64_t(row) * heads * width, raw_index.data_ptr(), false, false,
                        false, positions.data_ptr<int64_t>() + row, tail_k.data_ptr<float>(), tail_v.data_ptr<float>(),
                        tail_i.data_ptr<float>(), rotated_k.data_ptr<float>(), rotated_v.data_ptr<float>(),
                        ks.data_ptr<float>(), vs.data_ptr<float>(), pending_k.data_ptr<uint16_t>(),
                        pending_v.data_ptr<uint16_t>(), reference_views.data_ptr<tq::TqBlockView>(), heads, width,
                        padded, index_width, width, width, mfq_current_cuda_stream(), nullptr, nullptr, &q));
                };
                for (int row = 0; row < phase; ++row)
                    append(row);
                const auto seed_k = rotated_k.clone(), seed_v = rotated_v.clone();
                const auto seed_k_host = seed_k.to(kCPU), seed_v_host = seed_v.to(kCPU);
                std::vector<DenseTensor> expected_k(tokens), expected_v(tokens);
                for (int row = 0; row < tokens; ++row) {
                    append(phase + row);
                    if ((phase + row) % 4 != 3) {
                        expected_k[row] = pending_k.to(kCPU);
                        expected_v[row] = pending_v.to(kCPU);
                        ++prefixes;
                    }
                }
                const int remainder = (phase + tokens) % 4;
                DenseTensor expected_rotated_k, expected_rotated_v;
                if (remainder) {
                    expected_rotated_k = rotated_k.narrow(0, 0, remainder).to(kCPU).contiguous();
                    expected_rotated_v = rotated_v.narrow(0, 0, remainder).to(kCPU).contiguous();
                }
                auto output_k = gpu::empty({tokens, image_elements}, h), output_v = gpu::empty_like(output_k);
                auto output_views = gpu::empty({int64_t(tokens * count * sizeof(tq::TqBlockView))}, bytes);
                auto committed_k = gpu::empty_like(rotated_k), committed_v = gpu::empty_like(rotated_v);
                for (const int rows : {tokens, 1, 0})
                    for (const bool snapshots : {false, true})
                        for (const uint32_t flags : {0u, 254u, tq::tq_precision_flags(4)}) {
                            const int first = rows == tokens ? 0 : tokens - 1;
                            std::vector<tq::TqBlockView> source(snapshots ? tokens * count : blocks);
                            for (std::size_t i = 0; i < source.size(); ++i)
                                source[i] = {payload.data_ptr<uint8_t>() + i * 8,
                                             payload.data_ptr<uint8_t>() + i * 8 + 4, flags, flags};
                            std::vector<tq::SelectedBlock> selection(std::max(1, rows) * count);
                            for (int query = 0; query < rows; ++query) {
                                const int current = (4 + phase + first + query) / 4;
                                const std::array<tq::SelectedBlock, count> row{
                                    {{0, 15}, {current, 15}, {current, 5}, {current + 1, 15}, {-1, 15}, {current, 0}}};
                                std::copy(row.begin(), row.end(), selection.begin() + query * count);
                            }
                            auto source_views = upload(source), selected = upload(selection);
                            committed_k.fill_(-123.f);
                            committed_v.fill_(-123.f);
                            tq::PendingBatchCausalViews b{};
                            b.append_position = positions.data_ptr<int64_t>() + phase;
                            b.query_positions = rows ? positions.data_ptr<int64_t>() + phase + first : nullptr;
                            b.raw_keys = keys.data_ptr<float>();
                            b.raw_values = values.data_ptr<float>();
                            b.previous_rotated_keys = seed_k.data_ptr<float>();
                            b.previous_rotated_values = seed_v.data_ptr<float>();
                            b.committed_rotated_keys = committed_k.data_ptr<float>();
                            b.committed_rotated_values = committed_v.data_ptr<float>();
                            b.key_signs = ks.data_ptr<float>();
                            b.value_signs = vs.data_ptr<float>();
                            b.source_views = rows ? source_views.data_ptr<tq::TqBlockView>() : nullptr;
                            b.selected = rows ? selected.data_ptr<tq::SelectedBlock>() : nullptr;
                            b.keys = rows ? output_k.data_ptr<uint16_t>() : nullptr;
                            b.values = rows ? output_v.data_ptr<uint16_t>() : nullptr;
                            b.views = rows ? output_views.data_ptr<tq::TqBlockView>() : nullptr;
                            b.tokens = tokens;
                            b.queries = rows;
                            b.heads = heads;
                            b.width = width;
                            b.padded_width = padded;
                            b.selected_blocks = rows ? count : 0;
                            b.source_snapshots = snapshots;
                            if (rows && snapshots) {
                                b.query = {queries.narrow(1, phase + first, rows).data_ptr(),
                                           rotated_q.data_ptr<float>(), heads, queries.stride(0), half_query};
                                b.query_stride = queries.stride(1);
                                rotated_q.fill_(-123.f);
                            }
                            const auto context =
                                "QSA causal pending phase=" + std::to_string(phase) + " M=" + std::to_string(tokens) +
                                " width=" + std::to_string(width) + " rows=" + std::to_string(rows) +
                                " snapshots=" + std::to_string(snapshots) + " flags=" + std::to_string(flags);
                            checked(tq::tq_batch_causal_views(b, mfq_current_cuda_stream()));
                            if (rows && snapshots)
                                exact(rotated_q.narrow(0, 0, rows), reference_q.narrow(0, phase + first, rows).to(kCPU),
                                      context + " query rotation differs from M1");
                            if (remainder) {
                                exact(committed_k.narrow(0, 0, remainder), expected_rotated_k,
                                      context + " final K rotation differs from M1");
                                exact(committed_v.narrow(0, 0, remainder), expected_rotated_v,
                                      context + " final V rotation differs from M1");
                            }
                            const auto views_host = output_views.to(kCPU);
                            const auto* views = views_host.data_ptr<tq::TqBlockView>();
                            for (int query = 0; query < rows; ++query) {
                                const int row = first + query, current = (4 + phase + row) / 4;
                                if (expected_k[row].defined()) {
                                    exact(output_k.narrow(0, query, 1).reshape({image_elements}), expected_k[row],
                                          context + " K bits differ from M1");
                                    exact(output_v.narrow(0, query, 1).reshape({image_elements}), expected_v[row],
                                          context + " V bits differ from M1");
                                }
                                for (int slot = 0; slot < count; ++slot) {
                                    const int at = query * count + slot;
                                    const auto block = selection[at];
                                    tq::TqBlockView expected;
                                    if (block.id >= 0 && block.token_mask) {
                                        expected = source[snapshots ? at : block.id];
                                        if (expected_k[row].defined() && block.id == current)
                                            expected = {reinterpret_cast<const uint8_t*>(output_k.data_ptr<uint16_t>() +
                                                                                         query * image_elements),
                                                        reinterpret_cast<const uint8_t*>(output_v.data_ptr<uint16_t>() +
                                                                                         query * image_elements),
                                                        0, 0};
                                    }
                                    const auto actual = views[at];
                                    if (actual.key != expected.key || actual.value != expected.value ||
                                        actual.key_bits != expected.key_bits ||
                                        actual.value_bits != expected.value_bits)
                                        throw std::runtime_error(context + " changed canonical/partial view selection");
                                }
                            }
                            exact(source_views, upload(source).to(kCPU), context + " mutated source views");
                            ++cases;
                        }
                exact(seed_k, seed_k_host, "QSA causal pending mutated seeded K rotations");
                exact(seed_v, seed_v_host, "QSA causal pending mutated seeded V rotations");
            }
    }
    std::cerr << "QSA causal pending M2..8 exact M1 FP16/rotation parity PASS cases=" << cases
              << " partial_prefixes=" << prefixes
              << " phases=4 padded_widths=256,512,1024 history_only=1 last_query_only=1\n";
}

void check_eager_causality(int bits, int heads, int count) {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int width = 256, kv_heads = 2, iw = 16;
    const auto options = TensorOptions{}.device(Device{kCUDA, mfq_current_cuda_device()}).dtype(kFloat32);
    std::vector<float> data(count * kv_heads * width);
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = std::sin(float(i) * .073f) * .37f;
    auto q = gpu::full({1, heads, count, width}, .1875, options.dtype(kFloat16));
    auto iq = gpu::zeros({1, count, 3, iw}, options), raw = gpu::zeros({1, count, iw}, options);
    auto pos = gpu::arange(count, options.dtype(kInt64)).reshape({1, count});
    const auto run = [&](int step) {
        gpu::QsaTqCache cache(64, heads, kv_heads, width, 3, iw, 64, options, false, bits, {}, true);
        auto v = gpu::tensor(data, options).reshape({1, count, kv_heads, width});
        auto out = gpu::empty({1, count, heads * width}, options);
        for (int begin = 0; begin < count; begin += step) {
            const auto n = std::min(step, count - begin);
            auto kv = v.narrow(1, begin, n);
            cache.forward(
                q.narrow(2, begin, n), kv, kv, iq.narrow(1, begin, n), raw.narrow(1, begin, n), pos.narrow(1, begin, n),
                [&](const auto& x, const auto&) { return gpu::zeros({1, x.size(1) / 4, iw}, options); }, false, {},
                out.narrow(1, begin, n));
        }
        return out.to(kCPU, kFloat32).contiguous();
    };
    const auto baseline = run(count);
    // Do not compare two calls with the same cache history. Only the
    // step-wise execution reads completed blocks back from the archive.
    const auto sequential = run(1);
    for (int64_t i = 0; i < baseline.numel(); ++i) {
        const auto delta = baseline.data_ptr<float>()[i] - sequential.data_ptr<float>()[i];
        if (!std::isfinite(delta) || std::abs(delta) > .002f)
            throw std::runtime_error("QSA precision changed across append boundaries, bits=" + std::to_string(bits));
    }
    for (int i = (count - 1) * kv_heads * width; i < count * kv_heads * width; ++i)
        data[i] += 4.f;
    const auto changed = run(count);
    const auto prefix = (count - 1) * heads * width;
    if (std::memcmp(baseline.data_ptr(), changed.data_ptr(), prefix * sizeof(float)) ||
        !std::memcmp(baseline.data_ptr<float>() + prefix, changed.data_ptr<float>() + prefix,
                     heads * width * sizeof(float)))
        throw std::runtime_error("eager QSA suffix changed the prefix or had no effect on its own row");
}

void check_accepted_prefix_rollback(int bits) {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int maximum = 32, heads = 6, kv_heads = 2, width = 17, index_heads = 3, index_width = 13;
    const auto options = TensorOptions{}.device(Device{kCUDA, mfq_current_cuda_device()}).dtype(kFloat32);
    const auto make_values = [&](std::int64_t count, float frequency, float scale, float shift) {
        std::vector<float> values(static_cast<std::size_t>(count));
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = scale * std::sin(float(i) * frequency + shift) + 0.000123f;
        return gpu::tensor(values, options);
    };
    // Every path slices the same position-indexed inputs. Raw index values
    // deliberately retain FP32 bits that an FP16 archive cannot preserve.
    const auto keys = make_values(maximum * kv_heads * width, .13f, .1f, .07f).reshape({1, maximum, kv_heads, width});
    const auto values = make_values(maximum * kv_heads * width, .17f, .1f, .41f).reshape({1, maximum, kv_heads, width});
    const auto queries = make_values(heads * maximum * width, .023f, .3f, .11f).reshape({1, heads, maximum, width});
    const auto index_queries = make_values(maximum * index_heads * index_width, .093f, .4f, .19f)
                                   .reshape({1, maximum, index_heads, index_width});
    const auto raw_index = make_values(maximum * index_width, .071f, .5f, .29f).reshape({1, maximum, index_width});
    const auto gates = gpu::full({1, maximum, heads, width}, .7, options);
    const auto positions = gpu::arange(maximum, options.dtype(kInt64)).reshape({1, maximum});
    const gpu::QsaTqCache::Pool pool = [&](const auto& raw, const auto& starts) {
        return raw.reshape({1, raw.size(1) / 4, 4, index_width}).mean(2) +
               starts.to(kFloat32).reshape({1, starts.size(-1), 1}) * .0001;
    };
    const auto make_cache = [&] {
        return std::make_unique<gpu::QsaTqCache>(maximum, heads, kv_heads, width, index_heads, index_width, maximum,
                                                 options, false, bits, std::string{}, true);
    };
    const auto graph_append = [&](gpu::QsaTqCache& cache, int start, int count) {
        if (cache.position() != start || !cache.device_graph_kind(count))
            throw std::runtime_error("QSA rollback fixture has an invalid graph boundary");
        const auto q = queries.narrow(2, start, count), k = keys.narrow(1, start, count);
        const auto v = values.narrow(1, start, count), iq = index_queries.narrow(1, start, count);
        const auto raw = raw_index.narrow(1, start, count), pos = positions.narrow(1, start, count);
        const auto gate = gates.narrow(1, start, count);
        auto output = gpu::empty({1, count, heads * width}, options);
        cache.prepare_decode_tokens(count, true);
        gpu::DecodeWindow window(mfq_current_cuda_stream());
        capture(window, [&] { cache.forward_pending_graph(q, k, v, iq, raw, pos, gate, output, pool, pos); });
        window.run();
        cache.advance_graph(count);
        // Retire this graph before another independent cache reuses scratch.
        return output.to(kCPU).contiguous();
    };
    const auto exact_tail = [](const DenseTensor& actual, const DenseTensor& expected, const std::string& context,
                               const char* field) {
        if (actual.defined() != expected.defined())
            throw std::runtime_error(context + " changed " + field + " presence");
        if (!actual.defined())
            return;
        if (actual.scalar_type() != kFloat32 || expected.scalar_type() != kFloat32 ||
            actual.sizes() != expected.sizes() ||
            std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()) != 0)
            throw std::runtime_error(context + " changed exact FP32 " + field);
    };
    int cases = 0, crossing = 0, within_block = 0, double_truncates = 0;
    double worst_error = 0, worst_nmse = 0;
    // Start with a minimal boundary-crossing rejection: phase 2, M2, keep one input.
    for (const int phase : {2, 0, 1, 3}) {
        const int start = 4 + phase;
        auto seed = make_cache();
        seed->forward(queries.narrow(2, 0, start), keys.narrow(1, 0, start), values.narrow(1, 0, start),
                      index_queries.narrow(1, 0, start), raw_index.narrow(1, 0, start), positions.narrow(1, 0, start),
                      pool);
        const auto prefix = seed->capture_session(start);
        for (int count = 2; count <= 8; ++count)
            for (int retained = 1; retained < count; ++retained) {
                const int keep = start + retained;
                const auto context = "QSA accepted-prefix rollback bits=" + std::to_string(bits) +
                                     " phase=" + std::to_string(phase) + " width=" + std::to_string(count) +
                                     " accepted=" + std::to_string(retained - 1);
                auto candidate = make_cache(), reference = make_cache();
                candidate->restore_session(*prefix, false);
                reference->restore_session(*prefix, false);
                // Only candidate sees the rejected suffix. Truncating both caches
                // would let the same lossy reconstruction hide in the reference.
                graph_append(*candidate, start, count);
                auto eager = make_cache();
                eager->restore_session(*prefix, false);
                eager->forward(queries.narrow(2, start, count), keys.narrow(1, start, count),
                               values.narrow(1, start, count), index_queries.narrow(1, start, count),
                               raw_index.narrow(1, start, count), positions.narrow(1, start, count), pool);
                if (count >= 3 && retained < count - 1) {
                    candidate->truncate(start + count - 1);
                    eager->truncate(start + count - 1);
                    ++double_truncates;
                }
                candidate->truncate(keep);
                eager->truncate(keep);
                for (int row = start; row < keep; ++row)
                    graph_append(*reference, row, 1);
                if (candidate->position() != keep || reference->position() != keep)
                    throw std::runtime_error(context + " changed the accepted position");
                const auto actual = candidate->capture_session(keep), expected = reference->capture_session(keep);
                exact_tail(actual->tail_keys, expected->tail_keys, context, "tail keys");
                exact_tail(actual->tail_values, expected->tail_values, context, "tail values");
                exact_tail(actual->tail_index, expected->tail_index, context, "tail index");
                const auto eager_state = eager->capture_session(keep);
                exact_tail(eager_state->tail_keys, expected->tail_keys, context, "eager tail keys");
                exact_tail(eager_state->tail_values, expected->tail_values, context, "eager tail values");
                exact_tail(eager_state->tail_index, expected->tail_index, context, "eager tail index");
                if (keep % 4 && keep / 4 != (start + count) / 4)
                    ++crossing;
                else
                    ++within_block;

                const auto next = graph_append(*candidate, keep, 1), baseline = graph_append(*reference, keep, 1);
                double error = 0, energy = 0, maximum_error = 0;
                for (std::int64_t i = 0; i < next.numel(); ++i) {
                    const double a = next.data_ptr<float>()[i], b = baseline.data_ptr<float>()[i], delta = a - b;
                    error += delta * delta;
                    energy += b * b;
                    maximum_error = std::max(maximum_error, std::abs(delta));
                }
                const double nmse = error / std::max(energy, 1e-30);
                // Completed blocks already use distinct M1/window codec paths.
                // Keep the existing check_batch_graph output bounds; tail state
                // above has the stricter, exact FP32 preservation contract.
                if (!std::isfinite(error) || maximum_error > .002 || nmse > 5e-4)
                    throw std::runtime_error(context + " changed next-token attention: max=" +
                                             std::to_string(maximum_error) + " nmse=" + std::to_string(nmse));
                worst_error = std::max(worst_error, maximum_error);
                worst_nmse = std::max(worst_nmse, nmse);
                ++cases;
            }
    }
    std::cerr << "QSA accepted-prefix rollback PASS bits=" << bits << " cases=" << cases
              << " reconstructed_boundary_cases=" << crossing << " other_cases=" << within_block
              << " double_truncates=" << double_truncates
              << " exact_fp32_tail=1 restored_prefix=1 next_max=" << worst_error << " next_nmse=" << worst_nmse << '\n';
}

void check_async_history(int ram_bits = 0) {
    constexpr int heads = 8, kh = 2, width = 17, iw = 13, length = 260;
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    tyloi::cuda::QsaTqCache cache(512, heads, kh, width, 3, iw, 512, f, false, ram_bits, {}, ram_bits != 0);
    cache.set_budget(16ULL << 20);
    std::vector<float> source(length * kh * width);
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = .04f * std::sin(float(i) * .13f);
    const auto values = ::tyloi::cuda::tensor(source, f).reshape({1, length, kh, width});
    const auto append = [&](int start, int count) {
        auto q = ::tyloi::cuda::zeros({1, heads, count, width}, f);
        auto v = values.narrow(1, start, count);
        return cache.forward(
            q, v, v, ::tyloi::cuda::zeros({1, count, 3, iw}, f), ::tyloi::cuda::zeros({1, count, iw}, f),
            ::tyloi::cuda::arange(start, start + count, f.dtype(::tyloi::kInt64)).reshape({1, count}),
            [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, f); });
    };
    const auto validate = [&](const ::tyloi::DenseTensor& output, int end) {
        const auto cpu = output.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
        const auto row = output.numel() / heads / width - 1;
        for (int h = 0; h < heads; ++h)
            for (int d = 0; d < width; ++d) {
                double expected = 0;
                for (int t = 0; t < end; ++t)
                    expected += source[(t * kh + h / (heads / kh)) * width + d] / end;
                const auto actual = cpu.data_ptr<float>()[(row * heads + h) * width + d];
                if (!std::isfinite(actual) || std::abs(actual - expected) > 1.e-3)
                    throw std::runtime_error("Deferred history/reset changed causal attention");
            }
    };
    // Consume an outstanding observation before appending new blocks; no
    // output download or explicit GPU barrier separates these forwards.
    auto first = append(0, 125);
    const auto host_growth = [&](int queries) {
        std::size_t bytes = 0;
        for (const auto& [device, size] : cache.graph_growth(queries))
            if (device.is_cpu())
                bytes += size;
        return bytes;
    };
    // Crossing the observation boundary adds hits only for RAM storage;
    // GPU precision adaptation also needs the attention-mass payload.
    if (host_growth(3) != host_growth(1) + 32 * sizeof(float) * (ram_bits ? 1 : 2))
        throw std::runtime_error("History growth disagrees with its consumed payload");
    auto observed = append(125, 3);
    auto next = append(128, 4);
    validate(next, 132);
    cache.wait();
    const auto updates = cache.stats().updates;
    if (!ram_bits && updates != 1)
        throw std::runtime_error("Deferred history was lost or consumed twice");
    if (cache.stats().blocks != 33)
        throw std::runtime_error("Deferred history changed appended blocks");
    cache.wait();
    if (cache.stats().updates != updates)
        throw std::runtime_error("Repeated wait consumed history twice");
    auto pending = append(132, 128);
    cache.reset();
    if (cache.position() != 0)
        throw std::runtime_error("Reset retained an old observation timeline");
    auto restarted = append(0, 128);
    validate(restarted, 128);
    cache.wait();
    if (!ram_bits && cache.stats().updates != updates + 2)
        throw std::runtime_error("History was lost across reset");
    if (cache.stats().blocks != 32)
        throw std::runtime_error("Reset retained old history blocks");
    // A reset also safely retires queued attention without an observation.
    auto queued = append(128, 4);
    cache.reset();
    auto final = append(0, 4);
    validate(final, 4);
    cache.wait();
    std::cerr << "adaptive QSA deferred history, wait, append growth and queued reset PASS ram_bits=" << ram_bits
              << '\n';
}
void check_nonzero_attention(int heads, int kh, int width) {
    constexpr int t = 17, iw = 13;
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    std::vector<float> key(t * kh * width), value(key.size()), query(heads * t * width);
    const auto half = [](float x) { return __half2float(__float2half_rn(x)); };
    for (std::size_t i = 0; i < key.size(); ++i) {
        key[i] = half(.05f * std::sin(float(i) * .173f));
        value[i] = half(.1f * std::cos(float(i) * .131f));
    }
    for (std::size_t i = 0; i < query.size(); ++i)
        query[i] = half(4.f * std::sin(float(i) * .283f + .7f));
    auto k = ::tyloi::cuda::tensor(key, f).reshape({1, t, kh, width}).to(::tyloi::kFloat16);
    auto v = ::tyloi::cuda::tensor(value, f).reshape({1, t, kh, width}).to(::tyloi::kFloat16);
    auto q = ::tyloi::cuda::tensor(query, f).reshape({1, heads, t, width}).to(::tyloi::kFloat16);
    tyloi::cuda::QsaTqCache cache(64, heads, kh, width, 3, iw, 32, f);
    // Normalization emits FP32 Q in the real model. The cache explicitly
    // permits tensor-core operands while retaining FP32 accumulation.
    auto output =
        cache
            .forward(q.to(::tyloi::kFloat32), k, v, ::tyloi::cuda::zeros({1, t, 3, iw}, f),
                     ::tyloi::cuda::zeros({1, t, iw}, f),
                     ::tyloi::cuda::arange(0, t, f.dtype(::tyloi::kInt64)).reshape({1, t}),
                     [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, f); })
            .to(::tyloi::kCPU)
            .contiguous();
    tyloi::cuda::QsaTqCache reference_cache(64, heads, kh, width, 3, iw, 32, f);
    auto fp32 = reference_cache
                    .forward(
                        q.to(::tyloi::kFloat32), k, v, ::tyloi::cuda::zeros({1, t, 3, iw}, f),
                        ::tyloi::cuda::zeros({1, t, iw}, f),
                        ::tyloi::cuda::arange(0, t, f.dtype(::tyloi::kInt64)).reshape({1, t}),
                        [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, f); },
                        false, {}, {}, false)
                    .to(::tyloi::kCPU)
                    .contiguous();
    double maximum_error = 0, tensor_core_error = 0;
    for (int row = 0; row < t; ++row)
        for (int h = 0; h < heads; ++h) {
            std::vector<double> scores(row + 1);
            double peak = -1e100, total = 0;
            for (int at = 0; at <= row; ++at) {
                double score = 0;
                for (int d = 0; d < width; ++d)
                    score += query[(h * t + row) * width + d] * key[(at * kh + h / (heads / kh)) * width + d];
                scores[at] = score / std::sqrt(double(width));
                peak = std::max(peak, scores[at]);
            }
            for (auto& score : scores) {
                score = std::exp(score - peak);
                total += score;
            }
            for (int d = 0; d < width; ++d) {
                double expected = 0;
                for (int at = 0; at <= row; ++at)
                    expected += scores[at] * value[(at * kh + h / (heads / kh)) * width + d] / total;
                const auto actual = output.data_ptr<float>()[(row * heads + h) * width + d];
                const auto baseline = fp32.data_ptr<float>()[(row * heads + h) * width + d];
                tensor_core_error = std::max(tensor_core_error, double(std::abs(actual - baseline)));
                if (std::abs(actual - baseline) > 2e-4)
                    throw std::runtime_error("tensor-core QSA differs from FP32 attention on the same quantized KV");
                const double error = std::abs(actual - expected);
                maximum_error = std::max(maximum_error, error);
                // Same relative Affine8 outlier bound as the smaller-amplitude
                // uniform test; the tensor-core-only error is checked separately.
                if (!std::isfinite(actual) || error > 2.5e-3) {
                    std::cerr << "nonzero mismatch token=" << row << " head=" << h << " channel=" << d
                              << " expected=" << expected << " actual=" << actual << " error=" << error << '\n';
                    throw std::runtime_error("nonzero adaptive attention differs from CPU causal reference");
                }
            }
        }
    std::cerr << "adaptive QSA nonzero FP16 attention and padded tensor-core tile PASS heads=" << heads
              << " kv_heads=" << kh << " width=" << width << " max_quantization_error=" << maximum_error
              << " max_tensor_core_error=" << tensor_core_error << '\n';
}
void check_nonzero_attention_geometries() {
    for (int width : {256, 257, 1024})
        check_nonzero_attention(24, 2, width);
    // Exercise a partial second eight-head tile, multiple sixteen-head
    // groups, and padded channels against the independent CPU reference.
    check_nonzero_attention(20, 2, 256);
    check_nonzero_attention(48, 2, 256);
    check_nonzero_attention(36, 2, 257);
    check_nonzero_attention(24, 4, 256);
    check_nonzero_attention(10, 2, 257);
    check_nonzero_attention(12, 2, 1024);
}
void check_packed_decode_windows() {
    namespace tq = tyloinfer::qsa;
    constexpr int heads = 2, width = 256, rows = 4 * heads, images = 8 * 17;
    constexpr int metadata = (2 * rows + (rows + 1) / 2 + 3) & ~3;
    constexpr int stride = (metadata + rows * 256 + 15) & ~15;
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    const auto host = f.device(::tyloi::kCPU).dtype(::tyloi::kUInt8);
    std::vector<std::uint8_t> encoded(std::size_t(images) * 2 * stride);
    std::vector<tq::TqBlockView> views(images);
    std::vector<tq::SelectedBlock> selected(images);
    std::uint32_t rng = 0x713b9e21u;
    for (auto& x : encoded) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        x = std::uint8_t(rng);
    }
    for (int image = 0; image < images; ++image)
        for (int kind = 0; kind < 2; ++kind) {
            auto* record = encoded.data() + (image * 2 + kind) * stride;
            std::memset(record + 2 * rows, 0, metadata - 2 * rows);
            for (int row = 0; row < rows; ++row) {
                const auto scale = __float2half_rn(row % 5 == 0 ? 0.f : std::ldexp(1.f, -3 - row % 5));
                std::memcpy(record + 2 * row, &scale, 2);
            }
        }
    auto payload = ::tyloi::cuda::empty({int64_t(encoded.size())}, host);
    std::memcpy(payload.data_ptr(), encoded.data(), encoded.size());
    payload = payload.to(::tyloi::kCUDA);
    const auto upload = [&](const auto& values) {
        auto cpu = ::tyloi::cuda::empty({int64_t(values.size() * sizeof(values[0]))}, host);
        std::memcpy(cpu.data_ptr(), values.data(), size_t(cpu.numel()));
        return cpu.to(::tyloi::kCUDA);
    };
    for (int image = 0; image < images; ++image) {
        const unsigned bits = unsigned(image / 17 + 1), profile = unsigned(image % 17), flags = bits | (profile << 8);
        const auto* start = static_cast<const std::uint8_t*>(payload.data_ptr()) + image * 2 * stride;
        views[image] = {start, start + stride, flags, flags};
        selected[image] = {image, 15};
    }
    auto table = upload(views), selection = upload(selected),
         relative = ::tyloi::cuda::ones({16}, f.dtype(::tyloi::kFloat16));
    auto keys = ::tyloi::cuda::empty({images, heads, 4, width}, f.dtype(::tyloi::kFloat16)),
         values = ::tyloi::cuda::empty_like(keys);
    auto requested = ::tyloi::cuda::empty({images}, f.dtype(::tyloi::kInt32));
    const int status = tq::tq_stage_attention_blocks(
        static_cast<const tq::TqBlockView*>(table.data_ptr()), static_cast<const std::uint16_t*>(relative.data_ptr()),
        static_cast<std::uint16_t*>(keys.data_ptr()), static_cast<std::uint16_t*>(values.data_ptr()), images, heads,
        width, mfq_current_cuda_stream(), static_cast<const tq::SelectedBlock*>(selection.data_ptr()), 1, images,
        requested.data_ptr<std::uint32_t>());
    if (status)
        throw std::runtime_error(cudaGetErrorString(cudaError_t(status)));
    const auto actual_keys = keys.cpu().contiguous(), actual_values = values.cpu().contiguous();
    std::size_t checked = 0;
    for (int image = 0; image < images; ++image)
        for (int kind = 0; kind < 2; ++kind) {
            const int bits = image / 17 + 1, profile = image % 17, state_bits = profile ? profile : 16;
            const auto* record = encoded.data() + (image * 2 + kind) * stride;
            const auto* actual = static_cast<const std::uint16_t*>((kind ? actual_values : actual_keys).data_ptr());
            for (int head = 0; head < heads; ++head)
                for (int token = 0; token < 4; ++token)
                    for (int d = 0; d < width; ++d) {
                        float expected = 0;
                        for (int mode = 0; mode < 4; ++mode) {
                            const int row = head * 4 + mode, total = 256 * bits;
                            std::uint32_t state = 0;
                            const auto* stream = record + metadata + row * 32 * bits;
                            // Read individual circular bits, independently of the GPU's
                            // adjacent-coordinate extraction and word-boundary handling.
                            for (int j = 0; j < state_bits; ++j) {
                                const int bit = ((255 - d) * bits + j) % total;
                                state |= ((stream[bit / 8] >> (bit & 7)) & 1u) << j;
                            }
                            const std::uint32_t product = state * 0x83dcd12du;
                            const unsigned sum =
                                (product & 255) + ((product >> 8) & 255) + ((product >> 16) & 255) + (product >> 24);
                            const auto base =
                                __float2half_rn(std::fma(float(sum + 1024), __half2float(__ushort_as_half(0x1eee)),
                                                         __half2float(__ushort_as_half(0xc931))));
                            __half scale;
                            std::memcpy(&scale, record + 2 * row, 2);
                            const float value = __half2float(__float2half_rn(__half2float(base) * __half2float(scale)));
                            const int parity = ((token & mode) & 1) ^ (((token & mode) >> 1) & 1);
                            expected += (parity ? -.5f : .5f) * value;
                        }
                        const auto offset = ((std::size_t(image) * heads + head) * 4 + token) * width + d;
                        if (actual[offset] != __half_as_ushort(__float2half_rn(expected)))
                            throw std::runtime_error("Packed KV decode differs from circular-bit/H4 CPU reference");
                        ++checked;
                    }
        }
    std::cerr << "packed KV adjacent decode bits1..8/state0..16, wrap/three-word windows, zero scales and H4 exact "
                 "PASS values="
              << checked << '\n';
}
void check_shared_ram_kv_growth() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    state::KvOffloadConfig policy;
    policy.device = Device(kCUDA, mfq_current_cuda_device());
    policy.buffer_bytes = policy.gpu_budget_bytes = 8192;
    policy.ram_budget_bytes = 4096;
    policy.preallocate = true;
    policy.ssd_enabled = false;
    policy.grow_ram = true;
    const auto store = std::make_shared<state::KvOffloadStore>(policy);
    state::KvOffloadSequence first(store, 32, 64), second(store, 32, 64);
    std::vector<float> contents(4 * 64 * 32, 3.0f);
    std::fill_n(contents.begin(), 128 * 32, 2.0f);
    const auto rows = ops::reshape(ops::cast(ops::tensor(contents, policy.device), kFloat16), {256, 32});
    first.append(ops::slice(rows, 0, 0, 128));
    second.append(ops::slice(rows, 0, 128, 256));
    const auto allocated = [&] {
        for (const auto& [name, value] : store->metrics())
            if (name == "qsa_kv_ram_bytes")
                return value;
        throw std::logic_error("missing shared RAM KV metric");
    };
    if (allocated() <= policy.ram_budget_bytes)
        throw std::runtime_error("shared RAM KV did not grow");
    const auto restored = second.range_host(31, 66).dense();
    const auto values = ops::cast(restored, kFloat32).dense();
    for (std::int64_t i = 0; i < values.numel(); ++i)
        if (values.data_ptr<float>()[i] != 3.0f)
            throw std::runtime_error("shared RAM KV data changed while growing");
    const std::array<std::int64_t, 2> selected{65, 31};
    const std::array slices{state::KvOffloadSequence::GatherSlice{&first, selected, 0},
                            state::KvOffloadSequence::GatherSlice{&second, selected, 4}};
    auto live = first.gather_workspace(6);
    const auto workspace = store->find_graph_gather(state::KvOffloadStore::gather_layout(6, 32, kFloat16));
    if (workspace != live)
        throw std::runtime_error("graph plan did not retain its KV gather workspace");
    live.reset();
    const auto layout = state::KvOffloadStore::gather_layout(12, 32, kFloat16);
    (void)first.gather_workspace(layout.rows);
    const auto bytes = store->graph_workspace_bytes();
    store->reclaim_idle_gathers();
    if (store->graph_workspace_bytes() + layout.gpu_bytes() != bytes || first.gather_workspace(6) != workspace)
        throw std::runtime_error("reclaiming KV gather memory released a live workspace");
    first.gather_into(slices, *workspace);
    const auto gathered = ops::cast(workspace->rows.relocated(Device{kCPU}), kFloat32).dense();
    for (auto [offset, expected] : {std::pair{0, 2.0f}, std::pair{4, 3.0f}})
        for (int i = 0; i < 64; ++i)
            if (gathered.data_ptr<float>()[offset * 32 + i] != expected)
                throw std::runtime_error("batched KV gather mixed independent sequences");
    const auto options = TensorOptions{}.device(policy.device);
    const auto tokens =
        gpu::arange(4, 6, options.dtype(kFloat32)).to(kFloat16).reshape({2, 1, 1}).expand({2, 1, 32}).contiguous();
    const auto ids = gpu::tensor(std::vector<std::int64_t>{65, -1, 128, 31, 128, -1}, options.dtype(kInt64))
                         .to(kInt32)
                         .reshape({2, 1, 3});
    const auto positions = gpu::full({2, 1}, 128, options.dtype(kInt64));
    const std::array lanes{&first, &second};
    const auto staged = gpu::ops::stage_selected_kv(lanes, tokens, ids, 3, 1, 0, positions);
    const auto remapped = staged.indices.to(Device{kCPU}).contiguous();
    const auto lengths = staged.lengths.to(Device{kCPU});
    const std::array<std::int32_t, 6> expected_ids{0, -1, 1, 0, 1, -1};
    if (first.position() != 129 || second.position() != 129 ||
        !std::equal(expected_ids.begin(), expected_ids.end(), remapped.data_ptr<std::int32_t>()) ||
        lengths.data_ptr<std::int32_t>()[0] != 2 || lengths.data_ptr<std::int32_t>()[1] != 2)
        throw std::runtime_error("batched KV staging remapped selections incorrectly");
    const auto merged = staged.rows.to(Device{kCPU}, kFloat32).contiguous();
    const auto* staged_values = merged.data_ptr<float>();
    if (staged_values[0] != 2.0f || staged_values[32] != 4.0f || staged_values[96] != 3.0f ||
        staged_values[128] != 5.0f)
        throw std::runtime_error("batched KV staging returned the wrong values");
    const auto invalid = gpu::full({2, 1, 3}, 129, options.dtype(kInt32));
    invalid.select(0, 1).fill_(130);
    bool rejected = false;
    try {
        (void)gpu::ops::stage_selected_kv(lanes, tokens, invalid, 3, 1, 0,
                                          gpu::full({2, 1}, 129, options.dtype(kInt64)));
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    if (!rejected || first.position() != 129 || second.position() != 129)
        throw std::runtime_error("failed batched KV staging retained partial appends");
    const auto appended =
        gpu::arange(6, 10, options.dtype(kFloat32)).to(kFloat16).reshape({2, 2, 1}).expand({2, 2, 32}).contiguous();
    const auto windows =
        gpu::tensor(std::vector<std::int64_t>{65, 129, 65, 130, 31, 129, 31, 130}, options.dtype(kInt64))
            .to(kInt32)
            .reshape({2, 2, 2});
    const auto window_positions =
        gpu::arange(129, 131, options.dtype(kInt64)).reshape({1, 2}).expand({2, 2}).contiguous();
    const auto joint = gpu::ops::stage_selected_kv(lanes, appended, windows, 3, 1, 0, window_positions);
    const auto compact = joint.indices.to(Device{kCPU}).contiguous();
    const auto joint_lengths = joint.lengths.to(Device{kCPU});
    const std::array<std::int32_t, 8> compact_ids{0, 1, 0, 2, 0, 1, 0, 2};
    if (first.position() != 131 || second.position() != 131 ||
        !std::equal(compact_ids.begin(), compact_ids.end(), compact.data_ptr<std::int32_t>()) ||
        joint_lengths.data_ptr<std::int32_t>()[0] != 3 || joint_lengths.data_ptr<std::int32_t>()[1] != 3)
        throw std::runtime_error("batched KV verification did not reuse selected rows");
    const auto joint_rows = joint.rows.to(Device{kCPU}, kFloat32).contiguous();
    const std::array<float, 6> expected_rows{2, 6, 7, 3, 8, 9};
    for (std::size_t row = 0; row < expected_rows.size(); ++row)
        if (joint_rows.data_ptr<float>()[row * 32] != expected_rows[row])
            throw std::runtime_error("batched KV verification mixed independent sequences");
    second.reset();
    first.reset();
    if (allocated() != policy.ram_budget_bytes)
        throw std::runtime_error("shared RAM KV retained empty growth slabs");
}

void check_staged_ram_kv_graph() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int batch = 4, tokens = 2, width = 32, capacity = 3;
    for (const auto dtype : {kFloat16, kInt32}) {
        state::KvOffloadConfig policy;
        policy.device = Device(kCUDA, mfq_current_cuda_device());
        policy.buffer_bytes = policy.gpu_budget_bytes = 8192;
        policy.ram_budget_bytes = 4096;
        policy.preallocate = policy.ram_preallocated = true;
        policy.ssd_enabled = false;
        auto store = std::make_shared<state::KvOffloadStore>(policy);
        std::array owners{
            state::KvOffloadSequence(store, width, 3, dtype), state::KvOffloadSequence(store, width, 3, dtype),
            state::KvOffloadSequence(store, width, 3, dtype), state::KvOffloadSequence(store, width, 3, dtype)};
        const std::array lanes{&owners[0], &owners[1], &owners[2], &owners[3]};
        if (!std::ranges::all_of(lanes, [&](auto* lane) { return lane->supports_staged_host_append(dtype); }))
            throw std::logic_error("segmented KV fixture did not select host staging");
        const auto options = TensorOptions{}.device(policy.device);
        auto encoded = gpu::zeros({batch, tokens, width}, options.dtype(dtype));
        auto selected = gpu::empty({batch, tokens, capacity}, options.dtype(kInt32));
        auto positions = gpu::empty({batch, tokens}, options.dtype(kInt64));
        auto output = gpu::empty({batch, capacity, width}, encoded.options());
        gpu::ops::SelectedKvRows staged;
        const auto set_inputs = [&](int start) {
            const auto previous = std::max(0, start - 1);
            const std::vector<std::int64_t> ids{previous, start, -1, previous, start + 1, start};
            selected.copy_(gpu::tensor(ids, options.dtype(kInt64))
                               .to(kInt32)
                               .reshape({1, tokens, capacity})
                               .expand(selected.sizes()));
            positions.copy_(gpu::arange(start, start + tokens, options.dtype(kInt64))
                                .reshape({1, tokens})
                                .expand(positions.sizes()));
            for (int lane = 0; lane < batch; ++lane)
                for (int token = 0; token < tokens; ++token)
                    encoded.select(0, lane).select(0, token).fill_(lane * 16 + start + token + 1);
        };
        set_inputs(0);
        gpu::DecodeWindow window(mfq_current_cuda_stream());
        capture(window, [&] {
            staged = gpu::ops::stage_selected_kv(lanes, encoded, selected, capacity, 1, 0, positions);
            output.copy_(staged.rows);
        });
        if (gpu::MappedHostExchange::supported(policy.device.index) && window.segments() != 1)
            throw std::runtime_error("mapped RAM KV added a graph segment");
        for (int start = 0; start < 6; start += tokens) {
            set_inputs(start);
            window.run();
            const auto result = output.to(kCPU, kFloat32);
            const auto remapped = staged.indices.to(kCPU);
            const auto lengths = staged.lengths.to(kCPU);
            const std::array<std::int32_t, 6> expected_indices =
                start ? std::array<std::int32_t, 6>{0, 1, -1, 0, 2, 1} : std::array<std::int32_t, 6>{0, 0, -1, 0, 1, 0};
            for (int lane = 0; lane < batch; ++lane) {
                const auto length = lengths.data_ptr<std::int32_t>()[lane];
                if (length != (start ? 3 : 2) ||
                    !std::equal(expected_indices.begin(), expected_indices.end(),
                                remapped.data_ptr<std::int32_t>() + lane * tokens * capacity))
                    throw std::runtime_error("segmented RAM KV changed the selected indices");
                const std::array<int, 3> expected{std::max(0, start - 1), start + (start == 0), start + 1};
                for (int row = 0; row < length; ++row)
                    if (result.data_ptr<float>()[(lane * capacity + row) * width] != lane * 16 + expected[row] + 1)
                        throw std::runtime_error("segmented RAM KV gathered invalid bytes");
                const auto history = ops::cast(owners[lane].range_host(0, start + tokens), kFloat32).dense();
                for (int row = 0; row < start + tokens; ++row)
                    if (history.data_ptr<float>()[row * width] != lane * 16 + row + 1)
                        throw std::runtime_error("reusing a staged KV buffer changed earlier rows");
            }
        }
        const auto metrics = store->metrics();
        const auto d2h =
            std::ranges::find_if(metrics, [](const auto& item) { return item.first == "qsa_kv_d2h_bytes"; });
        if (d2h == metrics.end() || d2h->second != 3 * encoded.nbytes())
            throw std::runtime_error("segmented RAM KV did not account for its D2H bytes");
        set_inputs(6);
        selected.select(0, batch - 1).fill_(8);
        bool rejected = false;
        try {
            window.run();
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        if (!rejected || std::ranges::any_of(owners, [](const auto& lane) { return lane.position() != 6; }))
            throw std::runtime_error("failed segmented RAM KV read retained a partial append");
    }
}

void check_graph_signal_completion() {
    tyloi::cuda::DecodeWindow window(false);
    auto signal = window.signal();
    const auto read = [&] {
        std::uint32_t value = 0;
        const auto result = cudaMemcpy(&value, signal->admission_flag(), sizeof(value), cudaMemcpyDeviceToHost);
        if (result != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(result));
        return value;
    };
    signal->reset();
    signal->publish(true);
    signal->cancel();
    if (read() != 1)
        throw std::runtime_error("graph cancellation changed a published phase");
    signal->reset();
    signal->cancel();
    signal->publish(true);
    if (read() != 2)
        throw std::runtime_error("graph publication changed a cancelled phase");
    if (signal->probe_transfer_signal()) {
        signal->reset();
        signal->publish(false, true);
        signal->cancel();
        {
            const auto scope = window.transfer_scope();
            const auto result = cudaStreamSynchronize(mfq_current_cuda_stream());
            if (result != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(result));
        }
        if (read() != 1)
            throw std::runtime_error("graph cancellation changed a queued publication");
    }
}
void check_latent_query_storage() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int tokens = 32, heads = 16, width = 576, value_width = 512, cache = 128;
    const auto device = Device{kCUDA, mfq_current_cuda_device()};
    const auto options = TensorOptions{}.device(device).dtype(kFloat32);
    auto query = (gpu::remainder(gpu::arange(0, heads * tokens * width, options), 101) * 0.0137 - 0.75)
                     .reshape({1, heads, tokens, width});
    const auto keys = (gpu::remainder(gpu::arange(0, cache * width, options), 73) * 0.03125 - 1.0625)
                          .to(kFloat16)
                          .reshape({1, cache, width});
    const auto selections =
        gpu::arange(-1, 63, options.dtype(kInt32)).reshape({1, 1, 64}).expand({1, tokens, 64}).contiguous();
    const auto sinks = gpu::full({heads}, -1, options);
    const auto evaluate = [&](const DenseTensor& input) {
        return gpu::hy4_flash::selected_attention(input, keys, selections, sinks, value_width, 0.125).to(Device{kCPU});
    };
    const auto reduced = evaluate(query.to(kFloat16));
    const auto expanded = evaluate(query);
    if (reduced.nbytes() != expanded.nbytes() ||
        std::memcmp(reduced.data_ptr(), expanded.data_ptr(), expanded.nbytes()) != 0)
        throw std::runtime_error("Reduced latent query storage changed MMA output");
}

void check_latent_windows() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int batch = 2, heads = 32, width = 576, value_width = 512, capacity = 197;
    const auto device = Device{kCUDA, mfq_current_cuda_device()};
    const auto options = TensorOptions{}.device(device).dtype(kFloat32);
    const auto keys = (gpu::remainder(gpu::arange(0, batch * capacity * width, options), 79) * 0.0234375 - 0.875)
                          .to(kFloat16)
                          .reshape({batch, capacity, width});
    const auto sinks = gpu::full({heads}, -1, options);
    for (const int tokens : {1, 3, 33}) {
        const auto query =
            (gpu::remainder(gpu::arange(0, batch * heads * tokens * width, options), 101) * 0.0137 - 0.75)
                .to(kFloat16)
                .reshape({batch, heads, tokens, width});
        for (const bool ring : {false, true}) {
            for (const int window : {97, 129}) {
                auto host = gpu::empty({batch, tokens}, TensorOptions{}.device(kCPU).dtype(kInt64));
                for (int i = 0; i < tokens; ++i) {
                    host.data_ptr<std::int64_t>()[i] = i + 3;
                    host.data_ptr<std::int64_t>()[tokens + i] = (ring ? 3 * capacity + 5 : capacity - tokens) + i;
                }
                const auto positions = host.to(device);
                const auto indices =
                    gpu::hy4_flash::latent_indices(query, {}, positions, 1, window, ring ? capacity : 0, false);
                const auto expected =
                    gpu::hy4_flash::selected_attention(query, keys, indices, sinks, value_width, 0.0625)
                        .to(Device{kCPU});
                const auto actual = gpu::hy4_flash::latent_attention(query, keys, {}, positions, sinks, 1, window, ring,
                                                                     false, value_width, 0.0625)
                                        .to(Device{kCPU});
                for (std::int64_t i = 0; i < expected.numel(); ++i) {
                    const auto a = actual.data_ptr<float>()[i], e = expected.data_ptr<float>()[i];
                    if (!std::isfinite(a) || std::abs(a - e) > 0.001f)
                        throw std::runtime_error("Implicit latent window differs from explicit indices");
                }
            }
        }
    }
}

int main(int argc, char** argv) try {
    const auto layout = tyloi::cuda::qsa_cache_layout();
    if (layout.at("tokens_per_block") != 4 || layout.at("gpu_view_bytes").get<std::size_t>() == 0 ||
        layout.at("host_block_metadata_bytes").get<std::size_t>() == 0) {
        throw std::runtime_error("invalid QSA layout for model inspection");
    }
    check_attention_capability_errors();
    if (argc > 1 && std::string(argv[1]) == "--capability-only") {
        std::cout << "QSA capability failure/retry/cache checks PASS\n";
        return 0;
    }
    int devices = 0;
    const auto available = cudaGetDeviceCount(&devices);
    if (available != cudaSuccess || !devices) {
        std::cerr << "adaptive QSA cache test SKIP: " << cudaGetErrorString(available) << " devices=" << devices
                  << '\n';
        return 77;
    }
    set_directory(argc > 1 ? argv[1] : (std::filesystem::current_path() / "qsa-tq-test-cache").string());
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    auto graph_pool = tyloi::cuda::GraphPoolLease::acquire(context, mfq_current_cuda_stream());
    if (argc > 2 && std::string(argv[2]) == "--rollback-only") {
        for (int bits : {8, 4, 16})
            check_accepted_prefix_rollback(bits);
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "--causal-views-only") {
        check_causal_pending_views();
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "--canonical-parity-only") {
        check_canonical_parity();
        return 0;
    }
    if (argc <= 2)
        check_canonical_parity();
    check_pending_commit();
    if (argc > 2 && std::string(argv[2]) == "--pending-commit-only")
        return 0;
    check_shared_ram_kv_growth();
    check_staged_ram_kv_graph();
    check_graph_signal_completion();
    check_latent_query_storage();
    check_latent_windows();
    if (argc > 2 && std::string(argv[2]) == "--attention-only") {
        check_mass_observation();
        check_packed_decode_windows();
        check_nonzero_attention_geometries();
        std::cerr << "adaptive QSA attention-only checks PASS\n";
        return 0;
    }
    check_attention_partitions();
    check_mass_observation();
    check_selected_blocks();
    check_packed_decode_windows();
    check_causal_pending_views();
    for (int bits : {8, 4, 16}) {
        check_eager_causality(bits, 6, 7);
        check_eager_causality(bits, 16, 8);
        check_eager_causality(bits, 16, 64);
    }
    check_async_history();
    for (int bits : {16, 8, 4})
        check_async_history(bits);
    check(6, 17);
    check(10, 257);
    check(10, 257, true, true);
    check(24, 256, true, true);
    check_pending_graph(6, 17);
    check_pending_graph(10, 257);
    check_pending_graph(24, 256);
    check_pending_graph(24, 257);
    check(10, 257, true, true, false);
    check_pending_graph(24, 256, false);
    check_pending_graph(6, 17, false, true);
    check_pending_graph(24, 257, false, false, true);
    check_batch_graph(6, 17, 16);
    check_batch_graph(24, 256, 16);
    check_batch_graph(10, 257, 8);
    check_batch_graph(6, 17, 4);
    check_batch_graph(20, 257, 8);
    check_batch_graph(48, 256, 4);
    check_batch_graph(24, 1024, 16);
    for (int bits : {8, 4, 16})
        check_accepted_prefix_rollback(bits);
    check_nonzero_attention_geometries();
    std::cerr << "adaptive QSA cache checks PASS\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
