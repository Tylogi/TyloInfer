#include "qsa_ram_runtime_cases.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace qsa_ram_runtime {

void prefill_loan_lifetime() {
    setting("TYLOINFER_QSA_RAM_KV_BITS", "16");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32),
               h = f.dtype(::tyloi::kFloat16);
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    auto cache = std::make_unique<tyloi::cuda::QsaTqCache>(128, 6, 2, 64, 3, 13, 128, f, false);
    tyloi::cuda::RotaryEmbedding rotary(8, 128, 10000., {}, false, true);
    const auto index_weight = ::tyloi::cuda::full({13}, 1, f);
    const auto append = [&](int start, int count) {
        auto q = ::tyloi::cuda::zeros({1, 6, count, 64}, h), v = ::tyloi::cuda::full({1, count, 2, 64}, .03125, f);
        auto raw = ::tyloi::cuda::zeros({1, count, 13}, f), iq = ::tyloi::cuda::zeros({1, count, 3, 13}, f),
             gate = ::tyloi::cuda::zeros({1, count, 6, 64}, h);
        auto positions = ::tyloi::cuda::arange(start, start + count, f.dtype(::tyloi::kInt64)).reshape({1, count});
        auto out = cache->forward(
            q, v, v, iq, raw, positions,
            [&](const auto& x, const auto& blocks) {
                if (start)
                    return rotary.pool_normalized(x, index_weight, blocks, 4, 1e-5);
                return ::tyloi::cuda::zeros({1, x.size(1) / 4, 13}, f);
            },
            false, gate);
        const auto actual = out.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
        for (int64_t i = 0; i < actual.numel(); ++i)
            if (std::abs(actual.data_ptr<float>()[i] - .015625f) > .00001f)
                throw std::runtime_error("QSA workspace loan changed causal attention");
    };
    append(0, 4);
    cache->wait();
    auto storage = ::tyloi::cuda::empty({8 << 20}, f.dtype(::tyloi::kUInt8));
    context->begin_workspace_loan({{storage.data_ptr(), storage.nbytes()}}, stream);
    try {
        append(4, 33);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        cache->collect();
        context->suspend_workspace_loan();
        context->end_workspace_loan();
    } catch (...) {
        context->suspend_workspace_loan();
        cache.reset();
        try {
            context->end_workspace_loan();
        } catch (...) {
        }
        throw;
    }
    append(37, 7);
    cache->wait();
    std::cout << "QSA growing prefill workspace survives expert-loan release and later continuation PASS\n";
}
bool prefill_allocation_plan_regression() {
    using namespace tyloi;
    constexpr std::size_t MiB = 1ULL << 20;
    // Earlier runtime tests can retain small tensors in their workspace pool.
    // Use a separate ordinary pool while keeping the real device-wide budget.
    cuda::ContextSet contexts;
    cuda::ContextGuard context_guard(contexts);
    const auto context = cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    context->reclaim_idle_memory();
    if (context->available_memory() < 512 * MiB) {
        std::cout << "SKIP: QSA allocation-plan fixture needs 512 MiB of available device memory\n";
        return false;
    }
    struct Environment {
        std::vector<std::pair<const char*, std::optional<std::string>>> saved;
        void set(const char* key, const char* value) {
            saved.emplace_back(key, cuda::env_value(key));
            cuda::env_set(key, value);
        }
        ~Environment() {
            for (auto it = saved.rbegin(); it != saved.rend(); ++it)
                if (it->second)
                    cuda::env_set(it->first, it->second->c_str());
                else
                    cuda::env_clear(it->first);
        }
    } environment;
    environment.set("TYLOINFER_QSA_CACHE_MODE", "fp16");
    environment.set("TYLOINFER_QSA_RAM_KV_BITS", "16");
    environment.set("TYLOINFER_QSA_RAM_BUDGET_BYTES", "134217728");
    environment.set("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    environment.set("TYLOINFER_QSA_PREFILL_SCORE_BYTES", "67108864");
    environment.set("TYLOINFER_QSA_CPU_INDEXER", "0");
    environment.set("TYLOINFER_QSA_PREFILL_STAGING", "1");
    const auto f = TensorOptions{}.device(Device(kCUDA, mfq_current_cuda_device())).dtype(kFloat32);
    const auto h = f.dtype(kFloat16);
    constexpr int heads = 16, index_width = 8;
    struct Case {
        const char* name;
        int requested, kv_heads, width;
        bool fragmented, reused;
        std::size_t loan;
        bool window = false;
        std::size_t ordinary_allowance = 4 * MiB;
    };
    const std::array cases{Case{"contiguous", 128, 1, 64, false, false, 32 * MiB},
                           Case{"fragmented", 128, 1, 64, true, false, 32 * MiB},
                           Case{"ordinary", 1280, 16, 256, false, false, 256 * MiB, false, 64 * MiB},
                           Case{"reused", 1280, 16, 256, false, true, 256 * MiB, false, 64 * MiB},
                           Case{"whole-window", 129, 1, 64, true, false, 32 * MiB, true}};
    for (const auto& test : cases) {
        const int attention_budget = (test.requested + 3) / 4 * 4;
        const auto make_cache = [&] {
            // Match QsaCore::State: persistent metadata must not pin ordinary
            // workspace pages that this fixture is trying to constrain.
            cuda::ResidentAllocationScope resident;
            return std::make_unique<cuda::QsaTqCache>(test.requested + 16, heads, test.kv_heads, test.width, 1,
                                                      index_width, attention_budget, f, false);
        };
        auto cache = make_cache();
        const auto fresh_growth = cache->prefill_resident_growth_bytes(test.requested);
        const auto value = [](int token, int column) {
            // Exactly representable FP16 values give a nonconstant independent
            // causal oracle without an extra quantization reference.
            return .03125f + float((token + 3 * column) % 17 - 8) / 512.f;
        };
        const auto verify = [&](const DenseTensor& result, int start, int count) {
            double squared_error = 0, energy = 0, maximum = 0;
            for (int row = 0; row < count; ++row)
                for (int column = 0; column < test.width; ++column) {
                    double expected = 0;
                    for (int token = 0; token <= start + row; ++token)
                        expected += value(token, column);
                    expected *= .5 / double(start + row + 1);
                    for (int head = 0; head < heads; ++head) {
                        const auto actual = result.data_ptr<float>()[(row * heads + head) * test.width + column];
                        if (!std::isfinite(actual))
                            throw std::runtime_error("QSA planned execution produced nonfinite values");
                        const auto difference = double(actual) - expected;
                        squared_error += difference * difference;
                        energy += expected * expected;
                        maximum = std::max(maximum, std::abs(difference));
                    }
                }
            // Use the same normalized error bound as the FP16 causal-cache
            // reference above; the canonical Hadamard image is rounded to FP16.
            if (squared_error > 2e-6 * energy)
                throw std::runtime_error(std::string("QSA planned causal reference mismatch: ") + test.name +
                                         " maximum=" + std::to_string(maximum) +
                                         " relative_mse=" + std::to_string(squared_error / energy) +
                                         " first=" + std::to_string(result.data_ptr<float>()[0]));
        };
        std::int64_t pooled_blocks = 0;
        const auto execute = [&](int start, int count, DenseTensor output = {}) {
            const bool own_output = !output.defined();
            auto query = cuda::zeros({1, heads, count, test.width}, h);
            auto key = cuda::zeros({1, count, test.kv_heads, test.width}, f);
            auto host_value = cuda::empty({1, count, test.kv_heads, test.width}, f.device(kCPU));
            for (int token = 0; token < count; ++token)
                for (int head = 0; head < test.kv_heads; ++head)
                    for (int column = 0; column < test.width; ++column)
                        host_value.data_ptr<float>()[(token * test.kv_heads + head) * test.width + column] =
                            value(start + token, column);
            auto values = host_value.to(f);
            auto iq = cuda::zeros({1, count, 1, index_width}, f);
            auto raw = cuda::zeros({1, count, index_width}, f);
            auto gate = cuda::zeros({1, count, heads, test.width}, h);
            if (own_output)
                output = cuda::empty({count, heads, test.width}, h);
            auto positions = cuda::arange(start, start + count, f.dtype(kInt64)).reshape({1, count});
            const auto pool = [&](const DenseTensor& raw_values, const DenseTensor& block_positions) {
                if (block_positions.numel() != raw_values.size(1) / 4)
                    throw std::runtime_error("QSA planned pooling lost its block positions");
                pooled_blocks += block_positions.numel();
                return cuda::zeros({1, raw_values.size(1) / 4, index_width}, f);
            };
            const auto result = cache->forward(query, key, values, iq, raw, positions, pool, false, gate, output);
            if (cache->position() != start + count)
                throw std::runtime_error("QSA plan execution lost selected rows");
            if (own_output) {
                const auto host = result.cpu().to(kFloat32).contiguous();
                cache->wait();
                verify(host, start, count);
            }
        };
        // Exercise the same public operator without a limit first. This warms
        // library state and independently verifies the numerical fixture.
        execute(0, test.requested);
        cache->truncate(0);
        cache->wait();
        pooled_blocks = 0;
        if (!test.reused) {
            cache.reset();
            context->reclaim_idle_memory();
            cache = make_cache();
        }
        const auto growth = cache->prefill_resident_growth_bytes(test.requested);
        if (test.reused && !(growth < fresh_growth))
            throw std::runtime_error("QSA append/archive reuse fixture did not preserve its allocations");

        struct BudgetLoan {
            std::shared_ptr<cuda::Context> context;
            std::unique_ptr<cuda::QsaTqCache>& cache;
            cudaStream_t stream;
            std::size_t saved_limit;
            bool active = false;
            ~BudgetLoan() {
                if (active) {
                    (void)cudaStreamSynchronize(stream);
                    context->suspend_workspace_loan();
                    cache.reset();
                    try {
                        context->end_workspace_loan();
                    } catch (...) {
                        context->retire_workspace_loan();
                    }
                }
                try {
                    context->set_memory_limit(saved_limit);
                } catch (...) {
                }
            }
            void finish() {
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                cache->collect();
                context->suspend_workspace_loan();
                context->end_workspace_loan();
                active = false;
                context->set_memory_limit(saved_limit);
            }
        } loan{context, cache, stream, context->memory_stats().limit};
        const auto blocks = test.fragmented ? 16 : 1;
        const auto block_bytes = test.loan / blocks;
        constexpr std::size_t guard_bytes = 256;
        // A loan backing is resident weight storage. Allocating it in the
        // temporary pool would leave its page padding available as extra scratch.
        auto backing = [&] {
            cuda::RoutedWeightAllocationScope resident;
            return std::make_shared<DenseTensor>(
                cuda::empty({std::int64_t(test.loan + blocks * guard_bytes)}, f.dtype(kUInt8)));
        }();
        backing->fill_(0x5a);
        std::vector<std::pair<void*, std::size_t>> regions;
        for (int block = 0; block < blocks; ++block)
            regions.emplace_back(backing->data_ptr<std::uint8_t>() + block * (block_bytes + guard_bytes), block_bytes);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        context->reclaim_idle_memory();
        // Retain otherwise reusable resident pages so cache growth is tested
        // against the controlled process allowance, not allocator page padding.
        std::vector<DenseTensor> occupied_resident_pages;
        for (int page = 0; page < 64; ++page) {
            const auto idle = context->allocation_headroom().resident_reusable;
            if (idle <= MiB)
                break;
            {
                cuda::ResidentAllocationScope resident;
                occupied_resident_pages.push_back(cuda::empty({std::int64_t(MiB)}, f.dtype(kUInt8)));
            }
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (context->allocation_headroom().resident_reusable >= idle)
                throw std::runtime_error("QSA fixture could not occupy reusable resident pages");
        }
        if (context->allocation_headroom().resident_reusable > MiB)
            throw std::runtime_error("QSA fixture resident padding exceeds its bounded setup");
        // Resident growth needs room for the allocator's physical pages. The
        // larger cases exceed that allowance even when their loan is sufficient.
        const auto ordinary_allowance = test.ordinary_allowance;
        std::size_t ordinary = 0;
        // Pool retirement can lower process residency during set_memory_limit.
        // Existing reusable bytes are part of the allowance, not extra capacity.
        // Establish the measured allowance after retirement, not its old peak.
        for (int attempt = 0; attempt < 4; ++attempt) {
            const auto reusable = context->reusable_workspace_bytes();
            if (reusable > ordinary_allowance)
                throw std::runtime_error("QSA fixture has excess live ordinary-pool padding: " +
                                         std::to_string(reusable));
            const auto baseline = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
            context->set_memory_limit(baseline + ordinary_allowance - reusable);
            ordinary = context->available_memory() + context->reusable_workspace_bytes();
            if (ordinary == ordinary_allowance)
                break;
        }
        if (ordinary != ordinary_allowance)
            throw std::runtime_error(
                "QSA fixture could not establish its ordinary allocation allowance: " + std::to_string(ordinary) +
                " reusable=" + std::to_string(context->reusable_workspace_bytes()));
        const auto room = context->allocation_headroom();
        if (test.kv_heads > 1 && ((growth > room.free + room.resident_reusable) == test.reused))
            throw std::runtime_error("QSA fixture failed to isolate ordinary growth from reusable buffers: growth=" +
                                     std::to_string(growth) + " free=" + std::to_string(room.free) +
                                     " resident_reusable=" + std::to_string(room.resident_reusable));
        context->begin_workspace_loan(regions, stream, backing);
        loan.active = true;
        if (context->workspace_available() != test.loan || context->workspace_largest_available(stream) != block_bytes)
            throw std::runtime_error("QSA fixture lost its controlled continuous/fragmented loan geometry");
        cuda::QsaTqCache::PrefillInputs inputs;
        // These are the actual tensors allocated by execute(), in that order;
        // no attention scratch or cache allocation formula is duplicated.
        inputs.per_row = {std::size_t(heads * test.width) * sizeof(std::uint16_t),
                          std::size_t(test.kv_heads * test.width) * sizeof(float),
                          std::size_t(test.kv_heads * test.width) * sizeof(float),
                          index_width * sizeof(float),
                          index_width * sizeof(float),
                          std::size_t(heads * test.width) * sizeof(std::uint16_t)};
        if (test.window)
            inputs.fixed.push_back(std::size_t(test.requested) * heads * test.width * sizeof(std::uint16_t));
        else
            inputs.per_row.push_back(std::size_t(heads * test.width) * sizeof(std::uint16_t));
        inputs.per_row.push_back(sizeof(std::int64_t));
        std::optional<cuda::QsaTqCache::PrefillScope> whole_window;
        if (test.window)
            whole_window.emplace(*cache, test.requested);
        const auto before = context->memory_stats().allocated;
        const auto selected = cache->prefill_rows(test.requested, inputs);
        if (context->memory_stats().allocated != before || cache->position() != 0)
            throw std::runtime_error("QSA row planning allocated memory or mutated request state");
        const bool complete = !test.fragmented && (test.kv_heads == 1 || test.reused);
        if (selected <= 8 || selected > test.requested ||
            (complete ? selected != test.requested : selected == test.requested))
            throw std::runtime_error(std::string("QSA exact allocation selection mismatch: ") + test.name +
                                     " selected=" + std::to_string(selected) + " ordinary=" + std::to_string(ordinary));
        if (test.window) {
            const auto tail = test.requested % selected;
            if (tail <= 0 || tail > 8 || tail % 4 == 0)
                throw std::runtime_error("QSA whole-window fixture did not reach its partial decode tail");
            // Match forward_adaptive: select once, then allocate the complete
            // output once, and keep that owner through every selected tile.
            auto full_output = cuda::empty({test.requested, heads, test.width}, h);
            inputs.fixed.clear();
            for (int begin = 0; begin < test.requested; begin += int(selected)) {
                const auto count = std::min(int(selected), test.requested - begin);
                cache->prepare_prefill_inputs(count, inputs);
                execute(begin, count, full_output.narrow(0, begin, count));
            }
            whole_window.reset();
            const auto result = full_output.cpu().to(kFloat32).contiguous();
            cache->wait();
            full_output = {};
            if (cache->position() != test.requested || pooled_blocks != test.requested / 4)
                throw std::runtime_error("QSA whole-window execution omitted a tile or pooled a prefix twice");
            verify(result, 0, test.requested);
        } else
            execute(0, int(selected));
        loan.finish();
        if (context->workspace_loan_active())
            throw std::runtime_error("QSA plan left a live workspace loan");
        const auto host_backing = backing->cpu();
        for (int block = 0; block < blocks; ++block) {
            const auto* guard =
                host_backing.data_ptr<std::uint8_t>() + block * (block_bytes + guard_bytes) + block_bytes;
            if (!std::all_of(guard, guard + guard_bytes, [](auto byte) { return byte == 0x5a; }))
                throw std::runtime_error("QSA selected allocation crossed a fragmented-loan guard");
        }
        std::cout << "QSA exact prefill allocation " << test.name << " rows=" << selected << '/' << test.requested
                  << " ordinary=" << ordinary << " loan=" << test.loan << " PASS\n";
    }
    return true;
}

void long_prefill_operand_reuse() {
    setting("TYLOINFER_QSA_RAM_KV_BITS", "16");
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", std::to_string(128ULL << 20));
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    setting("TYLOINFER_QSA_PREFILL_SCORE_BYTES", std::to_string(512ULL << 10));
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32),
               h = f.dtype(::tyloi::kFloat16);
    constexpr int history = 17000, queries = 128, heads = 8, kh = 2, width = 256, iw = 13;
    tyloi::cuda::QsaTqCache cache(history + 8192, heads, kh, width, 3, iw, 2048, f, false);
    auto host = ::tyloi::cuda::empty({1, history + queries, kh, width}, f.device(::tyloi::kCPU));
    for (int i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = i % width < 2 ? .03125f : .04f * std::sin(float(i) * .013f);
    auto values = host.to(::tyloi::kCUDA);
    const auto pool = [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, f); };
    {
        auto q = ::tyloi::cuda::zeros({1, heads, history, width}, h),
             k = ::tyloi::cuda::zeros({1, history, kh, width}, f);
        auto iq = ::tyloi::cuda::zeros({1, history, 3, iw}, f), raw = ::tyloi::cuda::zeros({1, history, iw}, f);
        auto positions = ::tyloi::cuda::arange(history, f.dtype(::tyloi::kInt64)).reshape({1, history});
        (void)cache.forward(q, k, values.narrow(1, 0, history), iq, raw, positions, pool, true);
        cache.wait();
    }
    {
        const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
        const auto limit = context->memory_stats().limit;
        context->set_memory_limit(std::max(context->resident_memory_usage(), context->memory_stats().allocated) +
                                  (512ULL << 20));
        const auto available = context->available_memory() + context->reusable_workspace_bytes();
        const auto rows = cache.prefill_rows(8192);
        context->set_memory_limit(limit);
        const auto resident = cache.prefill_resident_growth_bytes(8192);
        const auto append_workspace = cache.prefill_workspace_bytes(8192);
        const auto decode_workspace = cache.prefill_workspace_bytes(8);
        if (append_workspace.ordinary != resident || !append_workspace.loanable || decode_workspace.ordinary ||
            decode_workspace.loanable)
            throw std::runtime_error("QSA prefill admission omitted score scratch or charged fixed decode scratch");
        if (rows != 8192)
            throw std::runtime_error("Tiled QSA scores unnecessarily split the outer PP/GEMM batch: rows=" +
                                     std::to_string(rows) + " available=" + std::to_string(available));
    }
    auto q = ::tyloi::cuda::zeros({1, heads, queries, width}, h), k = ::tyloi::cuda::zeros({1, queries, kh, width}, f);
    auto v = values.narrow(1, history, queries), iq = ::tyloi::cuda::zeros({1, queries, 3, iw}, f),
         raw = ::tyloi::cuda::zeros({1, queries, iw}, f);
    auto positions = ::tyloi::cuda::arange(history, history + queries, f.dtype(::tyloi::kInt64)).reshape({1, queries});
    auto gate = ::tyloi::cuda::zeros({1, queries, heads, width}, h);
    std::array<::tyloi::DenseTensor, 2> results;
    for (int staged = 0; staged < 2; ++staged) {
        setting("TYLOINFER_QSA_PREFILL_STAGING", std::to_string(staged));
        results[staged] = cache.forward(q, k, v, iq, raw, positions, pool, false, gate)
                              .to(::tyloi::kCPU, ::tyloi::kFloat32)
                              .contiguous();
        cache.wait();
        if (!staged)
            cache.truncate(history);
    }
    cache.truncate(history);
    const auto canonical = 2 * std::size_t(queries) * kh * width * sizeof(std::uint16_t);
    if (cache.prefill_resident_growth_bytes(queries) != canonical)
        throw std::runtime_error("QSA prefill budget charged reusable append and archive buffers");
    std::vector<tyloi::DenseTensor> tiles;
    {
        tyloi::cuda::QsaTqCache::PrefillScope layer(cache, history + queries);
        const int rows = queries / 2;
        for (int begin = 0; begin < queries; begin += rows) {
            tiles.push_back(cache.forward(q.narrow(2, begin, rows), k.narrow(1, begin, rows), v.narrow(1, begin, rows),
                                          iq.narrow(1, begin, rows), raw.narrow(1, begin, rows),
                                          positions.narrow(1, begin, rows), pool, false, gate.narrow(1, begin, rows)));
        }
    }
    auto layered = tyloi::cuda::cat(tiles, 0).to(tyloi::kCPU, tyloi::kFloat32).contiguous();
    cache.wait();
    const auto append = std::size_t(queries) * (2 * kh * width + iw) * sizeof(float);
    const auto archive = canonical + (queries / 4) * (8 * iw + 2 * (iw + 2));
    if (cache.prefill_resident_growth_bytes(queries) != append + canonical + archive)
        throw std::runtime_error("QSA prefill budget omitted append or archive growth");
    double maximum = 0, layer_difference = 0;
    for (int64_t i = 0; i < results[0].numel(); ++i) {
        const double difference = std::abs(results[0].data_ptr<float>()[i] - results[1].data_ptr<float>()[i]);
        if (!std::isfinite(difference))
            throw std::runtime_error("Long QSA prefill produced nonfinite output");
        maximum = std::max(maximum, difference);
        const double layered_error = std::abs(layered.data_ptr<float>()[i] - results[1].data_ptr<float>()[i]);
        if (!std::isfinite(layered_error))
            throw std::runtime_error("Scoped QSA staging produced nonfinite output");
        layer_difference = std::max(layer_difference, layered_error);
        if (i % width < 2 && std::abs(results[1].data_ptr<float>()[i] - .015625f) > 2e-5f)
            throw std::runtime_error("Long staged QSA changed constant-value causal attention");
    }
    if (maximum > 2e-4)
        throw std::runtime_error("Long staged QSA differs from direct mixed-precision attention");
    if (layer_difference > 2e-4 || cache.position() != history + queries)
        throw std::runtime_error("Scoped QSA staging changed attention or the final position");
    setting("TYLOINFER_QSA_PREFILL_STAGING", "1");
    setting("TYLOINFER_QSA_PREFILL_SCORE_BYTES", std::to_string(64ULL << 20));
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    std::cout << "Long QSA prefill beyond32MiB, multiple score tiles and direct-reference parity PASS max=" << maximum
              << '\n';
}

} // namespace qsa_ram_runtime
