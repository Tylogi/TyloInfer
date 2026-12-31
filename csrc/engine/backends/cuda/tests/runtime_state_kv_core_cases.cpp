#include "execution_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"

#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "runtime_state_cases.h"

namespace tyloi::cuda::test::runtime_state {
using namespace tyloi;
using namespace tyloi::cuda;

void check_kv_memory(TestExecution& execution) {
    namespace tb = tyloi::cuda;
    const auto options = tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kFloat16);
    memory::KvOptions config;
    config.dynamic = true;
    KvMemoryManager manager(config);
    // The arena receives encoded row width, including both affine records.
    auto allocation = manager.add(32768, 2, 128, 128, 16 + 2, 4, options);
    manager.finalize(execution.weights);
    check(allocation->index.scalar_type() == tensor::kInt16 && allocation->pooled.scalar_type() == tensor::kInt16 &&
              allocation->index.size(-1) == 18 && allocation->pooled.size(-1) == 18,
          "QSA Indexer allocation lost INT16 affine scale/zero records");
    const auto bytes = allocation->gpu_bytes();
    auto* address = allocation->keys.dense().data_ptr();
    auto prefix = tb::full({1, 2, 16, 128}, 3.0, options);
    allocation->keys.dense().narrow(2, 0, 16).copy_(prefix);
    manager.ensure(24576);
    check(allocation->keys.dense().data_ptr() == address, "dynamic KV moved its virtual address");
    check(allocation->gpu_bytes() > bytes, "dynamic KV failed to map growth pages");
    auto host = allocation->keys.dense().narrow(2, 0, 16).to(tensor::kCPU, tensor::kFloat32).contiguous();
    for (int i = 0; i < host.numel(); ++i)
        check(host.data_ptr<float>()[i] == 3.0f, "dynamic KV growth corrupted existing values");
    // Allocation admission must fail before creating any SSD fallback.
    memory::KvOptions constrained;
    constrained.gpu_limit = 8192;
    constrained.ram_limit_set = true;
    constrained.ram_limit = 0;
    KvMemoryManager rejected(constrained);
    auto pending = rejected.add(128, 1, 32, 32, 32, 2, options);
    bool failed = false;
    try {
        rejected.finalize(execution.weights);
    } catch (const std::runtime_error& e) {
        failed = std::string(e.what()).find("kv_memory_insufficient:") == 0;
    }
    check(failed && !pending->ready, "automatic KV silently exceeded RAM/VRAM capacity");

    // A small resident window deliberately overflows the selected-row union.
    // Both GPU hits and direct RAM reads must agree with a GPU-only oracle.
    for (int width : {32, 256})
        for (double bits : {0., 2.5, 4.}) {
            memory::KvOptions automatic;
            automatic.auto_stream_threshold = 128;
            automatic.resident_cells = 4;
            automatic.ram_limit_set = true;
            automatic.ram_limit = 1 << 20;
            KvMemoryManager tiered(automatic);
            const auto floating = options.dtype(tensor::kFloat32);
            const int key_bits = int(std::floor(bits)), value_bits = int(std::ceil(bits));
            const int key_width = bits ? cuda_kv_packed_width(width, key_bits) : width;
            const int value_width = bits ? cuda_kv_packed_width(width, value_bits) : width;
            auto memory = tiered.add(128, 1, key_width, value_width, 8, 4,
                                     options.dtype(bits ? tensor::kInt32 : tensor::kFloat16));
            tiered.finalize(execution.weights);
            check(memory->host && memory->hot.defined() && !memory->offload,
                  "automatic RAM KV did not keep a graph-compatible resident window");
            check(memory->ram_bytes() == memory->layout.raw_bytes() &&
                      memory->gpu_bytes() < memory->layout.raw_bytes() + memory->layout.index_bytes() + 4096,
                  "automatic RAM KV incorrectly charged the full raw cache to VRAM");
            auto raw = tb::arange(128 * width, floating).remainder(23).reshape({1, 1, 128, width}) / 23.;
            auto encoded_keys = bits ? cuda_kv_encode(raw, key_bits, false) : raw.to(tensor::kFloat16);
            auto encoded_values = bits ? cuda_kv_encode(raw * .5, value_bits, true) : (raw * .5).to(tensor::kFloat16);
            memory->keys.dense().copy_(encoded_keys);
            memory->values.dense().copy_(encoded_values);
            auto query = tb::full({1, 2, 2, width}, .125, floating);
            auto selected =
                tb::tensor(std::vector<int32_t>{1, 2, 3, 4, 127, 2, 1, 5, 6, 126}, options.dtype(tensor::kInt32))
                    .reshape({1, 2, 5});
            const auto check_published = [&](const std::vector<int>& rows) {
                const auto tags = memory->hot.mapping.cpu().contiguous();
                const auto slots = memory->hot.slot_ids.cpu().contiguous();
                for (int row : rows)
                    check(tags.data_ptr<int32_t>()[row] >= 0, "published KV row was not resident");
                for (const auto& pair : {std::pair{memory->keys.dense(), memory->hot.keys},
                                         std::pair{memory->values.dense(), memory->hot.values}}) {
                    const auto raw = pair.first.cpu().contiguous(), hot = pair.second.cpu().contiguous();
                    const auto bytes = raw.size(3) * raw.element_size();
                    for (int row = 0; row < 128; ++row) {
                        const int slot = tags.data_ptr<int32_t>()[row];
                        if (slot < 0)
                            continue;
                        check(slot < 4 && slots.data_ptr<int32_t>()[slot] == row,
                              "published KV has inconsistent row/slot ownership");
                        check(std::memcmp(static_cast<const char*>(raw.data_ptr()) + row * bytes,
                                          static_cast<const char*>(hot.data_ptr()) + slot * bytes, bytes) == 0,
                              "published KV retained stale encoded data");
                    }
                }
            };
            memory->hot.publish(memory->keys.dense(), memory->values.dense(),
                                tb::arange(4, options.dtype(tensor::kInt64)));
            check_published({0, 1, 2, 3});
            auto prefix =
                tb::tensor(std::vector<int32_t>{0, 1, 2, 3}, options.dtype(tensor::kInt32)).reshape({1, 1, 4});
            memory->hot.prepare(memory->keys.dense(), memory->values.dense(), prefix,
                                tb::tensor(std::vector<int64_t>{3}, options.dtype(tensor::kInt64)), 128, true);
            check(memory->hot.control.cpu().contiguous().data_ptr<int64_t>()[2] == 0,
                  "resident short prefix still queued RAM reads");
            // One append larger than the cache must retain the final window.
            memory->hot.publish(memory->keys.dense(), memory->values.dense(),
                                tb::arange(10, options.dtype(tensor::kInt64)));
            check_published({6, 7, 8, 9});
            const auto wrapped = memory->hot.mapping.cpu().contiguous();
            for (int row = 0; row < 6; ++row)
                check(wrapped.data_ptr<int32_t>()[row] < 0, "wrapped KV append retained an overwritten row tag");
            const auto compare = [&] {
                auto key = memory->keys.dense().clone(), value = memory->values.dense().clone();
                memory->hot.prepare(memory->keys.dense(), memory->values.dense(), selected);
                auto expected =
                    bits ? cuda_kv_attention(query, key, value, state::KvQuantization{double(bits)}, selected)
                         : mfq_qwen4_exp::sparse_gqa_attention(query, key, value, selected);
                auto actual =
                    bits ? cuda_kv_attention(query, memory->keys.dense(), memory->values.dense(),
                                             state::KvQuantization{double(bits)}, selected, {}, 0, {}, 0, {}, {}, 0,
                                             memory->hot.view())
                         : mfq_qwen4_exp::sparse_gqa_attention(query, memory->keys.dense(), memory->values.dense(),
                                                               selected, memory->hot.view());
                auto a = actual.cpu().contiguous(), e = expected.cpu().contiguous();
                for (int64_t i = 0; i < a.numel(); ++i)
                    check(std::abs(a.data_ptr<float>()[i] - e.data_ptr<float>()[i]) < 1e-5,
                          "resident/RAM selected attention changed the GPU-only result");
            };
            compare();
            compare();
            memory->hot.prepare(memory->keys.dense(), memory->values.dense(),
                                tb::tensor(std::vector<int32_t>{1}, options.dtype(tensor::kInt32)).reshape({1, 1, 1}));
            check(memory->hot.mapping.cpu().contiguous().data_ptr<int32_t>()[1] >= 0,
                  "KV overwrite test did not begin with a resident old row");
            auto replacement = tb::full({1, 1, 1, width}, .875, floating);
            memory->keys.dense().narrow(2, 1, 1).copy_(bits ? cuda_kv_encode(replacement, key_bits, false)
                                                            : replacement.to(tensor::kFloat16));
            memory->values.dense().narrow(2, 1, 1).copy_(bits ? cuda_kv_encode(replacement, value_bits, true)
                                                              : replacement.to(tensor::kFloat16));
            memory->hot.publish(memory->keys.dense(), memory->values.dense(),
                                tb::tensor(std::vector<int64_t>{1}, options.dtype(tensor::kInt64)));
            check_published({1});
            // Rewind below the hot-window boundary after a long-prefix lookup.
            memory->hot.publish(memory->keys.dense(), memory->values.dense(),
                                tb::arange(2, options.dtype(tensor::kInt64)));
            check_published({0, 1});
            compare();
            memory->hot.reset();
            compare();
            auto counters = memory->hot.control.cpu().contiguous();
            check(counters.data_ptr<int64_t>()[4] > 0 && counters.data_ptr<int64_t>()[5] > 0,
                  "resident KV test failed to exercise cold fills and bounded overflow");
        }
    memory::KvOptions no_ram;
    no_ram.auto_stream_threshold = 128;
    no_ram.resident_cells = 4;
    no_ram.ram_limit_set = true;
    no_ram.ram_limit = 0;
    KvMemoryManager gpu_only(no_ram);
    auto resident = gpu_only.add(128, 1, 32, 32, 8, 4, options);
    gpu_only.finalize(execution.weights);
    check(!resident->host && !resident->hot.defined(), "automatic KV ignored an unavailable RAM budget");
}

void check_exclusive_kv(TestExecution& execution) {
    namespace tb = tyloi::cuda;
    const auto options = tensor::TensorOptions().device(tensor::kCUDA);
    for (int width : {32, 256})
        for (double bits : {0., 2.5, 4.}) {
            const int maximum = 128, heads = 2, cells = 5;
            const int kw = bits ? cuda_kv_packed_width(width, int(std::floor(bits))) : width;
            const int vw = bits ? cuda_kv_packed_width(width, int(std::ceil(bits))) : width;
            memory::KvOptions policy;
            policy.budget_policy = true;
            policy.ram_limit_set = true;
            policy.ram_limit = 1 << 20;
            policy.gpu_budget = (maximum + maximum / 4) * (8 + 2) * 2 + cells * heads * (kw + vw) * (bits ? 4 : 2);
            KvMemoryManager manager(policy);
            auto memory =
                manager.add(maximum, heads, kw, vw, 8 + 2, 4, options.dtype(bits ? tensor::kInt32 : tensor::kFloat16));
            manager.finalize(execution.weights);
            check(memory->hot.exclusive(), "budgeted KV did not use exclusive GPU/RAM tiers");
            check(memory->ram_bytes() == std::size_t(maximum - cells) * heads * (kw + vw) * (bits ? 4 : 2),
                  "RAM KV duplicated GPU capacity");
            auto raw = tb::arange(heads * maximum * width, options.dtype(tensor::kFloat32))
                           .remainder(29)
                           .reshape({1, heads, maximum, width}) /
                       29.;
            auto k = bits ? cuda_kv_encode(raw, int(std::floor(bits)), false) : raw.to(tensor::kFloat16);
            auto v = bits ? cuda_kv_encode(raw * .5, int(std::ceil(bits)), true) : (raw * .5).to(tensor::kFloat16);
            auto positions = tb::arange(maximum, options.dtype(tensor::kInt64));
            memory->hot.append(k.narrow(2, 0, 31), v.narrow(2, 0, 31), positions.narrow(0, 0, 31));
            memory->hot.append(k.narrow(2, 31, 97), v.narrow(2, 31, 97), positions.narrow(0, 31, 97));
            auto selected =
                tb::tensor(std::vector<int32_t>{1, 2, 3, 4, 127, 2, 1, 5, 6, 126}, options.dtype(tensor::kInt32))
                    .reshape({1, 2, 5});
            auto query = tb::full({1, 4, 2, width}, .125, options.dtype(tensor::kFloat32));
            const auto compare = [&] {
                memory->hot.prepare(memory->keys.dense(), memory->values.dense(), selected);
                auto expected = bits ? cuda_kv_attention(query, k, v, state::KvQuantization{bits}, selected)
                                     : mfq_qwen4_exp::sparse_gqa_attention(query, k, v, selected);
                auto actual =
                    bits ? cuda_kv_attention(query, memory->keys.dense(), memory->values.dense(),
                                             state::KvQuantization{bits}, selected, {}, 0, {}, 0, {}, {}, 0,
                                             memory->hot.view())
                         : mfq_qwen4_exp::sparse_gqa_attention(query, memory->keys.dense(), memory->values.dense(),
                                                               selected, memory->hot.view());
                auto a = actual.cpu().contiguous(), e = expected.cpu().contiguous();
                for (int64_t i = 0; i < a.numel(); ++i)
                    check(std::abs(a.data_ptr<float>()[i] - e.data_ptr<float>()[i]) < 1e-5,
                          "exclusive KV attention differs from GPU-only oracle");
                auto saved = memory->hot.gather(maximum);
                for (const auto& pair : {std::pair{saved.first, k}, std::pair{saved.second, v}}) {
                    auto found = pair.first.cpu().contiguous(), oracle = pair.second.cpu().contiguous();
                    check(std::memcmp(found.data_ptr(), oracle.data_ptr(), found.nbytes()) == 0,
                          "exclusive KV migration corrupted encoded rows");
                }
            };
            compare();
            compare();
            // Rewrites at full capacity must reuse free GPU slots as well as RAM
            // slots; a fixed ring destination would require an extra cold row.
            for (int row : {1, 127, 4, 126, 2, 3}) {
                auto kr = k.narrow(2, row, 1).contiguous(), vr = v.narrow(2, row, 1).contiguous();
                memory->hot.append(kr, vr, positions.narrow(0, row, 1));
                compare();
            }
            memory->hot.reset();
            memory->hot.append(k, v, positions);
            compare();
        }
}

void check_decode_kv_append() {
    namespace tb = tyloi::cuda;
    auto stream = mfq_get_stream_from_pool();
    MfqCudaStreamGuard guard(stream);
    auto context = default_context();
    const auto pool = GraphPoolLease::acquire(context, stream.stream());
    constexpr int maximum = 96, cells = 32, heads = 2, width = 32, iw = 8;
    const auto options = tensor::TensorOptions().device(tensor::kCUDA);
    for (auto type : {tensor::kFloat16, tensor::kFloat32, tensor::kInt32})
        for (auto index_type : {tensor::kFloat16, tensor::kFloat32})
            for (bool cast : {false, true}) {
                if (cast && type != tensor::kFloat16)
                    continue;
                auto hot = HotKvCache::allocate(heads, maximum, cells, width, width, options.dtype(type));
                hot.set_cold_storage(tb::empty({1, heads, maximum - cells, width}, options.dtype(type)),
                                     tb::empty({1, heads, maximum - cells, width}, options.dtype(type)));
                // Both KV and indexer inputs retain a larger row stride.
                auto k = tb::arange(heads * maximum * (width + 8), options.dtype(tensor::kFloat32))
                             .remainder(71)
                             .reshape({1, maximum, heads, width + 8})
                             .narrow(3, 0, width)
                             .permute({0, 2, 1, 3})
                             .to(type);
                if (cast)
                    k = k.to(tensor::kFloat32) + .00031;
                auto v = (k.to(tensor::kFloat32) * 2).to(type);
                if (cast)
                    v = v.to(tensor::kFloat32) - .00039;
                auto raw = tb::arange(maximum * iw * 3, options.dtype(tensor::kFloat32))
                               .remainder(53)
                               .reshape({1, maximum, iw * 3})
                               .to(index_type)
                               .narrow(2, iw, iw);
                auto stored =
                    tb::zeros({1, maximum, iw},
                              options.dtype(index_type == tensor::kFloat16 ? tensor::kFloat32 : tensor::kFloat16));
                auto positions = tb::arange(maximum, options.dtype(tensor::kInt64));
                int begin = 0;
                for (int count : {1, 2, 3, 4, 5, 6, 11, 32, 32}) {
                    const bool fused =
                        hot.append_decode(k.narrow(2, begin, count), v.narrow(2, begin, count),
                                          positions.narrow(0, begin, count), raw.narrow(1, begin, count), stored);
                    check(fused || count > 8, "short KV append did not dispatch");
                    if (!fused) {
                        hot.append(k.narrow(2, begin, count).to(type), v.narrow(2, begin, count).to(type),
                                   positions.narrow(0, begin, count));
                        stored.index_copy_(1, positions.narrow(0, begin, count),
                                           raw.narrow(1, begin, count).to(stored.scalar_type()));
                    }
                    begin += count;
                }
                const auto compare = [&] {
                    auto saved = hot.gather(maximum);
                    for (const auto& pair : {std::pair{saved.first, k.to(type)}, std::pair{saved.second, v.to(type)},
                                             std::pair{stored, raw.to(stored.scalar_type())}}) {
                        auto a = pair.first.contiguous().cpu(), b = pair.second.contiguous().cpu();
                        check(a.nbytes() == b.nbytes() && !std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()),
                              "fused KV/index append changed stored rows");
                    }
                };
                compare();
                // Replay the same graph at new positions, rewriting both RAM and VRAM
                // rows at full capacity; every cold allocation must reuse freed space.
                auto pos = positions.narrow(0, 0, 6).clone();
                auto key = k.narrow(2, 0, 6).contiguous(), value = v.narrow(2, 0, 6).contiguous();
                auto index = raw.narrow(1, 0, 6).contiguous();
                auto source_k = k.to(type).contiguous(), source_v = v.to(type).contiguous();
                DecodeWindow window(mfq_current_cuda_stream(), false);
                capture_window(window, [&] {
                    check(hot.append_decode(key, value, pos, index, stored, true), "captured KV append rejected");
                    hot.prepare(source_k, source_v, pos.reshape({1, 1, 6}), pos, 6, true, true);
                });
                for (int start : {0, 90, 31, 12, 60, 1}) {
                    pos.copy_(positions.narrow(0, start, 6));
                    key.copy_(k.narrow(2, start, 6));
                    value.copy_(v.narrow(2, start, 6));
                    index.copy_(raw.narrow(1, start, 6));
                    window.run();
                    compare();
                }
            }
}
} // namespace tyloi::cuda::test::runtime_state
