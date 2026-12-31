#include "decode_window_cases.h"
#include "tensor_comparison.h"

#include "engine/backends/cuda/kernels/attention/selected.h"
#include "capture_fixture.h"
#include "attention_window_fixture.h"
#include "execution_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/models/source/model.h"
#include "attention_runtime_fixture.h"
#include "engine/backends/cuda/kernels/attention/qsa/resident_append.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <cstdlib>
#include <vector>

namespace tyloi::cuda::test::decode_window_qsa {
namespace tb = ::tyloi::cuda;
using tensor::DenseTensor;
using namespace ::tyloi::cuda;
using namespace ::tyloi;
using ::tyloi::cuda::test::qsa_weights;
using ::tyloi::cuda::test::QsaFixture;
using ::tyloi::cuda::test::attention_window::data;
using ::tyloi::cuda::test::attention_window::equal;
using ::tyloi::cuda::test::attention_window::linear;

tensor::DenseTensor composed_qsa_selection(const tensor::DenseTensor& blocks, const tensor::DenseTensor& positions,
                                           int64_t pool, int64_t budget, int64_t pools,
                                           const tensor::DenseTensor& existing_visible = tensor::DenseTensor{}) {
    const auto batch = blocks.size(0), tokens = blocks.size(1), count = blocks.size(2), columns = budget + pool - 1;
    auto indices = blocks.to(tensor::kInt64), absolute = positions.reshape({1, tokens, 1});
    auto visible = existing_visible;
    if (!visible.defined()) {
        auto ends = (tb::arange(pools, positions.options()) * pool + pool - 1).reshape({1, 1, pools});
        visible = ends <= absolute;
    }
    auto selected = tb::full({batch, tokens, columns}, -1, positions.options());
    if (count) {
        auto valid = visible.expand({batch, tokens, pools})
                         .gather(-1, indices)
                         .unsqueeze(-1)
                         .expand({batch, tokens, count, pool});
        auto expanded = indices.unsqueeze(-1) * pool + tb::arange(pool, indices.options());
        expanded = tb::where(valid, expanded, tb::full_like(expanded, -1));
        selected.narrow(-1, 0, count * pool).copy_(expanded.reshape({batch, tokens, count * pool}));
    }
    if (pool > 1) {
        auto tail_count = (absolute + 1).remainder(pool);
        auto offsets = tb::arange(pool - 1, positions.options()).reshape({1, 1, pool - 1});
        auto tail = absolute + 1 - tail_count + offsets;
        selected.narrow(-1, budget, pool - 1)
            .copy_(tb::where(offsets < tail_count, tail, tb::full_like(tail, -1)).expand({batch, tokens, pool - 1}));
    }
    auto dense = tb::arange(columns, positions.options()).reshape({1, 1, columns}).expand({batch, tokens, columns});
    dense = tb::where(dense <= absolute, dense, tb::full_like(dense, -1));
    return tb::where(absolute + 1 <= budget, dense, selected).to(tensor::kInt32).contiguous();
}
void qsa_selection_case() {
    int ordinary = 0, changing = 0;
    const auto bits = [](const tensor::DenseTensor& actual, const tensor::DenseTensor& expected) {
        auto x = actual.contiguous().cpu(), y = expected.contiguous().cpu();
        if (!same_host_tensor(x, y))
            throw std::runtime_error("QSA fused token selection dtype/shape/bytes differ");
    };
    for (int pool : {1, 4, 16})
        for (int budget : {5, 32, 2048})
            for (int batch : {1, 2})
                for (int mode = 0; mode < 8; ++mode) {
                    constexpr int tokens = 7;
                    const int capacity = budget + pool * 7 + 3, pools = (capacity + pool - 1) / pool,
                              count = std::min(budget / pool, pools);
                    const bool strided = mode & 4;
                    std::vector<int64_t> values(batch * tokens * count * (strided ? 2 : 1));
                    for (size_t i = 0; i < values.size(); ++i)
                        values[i] = (i * 3 + mode) % pools;
                    auto blocks =
                        tb::tensor(values).reshape({batch, tokens, count * (strided ? 2 : 1)}).to(tensor::kCUDA);
                    if (!(mode & 1))
                        blocks = blocks.to(tensor::kInt32);
                    if (strided)
                        blocks = blocks.slice(-1, 0, count * 2, 2);
                    const std::vector<int64_t> base_positions{0, 1, budget - 1, budget, budget + 1, capacity - 1, -1};
                    std::vector<int64_t> storage(tokens * (strided ? 2 : 1));
                    for (int i = 0; i < tokens; ++i)
                        storage[i * (strided ? 2 : 1)] = base_positions[i];
                    auto positions = tb::tensor(storage).to(tensor::kCUDA);
                    if (!(mode & 2))
                        positions = positions.to(tensor::kInt32);
                    if (strided)
                        positions = positions.slice(0, 0, tokens * 2, 2);
                    const auto reference = [&] {
                        return composed_qsa_selection(blocks, positions, pool, budget, pools);
                    };
                    const auto fused = [&] {
                        return mfq_qwen4_exp::qsa_selected_tokens(blocks, positions, pool, budget);
                    };
                    try {
                        bits(fused(), reference());
                    } catch (const std::exception& e) {
                        throw std::runtime_error(
                            "QSA selection pool=" + std::to_string(pool) + " budget=" + std::to_string(budget) +
                            " batch=" + std::to_string(batch) + " mode=" + std::to_string(mode) + ": " + e.what());
                    }
                    ++ordinary;
                    tensor::DenseTensor result;
                    DecodeWindow window(mfq_current_cuda_stream());
                    tyloi::cuda::test::capture_test_window(
                        window, [&] { result = fused(); }, [] {}, [&] { result = {}; });
                    for (int replay = 0; replay < 3; ++replay) {
                        std::vector<int64_t> moved(tokens);
                        for (int i = 0; i < tokens; ++i)
                            moved[i] = base_positions[(i + replay + 1) % tokens];
                        positions.copy_(tb::tensor(moved).to(tensor::kCUDA).to(positions.scalar_type()));
                        window.run();
                        bits(result, reference());
                        ++changing;
                    }
                }
    std::cout << "QSA fused token selection ordinary=" << ordinary << " changing_graph=" << changing
              << " bytes exact; dense prefix, sparse blocks, invisible/padded blocks, partial tail, count0, strided "
                 "Int32/Int64 PASS\n";
}
void qsa_sparse_gate_case() {
    int ordinary = 0, changing = 0;
    const auto bits = [](const tensor::DenseTensor& actual, const tensor::DenseTensor& expected) {
        auto x = actual.contiguous().cpu(), y = expected.contiguous().cpu();
        if (!same_host_tensor(x, y))
            throw std::runtime_error("QSA sparse fused gate dtype/shape/bytes differ");
    };
    for (const bool half_output : {false, true}) {
        auto x = data({2, 17, 5, 96}, 379, .75f).to(tensor::kFloat32);
        auto pair = data({2, 17, 5, 192}, 380, 6.f).to(tensor::kFloat32);
        for (auto gate : {pair.narrow(-1, 96, 96), pair.slice(-1, 0, 192, 2)}) {
            auto expected = x * tyloi::cuda::sigmoid(gate);
            bits(mfq_selected_attention::gated(x, gate, half_output, true),
                 expected.to(half_output ? tensor::kFloat16 : tensor::kFloat32));
        }
    }
    for (int tokens : {1, 3, 8})
        for (int count : {1, 31, 32, 33, 127, 512, 2051})
            for (int mode = 0; mode < 8; ++mode) {
                const int batch = tokens == 3 ? 2 : 1, heads = count < 127 || count == 2051 ? 24 : 48, kv = 2,
                          width = 256, capacity = 257;
                const auto gate_dtype = mode & 1 ? tensor::kFloat32 : tensor::kFloat16;
                const bool strided = mode & 2, half_output = mode & 4;
                auto query = data({batch, heads, tokens, width * 2}, 381, .3f).slice(-1, 0, width * 2, 2);
                if (mode & 1)
                    query = query.to(tensor::kFloat32);
                auto key = data({batch, kv, capacity, width}, 382, .17f), value = data(key.sizes().vec(), 383, .19f);
                auto gate = data({batch, tokens, heads, width * (strided ? 2 : 1)}, 384, 88.f).to(gate_dtype);
                if (strided)
                    gate = gate.slice(-1, 0, width * 2, 2);
                std::vector<int64_t> host_indices(batch * tokens * count);
                for (size_t i = 0; i < host_indices.size(); ++i)
                    host_indices[i] = i % 7 == 0    ? -1
                                      : i % 11 == 0 ? capacity + 3
                                                    : int64_t((i * 13 + i / count) % capacity);
                auto indices = tb::tensor(host_indices).reshape({batch, tokens, count}).to(tensor::kCUDA);
                if (!(mode & 1))
                    indices = indices.to(tensor::kInt32);
                const auto reference = [&] {
                    return mfq_qwen4_exp::attention_gate(
                        mfq_qwen4_exp::sparse_gqa_attention(query, key, value, indices), gate, half_output);
                };
                const auto fused = [&] {
                    return mfq_qwen4_exp::sparse_gqa_attention_gate(query, key, value, indices, gate, half_output);
                };
                bits(fused(), reference());
                ++ordinary;
                tensor::DenseTensor result;
                DecodeWindow window(mfq_current_cuda_stream());
                tyloi::cuda::test::capture_test_window(window, [&] { result = fused(); }, [] {}, [&] { result = {}; });
                for (int replay = 0; replay < 3; ++replay) {
                    query.copy_(
                        data(query.sizes().vec(), 385 + replay, replay == 0 ? 0.f : .31f).to(query.scalar_type()));
                    gate.copy_(data(gate.sizes().vec(), 388 + replay, replay == 2 ? 0.f : 88.f).to(gate_dtype));
                    if (replay == 0)
                        indices.fill_(-1);
                    else if (replay == 1)
                        indices.copy_(tb::tensor(host_indices)
                                          .reshape(indices.sizes())
                                          .to(tensor::kCUDA)
                                          .to(indices.scalar_type()));
                    else
                        indices.fill_(capacity + 7);
                    window.run();
                    bits(result, reference());
                    ++changing;
                }
            }
    // Preserve fallback behavior for other widths, BF16 gates and an empty KV cache.
    for (int width : {64, 256})
        for (int capacity : {0, 17}) {
            auto query = data({1, 4, 1, width}, 397, .3f), key = data({1, 2, capacity, width}, 398, .17f);
            auto gate = data({1, 1, 4, width}, 399, 88.f).to(tensor::kBFloat16);
            auto indices = tb::zeros({1, 1, 33}, query.options().dtype(tensor::kInt32));
            for (bool half_output : {false, true}) {
                bits(mfq_qwen4_exp::sparse_gqa_attention_gate(query, key, key, indices, gate, half_output),
                     mfq_qwen4_exp::attention_gate(mfq_qwen4_exp::sparse_gqa_attention(query, key, key, indices), gate,
                                                   half_output));
                ++ordinary;
            }
        }
    std::cout << "QSA sparse fused gate ordinary=" << ordinary << " changing_graph=" << changing
              << " bytes exact; partial/whole tiles, invalid/repeated indices, Half/Float strided query/gates, "
                 "BF16/empty-cache fallbacks PASS\n";
}
void qsa_resident_append_case() {
    using namespace tyloinfer::qsa;
    constexpr int batch = 3, heads = 2, tokens = 3, width = 144, iw = 48, capacity = 11;
    for (bool half : {false, true}) {
        auto keys = data({batch, tokens, heads, width + 4}, 103)
                        .narrow(3, 0, width)
                        .to(half ? tensor::kFloat16 : tensor::kFloat32);
        auto values = data({batch, tokens, heads, width + 8}, 107)
                          .narrow(3, 0, width)
                          .to(half ? tensor::kFloat32 : tensor::kFloat16);
        auto raw = data({batch, tokens, iw + 4}, 111).narrow(2, 0, iw).to(half ? tensor::kFloat32 : tensor::kFloat16);
        const auto options = keys.options().dtype(tensor::kFloat16);
        auto k = tb::zeros({batch, heads, capacity + 1, width}, options),
             v = tb::zeros({batch, heads, capacity, width}, options);
        auto records = tb::zeros({batch, capacity, iw + 2}, options.dtype(tensor::kInt16));
        auto ref_k = tb::zeros(k.sizes().vec(), options), ref_v = tb::zeros(v.sizes().vec(), options);
        auto ref_records = tb::zeros(records.sizes().vec(), records.options());
        ResidentAppend packet{};
        packet.heads = heads;
        packet.width = width;
        packet.index_width = iw;
        packet.kt = keys.stride(1);
        packet.kh = keys.stride(2);
        packet.vt = values.stride(1);
        packet.vh = values.stride(2);
        packet.index_pitch = raw.stride(1);
        packet.half_keys = half;
        packet.half_values = !half;
        packet.half_index = !half;
        std::vector<tensor::DenseTensor> positions;
        for (int i = 0; i < batch; ++i) {
            const int count = i + 1;
            positions.push_back(tb::arange(count, options.dtype(tensor::kInt64)) * 2 + i + 1);
            auto key = keys.narrow(0, i, 1).narrow(1, 0, count), value = values.narrow(0, i, 1).narrow(1, 0, count);
            auto index = raw.narrow(0, i, 1);
            packet.lanes[i] = {key.data_ptr(),
                               value.data_ptr(),
                               index.data_ptr(),
                               positions.back().data_ptr<int64_t>(),
                               static_cast<uint16_t*>(k.narrow(0, i, 1).data_ptr()),
                               static_cast<uint16_t*>(v.narrow(0, i, 1).data_ptr()),
                               records.narrow(0, i, 1).data_ptr<int16_t>(),
                               k.stride(1),
                               v.stride(1),
                               count,
                               capacity,
                               capacity};
            ref_k.narrow(0, i, 1).index_copy_(2, positions.back(), key.to(tensor::kFloat16).permute({0, 2, 1, 3}));
            ref_v.narrow(0, i, 1).index_copy_(2, positions.back(), value.to(tensor::kFloat16).permute({0, 2, 1, 3}));
            if (indexer_affine16_pack_at(index.data_ptr(), !half, packet.index_pitch,
                                         ref_records.narrow(0, i, 1).data_ptr<int16_t>(), positions.back().data_ptr(),
                                         true, count, iw, capacity, mfq_current_cuda_stream()))
                throw std::runtime_error("QSA index reference failed");
        }
        if (append_resident(packet, batch, tokens, mfq_current_cuda_stream()))
            throw std::runtime_error("QSA multi-request append failed");
        equal(k, ref_k, "QSA resident keys", 0, 0);
        equal(v, ref_v, "QSA resident values", 0, 0);
        equal(records.to(tensor::kFloat32), ref_records.to(tensor::kFloat32), "QSA resident index records", 0, 0);
    }
}

void qsa_request_projection_graph_case() {
    qsa_resident_append_case();
    constexpr int hidden = 32, heads = 6, kv = 2, iw = 32, ih = 3, maximum = 64;
    auto& executor = tyloi::cuda::Executor::current();
    int cases = 0;
    for (bool quantized : {false, true})
        for (bool half : {false, true})
            for (int width : {32, 48, 256})
                for (int batch : {2, 3, 4, 8})
                    for (int tokens : {1, 2, 3}) {
                        const auto dtype = half ? tensor::kFloat16 : tensor::kFloat32;
                        const auto weight = [&](int in, int out, int salt) -> tensor::Tensor {
                            return data({out, in}, salt, .2f).to(dtype);
                        };
                        const auto options = tensor::TensorOptions{}.device(tensor::kCUDA).dtype(tensor::kFloat32);
                        auto norm = tb::ones({width}, options), inorm = tb::ones({iw}, options);
                        auto weights = qsa_weights(weight(hidden, heads * 2 * width, 1), weight(hidden, kv * width, 2),
                                                   weight(hidden, kv * width, 3), weight(heads * width, hidden, 4),
                                                   weight(hidden, (ih + 1) * iw, 5), norm, norm, inorm, inorm);
                        weights.index_pre_key_norm = tb::ones({iw}, options);
                        tyloi::ops::QsaConfig config{
                            heads,  kv,      width,   ih,   iw,
                            4,      maximum, maximum, 1e-6, std::min(width / 2, iw),
                            10000., {},      false,   {},   tensor::Device(tensor::kCUDA, mfq_current_cuda_device()),
                            {}};
                        config.quantization.bits = quantized ? 8 : 0;
                        std::vector<std::unique_ptr<QsaFixture>> actual, oracle;
                        std::vector<tensor::DenseTensor> positions, cache_positions;
                        std::vector<tyloi::ops::Qsa::GraphRow> rows, serial_rows;
                        auto input = data({batch, tokens, hidden}, 17, .7f).to(dtype);
                        for (int row = 0; row < batch; ++row) {
                            positions.push_back(tb::arange(tokens, options.dtype(tensor::kInt64)) + row + 3);
                            cache_positions.push_back(tb::arange(tokens, options.dtype(tensor::kInt64)) + 3);
                            actual.push_back(std::make_unique<QsaFixture>(executor, weights, config));
                            oracle.push_back(std::make_unique<QsaFixture>(executor, weights, config));
                            const auto prefix = data({1, 3, hidden}, 31 + row, .7f).to(dtype);
                            const auto prefix_positions = tb::arange(3, options.dtype(tensor::kInt64));
                            actual.back()->forward(prefix, prefix_positions, prefix_positions, true);
                            oracle.back()->forward(prefix, prefix_positions, prefix_positions, true);
                            actual.back()->prepare_graph(prefix_positions, maximum);
                            oracle.back()->prepare_graph(prefix_positions, maximum);
                            rows.push_back({actual.back()->state.get(), positions.back(), cache_positions.back()});
                            serial_rows.push_back(
                                {oracle.back()->state.get(), positions.back(), cache_positions.back()});
                        }
                        tensor::DenseTensor output;
                        DecodeWindow window(mfq_current_cuda_stream());
                        tyloi::cuda::test::capture_test_window(
                            window,
                            [&] { output = actual.front()->operation->forward_independent_graph(input, rows).dense(); },
                            [] {}, [&] { output = {}; });
                        tensor::DenseTensor serial_output;
                        DecodeWindow serial_window(mfq_current_cuda_stream());
                        {
                            auto policy = tyloi::cuda::Executor::current_ffn();
                            policy.batch_serial = true;
                            auto scope = executor.enter(policy);
                            tyloi::cuda::test::capture_test_window(
                                serial_window,
                                [&] {
                                    serial_output = oracle.front()
                                                        ->operation->forward_independent_graph(input, serial_rows)
                                                        .dense();
                                },
                                [] {}, [&] { serial_output = {}; });
                        }
                        for (int iteration = 0; iteration < 3; ++iteration) {
                            input.copy_(data(input.sizes().vec(), 23 + iteration, .7f).to(dtype));
                            for (int row = 0; row < batch; ++row)
                                positions[row].copy_(tb::arange(tokens, positions[row].options()) *
                                                         (row + iteration + 1) +
                                                     row * 3 + iteration + 7);
                            window.run();
                            serial_window.run();
                            equal(output, serial_output, "parallel QSA changed batched attention", 0.f, 0.f);
                            for (int row = 0; row < batch; ++row) {
                                const auto expected = oracle[row]->forward_graph(
                                    input.narrow(0, row, 1), positions[row], cache_positions[row], {}, false);
                                // Batched and scalar projections use different GEMM reductions.
                                // Attention retains the shared fixture's quantized-cache tolerance.
                                equal(output.narrow(0, row, 1), expected,
                                      "independent QSA request projection and attention", half ? 3e-3f : 2e-4f, 5e-3f);
                                ++cases;
                            }
                        }
                        bool rejected = false;
                        try {
                            actual.front()->operation->forward_independent_graph(
                                input, std::span<const tyloi::ops::Qsa::GraphRow>(rows.data(), rows.size() - 1));
                        } catch (const std::exception&) {
                            rejected = true;
                        }
                        if (!rejected)
                            throw std::runtime_error("QSA independent graph accepted missing request rows");
                    }
    std::cout << "QSA independent requests: serial/parallel equality, changing positions, FP16/INT8 KV and channel "
                 "tails cases="
              << cases << " PASS\n";
}
} // namespace tyloi::cuda::test::decode_window_qsa
