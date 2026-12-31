#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/kernels/attention/relative.h"
#include "engine/backends/cuda/kernels/inkling2/loop_mixing.h"
#include "engine/backends/cuda/kernels/inkling2/attention.h"
#include "engine/backends/cuda/kernels/projection/low_rank_blend.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/tensor/pinned_copy.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/models/session/state.h"
#include "engine/state/kv/view.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using namespace tyloi;
namespace gpu = tyloi::cuda;
namespace inkling = tyloi::cuda::inkling2;

tyloi::tensor::DenseTensor values(std::initializer_list<std::int64_t> shape, int seed,
                                  tyloi::tensor::ScalarType type = tyloi::tensor::kFloat32) {
    auto cpu =
        gpu::empty(shape, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
    for (std::int64_t i = 0; i < cpu.numel(); ++i)
        cpu.data_ptr<float>()[i] = float((i * 11 + seed) % 31 - 15) * 0.0625f;
    return cpu.to(tyloi::tensor::Device{tyloi::tensor::kCUDA, 0}, type);
}

void equal(const tyloi::tensor::DenseTensor& lhs, const tyloi::tensor::DenseTensor& rhs, float tolerance = 0) {
    if (lhs.sizes() != rhs.sizes())
        throw std::runtime_error("Inkling result shape differs");
    const auto x = lhs.to(tyloi::tensor::Device{tyloi::tensor::kCPU}, tyloi::tensor::kFloat32).contiguous(),
               y = rhs.to(tyloi::tensor::Device{tyloi::tensor::kCPU}, tyloi::tensor::kFloat32).contiguous();
    for (std::int64_t i = 0; i < x.numel(); ++i) {
        const auto a = x.data_ptr<float>()[i], b = y.data_ptr<float>()[i];
        if (!std::isfinite(a) || !std::isfinite(b) || std::fabs(a - b) > tolerance)
            throw std::runtime_error("Inkling verification lane differs from independent execution");
    }
}

void check_attention(int width, int window) {
    constexpr std::int64_t tokens = 3, heads = 2;
    const auto q = values({2, 2 * heads, tokens, width}, 4, tyloi::tensor::kFloat16);
    const auto k = values({2, heads, tokens, width}, 7, tyloi::tensor::kFloat16);
    const auto v = values({2, heads, tokens, width}, 19, tyloi::tensor::kFloat16);
    const auto bias = values({2, 2 * heads, tokens, 5}, 13);
    const auto sinks = values({2, 2 * heads, tokens}, 18);
    const std::array<std::int64_t, 2> end{window + 5, window / 2 + 3};
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt64);
    auto lengths = gpu::empty({2}, options);
    std::copy(end.begin(), end.end(), lengths.data_ptr<std::int64_t>());
    lengths = lengths.to(q.device());
    std::array<gpu::attention::RelativeCache, 2> caches;
    for (int lane = 0; lane < 2; ++lane)
        caches[lane] = {values({1, heads, window + 2 + 2 * lane, width}, 6 + lane, tyloi::tensor::kFloat16),
                        values({1, heads, window + 2 + 2 * lane, width}, 9 + lane, tyloi::tensor::kFloat16),
                        window + lane};
    const std::array<gpu::attention::RelativeCache, 2> reference{
        {{caches[0].key.clone(), caches[0].value.clone(), caches[0].window},
         {caches[1].key.clone(), caches[1].value.clone(), caches[1].window}}};
    const auto result = gpu::attention::relative_decode(q, k, v, lengths, bias, sinks, caches);
    for (int lane = 0; lane < 2; ++lane) {
        const auto& old = reference[lane];
        for (int t = 0; t < tokens; ++t) {
            const auto slot = (end[lane] - tokens + t) % old.key.size(2);
            old.key.narrow(2, slot, 1).copy_(k.narrow(0, lane, 1).narrow(2, t, 1));
            old.value.narrow(2, slot, 1).copy_(v.narrow(0, lane, 1).narrow(2, t, 1));
        }
        const auto expected =
            gpu::attention::relative_attention(q.narrow(0, lane, 1), old.key, old.value, lengths.narrow(0, lane, 1),
                                               bias.narrow(0, lane, 1), sinks.narrow(0, lane, 1), old.window);
        equal(result.narrow(0, lane, 1), expected, 0.001f);
        equal(caches[lane].key, old.key);
        equal(caches[lane].value, old.value);
    }
}

tyloi::tensor::DenseTensor
relative_attention_reference(const tyloi::tensor::DenseTensor& q, const tyloi::tensor::DenseTensor& k,
                             const tyloi::tensor::DenseTensor& v, const tyloi::tensor::DenseTensor& bias,
                             const tyloi::tensor::DenseTensor& sinks, std::span<const std::int64_t> end, int window) {
    const int batch = int(q.size(0)), heads = int(q.size(1)), tokens = int(q.size(2)), width = int(q.size(3));
    const int kv_heads = int(k.size(1)), capacity = int(k.size(2)), group = heads / kv_heads;
    const int extent = int(bias.size(3));
    const auto host = tyloi::tensor::Device{tyloi::tensor::kCPU};
    const auto q_cpu = q.to(host, tyloi::tensor::kFloat32), k_cpu = k.to(host, tyloi::tensor::kFloat32),
               v_cpu = v.to(host, tyloi::tensor::kFloat32);
    const auto b_cpu = bias.to(host), s_cpu = sinks.to(host);
    auto expected = gpu::empty(q.sizes(), tyloi::tensor::TensorOptions{}.device(host).dtype(tyloi::tensor::kFloat32));
    const auto* q_data = q_cpu.data_ptr<float>();
    const auto* k_data = k_cpu.data_ptr<float>();
    const auto* v_data = v_cpu.data_ptr<float>();
    const auto* b_data = b_cpu.data_ptr<float>();
    const auto* s_data = s_cpu.data_ptr<float>();
    auto* expected_data = expected.data_ptr<float>();
    const double scale = 1 / std::sqrt(double(width));
    std::vector<double> sum(width);
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < heads; ++h) {
            const int bank = (b * kv_heads + h / group) * capacity * width;
            for (int t = 0; t < tokens; ++t) {
                const auto position = end[b] - tokens + t;
                const int row = (b * heads + h) * tokens + t;
                std::fill(sum.begin(), sum.end(), 0);
                double mass = std::exp(double(s_data[row]));
                for (auto p = std::max<std::int64_t>(0, position + 1 - window); p <= position; ++p) {
                    const auto offset = bank + (p % capacity) * width;
                    double score = 0;
                    for (int d = 0; d < width; ++d)
                        score += double(q_data[row * width + d]) * k_data[offset + d];
                    const auto distance = position - p;
                    const auto weight =
                        std::exp(score * scale + (distance < extent ? b_data[row * extent + distance] : 0.f));
                    mass += weight;
                    for (int d = 0; d < width; ++d)
                        sum[d] += weight * v_data[offset + d];
                }
                for (int d = 0; d < width; ++d)
                    expected_data[row * width + d] = float(sum[d] / mass);
            }
        }
    }
    return expected;
}

void check_relative_attention_reference(int tokens, int width, int group) {
    constexpr int batch = 2, kv_heads = 2, window = 193, extent = 97;
    const int heads = kv_heads * group, capacity = window + tokens - 1;
    const auto q = values({batch, heads, tokens, width}, 4, tyloi::tensor::kFloat16);
    const auto k = values({batch, kv_heads, capacity, width}, 9, tyloi::tensor::kFloat16);
    const auto v = values({batch, kv_heads, capacity, width}, 17, tyloi::tensor::kFloat16);
    const auto bias = values({batch, heads, tokens, extent}, 10);
    const auto sinks = values({batch, heads, tokens}, 11);
    const std::array<std::int64_t, batch> end{2 * capacity + 17, tokens + 12};
    auto lengths =
        gpu::empty({batch}, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt64));
    std::copy(end.begin(), end.end(), lengths.data_ptr<std::int64_t>());
    const auto strided_bias = bias.transpose(1, 2).contiguous().transpose(1, 2);
    auto actual = gpu::attention::relative_attention(q, k, v, lengths.to(q.device()), strided_bias, sinks, window);

    const auto expected = relative_attention_reference(q, k, v, bias, sinks, end, window);
    equal(actual, expected, 0.001f);
}

void check_relative_attention_partition(int window) {
    constexpr int batch = 2, kv_heads = 2, group = 3, tokens = 15, width = 128, extent = 97;
    const int heads = kv_heads * group, capacity = window + tokens - 1;
    const auto q = values({batch, heads, tokens, width}, 4, tyloi::tensor::kFloat16);
    const auto k = values({batch, kv_heads, capacity, width}, 9, tyloi::tensor::kFloat16);
    const auto v = values({batch, kv_heads, capacity, width}, 17, tyloi::tensor::kFloat16);
    const auto bias = values({batch, heads, tokens, extent}, 10);
    const auto sinks = values({batch, heads, tokens}, 11);
    // One wrapped long context and one short context; all calls use identical
    // physical K/V bytes, query rows, bias, sinks and logical positions.
    const std::array<std::int64_t, batch> end{2 * capacity + 17, tokens + 12};
    auto host_lengths =
        gpu::empty({batch}, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt64));
    std::copy(end.begin(), end.end(), host_lengths.data_ptr<std::int64_t>());
    const auto lengths = host_lengths.to(q.device());
    auto first_host_lengths = gpu::empty_like(host_lengths);
    for (int lane = 0; lane < batch; ++lane)
        first_host_lengths.data_ptr<std::int64_t>()[lane] = end[lane] - 1;
    const auto first_lengths = first_host_lengths.to(q.device());

    const auto whole = gpu::attention::relative_attention(q, k, v, lengths, bias, sinks, window);
    const auto last_q = q.narrow(2, tokens - 1, 1).contiguous();
    const auto last_bias = bias.narrow(2, tokens - 1, 1).contiguous();
    const auto last_sinks = sinks.narrow(2, tokens - 1, 1).contiguous();
    const auto expected = relative_attention_reference(last_q, k, v, last_bias, last_sinks, end, window);
    const auto direct = gpu::attention::relative_attention(last_q, k, v, lengths, last_bias, last_sinks, window);

    auto keys = gpu::empty({batch, kv_heads, tokens, width}, k.options());
    auto vals = gpu::empty_like(keys);
    const gpu::attention::RelativeCache partition{k.clone(), v.clone(), window};
    const auto zero_row = gpu::zeros({1, kv_heads, 1, width}, k.options());
    for (int lane = 0; lane < batch; ++lane) {
        for (int token = 0; token < tokens; ++token) {
            const auto slot = (end[lane] - tokens + token) % capacity;
            keys.narrow(0, lane, 1).narrow(2, token, 1).copy_(k.narrow(0, lane, 1).narrow(2, slot, 1));
            vals.narrow(0, lane, 1).narrow(2, token, 1).copy_(v.narrow(0, lane, 1).narrow(2, slot, 1));
            partition.key.narrow(0, lane, 1).narrow(2, slot, 1).copy_(zero_row);
            partition.value.narrow(0, lane, 1).narrow(2, slot, 1).copy_(zero_row);
        }
    }
    gpu::attention::append_relative_kv(keys.narrow(2, 0, tokens - 1).contiguous(),
                                       vals.narrow(2, 0, tokens - 1).contiguous(), first_lengths, partition);
    const auto first = gpu::attention::relative_attention(
        q.narrow(2, 0, tokens - 1).contiguous(), partition.key, partition.value, first_lengths,
        bias.narrow(2, 0, tokens - 1).contiguous(), sinks.narrow(2, 0, tokens - 1).contiguous(), window);
    gpu::attention::append_relative_kv(keys.narrow(2, tokens - 1, 1).contiguous(),
                                       vals.narrow(2, tokens - 1, 1).contiguous(), lengths, partition);
    const auto last = gpu::attention::relative_attention(last_q, partition.key, partition.value, lengths, last_bias,
                                                         last_sinks, window);
    equal(partition.key, k);
    equal(partition.value, v);

    const auto report = [&](const char* path, const tyloi::tensor::DenseTensor& actual) {
        const auto result = actual.to(tyloi::tensor::Device{tyloi::tensor::kCPU}, tyloi::tensor::kFloat32).contiguous();
        double maximum = 0, square_sum = 0;
        for (std::int64_t i = 0; i < result.numel(); ++i) {
            const auto error = double(result.data_ptr<float>()[i]) - expected.data_ptr<float>()[i];
            maximum = std::max(maximum, std::abs(error));
            square_sum += error * error;
        }
        std::cout << "relative_attention_partition window=" << window << " path=" << path << " max_error=" << maximum
                  << " rms_error=" << std::sqrt(square_sum / result.numel()) << " tolerance=0.001" << std::endl;
    };
    report("M15.last", whole.narrow(2, tokens - 1, 1));
    report("M14+1.last", last);
    report("M1", direct);
    // Preserve the independent FP64 accumulation and the existing absolute
    // precision contract; shape-dependent arithmetic need not be bitwise.
    equal(whole.narrow(2, tokens - 1, 1), expected, 0.001f);
    equal(last, expected, 0.001f);
    equal(direct, expected, 0.001f);
    equal(first, whole.narrow(2, 0, tokens - 1), 0.001f);
    equal(last, direct);
}

void check_ram_and_int8_attention(int tokens) {
    constexpr int batch = 2, heads = 2, group = 3, width = 80, capacity = 211, window = 177;
    const auto q = values({batch, heads * group, tokens, width}, 26, tyloi::tensor::kFloat16);
    const auto k = values({batch, heads, capacity, width}, 21, tyloi::tensor::kFloat16);
    const auto v = values({batch, heads, capacity, width}, 12, tyloi::tensor::kFloat16);
    const auto bias = values({batch, heads * group, tokens, 19}, 28);
    const auto sinks = values({batch, heads * group, tokens}, 15);
    auto lengths =
        gpu::empty({batch}, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt64));
    auto* positions = lengths.data_ptr<std::int64_t>();
    positions[0] = positions[1] = capacity;
    const auto fill_lengths = lengths.to(q.device());
    positions[0] = 2 * capacity + 8;
    positions[1] = capacity - 19;
    lengths = lengths.to(q.device());
    auto expected = gpu::attention::relative_attention(q, k, v, lengths, bias, sinks, window);
    for (const auto type : {tyloi::tensor::kFloat16, tyloi::tensor::kUInt8}) {
        tyloi::tensor::DenseTensor resident;
        for (const auto device : {q.device(), tyloi::tensor::Device{tyloi::tensor::kCPU}}) {
            const auto row = gpu::attention::relative_kv_width(width, type);
            const auto storage =
                state::allocate_kv(batch, heads, capacity, row, true, device, type, {}, device.is_cpu());
            const auto cache =
                gpu::attention::RelativeCache{storage.physical_key.dense(), storage.physical_value.dense(), window};
            gpu::attention::append_relative_kv(k, v, fill_lengths, cache);
            auto result = gpu::attention::relative_attention(q, cache.key, cache.value, lengths, bias, sinks, window);
            if (device.is_cuda()) {
                resident = result;
                equal(result, expected, type == tyloi::tensor::kUInt8 ? 0.004f : 0.f);
            } else {
                equal(result, resident);
            }
            if (tokens != 3)
                continue;
            const auto next_k = values({batch, heads, tokens, width}, 31, tyloi::tensor::kFloat16);
            const auto next_v = values({batch, heads, tokens, width}, 32, tyloi::tensor::kFloat16);
            const std::array<gpu::attention::RelativeCache, batch> rows{{
                {cache.key.narrow(0, 0, 1), cache.value.narrow(0, 0, 1), window},
                {cache.key.narrow(0, 1, 1), cache.value.narrow(0, 1, 1), window},
            }};
            std::array<gpu::attention::RelativeCache, batch> staged;
            if (device.is_cpu()) {
                std::array<tyloi::tensor::DenseTensor, 2 * batch> sources, targets;
                const auto options = tyloi::tensor::TensorOptions{}.device(q.device()).dtype(type);
                for (std::size_t lane = 0; lane < rows.size(); ++lane) {
                    sources[2 * lane] = rows[lane].key;
                    sources[2 * lane + 1] = rows[lane].value;
                    targets[2 * lane] = gpu::empty(rows[lane].key.sizes(), options);
                    targets[2 * lane + 1] = gpu::empty(rows[lane].value.sizes(), options);
                    staged[lane] = {targets[2 * lane], targets[2 * lane + 1], window};
                }
                gpu::copy_pinned_batch(targets, sources);
            }
            result = gpu::attention::relative_decode(
                q, next_k, next_v, lengths, bias, sinks, rows,
                std::span<const gpu::attention::RelativeCache>{staged.data(), device.is_cpu() ? staged.size() : 0});
            const auto after_append =
                gpu::attention::relative_attention(q, cache.key, cache.value, lengths, bias, sinks, window);
            equal(result, after_append, 0.001f);
            if (device.is_cpu()) {
                for (std::size_t lane = 0; lane < rows.size(); ++lane) {
                    equal(staged[lane].key, rows[lane].key);
                    equal(staged[lane].value, rows[lane].value);
                }
            }
        }
    }
}

void check_loop_operators() {
    constexpr int width = 80, rank = 24;
    auto history = values({2, 3, width}, 20);
    auto current = values({2, 3, width}, 7);
    auto message = values({2, 3, width}, 18);
    const auto queries = values({3, width}, 5);
    const auto packed = gpu::stack({history, message, current}, 2).reshape({6, 3, width});
    equal(inkling::residual_depth_mix({history, message}, current, queries, 1e-6f),
          inkling::residual_depth_mix(packed, queries, 1e-6f), 0.00001f);

    const tyloi::tensor::Tensor down = values({rank, width * 2}, 17), gain = values({width, rank}, 9),
                                forget = values({width, rank}, 8);
    const std::array branches{gpu::projection::LowRankBlend{current, message, down, gain, forget},
                              gpu::projection::LowRankBlend{message, current, down, forget, gain}};
    const auto output = gpu::projection::grouped_low_rank_blend(branches, 1e-6f);
    const auto unit = gpu::ones({width}, current.options());
    for (std::size_t i = 0; i < branches.size(); ++i) {
        const auto& item = branches[i];
        auto normalized = rms_norm_concat_pair_cuda(item.current, item.message, unit, 1e-6);
        auto low = gpu::matmul(normalized, item.down.dense().transpose(0, 1));
        auto gate = gpu::matmul(low, item.gain.dense().transpose(0, 1));
        auto keep = gpu::matmul(low, item.forget.dense().transpose(0, 1));
        equal(output.select(0, i), inkling::blend_loop_message(item.current, item.message, gate, keep), 0.0001f);
    }
}

void check_convolution() {
    const auto input = values({2, 3, 16}, 4);
    const auto weights = values({16, 5}, 7);
    std::array<tyloi::tensor::DenseTensor, 2> states{values({1, 4, 16}, 8), values({1, 4, 16}, 9)};
    const std::array<tyloi::tensor::DenseTensor, 2> snapshots{states[0].clone(), states[1].clone()};
    std::array<tyloi::tensor::DenseTensor*, 2> rows{&states[0], &states[1]};
    const auto output = inkling::residual_short_convolution(rows, input, weights);
    for (int lane = 0; lane < 2; ++lane) {
        const auto source = input.narrow(0, lane, 1);
        auto full = snapshots[lane].clone();
        equal(output.narrow(0, lane, 1), inkling::residual_short_convolution(full, source, weights));
        equal(states[lane], full);
        const auto kept = lane + 1;
        const auto counts = gpu::full({1}, kept, input.options().dtype(tyloi::tensor::kInt64));
        inkling::retain_convolution_prefix(states[lane], snapshots[lane], source, counts);
        auto committed = snapshots[lane].clone();
        (void)inkling::residual_short_convolution(committed, source.narrow(1, 0, kept), weights);
        equal(states[lane], committed);
    }
}

void check_routed_convolution() {
    const auto pairs = values({2, 3, 80}, 13), scores = values({2, 3}, 21);
    const auto residual = values({2, 1, 80}, 18), weights = values({80, 5}, 19);
    std::array<tyloi::tensor::DenseTensor, 2> histories{values({1, 4, 80}, 4), values({1, 4, 80}, 7)};
    std::array<tyloi::tensor::DenseTensor, 2> reference{histories[0].clone(), histories[1].clone()};
    std::array<tyloi::tensor::DenseTensor*, 2> fast{&histories[0], &histories[1]}, slow{&reference[0], &reference[1]};
    const auto reduced = moe_weighted_reduce_cuda(pairs, scores).reshape({2, 1, 80});
    const auto expected = residual + inkling::residual_short_convolution(slow, reduced, weights);
    equal(inkling::routed_short_convolution_step(fast, pairs, scores, weights, residual), expected, 0.00001f);
    equal(histories[0], reference[0], 0.00001f);
    equal(histories[1], reference[1], 0.00001f);
}

void check_fused_situ_packet() {
    tyloi::encoding::GgmlQuantizedTensor weight;
    weight.neuron_len = 96;
    const auto projected = values({3, 5, 2 * weight.neuron_len}, 19);
    for (const float linear_beta : {0.f, 25.f}) {
        const auto packed = gpu::gguf::try_prepare_indexed_situ_input(weight, projected, 4.f, linear_beta);
        const auto activated = inkling::situ_gate_up(projected, 4.f, linear_beta).reshape({-1, weight.neuron_len});
        equal(packed, gpu::gguf::prepare_indexed_input(weight, activated));
    }
}

void check_draft_cache_layout() {
    constexpr std::int64_t heads = 3, width = 8, capacity = 13;
    const auto source = values({capacity, heads, width}, 6, tyloi::tensor::kBFloat16);
    for (const auto placement : {source.device(), tyloi::tensor::Device{tyloi::tensor::kCPU}}) {
        for (const auto rows : {capacity, capacity - 3}) {
            const auto saved = capture_token_major_kv(source, rows, placement);
            if (saved.device() != placement || saved.size(2) != rows || !saved.is_contiguous())
                throw std::runtime_error("draft KV snapshot retained unused rows or changed placement");
            std::vector<tyloi::tensor::Tensor> staging;
            const auto restored =
                stage_token_major_kv(saved, capacity, source.device(), tyloi::tensor::kBFloat16, staging);
            if (restored.sizes() != source.sizes() || !restored.is_contiguous())
                throw std::runtime_error("restored draft KV capacity differs");
            equal(restored.narrow(0, 0, rows), source.narrow(0, 0, rows));
        }
    }
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    try {
        gpu::Executor executor({}, mfq_current_cuda_device());
        auto scope = executor.enter();
        check_attention(8, 7);
        check_attention(128, 192);
        check_relative_attention_reference(3, 128, 3);
        check_relative_attention_reference(97, 80, 2);
        check_relative_attention_partition(193);
        check_relative_attention_partition(4096);
        check_ram_and_int8_attention(3);
        check_ram_and_int8_attention(40);
        check_loop_operators();
        check_convolution();
        check_routed_convolution();
        check_fused_situ_packet();
        check_draft_cache_layout();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
