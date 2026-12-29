#include "mlx_projection_batch.h"
#include "engine/backends/metal/ops/decode/mlx_dflash2.h"
#include "engine/weights/source/formats.h"
#include "engine/weights/memory.h"
#include "engine/backends/metal/native/encoded.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#ifdef TYLOINFER_METAL_PAGED_PREFIX_CACHE
#include "engine/state/session/prefix_blocks.h"
#endif
#include "engine/backends/metal/native/kernel.h"
#include "mlx_tensor.h"
#include "engine/backends/metal/native/allocation.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include "engine/generation/mtp/policy.h"
#include "engine/backends/metal/native/device.h"
#include "engine/backends/metal/native/env.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <queue>
#include <stdexcept>
#include <unordered_set>
#include "engine/weights/source/meta.h"

namespace tyloi::metal {
namespace {
using namespace mlx::core;

array normalized(const array& value, const array& weight, float epsilon) {
    return fast::rms_norm(astype(value, bfloat16), weight, epsilon);
}

array rotated(const array& value, int dimension, float theta, int offset) {
    return fast::rope(value, dimension, false, theta, 1.f, offset);
}

} // namespace

int detail::dflash2_history_columns(int window, std::span<const int> positions) {
    // Until any lane wraps, the mask excludes the entire unused suffix.
    // Bucket the bound to keep SDPA shapes stable as the batch advances.
    if (window != 2048 || positions.empty())
        return window;
    const int used = *std::max_element(positions.begin(), positions.end());
    if (used >= window)
        return window;
    return std::max(128, (used + 127) / 128 * 128);
}

std::optional<detail::DFlash2Tiles> detail::dflash2_tiles(std::span<const int> positions) {
    // A full ring and eight proposal tokens need at most 65 tiles.
    // The reduction visits up to three tiles per SIMD lane.
    if (positions.empty() || positions.size() > 8 || mlx_metal_nax_disabled() || std::getenv("MLX_SDPA_BLOCKS") ||
        !metal_supports_nax() || !metal_threadgroup_supported(128, 14 * 1024))
        return std::nullopt;
    const auto [first, last] = std::minmax_element(positions.begin(), positions.end());
    if (*first < 0)
        return std::nullopt;
    const int count = (std::min(*last, 2048) + 8 + 31) / 32;
    std::array<int, 9> meta{count};
    std::copy(positions.begin(), positions.end(), meta.begin() + 1);
    return DFlash2Tiles{count, array(meta.begin(), {int(positions.size()) + 1}, uint32)};
}

array detail::DFlash2Tiles::attention(const array& q, const array& k, const array& v, const std::vector<array>& keys,
                                      const std::vector<array>& values) const {
    const int batch = metadata.shape(0) - 1;
    if (q.shape() != Shape{batch, 16, 8, 128} || k.shape() != Shape{batch, 2, 8, 128} || v.shape() != k.shape() ||
        q.dtype() != bfloat16 || k.dtype() != bfloat16 || v.dtype() != bfloat16 || keys.size() != std::size_t(batch) ||
        values.size() != keys.size())
        throw std::invalid_argument("DFlash2 tile attention geometry");

    // Group four heads and eight proposal tokens as in Splash's split
    // draft attention (see NOTICE). Each group shares one KV head, and
    // the entire proposal is visible to all of its queries.
    static const std::string header = R"METAL(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
)METAL";
    static const auto split =
        custom_kernel("dflash2_attn_split", {"query", "key", "value", "k0", "k1", "k2", "k3", "k4", "k5", "k6",
                                             "k7",    "v0",  "v1",    "v2", "v3", "v4", "v5", "v6", "v7", "meta"},
                      {"parts", "stats"}, R"METAL(
        constexpr ushort M = 32, N = 32, D = 128;
        const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint3 group = threadgroup_position_in_grid;
        const uint b = group.z, head = group.y, kv = head / 2u, tile = group.x;
        const uint position = meta[b + 1], history = min(position, 2048u);
        const uint begin = N * tile, end = history + 8u;
        if (begin >= end) return;
        const device bfloat* old_k = (b == 0 ? k0 : b == 1 ? k1 : b == 2 ? k2 : b == 3 ? k3 :
                                      b == 4 ? k4 : b == 5 ? k5 : b == 6 ? k6 : k7) + kv * 2048u * D;
        const device bfloat* old_v = (b == 0 ? v0 : b == 1 ? v1 : b == 2 ? v2 : b == 3 ? v3 :
                                      b == 4 ? v4 : b == 5 ? v5 : b == 6 ? v6 : v7) + kv * 2048u * D;
        const uint current = (b * 2u + kv) * 8u * D, slot = (b * 4u + head) * meta[0] + tile;
        alignas(16) threadgroup bfloat staged[N * D], prob[M * N];
        threadgroup float scores[M * N];
        auto q = tensor(const_cast<device bfloat*>(query) + (b * 4u + head) * M * D,
            dextents<int, 2>{D, M}, array<int, 2>{1, D});
        auto s = tensor(scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
        auto cache = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
            staged, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto p = tensor(prob, dextents<int, 2>{N, M}, array<int, 2>{1, N});
        auto qt = q.template slice<D, M>(0, 0);
        auto vt = cache.template slice<D, N>(0, 0);
        auto pt = p.template slice<N, M>(0, 0);
        constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto pv_desc = matmul2d_descriptor(M, D, N, false, false, false, matmul2d_descriptor::mode::multiply);
        matmul2d<qk_desc, execution_simdgroups<4>> qk;
        matmul2d<pv_desc, execution_simdgroups<4>> pv;

        // A boundary tile may span the cache and the current proposal.
        auto stage = [&](const device bfloat* past, const device bfloat* next) {
            for (uint i = tid * 8u; i < N * D; i += 128u * 8u) {
                const uint token = begin + i / D, dim = i % D;
                const device bfloat* src = token < history ? past + ((position - history + token) & 2047u) * D + dim :
                    token < end ? next + current + (token - history) * D + dim : nullptr;
                reinterpret_cast<threadgroup uint4*>(staged)[i / 8u] =
                    token < end ? *reinterpret_cast<const device uint4*>(src) : uint4(0);
            }
        };
        stage(old_k, key);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto qs = qk.template get_destination_cooperative_tensor<decltype(qt), decltype(vt), float>();
        qk.run(qt, vt, qs);
        qs.store(s.template slice<N, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // K is no longer live. Stage V in its place while reducing each
        // 32-element score row across four lanes.
        stage(old_v, value);
        const uint row = tid / 4u, start = (lane & 3u) * 8u;
        // Oldest visible key advances once per query. The eight proposal
        // rows are always visible and never take part in the ring rotation.
        const uint first = uint(max(0, int(history + row % 8u) - 2047));
        float high = -INFINITY, mass = 0.f;
        float logits[8];
        for (uint j = 0; j < 8; ++j) {
            const uint token = begin + start + j;
            logits[j] = token >= first && token < end ? scores[row * N + start + j] * 0.08838834764831845f : -INFINITY;
            high = max(high, logits[j]);
        }
        high = max(high, simd_shuffle_xor(high, 1));
        high = max(high, simd_shuffle_xor(high, 2));
        for (uint j = 0; j < 8; ++j) {
            const float w = begin + start + j >= first && begin + start + j < end ? fast::exp(logits[j] - high) : 0.f;
            prob[row * N + start + j] = bfloat(w);
            mass += w;
        }
        mass += simd_shuffle_xor(mass, 1);
        mass += simd_shuffle_xor(mass, 2);
        if (start == 0) {
            stats[(slot * M + row) * 2u] = high;
            stats[(slot * M + row) * 2u + 1u] = mass;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto acc = pv.template get_destination_cooperative_tensor<decltype(pt), decltype(vt), float>();
        pv.run(pt, vt, acc);
        auto out = tensor(parts + slot * M * D, dextents<int, 2>{D, M}, array<int, 2>{1, D});
        acc.store(out.template slice<D, M>(0, 0));
    )METAL",
                      header);
    static const auto reduce = custom_kernel("dflash2_attn_reduce", {"parts", "stats", "meta"}, {"attended"}, R"METAL(
        constexpr uint M = 32, N = 32, D = 128;
        const uint3 g = threadgroup_position_in_grid;
        const uint lane = thread_index_in_simdgroup, row = g.x * 4u + simdgroup_index_in_threadgroup, b = g.z;
        const uint slots = meta[0], count = (min(meta[b + 1], 2048u) + 8u + N - 1u) / N;
        const uint start = (b * 4u + g.y) * slots;
        // A shorter request leaves its trailing tiles unwritten. Never
        // include those slots in either the softmax or its weighted sum.
        float2 local[3];
        float peak = -INFINITY;
        const uint runs = (count + 31u) / 32u;
        for (uint j = 0; j < runs; ++j) {
            const uint i = 32u * j + lane;
            local[j] = i < count ? reinterpret_cast<const device float2*>(stats)[(start + i) * M + row]
                                 : float2(-INFINITY, 0.f);
            peak = max(peak, local[j].x);
        }
        peak = simd_max(peak);
        float den = 0.f;
        float4 acc = 0.f;
        for (uint j = 0; j < runs; ++j) {
            const float w = 32u * j + lane < count ? fast::exp(local[j].x - peak) : 0.f;
            den += local[j].y * w;
            for (uint i = 32u * j; i < min(count, 32u * j + 32u); ++i) {
                const uint src = ((start + i) * M + row) * (D / 4u) + lane;
                acc += simd_shuffle(w, ushort(i & 31u)) * reinterpret_cast<const device float4*>(parts)[src];
            }
        }
        den = simd_sum(den);
        const uint dst = ((b * 8u + row % 8u) * 16u + g.y * 4u + row / 8u) * (D / 4u) + lane;
        reinterpret_cast<device vec<bfloat, 4>*>(attended)[dst] = vec<bfloat, 4>(acc / den);
    )METAL");
    std::vector<array> data{q, k, v};
    data.reserve(20);
    for (const auto* past : {&keys, &values})
        for (int i = 0; i < 8; ++i)
            data.push_back((*past)[i < batch ? i : 0]);
    data.push_back(metadata);
    auto t = split(data, {{batch, 4, splits, 32, 128}, {batch, 4, splits, 32, 2}}, {float32, float32},
                   {128 * splits, 4, batch}, {128, 1, 1}, {}, std::nullopt, false, {});
    return reduce({t[0], t[1], metadata}, {{batch, 8, 2048}}, {bfloat16}, {128 * 8, 4, batch}, {128, 1, 1}, {},
                  std::nullopt, false, {})[0];
}

array detail::dflash2_ring_attention(const array& query, const array& key, const array& value,
                                     const std::vector<array>& past_keys, const std::vector<array>& past_values,
                                     const array& positions) {
    const int lanes = query.shape(0);
    const int query_heads = query.shape(1), kv_heads = key.shape(1);
    const int blocks = lanes > 4 ? 32 : 128;
    // Read the ring and proposal rows directly in four-token order. The
    // wider path uses fewer splits for short contexts. See NOTICE.
    static const auto options = [] {
        CompileOptions compile_options;
        compile_options.math_mode = MathMode::Safe;
        return compile_options;
    }();
    static const auto splits = [&] {
        const auto make = [&](int slots) {
            std::vector<std::string> names{"query", "key", "value"};
            for (const auto* prefix : {"key", "value"})
                for (int slot = 0; slot < slots; ++slot)
                    names.push_back(prefix + std::to_string(slot));
            names.push_back("positions");
            std::string source = R"METAL(
      const uint3 group = threadgroup_position_in_grid;
      const uint3 local = thread_position_in_threadgroup;
      constexpr uint D = 128, KV = KVHeads, Q = QueryHeads, Rows = 8, Window = 2048;
      const uint h = group.x / (Q / KV / 4), b = group.y, block = group.z, lane = thread_index_in_simdgroup;
      const uint row = local.z, qhead = group.x * 4 + local.y;
      const ulong q_offset = (ulong(b * Q + qhead) * Rows + row) * D + lane * 4;
      RING_POINTERS
      old_k += ulong(h) * Window * D + lane * 4;
      old_v += ulong(h) * Window * D + lane * 4;
      const ulong new_base = ulong(b * KV + h) * Rows * D + lane * 4;
      float q[4], o[4] = {0.f, 0.f, 0.f, 0.f};
      for (uint j = 0; j < 4; ++j) q[j] = 0.08838834764831845f * float(query[q_offset + j]);
      float maximum = -MAXFLOAT, denominator = 0.f;
      const auto add = [&](const thread bfloat* k, const thread bfloat* v) {
          float score = 0.f;
          for (uint j = 0; j < 4; ++j) score += q[j] * float(k[j]);
          score = simd_sum(score);
          const float next = max(maximum, score);
          const float previous = fast::exp(maximum-next);
          const float probability = fast::exp(score-next);
          maximum = next;
          denominator = denominator * previous + probability;
          for (uint j = 0; j < 4; ++j) o[j] = o[j] * previous + probability * float(v[j]);
      };
      const uint end = uint(positions[b]);
      // Later proposal rows can expire a prefix even before the cache wraps.
      const uint lower = end + row + 1 > Window ? end + row + 1 - Window : 0;
      constexpr uint Prefetch = 4;
      for (uint i = block; i < end; i += uint(Blocks) * Prefetch) {
          bfloat kr[Prefetch][4], vr[Prefetch][4];
          for (uint t = 0; t < Prefetch; ++t) {
              const uint token = i + t * uint(Blocks);
              if (token < end)
                  for (uint j = 0; j < 4; ++j) kr[t][j] = old_k[ulong(token) * D + j];
          }
          for (uint t = 0; t < Prefetch; ++t) {
              const uint token = i + t * uint(Blocks);
              if (token < end)
                  for (uint j = 0; j < 4; ++j) vr[t][j] = old_v[ulong(token) * D + j];
          }
          for (uint t = 0; t < Prefetch; ++t)
              if (i + t * uint(Blocks) >= lower && i + t * uint(Blocks)<end)
                  add(kr[t], vr[t]);
      }
      if (block < Rows) {
          bfloat k[4], v[4];
          for (uint j = 0; j < 4; ++j) {
              k[j] = key[new_base + ulong(block) * D + j];
              v[j] = value[new_base + ulong(block) * D + j];
          }
          add(k, v);
      }
      const ulong result = (ulong(b * Q + qhead) * Rows + row) * Blocks + block;
      if (lane == 0) { sums[result] = denominator; maxima[result] = maximum; }
      for (uint j = 0; j < 4; ++j) parts[result * D + lane * 4 + j] = bfloat(o[j]);
)METAL";
            std::string pointers;
            for (const auto* prefix : {"key", "value"}) {
                pointers += prefix[0] == 'k' ? "device const bfloat* old_k = " : "device const bfloat* old_v = ";
                for (int slot = 0; slot + 1 < slots; ++slot) {
                    const auto index = std::to_string(slot);
                    pointers += "b == " + index + " ? " + prefix + index + " : ";
                }
                pointers += prefix + std::to_string(slots - 1) + ";\n";
            }
            source.replace(source.find("RING_POINTERS"), std::string_view("RING_POINTERS").size(), pointers);
            return tyloi::metal::custom_kernel(slots == 4 ? "tinfer_draft_vector_ring_split"
                                                          : "tinfer_draft_vector_ring_split_wide",
                                               names, {"parts", "sums", "maxima"}, source, "", true, false, options);
        };
        return std::array{make(4), make(8)};
    }();
    static const auto reduce =
        tyloi::metal::custom_kernel("tinfer_draft_vector_ring_reduce", {"partials", "sums", "maxs"}, {"out"}, R"METAL(
      constexpr uint D = 128, Rows = 8, Q = QueryHeads, BN = 32;
      const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
      const uint h = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
      const ulong q = ulong(h) * Rows + row;
      device const float* maxima = maxs + q * Blocks;
      device const float* denominators = sums + q * Blocks;
      device const bfloat* part = partials + (q * Blocks + sg) * D + lane * 4;
      threadgroup float outputs[BN * BN];
      float total = 0.f, maximum = -MAXFLOAT, o[4] = {0.f, 0.f, 0.f, 0.f};
      for (uint k = 0; k < Blocks / BN; ++k) maximum = max(maximum, maxima[lane + BN * k]);
      maximum = simd_max(maximum);
      for (uint k = 0; k < Blocks / BN; ++k)
          total += fast::exp(maxima[lane + BN * k]-maximum) * denominators[lane + BN * k];
      total = simd_sum(total);
      for (uint k = 0; k < Blocks / BN; ++k) {
          const float factor = fast::exp(maxima[sg + BN * k]-maximum);
          for (uint j = 0; j < 4; ++j) o[j] += factor * float(part[ulong(k) * BN * D + j]);
      }
      for (uint j = 0; j < 4; ++j) {
          outputs[lane * BN + sg] = o[j];
          threadgroup_barrier(mem_flags::mem_threadgroup);
          o[j] = simd_sum(outputs[sg * BN + lane]);
          if (total != 0) o[j] /= total;
          threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (lane == 0) {
          const ulong base = (ulong(h / Q) * Rows * Q + ulong(row) * Q + h % Q) * D + sg * 4;
          for (uint j = 0; j < 4; ++j) out[base + j] = bfloat(o[j]);
      }
)METAL",
                                    "", true, false, options);
    const bool wide = lanes > 4;
    const int slots = wide ? 8 : 4;
    std::vector<array> inputs{query, key, value};
    inputs.reserve(4 + 2 * slots);
    for (const auto* ring : {&past_keys, &past_values})
        for (int lane = 0; lane < slots; ++lane)
            inputs.push_back((*ring)[lane < lanes ? lane : 0]);
    inputs.push_back(positions);
    const Shape partial_shape{lanes, query_heads, 8, blocks, 128};
    const Shape statistics_shape{lanes, query_heads, 8, blocks};
    const std::vector<std::pair<std::string, fast::TemplateArg>> parameters{
        {"Blocks", blocks}, {"QueryHeads", query_heads}, {"KVHeads", kv_heads}};
    const auto partials =
        splits[wide](inputs, {partial_shape, statistics_shape, statistics_shape}, {bfloat16, float32, float32},
                     {query_heads / 4 * 32, lanes * 4, blocks * 8}, {32, 4, 8}, parameters, std::nullopt, false, {});
    return reduce(partials, {{lanes, 8, query_heads * 128}}, {bfloat16}, {lanes * query_heads * 1024, 8, 1},
                  {1024, 1, 1}, parameters, std::nullopt, false, {})
        .front();
}

namespace {

array dynamic_convolution(const array& input, const array& dynamic, const array& base, const array& residual, int group,
                          bool finish) {
    static const auto kernel = tyloi::metal::custom_kernel(
        "tinfer_dflash2_dynamic_convolution", {"input", "dynamic", "base", "residual", "params"}, {"output"}, R"METAL(
uint index = thread_position_in_grid.x;
uint hidden = params[0], rows = params[1], groups = hidden / params[2], stage = params[3];
if (index >= hidden * rows) return;
uint row = index / hidden, channel = index % hidden, conv = channel / params[2];
uint dynamic_base = row * groups * 4u + stage * 2u * groups;
uint weight_base = stage * 2u * hidden;
float result = float(input[index]) * (float(base[weight_base + channel]) + float(dynamic[dynamic_base + conv]));
if (row % params[4] != 0u)
    result += float(input[index - hidden]) *
        (float(base[weight_base + hidden + channel]) + float(dynamic[dynamic_base + groups + conv]));
if (stage != 0u) result += float(residual[index]);
output[index] = bfloat(result);
)METAL");
    const int hidden = input.shape(2), rows = input.shape(0) * input.shape(1);
    return kernel(
        {input, dynamic, base, residual,
         array({uint32_t(hidden), uint32_t(rows), uint32_t(group), uint32_t(finish), uint32_t(input.shape(1))})},
        {input.shape()}, {bfloat16}, {hidden * rows, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

std::pair<array, array> candidates(const array& logits, int rows, int vocabulary) {
    static const auto kernel =
        tyloi::metal::custom_kernel("tinfer_dflash2_top16", {"values", "ids", "params"}, {"scores", "tokens"}, R"METAL(
const uint lane = thread_index_in_simdgroup;
const uint width = params[0], shards = params[1];
const uint row = threadgroup_position_in_grid.x / (FIRST ? shards : 1u);
const uint shard = FIRST ? threadgroup_position_in_grid.x % shards : 0u;
const uint begin = uint(ulong(width) * shard / shards);
const uint end = uint(ulong(width) * (shard + 1u) / shards);
float best[16]; uint best_id[16];
#pragma unroll
for (uint rank = 0; rank < 16; ++rank) { best[rank] = -INFINITY; best_id[rank] = 0xffffffffu; }
if (FIRST) {
    float floor_score = -INFINITY;
    for (uint chunk = begin; chunk < end; chunk += 32u * 16) {
        float block[16];
        float peak = -INFINITY;
#pragma unroll
        for (uint i = 0; i < 16; ++i) {
            const uint pos = chunk + lane + 32u * i;
            block[i] = pos < end ? float(values[ulong(row) * width + pos]) : -INFINITY;
            peak = max(peak, block[i]);
        }
        // Splash draft_select_top16_sharded: at least sixteen distinct tokens
        // attain or beat the sixteenth highest lane maximum. Preserve ties.
        uint above = 0;
#pragma unroll
        for (ushort other = 0; other < 32; ++other)
            above += uint(simd_shuffle(peak, other) > peak);
        floor_score = max(floor_score, simd_min(above < 16u ? peak : INFINITY));
#pragma unroll
        for (uint i = 0; i < 16; ++i) {
            const uint id = chunk + lane + 32u * i;
            const float score = block[i];
            if (id >= end || !(score >= floor_score) || score < best[15] ||
                (score == best[15] && id >= best_id[15])) continue;
            // Token IDs in this lane arrive in increasing order.
            bool take = true;
#pragma unroll
            for (uint j = 15; j > 0; --j) {
                const bool higher = score > best[j - 1] || (score == best[j - 1] && id < best_id[j - 1]);
                if (take) {
                    best[j] = higher ? best[j - 1] : score;
                    best_id[j] = higher ? best_id[j - 1] : id;
                }
                take = higher;
            }
            if (take) { best[0] = score; best_id[0] = id; }
        }
    }
} else {
    // Read one sorted list per lane. All sixteen rounds merge sorted heads.
    const ulong start = (ulong(row) * shards + lane) * 16u;
#pragma unroll
    for (uint i = 0; i < 16; ++i) {
        best[i] = values[start + i];
        best_id[i] = ids[start + i];
    }
}
for (uint rank = 0; rank < 16; ++rank) {
    float score = simd_max(best[0]);
    uint id = simd_min(best[0] == score ? best_id[0] : 0xffffffffu);
    if (lane == rank) {
        const ulong at = (ulong(row) * (FIRST ? shards : 1u) + shard) * 16u + rank;
        scores[at] = score; tokens[at] = id;
    }
    if (best_id[0] == id) {
#pragma unroll
        for (uint i = 0; i < 15; ++i) { best[i] = best[i + 1]; best_id[i] = best_id[i + 1]; }
        best[15] = -INFINITY; best_id[15] = 0xffffffffu;
    }
}
)METAL");
    // One SIMD group per shard, then one sorted shard per lane in the merge.
    constexpr int shards = 32;
    const auto params = array({uint32_t(vocabulary), uint32_t(shards)});
    auto partial =
        kernel({logits, zeros({1}, uint32), params}, {{rows, shards, 16}, {rows, shards, 16}}, {float32, uint32},
               {rows * shards * 32, 1, 1}, {32, 1, 1}, {{"FIRST", 1}}, std::nullopt, false, {});
    auto result = kernel({partial[0], partial[1], params}, {{rows, 16}, {rows, 16}}, {float32, uint32},
                         {rows * shards, 1, 1}, {shards, 1, 1}, {{"FIRST", 0}}, std::nullopt, false, {});
    return {std::move(result[0]), std::move(result[1])};
}

MlxDFlash2Proposal select_proposals(const array& logits, const array& hidden, const array& predecessor,
                                    const array& successor, const array& anchors, const array& offsets,
                                    int maximum_depth, const MlxDFlash2Config& config) {
    const auto batch = anchors.shape(0);
    auto [unary, ids] = candidates(contiguous(logits), logits.size() / config.vocabulary, config.vocabulary);
    static const auto kernel = tyloi::metal::custom_kernel(
        "tinfer_dflash2_select_chain",
        {"unary", "ids", "hidden", "predecessor", "successor", "anchors", "offsets", "params"},
        {"tokens", "confidence"}, R"METAL(
uint lane = thread_index_in_simdgroup, candidate = simdgroup_index_in_threadgroup;
const uint request = threadgroup_position_in_grid.x;
const uint stride = params[0], vocab = params[1];
const uint start = uint(offsets[request]), steps = uint(offsets[request + 1u]) - start;
const uint output_base = request * stride;
threadgroup float scores[16]; threadgroup uint previous;
if (thread_index_in_threadgroup == 0u) previous = uint(anchors[request]);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint row = 0u; row < steps; ++row) {
    const uint at = (start + row) * 16u;
    uint id = ids[at + candidate];
    uint safe_id = min(id, vocab - 1u), safe_previous = min(previous, vocab - 1u);
    float edge = 0.f;
    for (uint column = lane; column < uint(RANK); column += 32u)
        edge += (float(predecessor[ulong(safe_previous) * RANK + column]) *
            float(hidden[ulong(start + row) * RANK + column])) * float(successor[ulong(safe_id) * RANK + column]);
    edge = simd_sum(edge);
    if (lane == 0u) scores[candidate] = unary[at + candidate] + edge;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index_in_threadgroup == 0u) {
        uint best = 0u;
        for (uint i = 1u; i < 16u; ++i) if (scores[i] > scores[best]) best = i;
        float mass = 0.f;
        for (uint i = 0u; i < 16u; ++i) mass += exp(scores[i] - scores[best]);
        previous = ids[at + best];
        tokens[output_base + row] = int(previous); confidence[output_base + row] = 1.f / mass;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (thread_index_in_threadgroup == 0u) for (uint row = steps; row < stride; ++row) {
    tokens[output_base + row] = -1;
    confidence[output_base + row] = 0.f;
}
)METAL");
    auto output = kernel({unary, ids, contiguous(hidden), predecessor, successor, anchors, offsets,
                          array({uint32_t(maximum_depth), uint32_t(config.vocabulary)})},
                         {{batch, maximum_depth}, {batch, maximum_depth}}, {int32, float32}, {batch * 512, 1, 1},
                         {512, 1, 1}, {{"RANK", config.selector_rank}}, std::nullopt, false, {});
    return {std::move(output[0]), std::move(output[1])};
}

struct Loader {
    tyloi::Safetensors store;
    std::size_t bytes = 0;
    std::vector<array> allocations;
    std::string fingerprint;
    explicit Loader(const std::filesystem::path& directory) : store(directory) {
#ifdef TYLOINFER_METAL_PAGED_PREFIX_CACHE
        std::ifstream config(directory / "config.json", std::ios::binary);
        const std::string bytes{std::istreambuf_iterator<char>{config}, std::istreambuf_iterator<char>{}};
        fingerprint = tyloi::cache::block_hash_hex(tyloi::cache::sha256(bytes));
#endif
    }
    array dense(const std::string& name, const Shape& shape, bool retain = true) {
        const auto& record = store.records().at(name);
        const auto& metadata = record.metadata;
        if (metadata.dtype != "BF16" || !metadata.shape ||
            std::vector<std::int64_t>(shape.begin(), shape.end()) != *metadata.shape)
            throw std::invalid_argument("DFlash2 tensor shape or precision differs: " + name);
        auto value = array(allocator::malloc(metadata.nbytes), shape, bfloat16);
        store.read(record.location.shard, record.location.offset,
                   reinterpret_cast<std::byte*>(value.data<std::uint8_t>()), std::size_t(metadata.nbytes));
#ifdef TYLOINFER_METAL_PAGED_PREFIX_CACHE
        fingerprint += tyloi::cache::block_hash_hex(tyloi::cache::sha256(value.data<std::uint8_t>(), metadata.nbytes));
#endif
        if (retain) {
            bytes += value.nbytes();
            tyloi::metal::AllocationScope::record(value);
            allocations.push_back(value);
        }
        return value;
    }
    MlxLinear linear(const std::string& name, int rows, int columns) {
        auto source = dense(name + ".weight", {rows, columns}, false);
        auto quantized = quantize(source, 64, 4, "affine");
        eval(quantized);
        for (const auto& value : quantized) {
            bytes += value.nbytes();
            tyloi::metal::AllocationScope::record(value);
            allocations.push_back(value);
        }
        auto weight = MlxAffineWeight::from_arrays(quantized[0], quantized[1], quantized[2], 4, 64);
        weight.prepare_native(/*draft=*/true);
        MlxLinear result(std::move(weight));
        bytes += result.affine_weight_ref()->packed_nbytes() - quantized[0].nbytes() - quantized[1].nbytes() -
                 quantized[2].nbytes();
        return result;
    }
};

struct Layer {
    array input_norm, attention_base, q_norm, k_norm, post_norm, mlp_base;
    MlxLinear dynamic_attention, q, k, v, output, dynamic_mlp, gate, up, down;
    MlxProjectionBatch qkv, kv, ffn;
    Layer(Loader& loader, const MlxDFlash2Config& c, int index)
        : input_norm(loader.dense("layers." + std::to_string(index) + ".input_layernorm.weight", {c.hidden})),
          attention_base(
              loader.dense("layers." + std::to_string(index) + ".attention_conv.base_kernel", {2, 2, c.hidden})),
          q_norm(loader.dense("layers." + std::to_string(index) + ".self_attn.q_norm.weight", {c.head_dimension})),
          k_norm(loader.dense("layers." + std::to_string(index) + ".self_attn.k_norm.weight", {c.head_dimension})),
          post_norm(loader.dense("layers." + std::to_string(index) + ".post_attention_layernorm.weight", {c.hidden})),
          mlp_base(loader.dense("layers." + std::to_string(index) + ".mlp_conv.base_kernel", {2, 2, c.hidden})),
          dynamic_attention(loader.linear("layers." + std::to_string(index) + ".attention_conv.kernel_projection",
                                          4 * c.hidden / c.convolution_group, c.hidden)),
          q(loader.linear("layers." + std::to_string(index) + ".self_attn.q_proj", c.query_heads * c.head_dimension,
                          c.hidden)),
          k(loader.linear("layers." + std::to_string(index) + ".self_attn.k_proj", c.kv_heads * c.head_dimension,
                          c.hidden)),
          v(loader.linear("layers." + std::to_string(index) + ".self_attn.v_proj", c.kv_heads * c.head_dimension,
                          c.hidden)),
          output(loader.linear("layers." + std::to_string(index) + ".self_attn.o_proj", c.hidden,
                               c.query_heads * c.head_dimension)),
          dynamic_mlp(loader.linear("layers." + std::to_string(index) + ".mlp_conv.kernel_projection",
                                    4 * c.hidden / c.convolution_group, c.hidden)),
          gate(loader.linear("layers." + std::to_string(index) + ".mlp.gate_proj", c.intermediate, c.hidden)),
          up(loader.linear("layers." + std::to_string(index) + ".mlp.up_proj", c.intermediate, c.hidden)),
          down(loader.linear("layers." + std::to_string(index) + ".mlp.down_proj", c.hidden, c.intermediate)),
          qkv({&q, &k, &v}), kv({&k, &v}), ffn({&gate, &up}) {}
};

} // namespace

MlxDFlash2Config MlxDFlash2Config::load(const std::filesystem::path& directory) {
    std::ifstream input(directory / "config.json");
    if (!input)
        throw std::invalid_argument("DFlash2 config is unavailable");
    const auto json = tyloi::Metadata::parse(std::string(std::istreambuf_iterator<char>(input), {}));
    const auto& d = json.at("dflash_config");
    MlxDFlash2Config c;
    c.hidden = json.at("hidden_size").get<decltype(c.hidden)>();
    c.vocabulary = json.at("vocab_size").get<decltype(c.vocabulary)>();
    c.layers = json.at("num_hidden_layers").get<decltype(c.layers)>();
    c.intermediate = json.at("intermediate_size").get<decltype(c.intermediate)>();
    c.query_heads = json.at("num_attention_heads").get<decltype(c.query_heads)>();
    c.kv_heads = json.at("num_key_value_heads").get<decltype(c.kv_heads)>();
    c.head_dimension = json.at("head_dim").get<decltype(c.head_dimension)>();
    c.window = json.at("sliding_window").get<decltype(c.window)>();
    c.block_size = d.at("block_size").get<decltype(c.block_size)>();
    c.convolution_group = d.at("conv_group_size").get<decltype(c.convolution_group)>();
    c.selector_rank = d.at("selector_rank").get<decltype(c.selector_rank)>();
    c.candidates = d.at("selector_top_k").get<decltype(c.candidates)>();
    c.mask_token = d.at("mask_token_id").get<decltype(c.mask_token)>();
    c.target_layers = d.at("target_layer_ids").get<std::vector<int>>();
    c.rope_theta = json.at("rope_parameters").at("rope_theta").get<decltype(c.rope_theta)>();
    c.epsilon = json.at("rms_norm_eps").get<decltype(c.epsilon)>();
    if (c.hidden <= 0 || c.hidden % 64 || c.vocabulary < 16 || c.layers < 1 || c.layers > 64 || c.intermediate <= 0 ||
        c.intermediate % 64 || c.query_heads <= 0 || c.kv_heads <= 0 || c.query_heads % c.kv_heads ||
        c.head_dimension <= 0 || c.head_dimension % 2 || (std::int64_t(c.query_heads) * c.head_dimension) % 64 ||
        c.window <= 0 || c.block_size != 8 || c.candidates != 16 || c.convolution_group <= 0 ||
        c.hidden % c.convolution_group || c.selector_rank <= 0 || c.selector_rank % 32 || c.selector_rank > 256 ||
        d.at("conv_kernel_size").get<int>() != 2 || c.target_layers.empty() || c.target_layers.front() < 0 ||
        c.target_layers.size() > 32 ||
        std::adjacent_find(c.target_layers.begin(), c.target_layers.end(), std::greater_equal<int>()) !=
            c.target_layers.end() ||
        c.mask_token < 0 || c.mask_token >= c.vocabulary || json.value("hidden_act", "silu") != "silu" ||
        std::int64_t(c.hidden) * c.target_layers.size() > std::numeric_limits<int>::max() ||
        std::int64_t(c.hidden) * c.block_size > std::numeric_limits<int>::max() ||
        std::int64_t(c.query_heads) * c.head_dimension > std::numeric_limits<int>::max() ||
        !std::isfinite(c.rope_theta) || c.rope_theta <= 0 || !std::isfinite(c.epsilon) || c.epsilon <= 0)
        throw std::invalid_argument("unsupported DFlash2 checkpoint geometry");
    return c;
}

struct MlxDFlash2::Impl {
    MlxDFlash2Config config;
    std::vector<std::unique_ptr<Layer>> layers;
    MlxLinear context_projection, selector_projection;
    array hidden_norm, final_norm, predecessor, successor;
    std::optional<array> mask_embedding;
    std::vector<array> allocations;
    std::size_t bytes = 0;
    std::string prefix_key;
    Impl(Loader& loader, MlxDFlash2Config c)
        : config(std::move(c)),
          context_projection(loader.linear("fc", config.hidden, config.hidden * int(config.target_layers.size()))),
          selector_projection(
              loader.linear("candidate_selector.hidden_projection", config.selector_rank, config.hidden)),
          hidden_norm(loader.dense("hidden_norm.weight", {config.hidden})),
          final_norm(loader.dense("norm.weight", {config.hidden})),
          predecessor(
              loader.dense("candidate_selector.predecessor_codebook", {config.vocabulary, config.selector_rank})),
          successor(loader.dense("candidate_selector.successor_codebook", {config.vocabulary, config.selector_rank})) {
        for (int index = 0; index < config.layers; ++index)
            layers.push_back(std::make_unique<Layer>(loader, config, index));
        if (loader.store.records().contains("mask_embedding"))
            mask_embedding = loader.dense("mask_embedding", {config.hidden});
        bytes = loader.bytes;
        allocations = std::move(loader.allocations);
#ifdef TYLOINFER_METAL_PAGED_PREFIX_CACHE
        prefix_key = "dflash2-ring:" + tyloi::cache::block_hash_hex(tyloi::cache::sha256(loader.fingerprint));
#endif
    }
    void validate_context(const MlxDFlash2Context& context) const {
        if (context.owner != this || context.position < 0 ||
            context.position > std::numeric_limits<int>::max() - config.block_size ||
            context.layers.size() != std::size_t(config.layers))
            throw std::invalid_argument("DFlash2 context state differs from checkpoint");
        for (const auto& layer : context.layers)
            for (const auto* value : {&layer.keys, &layer.values})
                if (!*value || (*value)->shape() != Shape{1, config.kv_heads, config.window, config.head_dimension} ||
                    (*value)->dtype() != bfloat16)
                    throw std::invalid_argument("DFlash2 context cache geometry differs from checkpoint");
    }
};

MlxDFlash2 MlxDFlash2::load(const std::filesystem::path& directory) {
    auto config = MlxDFlash2Config::load(directory);
    Loader loader(directory);
    return MlxDFlash2(std::make_shared<Impl>(loader, std::move(config)));
}
const MlxDFlash2Config& MlxDFlash2::config() const noexcept { return impl_->config; }
std::size_t MlxDFlash2::weight_bytes() const noexcept { return impl_->bytes; }
const std::string& MlxDFlash2::prefix_cache_key() const noexcept { return impl_->prefix_key; }
void MlxDFlash2::track_weights() const {
    for (const auto& value : impl_->allocations) {
        tyloi::metal::AllocationScope::record(value);
        tyloi::weights::observe_weight(tyloi::metal::tensor(value));
    }
    const auto record = [](const MlxLinear& linear) {
        tyloi::weights::observe_weight(tyloi::Tensor{std::make_shared<tyloi::encoding::MetalTensor>(
            std::make_shared<MlxLinear>(linear), nullptr,
            std::vector<std::int64_t>{linear.output_size(), linear.input_size()})});
    };
    record(impl_->context_projection);
    record(impl_->selector_projection);
    for (const auto& layer : impl_->layers)
        for (const auto* linear : {&layer->dynamic_attention, &layer->q, &layer->k, &layer->v, &layer->output,
                                   &layer->dynamic_mlp, &layer->gate, &layer->up, &layer->down})
            record(*linear);
}
std::size_t MlxDFlash2Context::bytes() const noexcept {
    std::size_t result = 0;
    for (const auto& layer : layers) {
        if (layer.keys)
            result += layer.keys->nbytes();
        if (layer.values)
            result += layer.values->nbytes();
    }
    return result;
}

void MlxDFlash2::reset(MlxDFlash2Context& context) const {
    const auto& c = config();
    MlxDFlash2Context next;
    next.owner = impl_.get();
    for (int index = 0; index < c.layers; ++index)
        next.layers.push_back({zeros({1, c.kv_heads, c.window, c.head_dimension}, bfloat16),
                               zeros({1, c.kv_heads, c.window, c.head_dimension}, bfloat16)});
    context = std::move(next);
}

void MlxDFlash2::restore_context(MlxDFlash2Context& context) const {
    context.owner = impl_.get();
    impl_->validate_context(context);
}

void MlxDFlash2::restore_context(MlxDFlash2Context& context, const MlxDFlash2Context& snapshot) const {
    auto restored = snapshot;
    restored.owner = impl_.get();
    impl_->validate_context(restored);
    context = std::move(restored);
}

void MlxDFlash2::append_context(MlxDFlash2Context& context, const array& target_hidden, int start_position,
                                bool submit) const {
    const ContextCommit commit{&context, target_hidden, start_position};
    append_context_batch({&commit, 1}, submit);
}

void MlxDFlash2::append_context_batch(std::span<const ContextCommit> commits, bool submit) const {
    if (commits.empty())
        return;
    const auto& c = config();
    struct Lane {
        int begin, retained, position, end_position;
        std::optional<array> index;
        std::vector<MlxDFlash2Context::Layer> layers;
    };
    std::vector<Lane> lanes;
    std::vector<array> features, outputs;
    std::unordered_set<MlxDFlash2Context*> seen;
    int begin = 0;
    for (const auto& [context, hidden, start] : commits) {
        if (!context || !seen.insert(context).second)
            throw std::invalid_argument("invalid DFlash2 context lane");
        impl_->validate_context(*context);
        if (hidden.ndim() != 3 || hidden.shape(0) != 1 || hidden.shape(1) < 1 ||
            hidden.shape(2) != c.hidden * int(c.target_layers.size()) || start != context->position ||
            hidden.shape(1) > std::numeric_limits<int>::max() - start)
            throw std::invalid_argument("DFlash2 context position or hidden features differ");
        const int count = hidden.shape(1), retained = std::min(count, c.window), offset = count - retained;
        features.push_back(astype(slice(hidden, {0, offset, 0}, {1, count, hidden.shape(2)}), bfloat16));
        const int first = (start + offset) % c.window;
        std::optional<array> index;
        // Scatter also costs less for a single request committing just one token.
        if ((commits.size() == 1 && retained == 1) || first > c.window - retained) {
            auto slots = remainder(arange(start + offset, start + count, int32), array(c.window, int32));
            index = broadcast_to(reshape(slots, {1, 1, retained, 1}), {1, c.kv_heads, retained, c.head_dimension});
        }
        lanes.push_back({begin, retained, start + offset, start + count, std::move(index), {}});
        if (begin > std::numeric_limits<int>::max() - retained)
            throw std::invalid_argument("DFlash2 context batch is too large");
        begin += retained;
    }
    auto hidden = normalized(impl_->context_projection(features.size() == 1 ? features[0] : concatenate(features, 1)),
                             impl_->hidden_norm, c.epsilon);
    const auto part = [](const array& packed, const Lane& lane) {
        if (!lane.begin && lane.retained == packed.shape(1))
            return packed;
        return slice(packed, {0, lane.begin, 0}, {1, lane.begin + lane.retained, packed.shape(2)});
    };
    // As in Splash's draft_context_kv_commit, normalize and rotate accepted
    // keys together. Give each token its own absolute RoPE offset. The ring
    // writes below still use the request's own slot and wrap boundary.
    std::optional<array> key_positions;
    if (lanes.size() > 1 && std::size_t(begin) <= lanes.size() * c.block_size) {
        std::vector<int32_t> offsets;
        offsets.reserve(begin);
        for (const auto& lane : lanes)
            for (int pos = lane.position; pos < lane.end_position; ++pos)
                offsets.push_back(pos);
        key_positions.emplace(offsets.begin(), Shape{begin}, int32);
    }
    for (int layer = 0; layer < c.layers; ++layer) {
        auto projected = impl_->layers[layer]->kv(hidden);
        if (key_positions) {
            auto keys = reshape(projected[0], {begin, c.kv_heads, 1, c.head_dimension});
            keys = normalized(keys, impl_->layers[layer]->k_norm, c.epsilon);
            keys = fast::rope(keys, c.head_dimension, false, c.rope_theta, 1.f, *key_positions);
            projected[0] = reshape(keys, {1, begin, c.kv_heads * c.head_dimension});
        }
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            auto& lane = lanes[i];
            const auto& state = commits[i].context->layers[layer];
            const Shape shape{1, lane.retained, c.kv_heads, c.head_dimension};
            auto key = transpose(reshape(part(projected[0], lane), shape), {0, 2, 1, 3});
            if (!key_positions)
                key = rotated(normalized(key, impl_->layers[layer]->k_norm, c.epsilon), c.head_dimension, c.rope_theta,
                              lane.position);
            auto value = transpose(reshape(part(projected[1], lane), shape), {0, 2, 1, 3});
            // Accepted tree rows are a contiguous run in the ring except at wrap.
            const auto append = [&](const array& ring, const array& update) {
                if (lane.index)
                    return put_along_axis(ring, *lane.index, update, 2);
                const int first = lane.position % c.window;
                return slice_update(ring, update, {0, 0, first, 0},
                                    {1, c.kv_heads, first + lane.retained, c.head_dimension});
            };
            auto keys = append(*state.keys, key);
            auto values = append(*state.values, value);
            outputs.push_back(keys);
            outputs.push_back(values);
            lane.layers.push_back({std::move(keys), std::move(values)});
        }
    }
    if (submit && !MlxKernelPreparation::collecting())
        async_eval(outputs);
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        auto& context = *commits[i].context;
        context.layers = std::move(lanes[i].layers);
        context.position = lanes[i].end_position;
    }
}

MlxDFlash2Proposal MlxDFlash2::propose(const MlxDFlash2Context& context, int anchor, const array& embeddings,
                                       const std::function<array(const array&)>& output_head,
                                       const std::function<void(std::string_view, const array&)>& trace) const {
    const MlxDFlash2Context* lane = &context;
    const auto token = static_cast<std::int32_t>(anchor);
    auto result = propose_batch({&lane, 1}, {&token, 1}, embeddings, output_head, {}, trace);
    return {reshape(result.tokens, {-1}), reshape(result.confidence, {-1})};
}

struct MlxDFlash2::ProposalLattice {
    array logits, selector;
    std::vector<int> offsets;
    int maximum_depth;
};

MlxDFlash2::ProposalLattice
MlxDFlash2::proposal_lattice(std::span<const MlxDFlash2Context* const> contexts, std::span<const std::int32_t> anchors,
                             const array& embeddings, const std::function<array(const array&)>& output_head,
                             std::span<const int> depths,
                             const std::function<void(std::string_view, const array&)>& trace) const {
    const auto& c = config();
    if (contexts.empty() || contexts.size() != anchors.size() ||
        contexts.size() > std::numeric_limits<int>::max() / (c.block_size * std::int64_t(std::max(c.hidden, 1024))) ||
        (!depths.empty() && depths.size() != contexts.size()) || !output_head)
        throw std::invalid_argument("invalid DFlash2 proposal batch");
    const int batch = static_cast<int>(contexts.size());
    if (embeddings.shape() != Shape{batch, c.block_size, c.hidden})
        throw std::invalid_argument("invalid DFlash2 proposal embedding geometry");

    std::vector<int> positions;
    std::vector<int> row_offsets{0};
    int maximum_depth = 0;
    const bool direct_ring =
        batch >= 2 && batch <= 8 && c.block_size == 8 && c.window == 2048 &&
        ((c.query_heads == 32 && c.kv_heads == 8) || (batch == 2 && c.query_heads == 16 && c.kv_heads == 2)) &&
        c.head_dimension == 128 && metal_threadgroup_supported(1024, 4096) && !std::getenv("MLX_SDPA_BLOCKS") &&
        std::all_of(contexts.begin(), contexts.end(), [&](const auto* context) {
            return context && (batch <= 4 ? context->position < c.window : context->position <= 512);
        });
    for (int lane = 0; lane < batch; ++lane) {
        if (!contexts[lane] || anchors[lane] < 0 || anchors[lane] >= c.vocabulary)
            throw std::invalid_argument("invalid DFlash2 proposal lane");
        const auto& context = *contexts[lane];
        impl_->validate_context(context);
        const int depth = depths.empty() ? c.block_size - 1 : depths[lane];
        if (depth < 1 || depth >= c.block_size)
            throw std::invalid_argument("invalid DFlash2 proposal depth");
        row_offsets.push_back(row_offsets.back() + depth);
        maximum_depth = std::max(maximum_depth, depth);
        positions.push_back(context.position);
    }
    const auto tiles =
        c.query_heads == 16 && c.kv_heads == 2 && c.head_dimension == 128 && c.block_size == 8 && c.window == 2048
            ? detail::dflash2_tiles(positions)
            : std::nullopt;
    const bool compact = !tiles && !direct_ring && c.head_dimension == 128 && c.block_size == 8 &&
                         ((c.query_heads == 16 && c.kv_heads == 2) || (c.query_heads == 32 && c.kv_heads == 8));
    const int columns = compact ? detail::dflash2_history_columns(c.window, positions) : c.window;
    const auto history = [&](const array& ring) {
        return columns == c.window ? ring : slice(ring, {0, 0, 0, 0}, {1, c.kv_heads, columns, c.head_dimension});
    };
    std::optional<array> mask;
    if (!tiles && !direct_ring) {
        const auto slots = arange(columns, int32);
        const auto proposal_mask = ones({c.block_size, c.block_size}, bool_);
        std::vector<array> masks;
        for (const int position : positions) {
            auto logical = position < c.window
                               ? slots
                               : array(position - c.window, int32) +
                                     remainder(slots - array(position % c.window, int32) + array(c.window, int32),
                                               array(c.window, int32));
            auto lower =
                reshape(maximum(arange(c.block_size, int32) + array(position - (c.window - 1), int32), array(0, int32)),
                        {c.block_size, 1});
            auto past_mask = (expand_dims(logical, 0) >= lower) & (expand_dims(logical, 0) < array(position, int32));
            masks.push_back(
                reshape(concatenate({past_mask, proposal_mask}, 1), {1, 1, c.block_size, columns + c.block_size}));
        }
        mask = batch == 1 ? masks.front() : concatenate(masks, 0);
    }
    auto offsets = array(positions.begin(), {batch}, int32);
    auto hidden = astype(embeddings, bfloat16);
    if (impl_->mask_embedding)
        hidden = concatenate(
            {slice(hidden, {0, 0, 0}, {batch, 1, c.hidden}),
             broadcast_to(reshape(*impl_->mask_embedding, {1, 1, c.hidden}), {batch, c.block_size - 1, c.hidden})},
            1);
    for (int index = 0; index < c.layers; ++index) {
        const auto& layer = *impl_->layers[index];
        auto input = normalized(hidden, layer.input_norm, c.epsilon);
        auto dynamic = layer.dynamic_attention(input);
        auto convolved = dynamic_convolution(input, dynamic, layer.attention_base, hidden, c.convolution_group, false);
        auto qkv = layer.qkv(convolved);
        auto query = transpose(reshape(qkv[0], {batch, c.block_size, c.query_heads, c.head_dimension}), {0, 2, 1, 3});
        auto key = transpose(reshape(qkv[1], {batch, c.block_size, c.kv_heads, c.head_dimension}), {0, 2, 1, 3});
        auto value = transpose(reshape(qkv[2], {batch, c.block_size, c.kv_heads, c.head_dimension}), {0, 2, 1, 3});
        query = normalized(query, layer.q_norm, c.epsilon);
        key = normalized(key, layer.k_norm, c.epsilon);
        if (batch == 1) {
            query = rotated(query, c.head_dimension, c.rope_theta, positions.front());
            key = rotated(key, c.head_dimension, c.rope_theta, positions.front());
        } else {
            query = fast::rope(query, c.head_dimension, false, c.rope_theta, 1.f, offsets);
            key = fast::rope(key, c.head_dimension, false, c.rope_theta, 1.f, offsets);
        }
        std::vector<array> keys, values;
        for (const auto* context : contexts) {
            keys.push_back(history(*context->layers[index].keys));
            values.push_back(history(*context->layers[index].values));
        }
        auto attention = [&] {
            if (tiles)
                return tiles->attention(query, key, value, keys, values);
            if (direct_ring)
                return detail::dflash2_ring_attention(query, key, value, keys, values, offsets);
            auto attended = fast::scaled_dot_product_attention(
                query, concatenate({batch == 1 ? keys.front() : concatenate(keys, 0), key}, 2),
                concatenate({batch == 1 ? values.front() : concatenate(values, 0), value}, 2),
                1.f / std::sqrt(float(c.head_dimension)), "", mask);
            return reshape(transpose(attended, {0, 2, 1, 3}), {batch, c.block_size, c.query_heads * c.head_dimension});
        }();
        auto projected = layer.output(attention);
        auto residual =
            dynamic_convolution(projected, dynamic, layer.attention_base, hidden, c.convolution_group, true);
        input = normalized(residual, layer.post_norm, c.epsilon);
        dynamic = layer.dynamic_mlp(input);
        convolved = dynamic_convolution(input, dynamic, layer.mlp_base, residual, c.convolution_group, false);
        projected = layer.down(layer.ffn.swiglu(convolved));
        hidden = dynamic_convolution(projected, dynamic, layer.mlp_base, residual, c.convolution_group, true);
        if (trace)
            trace("layer_" + std::to_string(index), hidden);
    }
    hidden = normalized(hidden, impl_->final_norm, c.epsilon);
    const auto pack = [&](const array& values) {
        if (depths.empty())
            return slice(values, {0, 1, 0}, {batch, c.block_size, values.shape(2)});
        std::vector<array> rows;
        for (int lane = 0; lane < batch; ++lane)
            rows.push_back(slice(values, {lane, 1, 0}, {lane + 1, 1 + depths[lane], values.shape(2)}));
        return batch == 1 ? rows.front() : concatenate(rows, 1);
    };
    auto head_hidden = depths.empty() ? hidden : pack(hidden);
    auto logits = output_head(head_hidden);
    if (logits.shape() != Shape{head_hidden.shape(0), head_hidden.shape(1), c.vocabulary})
        throw std::invalid_argument("DFlash2 target output head vocabulary differs");
    auto selector = impl_->selector_projection(head_hidden);
    if (trace) {
        trace("final_hidden", head_hidden);
        trace("logits", logits);
        trace("selector_hidden", selector);
    }
    return {depths.empty() ? pack(logits) : logits, depths.empty() ? pack(selector) : selector, std::move(row_offsets),
            maximum_depth};
}

MlxDFlash2Block MlxDFlash2::block(const MlxDFlash2Context& context, const array& embeddings,
                                  const std::function<array(const array&)>& output_head,
                                  const std::function<void(std::string_view, const array&)>& trace) const {
    const MlxDFlash2Context* lane = &context;
    const std::int32_t anchor = 0;
    auto lattice = proposal_lattice({&lane, 1}, {&anchor, 1}, embeddings, output_head, {}, trace);
    auto [unary, ids] = candidates(contiguous(lattice.logits), config().block_size - 1, config().vocabulary);
    return {std::move(lattice.logits), std::move(lattice.selector), std::move(ids)};
}

MlxDFlash2Proposal MlxDFlash2::select(const MlxDFlash2Block& block, const array& anchor) const {
    if (anchor.size() != 1)
        throw std::invalid_argument("DFlash2 anchor must contain one token");
    const int depth = config().block_size - 1;
    auto result = select_proposals(block.logits, block.selector, impl_->predecessor, impl_->successor,
                                   reshape(astype(anchor, int32), {1}), array({0, depth}, int32), depth, config());
    return {reshape(result.tokens, {-1}), reshape(result.confidence, {-1})};
}

array MlxDFlash2::selector_logits(const MlxDFlash2Block& block, int row, const array& previous,
                                  const array& logits) const {
    const auto& c = config();
    if (row < 0 || row >= c.block_size - 1 || previous.size() != 1 || logits.size() != std::size_t(c.vocabulary))
        throw std::invalid_argument("DFlash2 selector row differs");
    auto ids = reshape(slice(block.candidates, {row, 0}, {row + 1, c.candidates}), {c.candidates});
    auto selector = reshape(slice(block.selector, {0, row, 0}, {1, row + 1, c.selector_rank}), {c.selector_rank});
    auto predecessor = reshape(take(impl_->predecessor, reshape(astype(previous, int32), {1}), 0), {c.selector_rank});
    auto successor = take(impl_->successor, ids, 0);
    auto edge = sum(astype(successor, float32) * (astype(predecessor, float32) * astype(selector, float32)), -1);
    auto score = take(reshape(astype(logits, float32), {c.vocabulary}), ids, 0) + edge;
    return reshape(
        put_along_axis(full({c.vocabulary}, -std::numeric_limits<float>::infinity(), float32), ids, score, 0),
        logits.shape());
}

MlxDFlash2Proposal MlxDFlash2::propose_batch(std::span<const MlxDFlash2Context* const> contexts,
                                             std::span<const std::int32_t> anchors, const array& embeddings,
                                             const std::function<array(const array&)>& output_head,
                                             std::span<const int> depths,
                                             const std::function<void(std::string_view, const array&)>& trace) const {
    auto lattice = proposal_lattice(contexts, anchors, embeddings, output_head, depths, trace);
    return select_proposals(lattice.logits, lattice.selector, impl_->predecessor, impl_->successor,
                            array(anchors.begin(), {static_cast<int>(anchors.size())}, int32),
                            array(lattice.offsets.begin(), {static_cast<int>(lattice.offsets.size())}, int32),
                            lattice.maximum_depth, config());
}

MlxDFlash2::TreeProposals MlxDFlash2::tree_proposals(std::span<const MlxDFlash2Context* const> contexts,
                                                     std::span<const std::int32_t> anchors, const array& embeddings,
                                                     const std::function<array(const array&)>& output_head,
                                                     std::span<const MlxDFlash2TreeInput> inputs) const {
    if (inputs.size() != contexts.size() || inputs.size() != anchors.size())
        throw std::invalid_argument("DFlash2 tree batch geometry disagrees");
    constexpr int choices = 16;
    const int vocab = config().vocabulary;
    std::vector<int> depths;
    std::vector<std::int32_t> previous_rows, first_anchors;
    for (std::size_t lane = 0; lane < inputs.size(); ++lane) {
        const auto& input = inputs[lane];
        if (input.rows < 2 || input.rows > 16 || input.depth < 1 || input.depth > 7 ||
            input.lookup.size() > static_cast<std::size_t>(input.depth) ||
            input.lookup.size() != input.lookup_rates.size() ||
            std::any_of(input.lookup.begin(), input.lookup.end(), [vocab](auto id) { return id < 0 || id >= vocab; }) ||
            std::any_of(input.lookup_rates.begin(), input.lookup_rates.end(), [](const auto& rates) {
                return std::any_of(rates.begin(), rates.end(),
                                   [](float p) { return !std::isfinite(p) || p < 0.f || p > 1.f; });
            }))
            throw std::invalid_argument("invalid DFlash2 tree bounds or lookup chain");
        depths.push_back(input.depth);
        for (int depth = 0; depth < input.depth; ++depth) {
            previous_rows.push_back(depth ? static_cast<int>(previous_rows.size()) - 1 : -1);
            first_anchors.push_back(anchors[lane]);
        }
    }
    auto draft = proposal_lattice(contexts, anchors, embeddings, output_head, depths, {});
    const int rows = draft.offsets.back();
    auto [unary, ids] = candidates(contiguous(draft.logits), rows, vocab);
    static const auto kernel = tyloi::metal::custom_kernel(
        "tinfer_dflash2_tree_edges",
        {"unary", "ids", "features", "predecessor", "successor", "previous", "anchors", "params"}, {"edges"}, R"METAL(
const uint pair = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint row = pair / 256u, candidate = pair % 16u, parent = (pair / 16u) % 16u;
const uint lane = thread_index_in_simdgroup;
if (row >= params[0]) return;
const int earlier = previous[row];
const int from = earlier >= 0 ? int(ids[16u * uint(earlier) + parent]) : parent == 0 ? anchors[row] : -1;
const uint to = ids[16u * row + candidate];
if (from < 0 || to >= params[1]) {
    if (lane == 0u) edges[pair] = -INFINITY;
    return;
}
float edge = 0.f;
for (uint c = lane; c < uint(RANK); c += 32u)
    edge += (float(predecessor[ulong(from) * RANK + c]) * float(features[ulong(row) * RANK + c])) *
        float(successor[ulong(to) * RANK + c]);
edge = simd_sum(edge);
if (lane == 0u) edges[pair] = unary[16u * row + candidate] + edge;
)METAL");
    const int groups = (rows * choices * choices + 3) / 4;
    auto edges = kernel({unary, ids, contiguous(draft.selector), impl_->predecessor, impl_->successor,
                         array(previous_rows.begin(), {rows}, int32), array(first_anchors.begin(), {rows}, int32),
                         array({static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(vocab)})},
                        {{rows, choices, choices}}, {float32}, {groups * 128, 1, 1}, {128, 1, 1},
                        {{"RANK", config().selector_rank}}, std::nullopt, false, {})[0];
    return {std::move(ids), std::move(edges), std::move(draft.offsets)};
}

std::vector<MlxDFlash2Tree> MlxDFlash2::propose_tree_batch(std::span<const MlxDFlash2Context* const> contexts,
                                                           std::span<const std::int32_t> anchors,
                                                           const array& embeddings,
                                                           const std::function<array(const array&)>& output_head,
                                                           std::span<const MlxDFlash2TreeInput> inputs) const {
    constexpr int choices = 16;
    const auto draft = tree_proposals(contexts, anchors, embeddings, output_head, inputs);
    const auto& ids = draft.ids;
    const auto& edges = draft.edges;
    eval(ids, edges);

    // Greedy portion of Splash's draft_select_tree. Lookup tokens and draft
    // candidates enter independently. A draft can join a lookup node once.
    struct Candidate {
        float score;
        int order, parent, position, slot;
        bool operator<(const Candidate& other) const {
            return score != other.score ? score < other.score : order > other.order;
        }
    };
    const auto* candidate_ids = ids.data<std::uint32_t>();
    const auto* scores = edges.data<float>();
    constexpr float intercept[] = {0.f, -.35f, -.8f, -.75f, -.75f, -.85f, -.45f};
    std::vector<MlxDFlash2Tree> result;
    for (std::size_t lane = 0; lane < inputs.size(); ++lane) {
        const auto& input = inputs[lane];
        const int begin = draft.offsets[lane], chain = static_cast<int>(input.lookup.size());
        auto& tree = result.emplace_back();
        tree.tokens.push_back(anchors[lane]);
        tree.parents.push_back(-1);
        tree.reach.push_back(1.f);
        std::array<bool, 16> on_lookup{true};
        std::priority_queue<Candidate> frontier;
        int order = 0;
        const auto lookup_rate = [&](int position) {
            const auto* options = candidate_ids + (begin + position) * choices;
            const auto* found =
                std::find(options, options + choices, static_cast<std::uint32_t>(input.lookup[position]));
            return input.lookup_rates[position][found == options ? 0 : found == options + choices ? 2 : 1];
        };
        const auto expand = [&](int parent, int position, int predecessor, float score) {
            const int row = begin + position;
            const auto* options = candidate_ids + row * choices;
            const auto* logits = scores + (row * choices + predecessor) * choices;
            const auto lookup = on_lookup[parent] && position < chain ? input.lookup[position] : -1;
            const float reserved = lookup >= 0 ? lookup_rate(position) : 0.f;
            const float best = *std::max_element(logits, logits + choices);
            std::array<float, choices> weights;
            float total = 0.f;
            for (int i = 0; i < choices; ++i) {
                weights[i] = std::exp(logits[i] - best);
                total += weights[i];
            }
            float left = 1.f - reserved, bound = score;
            for (int child = 0; child < 4 && total > 0.f; ++child) {
                auto ranked = std::max_element(weights.begin(), weights.end());
                if (*ranked == 0.f)
                    break;
                const int slot = static_cast<int>(ranked - weights.begin());
                const float q = std::clamp(*ranked / total, 1.e-6f, 1.f - 1.e-6f);
                *ranked = 0.f;
                const bool joins = static_cast<int>(options[slot]) == lookup;
                const float cap = left + (joins ? reserved : 0.f);
                const float p =
                    std::min(cap, 1.f / (1.f + std::exp(-(.7f * std::log(q / (1.f - q)) + intercept[position]))));
                left = cap - (joins ? std::max(p, reserved) : p);
                bound = std::min(bound, score * p);
                if (bound > 0.f)
                    frontier.push({bound, order++, parent, position, slot});
            }
        };
        expand(0, 0, 0, 1.f);
        if (chain)
            frontier.push({lookup_rate(0), order++, 0, 0, -1});
        while (!frontier.empty() && tree.tokens.size() < static_cast<std::size_t>(input.rows)) {
            const auto node = frontier.top();
            frontier.pop();
            const bool lookup = node.slot < 0;
            const std::int64_t token =
                lookup ? input.lookup[node.position] : candidate_ids[(begin + node.position) * choices + node.slot];
            int row = 1;
            for (; row < static_cast<int>(tree.tokens.size()); ++row)
                if (tree.parents[row] == node.parent && tree.tokens[row] == token)
                    break;
            if (row == static_cast<int>(tree.tokens.size())) {
                tree.tokens.push_back(token);
                tree.parents.push_back(node.parent);
                tree.reach.push_back(node.score);
                on_lookup[row] =
                    on_lookup[node.parent] && node.position < chain && token == input.lookup[node.position];
            }
            const int next = node.position + 1;
            if (next >= input.depth)
                continue;
            if (!lookup)
                expand(row, next, node.slot, node.score);
            else if (next < chain)
                frontier.push({node.score * lookup_rate(next), order++, row, next, -1});
        }
    }
    return result;
}

void MlxDFlash2::prepare(const std::function<array(const array&)>& output_head, bool tree_batch) const {
    if (auto* preparation = MlxKernelPreparation::current())
        preparation->collect([&] {
            const auto& c = config();
            MlxDFlash2Context context;
            reset(context);
            append_context(context, zeros({1, c.block_size, c.hidden * int(c.target_layers.size())}, bfloat16), 0);
            auto proposal = propose(context, 0, zeros({1, c.block_size, c.hidden}, bfloat16), output_head);
            preparation->add(proposal.tokens);
            preparation->add(proposal.confidence);
            if (tree_batch) {
                if (c.block_size == 8 && c.window == 2048 && c.query_heads == 32 && c.kv_heads == 8 &&
                    c.head_dimension == 128 && metal_threadgroup_supported(1024, 4096) &&
                    !std::getenv("MLX_SDPA_BLOCKS")) {
                    const auto ring = zeros({1, c.kv_heads, 2048, 128}, bfloat16);
                    const std::vector<array> past(8, ring);
                    const auto kv = zeros({8, c.kv_heads, 8, 128}, bfloat16);
                    preparation->add(detail::dflash2_ring_attention(zeros({8, c.query_heads, 8, 128}, bfloat16), kv, kv,
                                                                    past, past, zeros({8}, int32)));
                }
                // One gate/up pair prepares both plain and gated draft kernels
                // for each matrix tile without allocating extra KV rings.
                for (int lanes : {3, 6, 8})
                    preparation->add(
                        impl_->layers.front()->ffn.swiglu(zeros({lanes, c.block_size, c.hidden}, bfloat16)));
                std::array<MlxDFlash2Context, 4> state;
                std::array<const MlxDFlash2Context*, 4> contexts;
                std::array<std::int32_t, 4> anchors{};
                std::array<MlxDFlash2TreeInput, 4> inputs;
                std::vector<ContextCommit> commits;
                const auto features = zeros({1, c.block_size, c.hidden * int(c.target_layers.size())}, bfloat16);
                const int depth = std::min(7, c.block_size - 1);
                for (std::size_t lane = 0; lane < state.size(); ++lane) {
                    reset(state[lane]);
                    contexts[lane] = &state[lane];
                    inputs[lane] = {depth, depth + 1, {}, {}};
                    commits.push_back({&state[lane], features, 0});
                }
                append_context_batch(commits);
                for (int lanes : {1, 2, 3, 4}) {
                    const auto batch = tree_proposals(std::span(contexts).first(lanes), std::span(anchors).first(lanes),
                                                      zeros({lanes, c.block_size, c.hidden}, bfloat16), output_head,
                                                      std::span(inputs).first(lanes));
                    preparation->add(batch.edges);
                }
            }
            for (const auto dtype : {float16, bfloat16, float32})
                preparation->add(sample_greedy(zeros({c.block_size, c.vocabulary}, dtype)));
        });
}

} // namespace tyloi::metal
