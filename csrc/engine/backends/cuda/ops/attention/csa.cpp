#include "engine/ops/csa.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/kernels/attention/deepseek_v41.h"
#include "engine/backends/cuda/kernels/attention/deepseek_v4.h"
#include "backend.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>
#include <stdexcept>

namespace tyloi::ops {
namespace {
using DenseTensor = tensor::DenseTensor;
struct WorkShared {
    tensor::DenseTensor compressed_kv, index_k, topk, candidate_blocks;
    std::int64_t compressed_length = 0, ratio = 0;
    tensor::Tensor* scratch = nullptr;
    std::size_t scratch_count = 0;
    tensor::DenseTensor keep(tensor::DenseTensor value) {
        if (scratch && scratch_count < 32)
            scratch[scratch_count++].dense() = value;
        return value;
    }
};
inline tensor::DenseTensor weighted_rms(const tensor::DenseTensor& input, const tensor::Tensor& weight,
                                        double epsilon) {
    const auto shape = input.sizes().vec();
    if (!(!shape.empty() && weight.numel() == shape.back()))
        throw std::runtime_error("DeepSeek-V4.1 weighted RMS geometry mismatch");
    return rms_norm_cuda(input.reshape({-1, shape.back()}).to(tensor::kFloat32), weight.dense(), epsilon)
        .reshape(shape)
        .to(tensor::kFloat16)
        .contiguous();
}

inline tensor::DenseTensor rotate_token_major_tail(tensor::DenseTensor input, const tensor::DenseTensor& positions,
                                                   const ::tyloi::ops::TailRopeTable& rope, bool inverse = false) {
    if (!(input.dim() == 3))
        throw std::runtime_error("DeepSeek-V4.1 RoPE input must be [B,T,D]");
    auto value = input.unsqueeze(1).contiguous();
    auto rotated = ::tyloi::ops::tail_rope(value, positions, rope, inverse);
    return rotated.dense().squeeze(1).contiguous();
}

inline tensor::DenseTensor empty_topk(std::int64_t batch, std::int64_t tokens, const tensor::Device& device) {
    return ::tyloi::cuda::empty({batch, tokens, 0}, tensor::TensorOptions().device(device).dtype(tensor::kInt32));
}

inline tensor::DenseTensor normalize_topk(tensor::DenseTensor selected, const tensor::DenseTensor& values,
                                          std::int64_t pool_length) {
    selected = selected.to(tensor::kInt64).contiguous();
    auto valid = (selected >= 0.0) & (selected < static_cast<double>(pool_length));
    valid = valid & ::tyloi::cuda::isneginf(values).logical_not();
    auto masked = ::tyloi::cuda::where(valid, selected, static_cast<double>(pool_length));
    auto ordered = std::get<0>(::tyloi::cuda::sort(masked, -1, false));
    return ::tyloi::cuda::where(ordered < static_cast<double>(pool_length), ordered, -1.0)
        .to(tensor::kInt32)
        .contiguous();
}

inline tensor::DenseTensor select_topk(const tensor::DenseTensor& scores, std::int64_t requested,
                                       std::int64_t pool_length,
                                       const std::optional<tensor::DenseTensor>& source_indices = std::nullopt) {
    const auto width = scores.size(-1);
    const auto count = std::min(requested, width);
    if (count <= 0) {
        return empty_topk(scores.size(0), scores.size(1), scores.device());
    }
    tensor::DenseTensor relative;
    tensor::DenseTensor values;
    if (count == width) {
        relative = ::tyloi::cuda::arange(width, scores.options().dtype(tensor::kInt64))
                       .reshape({1, 1, width})
                       .expand({scores.size(0), scores.size(1), width})
                       .contiguous();
        values = scores;
    } else if (count == 512 && scores.scalar_type() == tensor::kFloat16) {
        relative = dsv4_topk512_cuda(scores.contiguous()).to(tensor::kInt64).contiguous();
        values = scores.gather(-1, relative);
    } else {
        auto result = ::tyloi::cuda::topk(scores, count, -1, true, false);
        values = std::get<0>(result);
        relative = std::get<1>(result);
    }
    auto selected = source_indices ? source_indices->to(tensor::kInt64).gather(-1, relative) : relative;
    return normalize_topk(selected, values, pool_length);
}

inline tensor::DenseTensor candidate_blocks_from_scores(const tensor::DenseTensor& scores, std::int64_t ratio,
                                                        std::int64_t position, std::int64_t requested_blocks,
                                                        std::int64_t block_size) {
    const auto batch = scores.size(0);
    const auto tokens = scores.size(1);
    const auto width = scores.size(2);
    const auto blocks = (width + block_size - 1) / block_size;
    const auto padded = blocks * block_size;
    tensor::DenseTensor padded_scores = scores;
    if (padded != width) {
        padded_scores =
            ::tyloi::cuda::cat({scores, ::tyloi::cuda::full({batch, tokens, padded - width},
                                                            -std::numeric_limits<float>::infinity(), scores.options())},
                               -1);
    }
    auto block_scores = padded_scores.reshape({batch, tokens, blocks, block_size}).amax(-1);
    auto int_options = scores.options().dtype(tensor::kInt64);
    auto visible = (::tyloi::cuda::arange(position + 1, position + tokens + 1, int_options).reshape({1, tokens, 1}) /
                    static_cast<double>(ratio));
    auto last = ::tyloi::cuda::where(visible > 0.0, (visible - 1.0) / static_cast<double>(block_size), -1.0);
    auto block_ids = ::tyloi::cuda::arange(blocks, int_options).reshape({1, 1, blocks});
    block_scores = ::tyloi::cuda::where(block_ids == last, std::numeric_limits<float>::infinity(), block_scores);
    const auto count = std::min(requested_blocks, blocks);
    auto result = ::tyloi::cuda::topk(block_scores, count, -1, true, false);
    auto values = std::get<0>(result);
    auto selected = std::get<1>(result);
    return ::tyloi::cuda::where(::tyloi::cuda::isneginf(values).logical_not(), selected, -1.0)
        .to(tensor::kInt32)
        .contiguous();
}

} // namespace
struct Csa::Impl {
    using State = Csa::State;
    CsaConfig config;
    std::int64_t layer, ratio;
    tensor::Tensor query_a, query_b, key_value, output_a, output_b;
    tensor::Tensor compressor_key_value, compressor_gate, index_query, index_key, index_score;
    tensor::Tensor query_a_norm, key_value_norm, sinks, compressor_norm, index_key_norm;
    TailRopeTable rope;
    Impl(CsaWeights w, CsaConfig c)
        : config(c), layer(c.layer), ratio(c.ratio), query_a(std::move(w.query_a)), query_b(std::move(w.query_b)),
          key_value(std::move(w.key_value)), output_a(std::move(w.output_a)), output_b(std::move(w.output_b)),
          compressor_key_value(std::move(w.compressor_key_value)), compressor_gate(std::move(w.compressor_gate)),
          index_query(std::move(w.index_query)), index_key(std::move(w.index_key)),
          index_score(std::move(w.index_score)), query_a_norm(std::move(w.query_a_norm)),
          key_value_norm(std::move(w.key_value_norm)), sinks(std::move(w.sinks)),
          compressor_norm(std::move(w.compressor_norm)), index_key_norm(std::move(w.index_key_norm)),
          rope(tyloi::ops::tail_rope_table(c.maximum, c.rope_theta, c.ratio, tensor::Device(tensor::kCUDA, c.device),
                                           c.compress_rope_theta, c.rope_original, c.rope_factor, c.rope_beta_fast,
                                           c.rope_beta_slow)) {}
    bool kv_source() const noexcept { return config.kv_source; }
    bool index_source() const noexcept { return config.index_source; }
    tensor::DenseTensor output_projection(tensor::DenseTensor attention) const {
        return tyloi::ops::low_rank(attention, output_a, output_b, config.o_groups, true, false).dense();
    }

    std::optional<tensor::DenseTensor> update_compressed_source(State& layer_state, WorkShared& shared,
                                                                const tensor::DenseTensor& input,
                                                                std::int64_t position) {
        const auto batch = input.size(0);
        const auto tokens = input.size(1);
        tensor::DenseTensor projected_kv, projected_score;
        const auto direct = [&] {
            return weighted_rms(tyloi::ops::project(input, compressor_key_value).dense(), compressor_norm,
                                config.rms_eps);
        };
        const auto project = [&] {
            projected_kv = tyloi::ops::project(input, compressor_key_value).dense().to(tensor::kFloat32).contiguous();
            shared.keep(projected_kv);
            projected_score = tyloi::ops::project(input, compressor_gate).dense().to(tensor::kFloat32).contiguous();
            shared.keep(projected_score);
            if (layer_state.speculative_pending) {
                layer_state.speculative_projected_kv.dense() = projected_kv;
                layer_state.speculative_projected_score.dense() = projected_score;
            }
        };
        const auto pool = [&](int64_t complete, int64_t cutoff) {
            auto kv_groups = projected_kv.narrow(1, 0, cutoff).reshape({batch, complete, ratio, config.head_dim});
            auto score_groups = projected_score.narrow(1, 0, cutoff).reshape({batch, complete, ratio, config.head_dim});
            auto pooled = (kv_groups * ::tyloi::cuda::softmax(score_groups, 2)).sum(2);
            return weighted_rms(pooled.to(tensor::kFloat16), compressor_norm, config.rms_eps);
        };
        const auto save = [&](int64_t cutoff, int64_t remainder) {
            layer_state.partial_kv.dense().narrow(1, 0, remainder).copy_(projected_kv.narrow(1, cutoff, remainder));
            layer_state.partial_score.dense()
                .narrow(1, 0, remainder)
                .copy_(projected_score.narrow(1, cutoff, remainder));
        };
        const auto write = [&](int64_t token, int64_t slot) {
            layer_state.partial_kv.dense().narrow(1, slot, 1).copy_(projected_kv.narrow(1, token, 1));
            layer_state.partial_score.dense().narrow(1, slot, 1).copy_(projected_score.narrow(1, token, 1));
        };
        const auto partial_pool = [&] {
            auto pooled =
                (layer_state.partial_kv.dense() * ::tyloi::cuda::softmax(layer_state.partial_score.dense(), 1))
                    .sum(1, true);
            return weighted_rms(pooled.to(tensor::kFloat16), compressor_norm, config.rms_eps);
        };
        const auto concat = [](const auto& emitted) { return ::tyloi::cuda::cat(emitted, 1).contiguous(); };
        if (!(ratio > 0))
            throw std::runtime_error("invalid compression ratio");
        if (ratio == 1)
            return std::optional<tensor::DenseTensor>(direct());
        project();
        std::vector<tensor::DenseTensor> emitted;
        if (layer_state.partial_length == 0 && position % ratio == 0) {
            const auto complete = tokens / ratio, cutoff = complete * ratio;
            if (complete > 0)
                emitted.push_back(pool(complete, cutoff));
            const auto remainder = tokens - cutoff;
            if (remainder > 0)
                save(cutoff, remainder);
            layer_state.partial_length = remainder;
        } else {
            for (int64_t token = 0; token < tokens; ++token) {
                const auto slot = (position + token) % ratio;
                write(token, slot);
                if (slot + 1 == ratio)
                    emitted.push_back(partial_pool());
            }
            layer_state.partial_length = (position + tokens) % ratio;
        }
        if (emitted.empty())
            return std::optional<tensor::DenseTensor>{};
        return std::optional<tensor::DenseTensor>(emitted.size() == 1 ? std::move(emitted.front()) : concat(emitted));
    }

    void publish_compressed_source(State& layer_state, WorkShared& shared, const tensor::DenseTensor& input,
                                   std::int64_t position) {
        std::optional<tensor::DenseTensor> latent;
        if (layer_state.prefilled_global_end == position + input.size(1))
            layer_state.prefilled_global_end = -1;
        else
            latent = update_compressed_source(layer_state, shared, input, position);
        if (latent) {
            shared.keep(*latent);
            const auto count = latent->size(1);
            const auto begin = layer_state.compressed_length;
            if (!(begin + count <= layer_state.compressed_kv.size(1)))
                throw std::runtime_error("DeepSeek-V4.1 compressed cache capacity exceeded");
            auto group_positions = ::tyloi::cuda::arange(begin * ratio, (begin + count) * ratio, ratio,
                                                         latent->options().dtype(tensor::kInt64));
            auto index_values =
                weighted_rms(tyloi::ops::project(*latent, index_key).dense(), index_key_norm, config.rms_eps);
            shared.keep(index_values);
            index_values = rotate_token_major_tail(index_values, group_positions, rope);
            shared.keep(index_values);
            index_values = dsv4_fp4_sim_cuda(index_values.contiguous());
            shared.keep(index_values);
            auto compressed = rotate_token_major_tail(*latent, group_positions, rope);
            shared.keep(compressed);
            compressed = deepseek_v41_mxfp4_e4m3_scale_sim_cuda(compressed.contiguous());
            shared.keep(compressed);
            auto rows = ::tyloi::cuda::arange(begin, begin + count, latent->options().dtype(tensor::kInt64));
            layer_state.index_k.dense().index_copy_(1, rows, index_values);
            layer_state.compressed_kv.dense().index_copy_(1, rows, compressed);
            layer_state.compressed_length += count;
        }
        shared.compressed_kv = layer_state.compressed_kv.dense();
        shared.index_k = layer_state.index_k.dense();
        shared.compressed_length = layer_state.compressed_length;
        shared.ratio = ratio;
    }

    tensor::DenseTensor compute_topk(State& layer_state, WorkShared& shared, const tensor::DenseTensor& input,
                                     const tensor::DenseTensor& q_rank, const tensor::DenseTensor& positions,
                                     std::int64_t position) {
        const auto batch = input.size(0);
        const auto tokens = input.size(1);
        const auto pool_length = shared.compressed_length;
        tensor::DenseTensor candidates;
        // Restrict scoring only when the candidate budget excludes some KV.
        // An all-inclusive list adds scattered loads without reducing work.
        const bool restricted = pool_length > config.candidate_topk_blocks * config.candidate_block_size;
        const auto empty = [&] { return empty_topk(batch, tokens, input.device()); };
        const auto reuse = [&] {
            if (!shared.topk.defined())
                throw std::runtime_error("DeepSeek-V4.1 CSA2 consumer has no published index plan");
            return shared.topk;
        };
        const auto score = [&] {
            auto query = tyloi::ops::project(q_rank, index_query)
                             .dense()
                             .reshape({batch, tokens, config.index_n_heads, config.index_head_dim})
                             .transpose(1, 2)
                             .contiguous();
            auto rotated = ::tyloi::ops::tail_rope(query, positions, rope);
            query = rotated.dense().transpose(1, 2).contiguous();
            shared.keep(query);
            query = dsv4_fp4_sim_cuda(query.to(tensor::kFloat16).contiguous());
            shared.keep(query);
            auto weights = tyloi::ops::project(input, index_score)
                               .dense()
                               .reshape({batch, tokens, config.index_n_heads})
                               .to(tensor::kFloat16)
                               .contiguous();
            shared.keep(weights);
            auto keys = shared.index_k.narrow(1, 0, pool_length).contiguous();
            shared.keep(keys);
            if (layer > config.candidate_source_layer && restricted) {
                if (!shared.candidate_blocks.defined())
                    throw std::runtime_error("DeepSeek-V4.1 hierarchical indexer has no candidates");
                candidates =
                    csa_candidates(tensor::Tensor{shared.candidate_blocks}, config.candidate_block_size, pool_length)
                        .dense();
                shared.keep(candidates);
                return tyloi::ops::measure("deepseek_v41.indexer.candidate_scores", [&] {
                    return dsv4_indexer_candidate_scores_cuda(query, keys, weights, candidates, position, ratio);
                });
            }
            return tyloi::ops::measure("deepseek_v41.indexer.full_scores",
                                       [&] { return dsv4_indexer_scores_cuda(query, keys, weights, position, ratio); });
        };
        const auto candidates_stage = [&](tensor::DenseTensor scores) {
            if (restricted)
                shared.candidate_blocks = candidate_blocks_from_scores(
                    scores, ratio, position, config.candidate_topk_blocks, config.candidate_block_size);
        };
        const auto select_candidates = [&](tensor::DenseTensor scores) {
            if (!restricted)
                return select_topk(scores, config.index_topk, pool_length);
            if (!candidates.defined())
                throw std::runtime_error("DeepSeek-V4.1 candidate scores are unavailable");
            return select_topk(scores, config.index_topk, pool_length, candidates);
        };
        const auto select = [&](tensor::DenseTensor scores) {
            return select_topk(scores, config.index_topk, pool_length);
        };
        const auto publish = [&](tensor::DenseTensor topk) { shared.topk = std::move(topk); };
        if (ratio == 0)
            return empty();
        if (!index_source())
            return reuse();
        auto selected = empty();
        if (pool_length > 0) {
            auto scores = shared.keep(score());
            if (layer == config.candidate_source_layer)
                candidates_stage(scores);
            selected = layer > config.candidate_source_layer ? select_candidates(scores) : select(scores);
        }
        publish(selected);
        return selected;
    }

    tensor::DenseTensor attention_forward(State& layer_state, WorkShared& shared, const tensor::DenseTensor& input,
                                          const tensor::DenseTensor& positions, std::int64_t position,
                                          const MfqOptional<tensor::DenseTensor>& sequence_lengths,
                                          bool truncated_local = false) {
        auto& local_kv = layer_state.local_kv.dense();
        const auto batch = input.size(0);
        const auto tokens = input.size(1);
        const auto local_history = truncated_local ? 0 : std::min(position, config.sliding_window);
        const auto rank = [&] {
            return weighted_rms(tyloi::ops::project(input, query_a).dense(), query_a_norm, config.rms_eps);
        };
        const auto query_stage = [&](tensor::DenseTensor q_rank) {
            auto query = tyloi::ops::project(q_rank, query_b)
                             .dense()
                             .reshape({batch, tokens, config.n_heads, config.head_dim})
                             .transpose(1, 2)
                             .contiguous()
                             .to(tensor::kFloat32);
            auto rotated = ::tyloi::ops::tail_rope(query, positions, rope);
            query = rotated.dense();

            return query;
        };
        const auto local_stage = [&] {
            auto local = weighted_rms(tyloi::ops::project(input, key_value).dense(), key_value_norm, config.rms_eps)
                             .reshape({batch, tokens, config.head_dim});
            local = rotate_token_major_tail(local, positions, rope);
            local = deepseek_v41_mxfp8_e4m3_sim_cuda(local.contiguous());

            return local;
        };
        const auto publish = [&] { publish_compressed_source(layer_state, shared, input, position); };
        const auto validate = [&] {
            if (!(shared.compressed_kv.defined() && shared.index_k.defined() && shared.ratio == ratio))
                throw std::runtime_error("DeepSeek-V4.1 CSA2 consumer ran before its source layer");
        };
        const auto index_stage = [&](tensor::DenseTensor q_rank) {
            return compute_topk(layer_state, shared, input, q_rank, positions, position);
        };
        const auto cache_stage = [&](tensor::DenseTensor local) {
            tensor::DenseTensor local_for_attention;
            if (tokens == 1) {
                auto slot = ::tyloi::cuda::full({1}, position % config.sliding_window,
                                                positions.options().dtype(tensor::kInt64));
                local_kv.index_copy_(1, slot, local);
                local_for_attention = local_kv;
            } else {
                const auto history = local_history;
                std::vector<tensor::DenseTensor> local_parts;
                if (history > 0) {
                    auto slots =
                        ::tyloi::cuda::arange(position - history, position, positions.options().dtype(tensor::kInt64))
                            .remainder(static_cast<double>(config.sliding_window))
                            .to(tensor::kInt64)
                            .contiguous();
                    local_parts.push_back(local_kv.index_select(1, slots));
                }
                local_parts.push_back(local);
                local_for_attention =
                    local_parts.size() == 1 ? local_parts.front() : ::tyloi::cuda::cat(local_parts, 1).contiguous();
                const auto recent = std::min(tokens, config.sliding_window);
                auto recent_slots = ::tyloi::cuda::arange(position + tokens - recent, position + tokens,
                                                          positions.options().dtype(tensor::kInt64))
                                        .remainder(static_cast<double>(config.sliding_window))
                                        .to(tensor::kInt64)
                                        .contiguous();
                local_kv.index_copy_(1, recent_slots, local.narrow(1, tokens - recent, recent));
            }

            const auto pool_length = ratio > 0 ? shared.compressed_length : 0;
            auto cache =
                pool_length > 0
                    ? ::tyloi::cuda::cat({local_for_attention, shared.compressed_kv.narrow(1, 0, pool_length)}, 1)
                          .contiguous()
                    : local_for_attention.contiguous();
            return cache;
        };
        const auto plan_stage = [&](tensor::DenseTensor topk) {
            const auto pool_length = ratio > 0 ? shared.compressed_length : 0;
            std::vector<tensor::DenseTensor> plan;
            if (tokens == 1) {
                auto lengths =
                    sequence_lengths.has_value()
                        ? sequence_lengths.value().to(input.device(), tensor::kInt64).contiguous()
                        : ::tyloi::cuda::full({batch}, position + 1, positions.options().dtype(tensor::kInt64));
                plan = dsv4_build_decode_plan_cuda(topk, lengths, pool_length, ratio > 0 ? ratio : 1,
                                                   config.sliding_window);
            } else {
                if (sequence_lengths.has_value())
                    throw std::runtime_error("DeepSeek-V4.1 chunked prefill does not accept per-row lengths");
                const auto history = local_history;
                plan = dsv4_build_prefill_plan_cuda(topk, position, history, pool_length, ratio > 0 ? ratio : 1,
                                                    config.sliding_window);
            }
            return plan;
        };
        const auto attend = [&](tensor::DenseTensor query, tensor::DenseTensor cache, const auto& plan) {
            return tyloi::ops::sparse_attention(query, cache, plan.at(0), plan.at(1), sinks,
                                                1.0 / std::sqrt(static_cast<double>(config.head_dim)))
                .dense();
        };
        const auto inverse = [&](tensor::DenseTensor attended) {
            auto value = attended.transpose(1, 2).contiguous();
            auto rotated = ::tyloi::ops::tail_rope(value, positions, rope, true);
            return rotated.dense().transpose(1, 2).contiguous();
        };
        const auto commit = [&] { layer_state.position += tokens; };
        const auto output = [&](tensor::DenseTensor attended) { return output_projection(attended); };
        auto q_rank = shared.keep(rank());
        auto q = shared.keep(query_stage(q_rank));
        auto kv = shared.keep(local_stage());
        if (kv_source())
            publish();
        else if (ratio > 0)
            validate();
        auto topk = shared.keep(index_stage(q_rank));
        auto values = shared.keep(cache_stage(std::move(kv)));
        auto indices = plan_stage(std::move(topk));
        for (const auto& value : indices)
            shared.keep(value);
        auto attended = shared.keep(attend(std::move(q), std::move(values), indices));
        auto hidden = shared.keep(inverse(std::move(attended)));
        commit();
        return shared.keep(output(std::move(hidden)));
    }

    /** Reset this layer's caches, reusing compatible backing storage. */
    void reset(State& layer_state, std::int64_t batch) {
        MfqCudaGuard guard(config.device);
        const tensor::Device device(tensor::kCUDA, config.device);
        const auto reset_tensor = [&](tensor::Tensor& value, std::int64_t length, std::int64_t width,
                                      tensor::ScalarType dtype, double fill) {
            const bool matches = value.defined() && value.dim() == 3 && value.size(0) == batch &&
                                 value.size(1) == length && value.size(2) == width && value.scalar_type() == dtype &&
                                 value.device() == device && value.representation<tensor::DenseTensor>() != nullptr &&
                                 value.is_contiguous();
            if (!matches)
                value = tyloi::ops::empty({batch, length, width}, tensor::TensorOptions().device(device).dtype(dtype));
            tyloi::ops::fill(value, fill);
        };
        reset_tensor(layer_state.local_kv, config.sliding_window, config.head_dim, tensor::kFloat16, 0);
        if (kv_source()) {
            const auto capacity = std::max<std::int64_t>(1, config.maximum / ratio);
            reset_tensor(layer_state.compressed_kv, capacity, config.head_dim, tensor::kFloat16, 0);
            reset_tensor(layer_state.index_k, capacity, config.index_head_dim, tensor::kFloat16, 0);
            if (ratio > 1) {
                reset_tensor(layer_state.partial_kv, ratio, config.head_dim, tensor::kFloat32, 0);
                reset_tensor(layer_state.partial_score, ratio, config.head_dim, tensor::kFloat32,
                             -std::numeric_limits<float>::infinity());
            } else {
                layer_state.partial_kv = {};
                layer_state.partial_score = {};
            }
        } else {
            layer_state.compressed_kv = {};
            layer_state.index_k = {};
            layer_state.partial_kv = {};
            layer_state.partial_score = {};
        }
        layer_state.position = 0;
        layer_state.compressed_length = 0;
        layer_state.partial_length = 0;
        layer_state.speculative_local_slots = {};
        layer_state.speculative_slot_ids = {};
        layer_state.speculative_partial_kv = {};
        layer_state.speculative_partial_score = {};
        layer_state.speculative_projected_kv = {};
        layer_state.speculative_projected_score = {};
        layer_state.speculative_position = -1;
        layer_state.speculative_pending = false;
        layer_state.prefilled_global_end = -1;
        layer_state.replay_local_window = false;
        layer_state.failed.clear();
    }

    /** Save the mutable cache state before a speculative window. */
    void begin_speculative(State& layer_state, std::int64_t draft_tokens) {
        if (!(!layer_state.speculative_pending && draft_tokens > 0 && draft_tokens <= config.sliding_window &&
              layer_state.local_kv.defined()))
            throw std::runtime_error("invalid DeepSeek-V4.1 speculative checkpoint");
        layer_state.speculative_slot_ids = tensor::Tensor{tensor::DenseTensor{}};
        layer_state.speculative_local_slots = tensor::Tensor{tensor::DenseTensor{}};
        layer_state.speculative_partial_kv = tensor::Tensor{tensor::DenseTensor{}};
        layer_state.speculative_partial_score = tensor::Tensor{tensor::DenseTensor{}};
        layer_state.speculative_position = layer_state.position;
        layer_state.speculative_compressed_length = layer_state.compressed_length;
        layer_state.speculative_partial_length = layer_state.partial_length;
        layer_state.speculative_slot_ids.dense() =
            ::tyloi::cuda::arange(layer_state.position, layer_state.position + draft_tokens,
                                  layer_state.local_kv.options().dtype(tensor::kInt64))
                .remainder(static_cast<double>(config.sliding_window))
                .to(tensor::kInt64)
                .contiguous();
        layer_state.speculative_local_slots.dense() =
            layer_state.local_kv.dense().index_select(1, layer_state.speculative_slot_ids.dense()).clone();
        if (layer_state.partial_kv.defined()) {
            layer_state.speculative_partial_kv.dense() = layer_state.partial_kv.dense().clone();
            layer_state.speculative_partial_score.dense() = layer_state.partial_score.dense().clone();
        }
        layer_state.speculative_pending = true;
    }

    /** Release the speculative checkpoint after a successful commit. */
    void commit_speculative(State& layer_state) {
        layer_state.speculative_pending = false;
        layer_state.speculative_local_slots = {};
        layer_state.speculative_slot_ids = {};
        layer_state.speculative_partial_kv = {};
        layer_state.speculative_partial_score = {};
        layer_state.speculative_projected_kv = {};
        layer_state.speculative_projected_score = {};
        layer_state.speculative_position = -1;
    }

    /** Restore rejected cache writes while retaining the accepted prefix. */
    void rollback_speculative(State& layer_state, std::int64_t position) {
        if (!(layer_state.speculative_pending && position >= layer_state.speculative_position &&
              position <= layer_state.position && layer_state.speculative_local_slots.defined() &&
              layer_state.speculative_slot_ids.defined()))
            throw std::runtime_error("DeepSeek-V4.1 speculative checkpoint is unavailable");
        const auto kept = position - layer_state.speculative_position;
        if (!(kept <= layer_state.speculative_slot_ids.numel()))
            throw std::runtime_error("DeepSeek-V4.1 retained prefix is out of range");
        const auto rejected = layer_state.speculative_slot_ids.numel() - kept;
        if (rejected)
            layer_state.local_kv.dense().index_copy_(
                1, layer_state.speculative_slot_ids.dense().narrow(0, kept, rejected),
                layer_state.speculative_local_slots.dense().narrow(1, kept, rejected));
        if (layer_state.speculative_partial_kv.defined()) {
            layer_state.partial_kv.dense().copy_(layer_state.speculative_partial_kv.dense());
            layer_state.partial_score.dense().copy_(layer_state.speculative_partial_score.dense());
        }
        layer_state.position = position;
        layer_state.compressed_length = layer_state.speculative_compressed_length;
        layer_state.partial_length = layer_state.speculative_partial_length;
        if (kept && kv_source()) {
            const auto total = layer_state.speculative_partial_length + kept;
            layer_state.compressed_length += total / ratio;
            layer_state.partial_length = total % ratio;
            // Complete compressed rows already contain the accepted prefix.
            // Rebuild only its unfinished group from the saved projections;
            // this needs no attention, projection or expert recomputation.
            for (int64_t slot = 0; slot < layer_state.partial_length; ++slot) {
                const auto source = total - layer_state.partial_length + slot - layer_state.speculative_partial_length;
                if (source < 0)
                    continue; // The original partial group was restored above.
                if (!(layer_state.speculative_projected_kv.defined() &&
                      layer_state.speculative_projected_score.defined()))
                    throw std::runtime_error("DeepSeek-V4.1 retained compressor projections are unavailable");
                layer_state.partial_kv.dense()
                    .narrow(1, slot, 1)
                    .copy_(layer_state.speculative_projected_kv.dense().narrow(1, source, 1));
                layer_state.partial_score.dense()
                    .narrow(1, slot, 1)
                    .copy_(layer_state.speculative_projected_score.dense().narrow(1, source, 1));
            }
        }
        commit_speculative(layer_state);
    }
};
} // namespace tyloi::ops

namespace tyloi::ops {
namespace {
std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("DeepSeek-V4.1 allocation planning overflow");
    return a * b;
}
std::size_t add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::overflow_error("DeepSeek-V4.1 allocation planning overflow");
    return a + b;
}
tensor::DenseTensor view(const tensor::Tensor& value) {
    if (value.defined() && !value.representation<tensor::DenseTensor>())
        throw std::invalid_argument("DeepSeek-V4.1 attention tensor must be dense");
    return value.representation<tensor::DenseTensor>() ? value.dense() : tensor::DenseTensor{};
}
struct SharedBridge {
    WorkShared value;
    tensor::Tensor compressed{tensor::DenseTensor{}}, index{tensor::DenseTensor{}}, topk{tensor::DenseTensor{}},
        candidates{tensor::DenseTensor{}};
    explicit SharedBridge(const Csa::Shared& shared) {
        value.compressed_kv = view(shared.compressed_kv);
        value.index_k = view(shared.index_k);
        value.topk = view(shared.topk);
        value.candidate_blocks = view(shared.candidate_blocks);
        value.compressed_length = shared.compressed_length;
        value.ratio = shared.ratio;
        compressed.dense() = value.compressed_kv;
        index.dense() = value.index_k;
        topk.dense() = value.topk;
        candidates.dense() = value.candidate_blocks;
    }
    void publish(Csa::Shared& shared) {
        compressed.dense() = value.compressed_kv;
        index.dense() = value.index_k;
        topk.dense() = value.topk;
        candidates.dense() = value.candidate_blocks;
        shared.compressed_kv = compressed;
        shared.index_k = index;
        shared.topk = topk;
        shared.candidate_blocks = candidates;
        shared.compressed_length = value.compressed_length;
        shared.ratio = value.ratio;
    }
};
} // namespace
tensor::Tensor csa_candidates(const tensor::Tensor& value, std::int64_t block_size, std::int64_t pool_length) {
    const auto& blocks = value.dense();
    const auto count = blocks.size(-1);
    auto block64 = blocks.to(tensor::kInt64);
    auto within =
        ::tyloi::cuda::arange(block_size, blocks.options().dtype(tensor::kInt64)).reshape({1, 1, 1, block_size});
    auto expanded = (block64.unsqueeze(-1) * static_cast<double>(block_size) + within)
                        .reshape({blocks.size(0), blocks.size(1), count * block_size});
    auto valid = (expanded >= 0.0) & (expanded < static_cast<double>(pool_length));
    return ::tyloi::cuda::where(valid, expanded, -1.0).to(tensor::kInt64).contiguous();
}

Csa::State::State(const State& other)
    : local_kv(other.local_kv), compressed_kv(other.compressed_kv), index_k(other.index_k),
      partial_kv(other.partial_kv), partial_score(other.partial_score),
      speculative_local_slots(other.speculative_local_slots), speculative_slot_ids(other.speculative_slot_ids),
      speculative_partial_kv(other.speculative_partial_kv), speculative_partial_score(other.speculative_partial_score),
      speculative_projected_kv(other.speculative_projected_kv),
      speculative_projected_score(other.speculative_projected_score), position(other.position),
      compressed_length(other.compressed_length), partial_length(other.partial_length),
      speculative_position(other.speculative_position),
      speculative_compressed_length(other.speculative_compressed_length),
      speculative_partial_length(other.speculative_partial_length), prefilled_global_end(other.prefilled_global_end),
      speculative_pending(other.speculative_pending), replay_local_window(other.replay_local_window) {}
Csa::State& Csa::State::operator=(const State& other) {
    if (this != &other) {
        State copy(other);
        *this = std::move(copy);
    }
    return *this;
}
Csa::Csa(CsaWeights weights, CsaConfig config) : impl_(std::make_unique<Impl>(std::move(weights), config)) {}
Csa::~Csa() = default;
Csa::Csa(Csa&&) noexcept = default;
Csa& Csa::operator=(Csa&&) noexcept = default;
void Csa::reset(State& state, std::int64_t batch) const { impl_->reset(state, batch); }
void Csa::begin_speculative(State& state, std::int64_t tokens) const {
    const MfqCudaGuard guard(impl_->config.device);
    impl_->begin_speculative(state, tokens);
}
void Csa::commit_speculative(State& state) const { impl_->commit_speculative(state); }
void Csa::rollback_speculative(State& state, std::int64_t position) const {
    const MfqCudaGuard guard(impl_->config.device);
    impl_->rollback_speculative(state, position);
}
std::size_t Csa::reset_growth(const State& state, std::int64_t batch) const {
    if (batch <= 0)
        throw std::invalid_argument("DeepSeek-V4.1 reset batch must be positive");
    const auto& c = impl_->config;
    const tensor::Device device(tensor::kCUDA, c.device);
    std::size_t bytes = 0;
    const auto plan = [&](const tensor::Tensor& tensor, std::int64_t length, std::int64_t width,
                          tensor::ScalarType type, std::size_t element) {
        const bool same = tensor.defined() && tensor.representation<tensor::DenseTensor>() &&
                          tensor.dense().is_contiguous() && tensor.device() == device && tensor.scalar_type() == type &&
                          tensor.dim() == 3 && tensor.size(0) == batch && tensor.size(1) == length &&
                          tensor.size(2) == width;
        if (!same)
            bytes = add(bytes, multiply(multiply(multiply(std::size_t(batch), std::size_t(length)), std::size_t(width)),
                                        element));
    };
    plan(state.local_kv, c.sliding_window, c.head_dim, tensor::kFloat16, 2);
    if (c.kv_source) {
        const auto capacity = std::max<std::int64_t>(1, c.maximum / c.ratio);
        plan(state.compressed_kv, capacity, c.head_dim, tensor::kFloat16, 2);
        plan(state.index_k, capacity, c.index_head_dim, tensor::kFloat16, 2);
        if (c.ratio > 1) {
            plan(state.partial_kv, c.ratio, c.head_dim, tensor::kFloat32, 4);
            plan(state.partial_score, c.ratio, c.head_dim, tensor::kFloat32, 4);
        }
    }
    return bytes;
}
std::size_t Csa::suffix_growth(const State& state, std::int64_t batch, std::int64_t tokens) const {
    const auto& c = impl_->config;
    if (batch <= 0 || tokens <= 0 || tokens > c.sliding_window || state.speculative_pending ||
        !state.local_kv.defined())
        throw std::invalid_argument("DeepSeek-V4.1 invalid speculative checkpoint");
    const auto rows = multiply(std::size_t(batch), std::size_t(tokens));
    auto bytes = add(multiply(multiply(std::size_t(tokens), sizeof(std::int64_t)), 3),
                     multiply(multiply(rows, std::size_t(c.head_dim)), 4));
    if (state.partial_kv.defined())
        bytes = add(bytes,
                    multiply(multiply(multiply(std::size_t(batch), std::size_t(c.ratio)), std::size_t(c.head_dim)), 8));
    return bytes;
}
std::size_t Csa::growth(const State&, std::int64_t batch, std::int64_t tokens, bool speculative) const {
    if (batch <= 0 || tokens <= 0)
        throw std::invalid_argument("DeepSeek-V4.1 invalid forward allocation window");
    const auto& c = impl_->config;
    return speculative && c.kv_source && c.ratio > 1
               ? multiply(multiply(multiply(std::size_t(batch), std::size_t(tokens)), std::size_t(c.head_dim)), 8)
               : 0;
}
std::vector<tensor::Tensor> Csa::storage(const State& state) const {
    std::vector<tensor::Tensor> result;
    const auto append = [&](const tensor::Tensor& value) {
        if (value.defined())
            result.emplace_back(value.dense());
    };
    append(state.local_kv);
    append(state.compressed_kv);
    append(state.index_k);
    append(state.partial_kv);
    append(state.partial_score);
    append(state.speculative_local_slots);
    append(state.speculative_slot_ids);
    append(state.speculative_partial_kv);
    append(state.speculative_partial_score);
    append(state.speculative_projected_kv);
    append(state.speculative_projected_score);
    for (const auto& value : state.failed)
        append(value);
    return result;
}
void Csa::publish_compressed(State& state, Shared& shared, const tensor::Tensor& input, std::int64_t position) const {
    const MfqCudaGuard guard(impl_->config.device);
    SharedBridge bridge(shared);
    const auto base = state.failed.size();
    state.failed.reserve(base + 37);
    state.failed.emplace_back(input.dense());
    state.failed.push_back(bridge.compressed);
    state.failed.push_back(bridge.index);
    state.failed.push_back(bridge.topk);
    state.failed.push_back(bridge.candidates);
    const auto scratch_start = state.failed.size();
    for (int i = 0; i < 32; ++i)
        state.failed.emplace_back(tensor::DenseTensor{});
    bridge.value.scratch = state.failed.data() + scratch_start;
    if (state.speculative_pending) {
        state.speculative_projected_kv = tensor::Tensor{tensor::DenseTensor{}};
        state.speculative_projected_score = tensor::Tensor{tensor::DenseTensor{}};
    }
    try {
        impl_->publish_compressed_source(state, bridge.value, input.dense(), position);
    } catch (...) {
        bridge.publish(shared);
        throw;
    }
    bridge.publish(shared);
    state.failed.resize(base);
}
tensor::Tensor Csa::forward(State& state, Shared& shared, const tensor::Tensor& input, const tensor::Tensor& positions,
                            std::int64_t position, const tensor::Tensor& sequence_lengths, bool truncated_local) const {
    const MfqCudaGuard guard(impl_->config.device);
    tensor::Tensor result{tensor::DenseTensor{}};
    SharedBridge bridge(shared);
    const auto base = state.failed.size();
    state.failed.reserve(base + 40);
    state.failed.emplace_back(input.dense());
    state.failed.emplace_back(positions.dense());
    if (sequence_lengths.defined())
        state.failed.emplace_back(sequence_lengths.dense());
    state.failed.push_back(result);
    state.failed.push_back(bridge.compressed);
    state.failed.push_back(bridge.index);
    state.failed.push_back(bridge.topk);
    state.failed.push_back(bridge.candidates);
    const auto scratch_start = state.failed.size();
    for (int i = 0; i < 32; ++i)
        state.failed.emplace_back(tensor::DenseTensor{});
    bridge.value.scratch = state.failed.data() + scratch_start;
    if (state.speculative_pending) {
        state.speculative_projected_kv = tensor::Tensor{tensor::DenseTensor{}};
        state.speculative_projected_score = tensor::Tensor{tensor::DenseTensor{}};
    }
    try {
        const auto lengths =
            sequence_lengths.defined() ? MfqOptional<tensor::DenseTensor>(sequence_lengths.dense()) : mfq_nullopt;
        result.dense() = impl_->attention_forward(state, bridge.value, input.dense(), positions.dense(), position,
                                                  lengths, truncated_local);
    } catch (...) {
        bridge.publish(shared);
        throw;
    }
    bridge.publish(shared);
    state.failed.resize(base);
    return result;
}
} // namespace tyloi::ops
