#pragma once

#include "engine/ops/ops.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace tyloi::models {

struct AttentionStep {
    ::tyloi::Tensor positions;
    ::tyloi::Tensor sequence_lengths;
    ::tyloi::Tensor cache_positions;
    std::int64_t cache_position = 0;
    std::int64_t planned_kv_length = 0;
    std::int64_t decode_attention_parts = 0;
    /** Optional key-validity mask covering the visible cache. */
    ::tyloi::Tensor attention_mask;
    // Positions are the contiguous tail ending at each length, which must be in [tokens, capacity].
    bool contiguous_tail = false;
    std::int64_t bidirectional_prefix = 0;
    // The caller generated write positions [cache_position, cache_position + tokens).
    bool sequential_kv = false;
    // A preceding projection pass has populated this complete visible window.
    std::int64_t complete_kv_length = 0;
    ops::AttentionWindow* window = nullptr;
};

struct AttentionRow {
    AttentionStep step;
    state::KvView cache;
};

// Keep the joined metadata for one forward or graph recording. The recorded
// copies still read the current row metadata on every graph replay.
class AttentionRowBatch {
    friend struct FullAttention;
    struct Metadata {
        Device device;
        std::vector<std::array<Tensor, 4>> sources;
        std::array<Tensor, 4> joined;
    };
    std::optional<AttentionRow> join_paged_decode_rows(std::span<const AttentionRow> rows, std::int64_t tokens);
    std::vector<Metadata> metadata_;
};

struct FullAttention {
    int layer = -1;
    bool sliding = false;
    bool value_equals_key = false;
    std::int64_t attention_heads = 0;
    std::int64_t kv_heads = 0;
    std::int64_t attention_head_dim = 0;
    std::int64_t attention_rotary_dim = 0;
    std::int64_t attention_window = 0;
    std::int64_t max_position_embeddings = 0;
    double attention_scale = 0.0;
    double rms_norm_eps = 1e-6;
    double norm_weight_offset = 1.0;
    bool official_bf16 = false;
    // NoPE GQA: skip rotary operations while keeping the KV cache normal.
    bool no_rope = false;
    tyloi::ops::RopeTable attention_rope;
    ::tyloi::Tensor attn_norm, q_norm, k_norm, v_norm;
    std::vector<::tyloi::Tensor> qkv;
    bool attention_output_gate = false;
    bool split_q_kv_projections = false;
    ::tyloi::Tensor q_projection, k_projection, v_projection, o;
    tyloi::state::KvQuantization kv_quantization;
    std::array<::tyloi::Tensor, 2> forward(const tyloi::Tensor& input, const AttentionStep& step,
                                           tyloi::state::KvView cache, const tyloi::ops::RopeTable& rope,
                                           tyloi::ops::Trace* trace = nullptr, bool history_only = false) const;
    std::array<Tensor, 2> forward_rows(const Tensor& input, std::span<const AttentionRow> rows,
                                       const ops::RopeTable& rope, AttentionRowBatch& batch,
                                       ops::Trace* trace = nullptr) const;
    /** Apply attention to packed [1, total, hidden] input with one cache per offset range. */
    std::array<Tensor, 2> forward_packed(const Tensor& input, std::span<const AttentionRow> rows,
                                         std::span<const std::int64_t> offsets, const ops::RopeTable& rope,
                                         AttentionRowBatch& batch, ops::Trace* trace = nullptr) const;

  private:
    struct Heads {
        Tensor residual, query, key, value, gate;
    };
    enum class Projection { all, query, kv };
    Heads project_heads(const Tensor& input, ops::Trace* trace, Projection selection = Projection::all) const;
    Tensor attend(const Heads& heads, const AttentionStep& step, state::KvView cache, const ops::RopeTable& rope,
                  ops::Trace* trace, bool history_only) const;
    Tensor project_output(const Tensor& values, const Tensor& gate, ops::Trace* trace) const;
};

} // namespace tyloi::models
