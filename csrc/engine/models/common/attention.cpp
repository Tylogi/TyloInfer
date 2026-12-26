#include "engine/models/common/attention.h"
#include "engine/config.h"
#include "engine/ops/ops.h"
#include <algorithm>
#include <cstdio>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::models {

namespace {
struct Profile {
    Device device;
    ops::Trace* trace;
    std::int64_t batch, tokens;

    template <class Operation> decltype(auto) measure(const char* name, Operation&& operation) const {
        return ops::measure(name, device, std::forward<Operation>(operation));
    }
    void stage(const char* name, const Tensor& value, int token_axis = 1) const {
        if (!trace || !value)
            return;
        auto ordered = token_axis == 1 ? value : ops::contiguous(ops::transpose(value, 1, token_axis));
        auto shaped = ops::reshape(ordered, {batch, tokens, -1});
        trace->emplace_back(name, ops::clone(ops::contiguous(ops::cast(shaped, kFloat32))));
    }
};

bool batch_attention_projections(const ops::Trace* trace) {
    const auto* option = engine::environment_value("TYLOINFER_BATCH_ATTENTION_PROJECTIONS");
    return !trace && (!option || option[0] != '0');
}

bool valid_cache_positions(const Tensor& positions, std::int64_t batch, std::int64_t tokens) {
    return (positions.dim() == 1 && positions.size(0) == tokens) ||
           (positions.dim() == 2 && positions.size(0) == batch && positions.size(1) == tokens);
}
} // namespace

std::optional<AttentionRow> AttentionRowBatch::join_paged_decode_rows(std::span<const AttentionRow> rows,
                                                                      std::int64_t tokens) {
    if (rows.empty() || tokens <= 0)
        return std::nullopt;
    const auto& first = rows.front().cache;
    if (!first.paged() || first.ring || first.dtype != kFloat16 || !state::kv_bits_valid(first.quantization.bits) ||
        !first.defined() || (!first.page_table.is_cuda() && !first.page_table.is_metal()) ||
        first.pages_per_chunk <= 0 || first.heads <= 0 || first.head_dim <= 0 ||
        (first.quantization.enabled() && first.head_dim > 1024))
        return std::nullopt;
    const auto device = first.page_table.device();
    const auto pointer_table = [&](const Tensor& table) {
        return table && table.device() == device && table.scalar_type() == kInt64 && table.is_contiguous() &&
               table.numel() > 0;
    };
    if (device.is_cuda() && (!pointer_table(first.key_chunk_ptrs) || !pointer_table(first.value_chunk_ptrs) ||
                             first.key_chunk_ptrs.numel() != first.value_chunk_ptrs.numel()))
        return std::nullopt;
    const auto same_pool = [&](const state::KvView& cache) {
        return device.is_metal() ? cache.physical_key.same_view(first.physical_key) &&
                                       cache.physical_value.same_view(first.physical_value)
                                 : cache.key_chunk_ptrs.same_view(first.key_chunk_ptrs) &&
                                       cache.value_chunk_ptrs.same_view(first.value_chunk_ptrs);
    };
    const auto on_device = [&](const Tensor& input, std::int64_t count) {
        return input && input.device() == device && valid_cache_positions(input, 1, count);
    };
    AttentionStep step;
    for (const auto& row : rows) {
        const auto& [lane, cache] = row;
        if (!cache.paged() || cache.ring || cache.batch != 1 || cache.dtype != first.dtype ||
            cache.quantization != first.quantization || cache.page_size != first.page_size ||
            cache.pages_per_chunk != first.pages_per_chunk || cache.heads != first.heads ||
            cache.head_dim != first.head_dim || !same_pool(cache) || !cache.page_table ||
            cache.page_table.device() != device || cache.page_table.scalar_type() != kInt32 ||
            cache.page_table.dim() != 2 || cache.page_table.size(0) != 1 ||
            cache.page_table.size(1) != first.page_table.size(1) || lane.cache_position <= 0 || lane.attention_mask ||
            lane.bidirectional_prefix || !on_device(lane.positions, tokens) || !on_device(lane.sequence_lengths, 1) ||
            lane.sequence_lengths.scalar_type() != kInt64 ||
            (lane.cache_positions && !on_device(lane.cache_positions, tokens)))
            return std::nullopt;
        step.cache_position = std::max(step.cache_position, lane.cache_position);
        step.planned_kv_length = std::max(step.planned_kv_length, lane.planned_kv_length);
        step.decode_attention_parts = std::max(step.decode_attention_parts, lane.decode_attention_parts);
    }
    const auto sources = [](const AttentionRow& row) {
        const auto& step = row.step;
        return std::array{step.positions, step.cache_positions ? step.cache_positions : step.positions,
                          step.sequence_lengths, row.cache.page_table};
    };
    auto entry = std::find_if(metadata_.begin(), metadata_.end(),
                              [&](const auto& metadata) { return metadata.device == device; });
    if (entry == metadata_.end()) {
        metadata_.push_back({device, {}, {}});
        entry = std::prev(metadata_.end());
    }
    const bool matches =
        entry->sources.size() == rows.size() &&
        std::equal(rows.begin(), rows.end(), entry->sources.begin(), [&](const auto& row, const auto& cached) {
            const auto current = sources(row);
            return std::equal(current.begin(), current.end(), cached.begin(),
                              [](const auto& a, const auto& b) { return a.same_view(b); });
        });
    if (!matches) {
        std::vector<Tensor> positions, write_positions, lengths, page_tables;
        std::vector<std::array<Tensor, 4>> source_views;
        positions.reserve(rows.size());
        write_positions.reserve(rows.size());
        lengths.reserve(rows.size());
        page_tables.reserve(rows.size());
        source_views.reserve(rows.size());
        for (const auto& row : rows) {
            auto source = sources(row);
            positions.push_back(ops::reshape(source[0], {1, tokens}));
            write_positions.push_back(ops::reshape(source[1], {1, tokens}));
            lengths.push_back(ops::reshape(source[2], {1}));
            page_tables.push_back(source[3]);
            source_views.push_back(std::move(source));
        }
        entry->joined = {ops::cat(positions, 0), ops::cat(write_positions, 0), ops::cat(lengths, 0),
                         ops::cat(page_tables, 0)};
        entry->sources = std::move(source_views);
    } else if (const auto* trace = engine::environment_value("TYLOINFER_TRACE_KERNEL_DISPATCH");
               trace && trace[0] == '1') {
        static thread_local bool reported = false;
        if (!reported) {
            reported = true;
            std::fprintf(stderr, "native_paged_batch_metadata reused=1 rows=%zu\n", rows.size());
        }
    }
    step.positions = entry->joined[0];
    step.cache_positions = entry->joined[1];
    step.sequence_lengths = entry->joined[2];
    auto cache = first;
    cache.batch = static_cast<std::int64_t>(rows.size());
    cache.page_table = entry->joined[3];
    return AttentionRow{std::move(step), std::move(cache)};
}

FullAttention::Heads FullAttention::project_heads(const Tensor& input, ops::Trace* trace, Projection selection) const {
    const auto B = input.size(0), T = input.size(1);

    const Profile profile{input.device(), attention_output_gate ? trace : nullptr, B, T};
    const auto measure = [&](const char* name, auto&& action) {
        return profile.measure(name, std::forward<decltype(action)>(action));
    };
    ::tyloi::Tensor x;
    if (official_bf16 && input.scalar_type() != tyloi::ScalarType::bfloat16) {
        auto converted = tyloi::ops::cast(input, tyloi::ScalarType::bfloat16);
        x = tyloi::ops::contiguous(converted);
    } else {
        x = tyloi::ops::copy(input, input.device());
    }
    auto residual = x;
    const std::int64_t nh = attention_heads, nkh = kv_heads, hd = attention_head_dim;
    auto parts = measure("full.qkv", [&]() {
        std::array<Tensor, 3> separate;
        std::span<const Tensor> projections = qkv;
        if (split_q_kv_projections) {
            separate = {q_projection, k_projection, v_projection};
            projections = std::span<const Tensor>(separate).first(value_equals_key ? 2 : 3);
        }
        if (selection == Projection::query)
            projections = projections.first(1);
        else if (selection == Projection::kv)
            projections = projections.subspan(1);
        if (!official_bf16 && trace == nullptr) {
            tyloi::Tensor normalized;
            auto fused =
                tyloi::ops::project_group_rms(x, attn_norm, projections, rms_norm_eps, norm_weight_offset, normalized);
            if (!fused.empty())
                return fused;
        }
        auto xn = measure("full.attn_norm", [&]() {
            return tyloi::ops::rms_norm(x, attn_norm, rms_norm_eps, norm_weight_offset,
                                        official_bf16 ? tyloi::ScalarType::bfloat16 : tyloi::ScalarType::float32);
        });
        profile.stage("qwen.attn_norm", xn);
        if (!split_q_kv_projections)
            return tyloi::ops::project_group(xn, projections);
        std::vector<::tyloi::Tensor> result;
        result.reserve(projections.size());
        for (const auto& projection : projections)
            result.push_back(tyloi::ops::project(xn, projection));
        return result;
    });
    const auto expected =
        selection == Projection::query ? 1u : (value_equals_key ? 2u : 3u) - (selection == Projection::kv ? 1u : 0u);
    if (parts.size() != expected)
        throw std::runtime_error("attention projection group has the wrong output count");
    Tensor q_full, k_full, v_full;
    if (selection != Projection::kv)
        q_full = parts[0];
    if (selection != Projection::query) {
        const auto first = selection == Projection::kv ? 0 : 1;
        k_full = parts[first];
        v_full = value_equals_key ? k_full : parts[first + 1];
    }
    profile.stage("qwen.q_projection", q_full);
    profile.stage("qwen.k_projection", k_full);
    profile.stage("qwen.v_projection", v_full);
    if (official_bf16) {
        for (auto* tensor : {&q_full, &k_full, &v_full})
            if (*tensor)
                *tensor = ops::contiguous(ops::cast(*tensor, kBFloat16));
    }
    ::tyloi::Tensor q_raw, q_gate;
    measure("full.qkv_view", [&]() {
        if (!q_full)
            return Tensor{};
        if (attention_output_gate) {
            auto qp = tyloi::ops::reshape(q_full, std::array{B, T, nh, hd * 2});
            auto chunks = tyloi::ops::chunk(qp, 2, -1);
            q_raw = chunks[0];
            q_gate = chunks[1];
        } else {
            q_raw = tyloi::ops::reshape(q_full, std::array{B, T, nh, hd});
        }
        return q_raw;
    });
    auto q = measure("full.q_view", [&]() {
        if (!q_raw)
            return Tensor{};
        return tyloi::ops::transpose(q_raw, 1, 2);
    });
    auto k = measure("full.k_view", [&]() {
        if (!k_full)
            return Tensor{};
        auto shaped = tyloi::ops::reshape(k_full, std::array{B, T, nkh, hd});
        return tyloi::ops::transpose(shaped, 1, 2);
    });
    auto v = measure("full.v_view", [&]() {
        if (!v_full)
            return Tensor{};
        auto shaped = tyloi::ops::reshape(v_full, std::array{B, T, nkh, hd});
        return tyloi::ops::transpose(shaped, 1, 2);
    });
    return {std::move(residual), std::move(q), std::move(k), std::move(v), std::move(q_gate)};
}

Tensor FullAttention::attend(const Heads& heads, const AttentionStep& step, state::KvView cache,
                             const ops::RopeTable& rope, ops::Trace* trace, bool history_only) const {
    if (!step.positions)
        throw std::runtime_error("attention positions are missing");
    const auto& pos = step.positions;
    const auto cache_pos = step.cache_position;
    const auto& active = heads.query ? heads.query : heads.key;
    const auto B = active.size(0), T = active.size(2);
    const auto nh = attention_heads, hd = attention_head_dim;
    auto q = heads.query, k = heads.key, v = heads.value;

    const Profile profile{active.device(), attention_output_gate ? trace : nullptr, B, T};
    const auto measure = [&](const char* name, auto&& action) {
        return profile.measure(name, std::forward<decltype(action)>(action));
    };
    const std::int64_t attn_width = nh * hd;
    const auto& active_rope = attention_rope.cos && attention_rope.cos.defined() ? attention_rope : rope;
    const bool apply_rotary = !no_rope;
    auto positions_cast =
        tyloi::ops::cast(step.cache_positions ? step.cache_positions : pos, tyloi::ScalarType::int64, active.device());
    auto write_positions = tyloi::ops::contiguous(positions_cast);
    if (!valid_cache_positions(write_positions, B, T)) {
        throw std::runtime_error("KV cache positions must have shape [tokens] or [batch,tokens]");
    }
    // A leading extent of three denotes semantic axes only in the single-image path.
    const bool grid_mrope_positions = B == 1 && step.cache_positions && pos.dim() == 2 && pos.size(0) == 3;
    std::pair<::tyloi::Tensor, ::tyloi::Tensor> kv;
    bool prepared = false;
    if (history_only || step.complete_kv_length > 0) {
        const auto normalize = [&](Tensor value, const Tensor& weight) {
            if (!value)
                return Tensor{};
            value = ops::contiguous(value);
            return weight ? ops::rms_norm(value, weight, rms_norm_eps, norm_weight_offset,
                                          official_bf16 ? kBFloat16 : kFloat32)
                          : value;
        };
        q = normalize(q, q_norm);
        k = normalize(k, k_norm);
        v = normalize(v, v_norm);
        if (apply_rotary) {
            if (q)
                q = ops::rope(q, pos, active_rope, official_bf16, grid_mrope_positions);
            if (k)
                k = ops::rope(k, pos, active_rope, official_bf16, grid_mrope_positions);
        }
        if (history_only) {
            ops::append_kv(cache, k, v, write_positions, cache_pos, !step.sequence_lengths);
            return {};
        }
        // Completed KV is immutable throughout the query-only pass.
        if (cache.paged())
            throw std::invalid_argument("completed attention windows require contiguous KV");
        k = ops::slice(cache.physical_key, 2, cache_pos, cache_pos + T);
        v = ops::slice(cache.physical_value, 2, cache_pos, cache_pos + T);
        prepared = true;
    }
    if (!prepared) {
        if (apply_rotary && (official_bf16 || (trace == nullptr && !grid_mrope_positions)) &&
            (!v_norm || !v_norm.defined()) && q_norm && q_norm.defined() && k_norm && k_norm.defined()) {
            auto result = tyloi::ops::norm_rope_kv(
                tyloi::ops::AttentionInput{q, k, v, pos, write_positions, step.sequence_lengths, step.attention_mask,
                                           cache_pos},
                cache, active_rope, q_norm, k_norm, rms_norm_eps, norm_weight_offset);
            if (result) {
                q = std::move(result);
                prepared = true;
            }
        }
        if (!prepared) {
            auto normalized =
                tyloi::ops::qkv_norm({tyloi::ops::contiguous(q), tyloi::ops::contiguous(k), tyloi::ops::contiguous(v)},
                                     {q_norm, k_norm, v_norm}, rms_norm_eps, norm_weight_offset,
                                     official_bf16 ? tyloi::ScalarType::bfloat16 : tyloi::ScalarType::float32);
            q = normalized[0];
            k = normalized[1];
            v = normalized[2];
            if (apply_rotary && official_bf16) {
                auto result =
                    tyloi::ops::rope_kv(tyloi::ops::AttentionInput{q, k, v, pos, write_positions}, cache, active_rope);
                if (result) {
                    q = std::move(result);
                    prepared = true;
                }
            }
            if (!prepared) {
                if (apply_rotary) {
                    q = measure("full.q_rope", [&]() {
                        return tyloi::ops::rope(q, pos, active_rope, official_bf16, grid_mrope_positions);
                    });
                    k = measure("full.k_rope", [&]() {
                        return tyloi::ops::rope(k, pos, active_rope, official_bf16, grid_mrope_positions);
                    });
                }
                kv = measure("full.kv_write", [&]() {
                    return tyloi::ops::append_kv(cache, k, v, write_positions, cache_pos, !step.sequence_lengths);
                });
            }
        }
    }
    if ((prepared || step.complete_kv_length > 0) && !cache.paged()) {
        const auto visible = step.complete_kv_length > 0 ? step.complete_kv_length : cache_pos + T;
        kv = {tyloi::ops::slice(cache.physical_key, 2, 0, visible),
              tyloi::ops::slice(cache.physical_value, 2, 0, visible)};
    }
    profile.stage("qwen.q_rope", q, 2);
    profile.stage("qwen.k_rope", k, 2);
    cache.visible_key = kv.first;
    cache.visible_value = kv.second;
    auto result = tyloi::ops::attention(
        tyloi::ops::AttentionInput{q, k, v, pos, write_positions, step.sequence_lengths, step.attention_mask, cache_pos,
                                   step.planned_kv_length, step.decode_attention_parts, step.contiguous_tail,
                                   step.bidirectional_prefix, step.sequential_kv, step.complete_kv_length, step.window},
        cache, tyloi::ops::AttentionConfig{official_bf16, sliding, attention_window, attention_scale});
    auto a = result.value;
    profile.stage("qwen.attention", a, result.token_major ? 1 : 2);
    auto af = measure("full.attn_out_view", [&]() {
        if (!result.token_major) {
            auto transposed = tyloi::ops::transpose(a, 1, 2);
            a = tyloi::ops::contiguous(transposed);
        }
        return tyloi::ops::reshape(a, std::array{B, T, attn_width});
    });
    return af;
}

Tensor FullAttention::project_output(const Tensor& values, const Tensor& gate, ops::Trace* trace) const {
    const auto B = values.size(0), T = values.size(1);

    const Profile profile{values.device(), attention_output_gate ? trace : nullptr, B, T};
    const auto measure = [&](const char* name, auto&& action) {
        return profile.measure(name, std::forward<decltype(action)>(action));
    };
    Tensor oo;
    if (gate) {
        oo = measure("full.o_proj_gate", [&]() { return tyloi::ops::sigmoid_project(values, gate, o); });
    } else {
        oo = measure("full.o_proj", [&]() {
            auto output = tyloi::ops::project(values, o);
            if (!official_bf16)
                return output;
            auto converted = tyloi::ops::cast(output, tyloi::ScalarType::bfloat16);
            return tyloi::ops::contiguous(converted);
        });
    }
    profile.stage("qwen.o_projection", oo);
    if (official_bf16) {
        auto converted = tyloi::ops::cast(oo, tyloi::ScalarType::bfloat16);
        oo = tyloi::ops::contiguous(converted);
    }
    return oo;
}

std::array<Tensor, 2> FullAttention::forward(const Tensor& input, const AttentionStep& step, state::KvView cache,
                                             const ops::RopeTable& rope, ops::Trace* trace, bool history_only) const {
    if (!step.positions)
        throw std::runtime_error("attention positions are missing");
    const auto selection = history_only                  ? Projection::kv
                           : step.complete_kv_length > 0 ? Projection::query
                                                         : Projection::all;
    auto heads = project_heads(input, trace, selection);
    auto values = attend(heads, step, std::move(cache), rope, trace, history_only);
    if (history_only)
        return {};
    return {std::move(heads.residual), project_output(values, heads.gate, trace)};
}

std::array<Tensor, 2> FullAttention::forward_rows(const Tensor& input, std::span<const AttentionRow> rows,
                                                  const ops::RopeTable& rope, AttentionRowBatch& batch,
                                                  ops::Trace* trace) const {
    if (rows.empty() || input.dim() != 3 || input.size(0) != static_cast<std::int64_t>(rows.size()))
        throw std::invalid_argument("attention inputs must match the independent rows");
    if (rows.size() == 1)
        return forward(input, rows.front().step, rows.front().cache, rope, trace);
    const auto view = [](const Tensor& value, std::int64_t i) { return ops::slice(value, 0, i, i + 1); };
    if (!batch_attention_projections(trace)) {
        std::vector<Tensor> residuals, outputs;
        residuals.reserve(rows.size());
        outputs.reserve(rows.size());
        for (std::int64_t i = 0; i < input.size(0); ++i) {
            auto result = forward(view(input, i), rows[i].step, rows[i].cache, rope, trace);
            residuals.push_back(std::move(result[0]));
            outputs.push_back(std::move(result[1]));
        }
        return {ops::cat(residuals, 0), ops::cat(outputs, 0)};
    }

    auto heads = project_heads(input, nullptr);
    if (!official_bf16 && !sliding) {
        if (auto joined = batch.join_paged_decode_rows(rows, input.size(1))) {
            if (const auto* trace = engine::environment_value("TYLOINFER_TRACE_KERNEL_DISPATCH");
                trace && trace[0] == '1') {
                static thread_local bool reported = false;
                if (!reported) {
                    reported = true;
                    std::fprintf(stderr, "native_paged_attention_batch joined=1 rows=%zu tokens=%lld kv_bits=%.1f\n",
                                 rows.size(), static_cast<long long>(input.size(1)), joined->cache.quantization.bits);
                }
            }
            auto values = attend(heads, joined->step, std::move(joined->cache), rope, nullptr, false);
            return {std::move(heads.residual), project_output(values, heads.gate, nullptr)};
        }
    }
    std::vector<Tensor> values;
    values.reserve(rows.size());
    for (std::int64_t i = 0; i < input.size(0); ++i) {
        const Heads lane{{}, view(heads.query, i), view(heads.key, i), view(heads.value, i), {}};
        values.push_back(attend(lane, rows[i].step, rows[i].cache, rope, nullptr, false));
    }
    return {std::move(heads.residual), project_output(ops::cat(values, 0), heads.gate, nullptr)};
}

std::array<Tensor, 2> FullAttention::forward_packed(const Tensor& input, std::span<const AttentionRow> rows,
                                                    std::span<const std::int64_t> offsets, const ops::RopeTable& rope,
                                                    AttentionRowBatch& batch, ops::Trace* trace) const {
    if (rows.empty() || input.dim() != 3 || input.size(0) != 1 || offsets.size() != rows.size() + 1 ||
        offsets.front() != 0 || offsets.back() != input.size(1))
        throw std::invalid_argument("packed attention input does not match its row offsets");
    const auto width = offsets[1];
    bool equal_width = true;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (offsets[i] < 0 || offsets[i + 1] <= offsets[i] || offsets[i + 1] > input.size(1))
            throw std::invalid_argument("invalid packed attention row range");
        const auto tokens = offsets[i + 1] - offsets[i];
        equal_width &= tokens == width;
        const auto& step = rows[i].step;
        if (!step.positions)
            throw std::invalid_argument("packed attention row positions are missing");
        const auto& positions = step.cache_positions ? step.cache_positions : step.positions;
        if (!valid_cache_positions(positions, 1, tokens))
            throw std::invalid_argument("packed attention row positions do not match its token range");
    }
    if (rows.size() == 1)
        return forward(input, rows.front().step, rows.front().cache, rope, trace);
    if (equal_width) {
        const auto count = static_cast<std::int64_t>(rows.size());
        auto result =
            forward_rows(ops::reshape(ops::contiguous(input), {count, width, input.size(2)}), rows, rope, batch, trace);
        for (auto& value : result)
            value = ops::reshape(ops::contiguous(value), {1, input.size(1), value.size(2)});
        return result;
    }

    const auto view = [&](const Tensor& value, int axis, std::size_t row) {
        return ops::slice(value, axis, offsets[row], offsets[row + 1]);
    };
    if (!batch_attention_projections(trace)) {
        std::vector<Tensor> residuals, outputs;
        residuals.reserve(rows.size());
        outputs.reserve(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            auto result = forward(view(input, 1, i), rows[i].step, rows[i].cache, rope, trace);
            residuals.push_back(std::move(result[0]));
            outputs.push_back(std::move(result[1]));
        }
        return {ops::cat(residuals, 1), ops::cat(outputs, 1)};
    }

    auto heads = project_heads(input, nullptr);
    std::vector<Tensor> values;
    values.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const Heads lane{{}, view(heads.query, 2, i), view(heads.key, 2, i), view(heads.value, 2, i), {}};
        values.push_back(attend(lane, rows[i].step, rows[i].cache, rope, nullptr, false));
    }
    return {std::move(heads.residual), project_output(ops::cat(values, 1), heads.gate, nullptr)};
}

} // namespace tyloi::models
