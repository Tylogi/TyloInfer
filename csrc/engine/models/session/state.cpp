#include "engine/models/session/state.h"
#include "engine/models/session/codec.h"
#include "engine/models/session/snapshot.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace {

using HybridKind = HybridBlockSessionStateKind;

struct HybridPage {
    uint32_t start, count, layers;
    bool exact, predictor;
};

HybridPage hybrid_page(SessionBlockReader& reader) {
    std::array<uint8_t, 8> magic{};
    reader.raw(magic.data(), magic.size(), "magic");
    if (magic != SessionBlockMagic::hybrid)
        throw CudaSessionStateError("unsupported hybrid prefix block");
    const auto start = reader.scalar<uint32_t>("start"), count = reader.scalar<uint32_t>("count");
    const auto layers = reader.scalar<uint32_t>("layers"), flags = reader.scalar<uint32_t>("flags");
    if (!count || !layers || layers > 4096 || flags > 3 || flags == 2)
        throw CudaSessionStateError("invalid hybrid prefix block");
    return {start, count, layers, bool(flags & 1), bool(flags & 2)};
}

bool hybrid_attention(HybridKind kind) {
    return kind == HybridKind::FullAttention || kind == HybridKind::AttentionConvolution;
}

bool hybrid_recurrent_geometry(const tyloi::tensor::Tensor& convolution, const tyloi::tensor::Tensor& recurrent) {
    return convolution && recurrent && convolution.device() == recurrent.device() &&
           convolution.scalar_type() == tyloi::tensor::kFloat32 && recurrent.scalar_type() == tyloi::tensor::kFloat32 &&
           convolution.dim() == 3 && recurrent.dim() == 4 && convolution.size(0) == 1 && recurrent.size(0) == 1 &&
           convolution.numel() > 0 && recurrent.numel() > 0;
}

std::pair<tyloi::tensor::Tensor, tyloi::tensor::Tensor> read_hybrid_kv(SessionBlockReader& reader, int64_t count) {
    auto key = reader.tensor().first;
    const auto device = reader.tensor_device();
    auto value = reader.tensor().first;
    if (reader.tensor_device() != device || !session_kv_geometry_matches(key, value) || key.size(0) != 1 ||
        key.size(2) != count)
        throw CudaSessionStateError("invalid hybrid KV block");
    return {std::move(key), std::move(value)};
}

bool draft_boundary(std::int64_t predictor, std::int64_t target) {
    return predictor > 0 && (predictor == target || predictor == target - 1);
}

void write_kv_predictor(SessionBlockWriter& writer, const MtpSessionState& state, std::int64_t target) {
    const auto* layers = std::get_if<std::vector<KvSnapshot>>(&state.payload);
    const auto& hidden = state.last_target_hidden;
    if (!layers || layers->empty() || layers->size() > 4096 || !draft_boundary(state.cache_pos, target) || !hidden ||
        hidden.dim() != 3 || hidden.size(0) != 1 || hidden.size(1) != 1)
        throw CudaSessionStateError("invalid predictor prefix checkpoint");
    writer.scalar<std::int64_t>(state.cache_pos);
    writer.tensor(hidden, state.last_target_hidden_destination.value_or(hidden.device()));
    writer.scalar<std::uint32_t>(static_cast<std::uint32_t>(layers->size()));
    for (const auto& layer : *layers) {
        validate_kv(layer);
        if (layer.k.size(2) != (layer.ring ? layer.capacity : state.cache_pos))
            throw CudaSessionStateError("invalid predictor prefix KV span");
        writer.scalar<std::int64_t>(layer.capacity);
        writer.scalar<std::uint32_t>(layer.ring);
        writer.tensor(layer.k, layer.target_device());
        writer.tensor(layer.v, layer.target_device());
    }
}

std::optional<MtpSessionState> read_kv_predictor(SessionBlockReader& reader, std::int64_t target, bool final) {
    const auto position = reader.scalar<std::int64_t>("predictor position");
    if (!draft_boundary(position, target))
        throw CudaSessionStateError("invalid predictor prefix position");
    MtpSessionState snapshot;
    snapshot.cache_pos = position;
    if (final) {
        snapshot.last_target_hidden = reader.tensor().first;
        snapshot.last_target_hidden_destination = reader.tensor_device();
        const auto& hidden = snapshot.last_target_hidden;
        if (!hidden || hidden.dim() != 3 || hidden.size(0) != 1 || hidden.size(1) != 1)
            throw CudaSessionStateError("invalid predictor prefix hidden state");
        snapshot.bytes = hidden.nbytes();
    } else
        reader.skip_tensor();
    const auto count = reader.scalar<std::uint32_t>("predictor layer count");
    if (!count || count > 4096)
        throw CudaSessionStateError("invalid predictor prefix layer count");
    auto& layers = std::get<std::vector<KvSnapshot>>(snapshot.payload);
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto capacity = reader.scalar<std::int64_t>("predictor KV capacity");
        const auto ring = reader.scalar<std::uint32_t>("predictor KV ring");
        if (capacity <= 0 || ring > 1 || (!ring && position > capacity))
            throw CudaSessionStateError("invalid predictor prefix KV layout");
        if (!final) {
            reader.skip_tensor();
            reader.skip_tensor();
            continue;
        }
        auto [key, value] = read_hybrid_kv(reader, ring ? capacity : position);
        snapshot.bytes += key.nbytes() + value.nbytes();
        layers.push_back({std::move(key), std::move(value), capacity, bool(ring), reader.tensor_device()});
    }
    if (!final)
        return {};
    return snapshot;
}

} // namespace

tyloi::tensor::Tensor concatenate_session_tensors(std::span<const tyloi::tensor::Tensor> tensors,
                                                  std::int64_t dimension) {
    if (tensors.empty() || !tensors.front() || !tensors.front().device().is_cpu() || tensors.front().is_encoded() ||
        dimension < 0 || dimension >= tensors.front().dim())
        throw CudaSessionStateError("invalid host session fragments");
    std::vector<std::int64_t> shape;
    for (int axis = 0; axis < tensors.front().dim(); ++axis)
        shape.push_back(tensors.front().size(axis));
    shape[dimension] = 0;
    for (const auto& tensor : tensors) {
        if (!tensor || tensor.is_encoded() || tensor.device() != tensors.front().device() ||
            tensor.scalar_type() != tensors.front().scalar_type() || tensor.dim() != tensors.front().dim())
            throw CudaSessionStateError("incompatible host session fragments");
        for (int axis = 0; axis < tensor.dim(); ++axis)
            if (axis != dimension && tensor.size(axis) != shape[axis])
                throw CudaSessionStateError("incompatible host session fragment shape");
        if (tensor.size(dimension) < 0 || shape[dimension] > INT64_MAX - tensor.size(dimension))
            throw CudaSessionStateError("host session fragment extent overflow");
        shape[dimension] += tensor.size(dimension);
    }
    auto result = tyloi::ops::empty(shape, tensors.front().options());
    std::int64_t offset = 0;
    for (const auto& tensor : tensors) {
        const auto end = offset + tensor.size(dimension);
        tyloi::ops::copy_into(tyloi::ops::slice(result, dimension, offset, end), tensor);
        offset = end;
    }
    return result;
}

std::vector<SessionBlockPayload> encode_paged_session(const TextSessionState& state, size_t block_size,
                                                      size_t first_block, size_t maximum_blocks) {
    const auto& magic = SessionBlockMagic::full;
    const auto* layers = std::get_if<std::vector<KvSnapshot>>(&state.payload);
    // Paged prefixes are text-only; media positions are not block-sliceable.
    if (!block_size || !state.media_spans.empty() || state.kind() != TextSessionStateKind::FullAttention ||
        state.decode_position_delta != 0 || !state.input_key.empty() || state.cache_pos <= 0 || layers == nullptr ||
        layers->empty() || state.tokens.size() != static_cast<size_t>(state.cache_pos)) {
        throw std::runtime_error("CUDA session state is not block-sliceable");
    }
    const size_t block_count = 1 + (state.tokens.size() - 1) / block_size;
    if (first_block > block_count) {
        throw std::runtime_error("invalid CUDA cache first block");
    }
    const size_t end_block = maximum_blocks > block_count - first_block ? block_count : first_block + maximum_blocks;
    std::vector<SessionBlockPayload> result;
    result.reserve(end_block - first_block);
    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const int64_t start = static_cast<int64_t>(block_index * block_size);
        const auto count = std::min(block_size, state.tokens.size() - block_index * block_size);
        SessionBlockWriter writer;
        writer.raw(magic.data(), magic.size());
        writer.scalar<uint32_t>(static_cast<uint32_t>(start));
        writer.scalar<uint32_t>(static_cast<uint32_t>(count));
        writer.scalar<uint32_t>(static_cast<uint32_t>(layers->size()));
        for (const auto& layer : *layers) {
            const auto& k = layer.k;
            const auto& v = layer.v;
            if (layer.ring || layer.capacity < state.cache_pos || !k || !v || k.is_encoded() || v.is_encoded() ||
                k.device() != v.device() || !session_kv_geometry_matches(k, v) ||
                k.size(2) < start + static_cast<int64_t>(count)) {
                throw std::runtime_error("CUDA session layer cannot be block-sliced");
            }
            writer.scalar<int64_t>(layer.capacity);
            writer.tensor(tyloi::ops::slice(k, 2, start, start + static_cast<int64_t>(count)), layer.target_device());
            writer.tensor(tyloi::ops::slice(v, 2, start, start + static_cast<int64_t>(count)), layer.target_device());
        }
        result.push_back(std::move(writer).finish());
    }
    return result;
}

SessionBlockPayload encode_paged_block(const TextSessionState& state, size_t block_size, size_t block_index) {
    auto result = encode_paged_session(state, block_size, block_index, 1);
    if (result.size() != 1) {
        throw std::runtime_error("invalid CUDA cache block index");
    }
    return std::move(result.front());
}

DecodedSessionBlock decode_paged_block(const std::vector<uint8_t>& payload) {
    const auto& magic = SessionBlockMagic::full;
    SessionBlockReader reader(payload);
    std::array<uint8_t, 8> found_magic{};
    reader.raw(found_magic.data(), found_magic.size(), "magic");
    if (found_magic != magic) {
        throw CudaSessionStateError("unsupported CUDA paged cache payload");
    }
    DecodedSessionBlock block;
    block.start = reader.scalar<uint32_t>("start");
    block.count = reader.scalar<uint32_t>("count");
    const auto layer_count = reader.scalar<uint32_t>("layer count");
    if (block.count == 0 || layer_count == 0 || layer_count > 4096) {
        throw CudaSessionStateError("invalid CUDA paged cache geometry");
    }
    block.layers.reserve(layer_count);
    for (uint32_t index = 0; index < layer_count; ++index) {
        DecodedSessionBlockLayer layer;
        layer.capacity = reader.scalar<int64_t>("capacity");
        if (layer.capacity < static_cast<int64_t>(block.start) + block.count)
            throw CudaSessionStateError("CUDA paged cache block exceeds KV capacity");
        auto key = reader.tensor();
        const auto key_device = reader.tensor_device();
        auto value = reader.tensor();
        if (key_device != reader.tensor_device() || !session_kv_geometry_matches(key.first, value.first) ||
            key.first.size(2) != static_cast<int64_t>(block.count)) {
            throw CudaSessionStateError("invalid CUDA paged cache layer");
        }
        layer.device = key_device;
        layer.k = std::move(key.first);
        layer.v = std::move(value.first);
        block.layers.push_back(std::move(layer));
    }
    reader.expect_end();
    return block;
}

TextSessionState decode_paged_session(const std::vector<SessionBlockPayload>& payloads,
                                      const std::vector<int64_t>& tokens, size_t block_size) {
    if (!block_size || tokens.empty() || payloads.size() != 1 + (tokens.size() - 1) / block_size) {
        throw CudaSessionStateError("CUDA paged cache chain length mismatch");
    }
    std::vector<DecodedSessionBlock> blocks;
    blocks.reserve(payloads.size());
    size_t expected_start = 0;
    size_t layer_count = 0;
    for (const auto& payload : payloads) {
        if (!payload) {
            throw CudaSessionStateError("CUDA paged cache block payload is null");
        }
        auto block = decode_paged_block(*payload);
        const auto expected_count = std::min(block_size, tokens.size() - expected_start);
        if (block.start != expected_start || block.count != expected_count ||
            (layer_count != 0 && block.layers.size() != layer_count)) {
            throw CudaSessionStateError("incompatible CUDA paged cache chain");
        }
        expected_start += block.count;
        layer_count = block.layers.size();
        blocks.push_back(std::move(block));
    }
    TextSessionState state;
    state.tokens = tokens;
    state.cache_pos = static_cast<int64_t>(tokens.size());
    state.payload = std::vector<KvSnapshot>{};
    auto& layers = std::get<std::vector<KvSnapshot>>(state.payload);
    layers.reserve(layer_count);
    for (size_t layer_index = 0; layer_index < layer_count; ++layer_index) {
        const auto& final = blocks.back().layers[layer_index];
        std::vector<int64_t> key_shape, value_shape;
        for (int axis = 0; axis < 4; ++axis) {
            key_shape.push_back(axis == 2 ? static_cast<int64_t>(tokens.size()) : final.k.size(axis));
            value_shape.push_back(axis == 2 ? static_cast<int64_t>(tokens.size()) : final.v.size(axis));
        }
        auto key = tyloi::ops::empty(key_shape, final.k.options());
        auto value = tyloi::ops::empty(value_shape, final.v.options());
        int64_t offset = 0;
        for (const auto& block : blocks) {
            const auto& layer = block.layers[layer_index];
            // Earlier pages may have been captured before the KV allocation grew.
            if (layer.device != final.device || layer.k.scalar_type() != final.k.scalar_type() ||
                layer.k.size(0) != final.k.size(0) || layer.k.size(1) != final.k.size(1) ||
                layer.k.size(3) != final.k.size(3) || layer.v.size(3) != final.v.size(3)) {
                throw CudaSessionStateError("inconsistent CUDA paged cache topology");
            }
            tyloi::ops::copy_into(tyloi::ops::slice(key, 2, offset, offset + block.count), layer.k);
            tyloi::ops::copy_into(tyloi::ops::slice(value, 2, offset, offset + block.count), layer.v);
            offset += block.count;
        }
        state.bytes += static_cast<size_t>(key.numel() * key.element_size() + value.numel() * value.element_size());
        layers.push_back(KvSnapshot{
            std::move(key),
            std::move(value),
            final.capacity,
            false,
            final.device,
        });
    }
    return state;
}

bool hybrid_paged_exact(const SessionBlockPayload& payload, bool predictor) {
    if (!payload)
        return false;
    SessionBlockReader reader(*payload);
    const auto header = hybrid_page(reader);
    return header.exact && (!predictor || header.predictor);
}

SessionBlockPayload encode_hybrid_paged_block(const TextSessionState& state, size_t block_size, size_t block_index) {
    const auto* layers = std::get_if<std::vector<HybridBlockSessionState>>(&state.payload);
    if (!layers || layers->empty() || layers->size() > 4096 || !block_size || state.cache_pos <= 0 ||
        state.cache_pos > UINT32_MAX || state.tokens.size() != size_t(state.cache_pos) ||
        block_index > (state.tokens.size() - 1) / block_size || state.decode_position_delta || !state.input_key.empty())
        throw CudaSessionStateError("invalid hybrid prefix checkpoint");
    const auto start = block_index * block_size, count = std::min(block_size, state.tokens.size() - start);
    const bool exact = start + count == state.tokens.size();
    const std::size_t flags = exact ? (state.mtp ? 3 : 1) : 0;
    SessionBlockWriter writer;
    writer.raw(SessionBlockMagic::hybrid.data(), SessionBlockMagic::hybrid.size());
    for (const auto field : {start, count, layers->size(), flags})
        writer.scalar<uint32_t>(static_cast<uint32_t>(field));
    for (const auto& layer : *layers) {
        writer.scalar<uint32_t>(static_cast<uint32_t>(layer.kind));
        if (layer.kind == HybridKind::Stateless)
            continue;
        if (layer.kind == HybridKind::Recurrent) {
            if (!exact)
                continue;
            if (!hybrid_recurrent_geometry(layer.convolution, layer.recurrent))
                throw CudaSessionStateError("invalid hybrid recurrent checkpoint");
            const auto target = layer.recurrent_destination.value_or(layer.recurrent.device());
            writer.scalar<uint32_t>(layer.transposed);
            writer.tensor(layer.convolution, target);
            writer.tensor(layer.recurrent, target);
            continue;
        }
        if (!hybrid_attention(layer.kind) || layer.recurrent)
            throw CudaSessionStateError("unsupported hybrid checkpoint layer");
        const auto& kv = layer.full_attention;
        if (!session_kv_geometry_matches(kv.k, kv.v) || kv.k.size(0) != 1 || kv.capacity < kv.k.size(2) ||
            (kv.ring ? kv.k.size(2) != kv.capacity : kv.k.size(2) < int64_t(start + count)))
            throw CudaSessionStateError("invalid hybrid checkpoint KV");
        writer.scalar<int64_t>(kv.capacity);
        writer.scalar<uint32_t>(kv.ring);
        if (!kv.ring || exact) {
            const auto begin = kv.ring ? int64_t(0) : int64_t(start);
            const auto end = kv.ring ? kv.capacity : int64_t(start + count);
            writer.tensor(tyloi::ops::slice(kv.k, 2, begin, end), kv.target_device());
            writer.tensor(tyloi::ops::slice(kv.v, 2, begin, end), kv.target_device());
        }
        if (exact && layer.kind == HybridKind::AttentionConvolution)
            writer.tensor(layer.convolution, kv.target_device());
    }
    if (exact && state.mtp)
        write_kv_predictor(writer, *state.mtp, state.cache_pos);
    return std::move(writer).finish();
}

TextSessionState decode_hybrid_paged_session(const std::vector<SessionBlockPayload>& payloads,
                                             const std::vector<int64_t>& tokens, size_t block_size) {
    if (tokens.empty() || tokens.size() > UINT32_MAX || !block_size ||
        payloads.size() != (tokens.size() - 1) / block_size + 1)
        throw CudaSessionStateError("invalid hybrid prefix chain length");
    struct Parts {
        std::vector<tyloi::tensor::Tensor> keys, values;
    };
    std::vector<Parts> fragments;
    TextSessionState state;
    state.tokens = tokens;
    state.cache_pos = int64_t(tokens.size());
    auto& layers = state.payload.emplace<std::vector<HybridBlockSessionState>>();
    for (size_t page = 0; page < payloads.size(); ++page) {
        if (!payloads[page])
            throw CudaSessionStateError("invalid hybrid prefix block");
        SessionBlockReader reader(*payloads[page]);
        const auto header = hybrid_page(reader);
        const bool final = page + 1 == payloads.size();
        const auto start = page * block_size;
        if (header.start != start || header.count != std::min(block_size, tokens.size() - start) ||
            (page && header.layers != layers.size()) || (final && !header.exact))
            throw CudaSessionStateError("invalid hybrid prefix block boundary");
        if (!page) {
            layers.resize(header.layers);
            fragments.resize(header.layers);
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            auto& layer = layers[i];
            auto& kv = layer.full_attention;
            auto& parts = fragments[i];
            const auto kind = static_cast<HybridKind>(reader.scalar<uint32_t>("layer kind"));
            const bool recurrent = kind == HybridKind::Recurrent;
            if ((!hybrid_attention(kind) && !recurrent && kind != HybridKind::Stateless) ||
                (page && kind != layer.kind))
                throw CudaSessionStateError("invalid hybrid prefix layer kind");
            layer.kind = kind;
            if (kind == HybridKind::Stateless)
                continue;
            if (recurrent) {
                if (!header.exact)
                    continue;
                const auto transposed = reader.scalar<uint32_t>("recurrent transpose");
                if (transposed > 1)
                    throw CudaSessionStateError("invalid hybrid recurrent layout");
                if (!final) {
                    reader.skip_tensor();
                    reader.skip_tensor();
                    continue;
                }
                layer.convolution = reader.tensor().first;
                layer.recurrent_destination = reader.tensor_device();
                layer.recurrent = reader.tensor().first;
                if (layer.recurrent_destination != reader.tensor_device() ||
                    !hybrid_recurrent_geometry(layer.convolution, layer.recurrent))
                    throw CudaSessionStateError("invalid hybrid recurrent prefix");
                layer.transposed = bool(transposed);
                state.bytes += layer.convolution.nbytes() + layer.recurrent.nbytes();
                continue;
            }
            const auto capacity = reader.scalar<int64_t>("KV capacity");
            const auto ring = reader.scalar<uint32_t>("KV ring");
            if (ring > 1 || capacity <= 0 || (page && bool(ring) != kv.ring) ||
                (!ring && capacity < int64_t(start + header.count)))
                throw CudaSessionStateError("inconsistent hybrid prefix KV geometry");
            kv.ring = bool(ring);
            if (ring && !header.exact)
                continue;
            if (ring && !final) {
                reader.skip_tensor();
                reader.skip_tensor();
                if (kind == HybridKind::AttentionConvolution)
                    reader.skip_tensor();
                continue;
            }
            auto [key, value] = read_hybrid_kv(reader, ring ? capacity : int64_t(header.count));
            const auto target = reader.tensor_device();
            if (kv.destination && *kv.destination != target)
                throw CudaSessionStateError("inconsistent hybrid prefix KV device");
            kv.destination = target;
            if (header.exact && kind == HybridKind::AttentionConvolution) {
                if (final) {
                    layer.convolution = reader.tensor().first;
                    if (reader.tensor_device() != target)
                        throw CudaSessionStateError("inconsistent hybrid convolution device");
                } else
                    reader.skip_tensor();
            }
            if (!ring) {
                parts.keys.push_back(std::move(key));
                parts.values.push_back(std::move(value));
            }
            if (final) {
                kv.capacity = capacity;
                kv.k = ring ? std::move(key) : concatenate_session_tensors(parts.keys, 2);
                kv.v = ring ? std::move(value) : concatenate_session_tensors(parts.values, 2);
                state.bytes += kv.k.nbytes() + kv.v.nbytes() + layer.convolution.nbytes();
                parts = {};
            }
        }
        if (header.predictor) {
            auto predictor = read_kv_predictor(reader, std::int64_t(start + header.count), final);
            if (predictor) {
                state.bytes += predictor->bytes;
                state.mtp = std::move(predictor);
            }
        }
        reader.expect_end();
    }
    return state;
}
