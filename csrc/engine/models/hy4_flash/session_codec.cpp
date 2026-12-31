#include "engine/models/hy4_flash/session_codec.h"
#include "engine/models/session/codec.h"
#include "engine/models/session/snapshot.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <array>

namespace tyloi::models::hy4_flash {
namespace {

constexpr std::uint32_t exact_flag = 1, predictor_flag = 2;

struct Page {
    std::uint32_t start, count, layers, flags;
};

Page read_page(SessionBlockReader& reader) {
    std::array<std::uint8_t, 8> header{};
    reader.raw(header.data(), header.size(), "magic");
    if (header != SessionBlockMagic::hy4)
        throw CudaSessionStateError("unsupported latent attention checkpoint");
    Page page{reader.scalar<std::uint32_t>("start"), reader.scalar<std::uint32_t>("count"),
              reader.scalar<std::uint32_t>("layers"), reader.scalar<std::uint32_t>("flags")};
    if (!page.count || !page.layers || page.layers > 4096 || page.flags > 3 || page.flags == predictor_flag)
        throw CudaSessionStateError("invalid latent attention checkpoint");
    return page;
}

bool valid_rows(const tensor::Tensor& tensor, tensor::ScalarType type, std::int64_t rows) {
    return tensor && tensor.device().is_cpu() && tensor.scalar_type() == type && tensor.dim() == 3 &&
           tensor.size(0) == 1 && tensor.size(1) == rows;
}

void write_optional(SessionBlockWriter& writer, const tensor::Tensor& tensor, tensor::Device device) {
    writer.scalar<std::uint32_t>(tensor.defined());
    if (tensor)
        writer.tensor(tensor, device);
}

tensor::Tensor read_optional(SessionBlockReader& reader, bool keep) {
    const auto present = reader.scalar<std::uint32_t>("tensor presence");
    if (present > 1)
        throw CudaSessionStateError("invalid latent attention tensor flag");
    if (!present)
        return {};
    if (keep)
        return reader.tensor().first;
    reader.skip_tensor();
    return {};
}

} // namespace

bool exact(const SessionBlockPayload& payload, bool predictor) {
    if (!payload)
        return false;
    SessionBlockReader reader(*payload);
    const auto flags = read_page(reader).flags;
    return (flags & exact_flag) && (!predictor || (flags & predictor_flag));
}

SessionBlockPayload encode_block(const TextSessionState& state, std::size_t block_size, std::size_t index) {
    const auto* snapshot = std::get_if<Snapshot>(&state.payload);
    if (!snapshot || snapshot->layers.empty() || snapshot->layers.size() > 4096 ||
        (!snapshot->device.is_cuda() && !snapshot->device.is_metal()) || state.cache_pos <= 0 ||
        state.cache_pos > UINT32_MAX || state.tokens.size() != std::size_t(state.cache_pos) || !block_size ||
        index > (state.tokens.size() - 1) / block_size || !state.input_key.empty() ||
        snapshot->engram_context.size() > 65536)
        throw CudaSessionStateError("invalid latent attention checkpoint boundary");
    const auto start = index * block_size, count = std::min(block_size, state.tokens.size() - start);
    const auto end = start + count;
    const bool terminal = end == state.tokens.size();
    const auto device = snapshot->device;
    const auto flags = terminal ? exact_flag | (state.mtp ? predictor_flag : 0) : 0;
    SessionBlockWriter writer;
    writer.raw(SessionBlockMagic::hy4.data(), SessionBlockMagic::hy4.size());
    for (const auto number : {start, count, snapshot->layers.size(), std::size_t(flags)})
        writer.scalar<std::uint32_t>(static_cast<std::uint32_t>(number));
    for (const auto& layer : snapshot->layers) {
        const auto group = layer.index_group_size;
        const auto rows = layer.ring ? layer.kv_capacity : state.cache_pos;
        if (layer.kv_capacity < rows || group < 0 || group > 64 ||
            (layer.kv_bits && (layer.ring || layer.kv_bits < 2 || layer.kv_bits > 8)) ||
            !valid_rows(layer.kv, layer.kv_bits ? tensor::kInt32 : tensor::kFloat16, rows))
            throw CudaSessionStateError("invalid latent attention KV layout");
        writer.scalar<std::int64_t>(layer.kv_capacity);
        writer.scalar<std::int32_t>(layer.kv_bits);
        writer.scalar<std::uint32_t>(layer.ring);
        writer.scalar<std::int64_t>(layer.index_capacity);
        writer.scalar<std::int64_t>(group);
        if (layer.ring) {
            if (terminal)
                writer.tensor(layer.kv, device);
        } else
            writer.tensor(ops::slice(layer.kv, 1, start, end), device);
        if (group) {
            const auto first = start / group, last = end / group;
            if (last > first) {
                if (!valid_rows(layer.records, device.is_metal() ? tensor::kFloat16 : tensor::kInt16,
                                state.cache_pos / group))
                    throw CudaSessionStateError("invalid latent attention index layout");
                writer.tensor(ops::slice(layer.records, 1, first, last), device);
            }
            if (terminal) {
                writer.tensor(layer.pending_values, device);
                writer.tensor(layer.pending_logits, device);
            }
        }
        if (terminal)
            write_optional(writer, layer.selection, device);
    }
    if (terminal) {
        writer.scalar<std::int64_t>(state.decode_position_delta);
        writer.scalar<std::uint32_t>(static_cast<std::uint32_t>(snapshot->engram_context.size()));
        for (const auto token : snapshot->engram_context)
            writer.scalar<std::int64_t>(token);
        if (state.mtp) {
            const auto* draft = std::get_if<std::vector<KvSnapshot>>(&state.mtp->payload);
            if (!draft || !draft->empty() || state.mtp->cache_pos != state.cache_pos)
                throw CudaSessionStateError("invalid latent attention predictor boundary");
            writer.tensor(state.mtp->last_target_hidden, device);
        }
    }
    return std::move(writer).finish();
}

TextSessionState decode_session(const std::vector<SessionBlockPayload>& payloads,
                                const std::vector<std::int64_t>& tokens, std::size_t block_size) {
    if (tokens.empty() || tokens.size() > UINT32_MAX || !block_size ||
        payloads.size() != (tokens.size() - 1) / block_size + 1)
        throw CudaSessionStateError("invalid latent attention checkpoint length");
    struct Fragments {
        std::vector<tensor::Tensor> kv, index;
    };
    std::vector<Fragments> fragments;
    TextSessionState state;
    state.tokens = tokens;
    state.cache_pos = static_cast<std::int64_t>(tokens.size());
    auto& snapshot = state.payload.emplace<Snapshot>();
    for (std::size_t index = 0; index < payloads.size(); ++index) {
        if (!payloads[index])
            throw CudaSessionStateError("missing latent attention checkpoint page");
        SessionBlockReader reader(*payloads[index]);
        const auto header = read_page(reader);
        const auto start = index * block_size, end = start + header.count;
        const bool terminal = index + 1 == payloads.size(), complete = (header.flags & exact_flag) != 0;
        if (header.start != start || header.count != std::min(block_size, tokens.size() - start) ||
            (index && header.layers != snapshot.layers.size()) || (terminal && !complete))
            throw CudaSessionStateError("invalid latent attention checkpoint page boundary");
        if (!index) {
            snapshot.layers.resize(header.layers);
            fragments.resize(header.layers);
        }
        for (std::size_t i = 0; i < snapshot.layers.size(); ++i) {
            auto& layer = snapshot.layers[i];
            auto& parts = fragments[i];
            const auto capacity = reader.scalar<std::int64_t>("latent capacity");
            const auto bits = reader.scalar<std::int32_t>("latent precision");
            const auto ring = reader.scalar<std::uint32_t>("latent ring");
            const auto index_capacity = reader.scalar<std::int64_t>("index capacity");
            const auto group = reader.scalar<std::int64_t>("index group size");
            if (capacity <= 0 || ring > 1 || (!ring && capacity < std::int64_t(end)) ||
                (bits && (ring || bits < 2 || bits > 8)) || group < 0 || group > 64 ||
                (group ? index_capacity < std::int64_t(end / group) : index_capacity != 0) ||
                (index && (layer.ring != bool(ring) || layer.kv_bits != bits || layer.index_group_size != group)))
                throw CudaSessionStateError("inconsistent latent attention checkpoint layout");
            layer.ring = ring != 0;
            layer.kv_bits = bits;
            layer.kv_capacity = capacity;
            layer.index_capacity = index_capacity;
            layer.index_group_size = group;
            if (!ring || complete) {
                if (ring && !terminal)
                    reader.skip_tensor();
                else {
                    auto kv = reader.tensor().first;
                    const auto target = reader.tensor_device();
                    if ((!target.is_cuda() && !target.is_metal()) ||
                        ((snapshot.device.is_cuda() || snapshot.device.is_metal()) && snapshot.device != target))
                        throw CudaSessionStateError("inconsistent latent attention checkpoint device");
                    snapshot.device = target;
                    if (!valid_rows(kv, bits ? tensor::kInt32 : tensor::kFloat16, ring ? capacity : header.count))
                        throw CudaSessionStateError("invalid latent attention KV page");
                    if (ring)
                        layer.kv = std::move(kv);
                    else
                        parts.kv.push_back(std::move(kv));
                }
            }
            if (group) {
                const auto count = end / group - start / group;
                if (count) {
                    auto records = reader.tensor().first;
                    if (reader.tensor_device() != snapshot.device ||
                        !valid_rows(records, snapshot.device.is_metal() ? tensor::kFloat16 : tensor::kInt16, count))
                        throw CudaSessionStateError("invalid latent attention index page");
                    parts.index.push_back(std::move(records));
                }
                if (complete) {
                    if (terminal) {
                        layer.pending_values = reader.tensor().first;
                        layer.pending_logits = reader.tensor().first;
                    } else {
                        reader.skip_tensor();
                        reader.skip_tensor();
                    }
                }
            }
            if (complete)
                layer.selection = read_optional(reader, terminal);
            if (terminal) {
                if (!ring)
                    layer.kv = concatenate_session_tensors(parts.kv, 1);
                if (!parts.index.empty())
                    layer.records = concatenate_session_tensors(parts.index, 1);
                layer.tensors([&](const tensor::Tensor& tensor) { state.bytes += tensor.nbytes(); });
                parts = {};
            }
        }
        if (complete) {
            const auto delta = reader.scalar<std::int64_t>("position delta");
            const auto count = reader.scalar<std::uint32_t>("Engram context length");
            if (count > 65536)
                throw CudaSessionStateError("invalid Engram context length");
            if (terminal) {
                state.decode_position_delta = delta;
                for (std::uint32_t i = 0; i < count; ++i)
                    snapshot.engram_context.push_back(reader.scalar<std::int64_t>("Engram context token"));
                state.bytes += count * sizeof(std::int64_t);
            } else
                reader.skip(count * sizeof(std::int64_t), "Engram context");
            if (header.flags & predictor_flag) {
                if (terminal) {
                    auto& draft = state.mtp.emplace();
                    draft.cache_pos = state.cache_pos;
                    draft.last_target_hidden = reader.tensor().first;
                    draft.last_target_hidden_destination = reader.tensor_device();
                    draft.bytes = draft.last_target_hidden.nbytes();
                    state.bytes += draft.bytes;
                } else
                    reader.skip_tensor();
            }
        }
        reader.expect_end();
    }
    return state;
}

} // namespace tyloi::models::hy4_flash
