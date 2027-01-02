#include "engine/models/session/codec.h"
#include "engine/models/session/cache.h"
#include "engine/models/session/snapshot.h"
#include "engine/models/deepseek_v41/session_codec.h"
#include "engine/models/hy4_flash/session_codec.h"
#include "engine/models/qwen4/session_codec.h"
#include "engine/models/source/model.h"
#include "engine/io/path.h"
#include "engine/weights/source/meta.h"
#include "engine/io/read_window.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <filesystem>
#include <sstream>
#include <stdexcept>

namespace {

bool has_magic(const SessionBlockPayload& payload, const SessionBlockMagic::Tag& magic) {
    return payload && payload->size() >= magic.size() && std::equal(magic.begin(), magic.end(), payload->begin());
}

} // namespace

namespace tyloi::models {

std::string prefix_cache_compatibility_key(const tyloi::ModelSource& source, int64_t max_position_embeddings,
                                           tensor::Device device, std::string_view kv_fingerprint,
                                           std::string* legacy_key) {
    if (!device.is_cuda() && !device.is_metal())
        throw std::invalid_argument("prefix cache requires a supported device");
    std::error_code error;
    const auto canonical_location = [&](const auto& path) {
        const auto location = std::filesystem::canonical(path, error).generic_u8string();
        if (error)
            throw std::runtime_error("cannot resolve prefix cache source: " + error.message());
        return std::string(location.begin(), location.end());
    };
    std::ostringstream key;
    std::string locations;
    const auto backend = device.is_cuda() ? "cuda" : "metal";
    const bool qwen4 = source.architecture() == "qwen4_moe" || source.architecture() == "qwen4_moe_text";
    key << "mfq-" << backend << "-prefix\n"
        << "codec=" << backend << '-'
        << (qwen4                                     ? "qwen4-session"
            : source.architecture() == "qwen4_exp"    ? "qwen4-exp-session"
            : source.architecture() == "deepseek_v41" ? "deepseek-v41-session"
                                                      : "full-attention-kv")
        << '\n'
        << "context=" << max_position_embeddings << '\n'
        << "architecture=" << source.architecture() << '\n';
    if (!kv_fingerprint.empty())
        key << "kv=" << kv_fingerprint << '\n';
    for (std::size_t index = 0; index < source.source_paths().size(); ++index) {
        const auto path = tyloi::io::native_path(source.source_paths()[index]);
        locations.append(canonical_location(path));
        locations.push_back('\0');
        const auto size = std::filesystem::file_size(path, error);
        if (error) {
            throw std::runtime_error("cannot identify model source for prefix cache: " + error.message());
        }
        const auto modified = std::filesystem::last_write_time(path, error);
        if (error) {
            throw std::runtime_error("cannot identify model source timestamp: " + error.message());
        }
        const auto modified_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(modified.time_since_epoch()).count();
        key << "source=" << index << ':' << io::path_to_utf8(path.filename()) << ':' << size << ':' << modified_ns
            << '\n';
    }
    if (const auto* checkpoint = source.checkpoint_metadata()) {
        std::ostringstream assets;
        const auto root = checkpoint->root.generic_u8string();
        assets << std::string(root.begin(), root.end()) << '\0' << checkpoint->source_prefix << '\0'
               << cache::block_hash_hex(cache::sha256(checkpoint->effective_config));
        for (const auto& [name, file] : checkpoint->sidecars) {
            const auto path = tyloi::io::native_path(file);
            const auto location = canonical_location(path);
            const auto size = std::filesystem::file_size(path, error);
            if (error)
                throw std::runtime_error("cannot identify prefix cache asset: " + error.message());
            assets << '\0' << name << '\0' << location << '\0' << size << ':';
            // Hash small configuration files even if an edit preserves file size and mtime.
            auto extension = io::path_to_utf8(path.extension());
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            if (size <= (16u << 20) && (extension == ".json" || extension == ".jinja")) {
                const auto data = tyloi::weights::read_file(path, 16u << 20);
                assets << cache::block_hash_hex(cache::sha256(data.data(), data.size()));
            } else {
                const auto modified = std::filesystem::last_write_time(path, error);
                if (error)
                    throw std::runtime_error("cannot identify prefix cache asset timestamp: " + error.message());
                assets << modified.time_since_epoch().count();
            }
        }
        key << "assets=" << cache::block_hash_hex(cache::sha256(assets.str())) << '\n';
    }
    for (const auto& tensor : source.tensors()) {
        key << "tensor=" << tensor.name << ':' << tensor.dtype << ':' << tensor.nbytes << '\n';
    }
    if (legacy_key)
        *legacy_key = key.str();
    if (!locations.empty())
        key << "sources=" << cache::block_hash_hex(cache::sha256(locations)) << '\n';
    return key.str();
}

TextSessionState SessionOps::decode(const std::vector<SessionBlockPayload>& payloads,
                                    const std::vector<std::int64_t>& tokens, std::size_t block_size) {
    if (!payloads.empty() && has_magic(payloads.front(), SessionBlockMagic::qwen4_exp))
        return tyloi::models::qwen4::decode_session(tyloi::models::qwen4::Variant::preview, payloads, tokens,
                                                    block_size);
    if (!payloads.empty() && has_magic(payloads.front(), SessionBlockMagic::deepseek))
        return tyloi::models::deepseek_v41::decode_session(payloads, tokens, block_size);
    if (!payloads.empty() && has_magic(payloads.front(), SessionBlockMagic::hybrid))
        return decode_hybrid_paged_session(payloads, tokens, block_size);
    if (!payloads.empty() && has_magic(payloads.front(), SessionBlockMagic::hy4))
        return hy4_flash::decode_session(payloads, tokens, block_size);
    if (!payloads.empty() && has_magic(payloads.front(), SessionBlockMagic::qwen4))
        return tyloi::models::qwen4::decode_session(tyloi::models::qwen4::Variant::released, payloads, tokens,
                                                    block_size);
    return decode_paged_session(payloads, tokens, block_size);
}

TextSessionState SessionOps::load_prefix(tyloi::cache::PrefixBlockStore& cache,
                                         std::vector<tyloi::cache::BlockHash>& blocks,
                                         const std::vector<std::int64_t>& prompt, bool borrow) {
    if (blocks.empty())
        return {};
    if (borrow) {
        if (const auto first = cache.borrow(blocks.front()); first && first->payload_bytes >= 8) {
            std::array<std::uint8_t, 8> magic{};
            first->read_range_into(0, magic.data(), magic.size());
            if (magic == SessionBlockMagic::qwen4_exp)
                return tyloi::models::qwen4::decode_prefix(tyloi::models::qwen4::Variant::preview, cache, blocks,
                                                           prompt);
            if (magic == SessionBlockMagic::qwen4)
                return tyloi::models::qwen4::decode_prefix(tyloi::models::qwen4::Variant::released, cache, blocks,
                                                           prompt);
        }
    }
    const auto block_size = cache.block_size_tokens();
    auto payloads = cache.load_prefix(blocks);
    payloads.resize(decodable_blocks(payloads));
    blocks.resize(payloads.size());
    if (payloads.empty())
        return {};
    std::size_t matched = 0;
    for (const auto& payload : payloads) {
        const auto count = token_count(payload);
        if (!count || count > block_size || count > prompt.size() - matched)
            throw CudaSessionStateError("invalid paged prefix token count");
        matched += count;
    }
    const std::vector<std::int64_t> tokens(prompt.begin(), prompt.begin() + matched);
    return decode(payloads, tokens, block_size);
}

SessionBlockPayload SessionOps::encode(const Snapshot& state, std::size_t block_size, std::size_t index) {
    if (!block_size || !state.media_spans.empty())
        throw std::invalid_argument("invalid paged text session boundary");
    // Borrowed prefix images retain immutable file versions. Serializing one
    // block visits adjacent small KV/index ranges; share the existing bounded
    // read window across every codec without retaining another payload cache.
    tyloi::io::ScopedFileReadWindow reads;
    if (state.kind() == TextSessionStateKind::Qwen4 || state.kind() == TextSessionStateKind::Qwen4Exp)
        return tyloi::models::qwen4::encode_block(state, block_size, index);
    if (state.kind() == TextSessionStateKind::DeepseekV41)
        return tyloi::models::deepseek_v41::encode_block(state, block_size, index);
    if (state.kind() == TextSessionStateKind::HybridAttention)
        return encode_hybrid_paged_block(state, block_size, index);
    if (state.kind() == TextSessionStateKind::Hy4Flash)
        return hy4_flash::encode_block(state, block_size, index);
    return encode_paged_block(state, block_size, index);
}

bool SessionOps::paged_mtp(const Snapshot& state) {
    if (state.kind() == TextSessionStateKind::HybridAttention && state.mtp)
        return std::holds_alternative<std::vector<KvSnapshot>>(state.mtp->payload);
    return state.kind() == TextSessionStateKind::Qwen4 || state.kind() == TextSessionStateKind::Qwen4Exp ||
           state.kind() == TextSessionStateKind::DeepseekV41 || state.kind() == TextSessionStateKind::Hy4Flash;
}

bool SessionOps::partial_blocks(const Snapshot& state) {
    return paged_mtp(state) || state.kind() == TextSessionStateKind::HybridAttention ||
           state.kind() == TextSessionStateKind::FullAttention;
}

bool SessionOps::paged_media(const Snapshot& state) { return state.kind() == TextSessionStateKind::DeepseekV41; }

bool SessionOps::checkpoint_needs_update(const SessionBlockPayload& payload, const Snapshot& state) {
    if (state.kind() == TextSessionStateKind::HybridAttention)
        return !hybrid_paged_exact(payload, state.mtp.has_value());
    if (state.kind() == TextSessionStateKind::Hy4Flash)
        return !hy4_flash::exact(payload, state.mtp.has_value());
    if (state.kind() == TextSessionStateKind::Qwen4 || state.kind() == TextSessionStateKind::Qwen4Exp)
        return tyloi::models::qwen4::checkpoint_needs_update(payload, state);
    if (state.kind() != TextSessionStateKind::DeepseekV41)
        return false;
    return tyloi::models::deepseek_v41::checkpoint_needs_update(payload, state);
}

std::size_t SessionOps::decodable_blocks(const std::vector<SessionBlockPayload>& payloads, bool predictor) {
    return paged_decodable_blocks(payloads, predictor);
}

std::size_t SessionOps::token_count(const SessionBlockPayload& payload) { return paged_payload_tokens(payload); }

} // namespace tyloi::models

size_t paged_payload_tokens(const SessionBlockPayload& payload) {
    if (!payload)
        throw CudaSessionStateError("null CUDA prefix block");
    SessionBlockReader reader(*payload);
    std::array<uint8_t, 8> magic{};
    reader.raw(magic.data(), magic.size(), "magic");
    if (magic != SessionBlockMagic::qwen4_exp && magic != SessionBlockMagic::qwen4 &&
        magic != SessionBlockMagic::full && magic != SessionBlockMagic::deepseek &&
        magic != SessionBlockMagic::hybrid && magic != SessionBlockMagic::hy4)
        throw CudaSessionStateError("invalid CUDA prefix block header");
    (void)reader.scalar<uint32_t>("start");
    return reader.scalar<uint32_t>("count");
}
size_t paged_decodable_blocks(const std::vector<SessionBlockPayload>& payloads, bool predictor) {
    for (size_t count = payloads.size(); count > 0; --count) {
        const auto& payload = payloads[count - 1];
        (void)paged_payload_tokens(payload);
        if (has_magic(payload, SessionBlockMagic::full))
            return predictor ? 0 : count;
        if (has_magic(payload, SessionBlockMagic::deepseek)) {
            if (tyloi::models::deepseek_v41::exact(payload, predictor))
                return count;
            continue;
        }
        if (has_magic(payload, SessionBlockMagic::hybrid)) {
            if (hybrid_paged_exact(payload, predictor))
                return count;
            continue;
        }
        if (has_magic(payload, SessionBlockMagic::hy4)) {
            if (tyloi::models::hy4_flash::exact(payload, predictor))
                return count;
            continue;
        }
        if (has_magic(payload, SessionBlockMagic::qwen4)) {
            if (tyloi::models::qwen4::exact(tyloi::models::qwen4::Variant::released, payload, predictor))
                return count;
            continue;
        }
        if (has_magic(payload, SessionBlockMagic::qwen4_exp) &&
            tyloi::models::qwen4::exact(tyloi::models::qwen4::Variant::preview, payload, predictor))
            return count;
    }
    return 0;
}
