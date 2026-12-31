#pragma once

// GGUF metadata adapter for the integrated tokenizer.
// Portions derived from ggml-org/llama.cpp.
// SPDX-License-Identifier: MIT

#include "gguf.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace tyloi::engine {

enum class GgufKey {
    general_architecture,
    general_name,
    vocab_size,
    tokenizer_model,
    tokenizer_pre,
    tokenizer_list,
    tokenizer_token_type,
    tokenizer_token_type_count,
    tokenizer_scores,
    tokenizer_merges,
    tokenizer_bos_id,
    tokenizer_eos_id,
    tokenizer_eog_ids,
    tokenizer_eot_id,
    tokenizer_eom_id,
    tokenizer_unk_id,
    tokenizer_sep_id,
    tokenizer_pad_id,
    tokenizer_mask_id,
    tokenizer_add_bos,
    tokenizer_add_eos,
    tokenizer_add_sep,
    tokenizer_add_prefix,
    tokenizer_remove_extra_ws,
    tokenizer_precompiled_charsmap,
    tokenizer_normalizer_lowercase,
    tokenizer_normalizer_strip_accents,
    tokenizer_fim_pre_id,
    tokenizer_fim_suf_id,
    tokenizer_fim_mid_id,
    tokenizer_fim_pad_id,
    tokenizer_fim_rep_id,
    tokenizer_fim_sep_id,
    tokenizer_suppress_tokens,
    tokenizer_prefix_id,
    tokenizer_suffix_id,
    tokenizer_middle_id,
};

struct GgufKeys {
    explicit GgufKeys(std::string architecture = {}) : architecture(std::move(architecture)) {}

    std::string operator()(GgufKey key) const {
        switch (key) {
        case GgufKey::general_architecture:
            return "general.architecture";
        case GgufKey::general_name:
            return "general.name";
        case GgufKey::vocab_size:
            return (architecture.empty() ? "unknown" : architecture) + ".vocab_size";
        case GgufKey::tokenizer_model:
            return "tokenizer.ggml.model";
        case GgufKey::tokenizer_pre:
            return "tokenizer.ggml.pre";
        case GgufKey::tokenizer_list:
            return "tokenizer.ggml.tokens";
        case GgufKey::tokenizer_token_type:
            return "tokenizer.ggml.token_type";
        case GgufKey::tokenizer_token_type_count:
            return "tokenizer.ggml.token_type_count";
        case GgufKey::tokenizer_scores:
            return "tokenizer.ggml.scores";
        case GgufKey::tokenizer_merges:
            return "tokenizer.ggml.merges";
        case GgufKey::tokenizer_bos_id:
            return "tokenizer.ggml.bos_token_id";
        case GgufKey::tokenizer_eos_id:
            return "tokenizer.ggml.eos_token_id";
        case GgufKey::tokenizer_eog_ids:
            return "tokenizer.ggml.eog_token_ids";
        case GgufKey::tokenizer_eot_id:
            return "tokenizer.ggml.eot_token_id";
        case GgufKey::tokenizer_eom_id:
            return "tokenizer.ggml.eom_token_id";
        case GgufKey::tokenizer_unk_id:
            return "tokenizer.ggml.unknown_token_id";
        case GgufKey::tokenizer_sep_id:
            return "tokenizer.ggml.seperator_token_id";
        case GgufKey::tokenizer_pad_id:
            return "tokenizer.ggml.padding_token_id";
        case GgufKey::tokenizer_mask_id:
            return "tokenizer.ggml.mask_token_id";
        case GgufKey::tokenizer_add_bos:
            return "tokenizer.ggml.add_bos_token";
        case GgufKey::tokenizer_add_eos:
            return "tokenizer.ggml.add_eos_token";
        case GgufKey::tokenizer_add_sep:
            return "tokenizer.ggml.add_sep_token";
        case GgufKey::tokenizer_add_prefix:
            return "tokenizer.ggml.add_space_prefix";
        case GgufKey::tokenizer_remove_extra_ws:
            return "tokenizer.ggml.remove_extra_whitespaces";
        case GgufKey::tokenizer_precompiled_charsmap:
            return "tokenizer.ggml.precompiled_charsmap";
        case GgufKey::tokenizer_normalizer_lowercase:
            return "tokenizer.ggml.normalizer.lowercase";
        case GgufKey::tokenizer_normalizer_strip_accents:
            return "tokenizer.ggml.normalizer.strip_accents";
        case GgufKey::tokenizer_fim_pre_id:
            return "tokenizer.ggml.fim_pre_token_id";
        case GgufKey::tokenizer_fim_suf_id:
            return "tokenizer.ggml.fim_suf_token_id";
        case GgufKey::tokenizer_fim_mid_id:
            return "tokenizer.ggml.fim_mid_token_id";
        case GgufKey::tokenizer_fim_pad_id:
            return "tokenizer.ggml.fim_pad_token_id";
        case GgufKey::tokenizer_fim_rep_id:
            return "tokenizer.ggml.fim_rep_token_id";
        case GgufKey::tokenizer_fim_sep_id:
            return "tokenizer.ggml.fim_sep_token_id";
        case GgufKey::tokenizer_suppress_tokens:
            return "tokenizer.ggml.suppress_tokens";
        case GgufKey::tokenizer_prefix_id:
            return "tokenizer.ggml.prefix_token_id";
        case GgufKey::tokenizer_suffix_id:
            return "tokenizer.ggml.suffix_token_id";
        case GgufKey::tokenizer_middle_id:
            return "tokenizer.ggml.middle_token_id";
        }
        throw std::runtime_error("unknown tokenizer metadata key");
    }

    std::string architecture;
};

struct GgufLoader {
    GgufLoader(gguf_context* metadata, GgufKeys keys) : metadata(metadata), keys(std::move(keys)) {}

    template <typename T> bool get_key(const std::string& key, T& result, bool required = true) const {
        const int index = gguf_find_key(metadata, key.c_str());
        if (index < 0) {
            if (required)
                throw std::runtime_error("GGUF key not found: " + key);
            return false;
        }
        const gguf_type type = gguf_get_kv_type(metadata, index);
        if constexpr (std::is_same_v<T, std::string>) {
            if (type != GGUF_TYPE_STRING)
                throw std::runtime_error("GGUF key is not a string: " + key);
            result = gguf_get_val_str(metadata, index);
        } else if constexpr (std::is_same_v<T, bool>) {
            if (type != GGUF_TYPE_BOOL)
                throw std::runtime_error("GGUF key is not a bool: " + key);
            result = gguf_get_val_bool(metadata, index);
        } else if constexpr (std::is_same_v<T, uint32_t>) {
            if (type == GGUF_TYPE_UINT32)
                result = gguf_get_val_u32(metadata, index);
            else if (type == GGUF_TYPE_INT32)
                result = static_cast<uint32_t>(gguf_get_val_i32(metadata, index));
            else
                throw std::runtime_error("GGUF key is not a 32-bit integer: " + key);
        } else {
            static_assert(!sizeof(T), "unsupported GGUF metadata type");
        }
        return true;
    }

    template <typename T> bool get_key(GgufKey key, T& result, bool required = true) const {
        return get_key(keys(key), result, required);
    }

    gguf_context* metadata;
    GgufKeys keys;
};

} // namespace tyloi::engine
