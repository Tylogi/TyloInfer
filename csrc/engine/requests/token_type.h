#pragma once

// GGUF tokenizer.ggml.token_type values, shared with the C vocabulary reader.
// Portions derived from ggml-org/llama.cpp. SPDX-License-Identifier: MIT
enum mfq_text_token_type {
    TYLOINFER_TEXT_TOKEN_TYPE_UNDEFINED = 0,
    TYLOINFER_TEXT_TOKEN_TYPE_NORMAL = 1,
    TYLOINFER_TEXT_TOKEN_TYPE_UNKNOWN = 2,
    TYLOINFER_TEXT_TOKEN_TYPE_CONTROL = 3,
    TYLOINFER_TEXT_TOKEN_TYPE_USER_DEFINED = 4,
    TYLOINFER_TEXT_TOKEN_TYPE_UNUSED = 5,
    TYLOINFER_TEXT_TOKEN_TYPE_BYTE = 6,
};
