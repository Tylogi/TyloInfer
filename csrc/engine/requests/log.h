#pragma once

// Logging bridge for requests/ internal translation units.
// SPDX-License-Identifier: Apache-2.0

#include "ggml-impl.h"

#define TYLOINFER_TEXT_LOG(...) GGML_LOG(__VA_ARGS__)
#define TYLOINFER_TEXT_LOG_INFO(...) GGML_LOG_INFO(__VA_ARGS__)
#define TYLOINFER_TEXT_LOG_WARN(...) GGML_LOG_WARN(__VA_ARGS__)
#define TYLOINFER_TEXT_LOG_ERROR(...) GGML_LOG_ERROR(__VA_ARGS__)
#define TYLOINFER_TEXT_LOG_DEBUG(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define TYLOINFER_TEXT_LOG_CONT(...) GGML_LOG_CONT(__VA_ARGS__)

#define LOG_DBG(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define LOG_INF(...) GGML_LOG_INFO(__VA_ARGS__)
#define LOG_WRN(...) GGML_LOG_WARN(__VA_ARGS__)
#define LOG_ERR(...) GGML_LOG_ERROR(__VA_ARGS__)
#define LOG_DBGV(verbosity, ...) GGML_LOG_DEBUG(__VA_ARGS__)
#define LOG_INFV(verbosity, ...) GGML_LOG_INFO(__VA_ARGS__)
#define LOG_WRNV(verbosity, ...) GGML_LOG_WARN(__VA_ARGS__)
#define LOG_ERRV(verbosity, ...) GGML_LOG_ERROR(__VA_ARGS__)
