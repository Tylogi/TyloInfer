#pragma once

#include "../request.h"

namespace tyloi::engine {
class MfqTokenizer;

namespace deepseek {
void prepare_prefix(const std::string& model_type, const MfqTokenizer& tokenizer, const InferenceInput& input,
                    InferenceRequest& work);
void prepare_media(const MfqTokenizer& tokenizer, std::int32_t vocabulary, std::vector<std::int64_t>& prompt,
                   MfqMultimodalInput& media, bool v41);
} // namespace deepseek

namespace minicpm {
void prepare_media(const MfqTokenizer& tokenizer, const std::vector<std::int64_t>& prompt, MfqMultimodalInput& media);
void prepare_duplex_session(const MfqTokenizer& tokenizer, const std::string& system_prompt,
                            MfqDuplexSessionParams& parameters);
void prepare_duplex_step(const MfqTokenizer& tokenizer, const std::string& text, MfqDuplexStepInput& step);
} // namespace minicpm
} // namespace tyloi::engine
