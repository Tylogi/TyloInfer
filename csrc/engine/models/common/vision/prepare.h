#pragma once

#include "engine/generation/sequence.h"
#include "engine/models/input.h"
#include "engine/state/media.h"

#include <span>
#include <string>

namespace tyloi::models {
class CausalModel;

namespace vision {

// The encoder is lazy. On a cache hit it must never upload pixels or stage weights.
StepSequence<Prepared> encode_cached(StepSequence<tensor::Tensor> encoder, cache::Media& images, std::string key,
                                     std::int64_t rows, std::int64_t width, tensor::Tensor& features,
                                     bool multi_media = false);

Prepared embed(const CausalModel& model, const std::vector<std::int64_t>& tokens, tensor::Device device);
void inject(Prepared& prompt, const tensor::Tensor& features, std::span<const std::int64_t> indices);
void inject(Prepared& prompt, const tensor::Tensor& features, std::int64_t begin, std::int64_t end);

} // namespace vision
} // namespace tyloi::models
