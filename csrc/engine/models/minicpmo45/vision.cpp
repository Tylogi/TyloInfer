#include "engine/models/minicpmo45/text/model.h"
#include "engine/models/minicpmo45/text/state.h"
#include "engine/models/minicpmo45/vision.h"
#include "engine/models/minicpmo45/audio.h"
#include "engine/models/common/vision/prepare.h"
#include "engine/requests/media.h"
#include "engine/state/session/prefix_blocks.h"

namespace tyloi::cuda::minicpmo45::text {
namespace vision = tyloi::models::vision;
namespace {

std::string media_cache_key(const MfqMultimodalInput& media) {
    const auto hash = [](const auto& values) {
        return cache::block_hash_hex(cache::sha256(values.data(), values.size() * sizeof(values[0])));
    };
    return "minicpmo45|" + hash(media.pixel_values) + hash(media.pixel_shape) + hash(media.patch_mask) +
           hash(media.patch_mask_shape) + hash(media.target_sizes) + hash(media.target_sizes_shape);
}

StepSequence<Tensor> encode(const Model& model, const MfqMultimodalInput& media, Device device) {
    auto pixels = tyloi::ops::reshape(tyloi::ops::tensor(media.pixel_values, device), media.pixel_shape);
    auto mask = cuda::tensor(media.patch_mask).reshape(media.patch_mask_shape).to(kBool);
    auto sizes = cuda::tensor(media.target_sizes).reshape(media.target_sizes_shape);
    auto steps = model.vision->forward_steps(pixels, Tensor(mask), Tensor(sizes));
    while (auto step = steps.next()) {
        if (!step.value) {
            co_yield std::move(step);
            continue;
        }
        auto projected = model.resampler->forward(*step.value, Tensor(sizes));
        co_yield tyloi::ops::reshape(projected, {-1, model.config.hidden_size});
    }
}

} // namespace

StepSequence<models::Prepared> Model::prepare(const std::vector<int64_t>& tokens, const MfqMultimodalInput& media,
                                              models::State& value) const {
    auto* state = dynamic_cast<State*>(&value);
    if (!state || !state->belongs_to(*this))
        throw std::invalid_argument("MiniCPM-o state belongs to a different model");
    if (!vision || !resampler || !audio)
        throw std::invalid_argument("model has no multimodal component");
    const Device device{kCUDA, primary};
    auto prompt = vision::embed(*this, tokens, device);
    const auto images = models::minicpmo45::media_bounds(media.image_bounds);
    if (!images.empty()) {
        const auto queries = resampler->query.size(0);
        const auto count = int64_t(images.size());
        if (media.pixel_shape.empty() || media.pixel_shape.front() != count)
            throw std::invalid_argument("MiniCPM-o image count does not match the prompt");
        for (const auto& bound : images) {
            if (bound.batch || bound.source >= count || bound.end > int64_t(tokens.size()) ||
                bound.end - bound.begin != queries)
                throw std::invalid_argument("MiniCPM-o image bound does not match encoded length");
        }
        Tensor features;
        const auto key = media_cache_key(media);
        auto encoding = vision::encode_cached(encode(*this, media, device), state->images, key, count * queries,
                                              config.hidden_size, features);
        while (auto step = encoding.next())
            co_yield std::move(step);
        for (const auto& bound : images) {
            auto first = bound.source * queries;
            auto image = tyloi::ops::slice(features, 0, first, first + queries);
            vision::inject(prompt, image, bound.begin, bound.end);
        }
        co_yield StepState::advanced;
    }

    const auto audios = models::minicpmo45::media_bounds(media.audio_bounds);
    if (!audios.empty()) {
        auto features =
            tyloi::ops::reshape(tyloi::ops::tensor(media.audio_features, device), media.audio_features_shape);
        auto lengths = cuda::tensor(media.audio_lengths);
        MiniCPMO45AudioEncoder::State audio_state(*audio);
        auto steps = audio->forward_steps(features, Tensor(lengths), audio_state, false);
        Tensor encoded;
        while (auto step = steps.next()) {
            if (step.value)
                encoded = std::move(*step.value);
            else
                co_yield step.state;
        }
        const auto pooled = MiniCPMO45AudioEncoder::pooled_lengths(lengths);
        for (const auto& bound : audios) {
            if (bound.batch || size_t(bound.source) >= pooled.size() || encoded.dim() != 3 ||
                bound.source >= encoded.size(0) || pooled[bound.source] > encoded.size(1))
                throw std::invalid_argument("MiniCPM-o audio bound source is out of range");
            auto item = tyloi::ops::select(encoded, 0, bound.source);
            vision::inject(prompt, tyloi::ops::slice(item, 0, 0, pooled[bound.source]), bound.begin, bound.end);
        }
        co_yield StepState::advanced;
    }
    prompt.positions = tyloi::ops::arange(0, int64_t(tokens.size()), device);
    co_yield std::move(prompt);
}

} // namespace tyloi::cuda::minicpmo45::text
