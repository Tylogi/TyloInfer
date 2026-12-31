#include "engine/models/minicpmo45/text/model.h"
#include "engine/models/minicpmo45/text/state.h"
#include "engine/models/minicpmo45/vision.h"
#include "engine/models/minicpmo45/audio.h"
#include "engine/models/common/vision/prepare.h"
#include "engine/requests/media.h"

namespace tyloi::cuda::minicpmo45::text {
namespace vision = tyloi::models::vision;
namespace {

StepSequence<tensor::Tensor> encode(const Model& model, const engine::MultimodalInput& media, tensor::Device device) {
    auto pixels = tyloi::ops::reshape(tyloi::ops::tensor(media.pixel_values, device), media.pixel_shape);
    auto mask = cuda::tensor(media.patch_mask).reshape(media.patch_mask_shape).to(tensor::kBool);
    auto sizes = cuda::tensor(media.target_sizes).reshape(media.target_sizes_shape);
    auto steps = model.vision->forward_steps(pixels, tensor::Tensor(mask), tensor::Tensor(sizes));
    while (auto step = steps.next()) {
        if (!step.value) {
            co_yield std::move(step);
            continue;
        }
        auto projected = model.resampler->forward(*step.value, tensor::Tensor(sizes));
        co_yield tyloi::ops::reshape(projected, {-1, model.config.hidden_size});
    }
}

} // namespace

StepSequence<models::Prepared> Model::prepare(const std::vector<int64_t>& tokens, const engine::MultimodalInput& media,
                                              models::State& value) const {
    auto* state = dynamic_cast<State*>(&value);
    if (!state || !state->belongs_to(*this))
        throw std::invalid_argument("MiniCPM-o state belongs to a different model");
    if (!vision || !resampler || !audio)
        throw std::invalid_argument("model has no multimodal component");
    const tensor::Device device{tensor::kCUDA, primary};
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
        tensor::Tensor features;
        auto encoding = encode(*this, media, device);
        while (auto step = encoding.next()) {
            if (step.layer || step.graph)
                throw std::logic_error("vision encoding does not support layer or graph events");
            if (step.workspace)
                co_yield *step.workspace;
            else if (step.value)
                features = std::move(*step.value);
            else
                co_yield step.state;
        }
        if (!features || features.dim() != 2 || features.size(0) != count * queries ||
            features.size(1) != config.hidden_size)
            throw std::invalid_argument("vision features do not match the placeholder count or embedding width");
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
        auto steps = audio->forward_steps(features, tensor::Tensor(lengths), audio_state, false);
        tensor::Tensor encoded;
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
