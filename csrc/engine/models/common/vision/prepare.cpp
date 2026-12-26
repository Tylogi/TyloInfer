#include "prepare.h"
#include "engine/models/causal_model.h"
#include "engine/ops/ops.h"

#include <array>
#include <stdexcept>

namespace tyloi::models::vision {
namespace {

void validate(const Tensor& features, std::int64_t rows, std::int64_t width) {
    if (!features || features.dim() != 2 || features.size(0) != rows || features.size(1) != width)
        throw std::invalid_argument("vision features do not match the placeholder count or embedding width");
}

Tensor as_embeddings(const Prepared& prompt, const Tensor& features, std::int64_t rows) {
    const auto& target = prompt.embeddings;
    if (!target || target.dim() != 3 || target.size(0) != 1 ||
        target.size(1) + std::int64_t(prompt.required_prefix_tokens) != std::int64_t(prompt.token_ids.size()))
        throw std::invalid_argument("media requires one embedding per uncached prompt token");
    validate(features, rows, target.size(2));
    return ops::unsqueeze(ops::cast(features, target.scalar_type()), 0);
}

} // namespace

StepSequence<Prepared> encode_cached(StepSequence<Tensor> encoder, cache::Media& images, std::string key,
                                     std::int64_t rows, std::int64_t width, Tensor& features, bool multi_media) {
    if (!multi_media) {
        const std::array<std::string, 1> current{key};
        images.retain(current);
    }
    features = images.find(key);
    if (features) {
        validate(features, rows, width);
        co_return;
    }
    Tensor result;
    while (auto step = encoder.next()) {
        if (step.layer || step.graph)
            throw std::logic_error("vision encoding does not support layer or graph events");
        if (step.workspace)
            co_yield *step.workspace;
        else if (step.value)
            result = std::move(*step.value);
        else
            co_yield step.state;
    }
    validate(result, rows, width);
    images.store(std::move(key), result);
    features = std::move(result);
}

Prepared embed(const CausalModel& model, const std::vector<std::int64_t>& tokens, Device device,
               std::size_t required_prefix) {
    if (required_prefix >= tokens.size())
        throw std::invalid_argument("a cached media prefix must leave at least one prompt token");
    Prepared prompt;
    prompt.token_ids = tokens;
    prompt.required_prefix_tokens = required_prefix;
    auto ids = ops::reshape(ops::tensor(std::span(tokens).subspan(required_prefix), device), {1, -1});
    prompt.embeddings = ops::contiguous(model.embedding(ids, device.index));
    return prompt;
}

void inject(Prepared& prompt, const Tensor& features, std::span<const std::int64_t> indices) {
    auto source = as_embeddings(prompt, features, std::int64_t(indices.size()));
    std::int64_t previous = -1;
    for (auto index : indices) {
        if (index <= previous || index >= prompt.embeddings.size(1))
            throw std::invalid_argument("media placeholder indices must be ordered and inside the prompt");
        previous = index;
    }
    auto index = ops::tensor(indices, prompt.embeddings.device());
    ops::index_copy(prompt.embeddings, 1, index, source);
}

void inject(Prepared& prompt, const Tensor& features, std::int64_t begin, std::int64_t end) {
    if (begin < 0 || end <= begin || end > std::int64_t(prompt.token_ids.size() - prompt.required_prefix_tokens))
        throw std::invalid_argument("media placeholder interval is outside the prompt");
    auto source = as_embeddings(prompt, features, end - begin);
    ops::copy_into(ops::slice(prompt.embeddings, 1, begin, end), source);
}

} // namespace tyloi::models::vision
