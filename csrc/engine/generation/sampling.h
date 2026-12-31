#pragma once

#include "engine/ops/ops.h"
#include "engine/requests/sampling.h"

#include <cstdint>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <vector>
#include <random>
#include <stdexcept>
#include <utility>

namespace tyloi::engine {

// CPU reference sampling used by evaluators that require float arithmetic and
// their supplied RNG. Temperature and penalties have already been applied.
template <class Rng>
std::int64_t sample_top_k_top_p(std::span<const float> logits, std::int64_t top_k, double top_p,
                                std::int64_t minimum_keep, Rng& rng) {
    if (logits.empty() || top_k <= 0 || top_k > static_cast<std::int64_t>(logits.size()) ||
        !(top_p > 0.0 && top_p <= 1.0) || minimum_keep < 0 || minimum_keep > top_k)
        throw std::invalid_argument("invalid reference sampling geometry");
    const auto maximum = *std::max_element(logits.begin(), logits.end());
    if (!std::isfinite(maximum))
        throw std::invalid_argument("no finite sampling scores");
    std::vector<std::pair<float, std::int64_t>> probabilities;
    probabilities.reserve(logits.size());
    float sum = 0.0F;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const auto probability = std::exp(logits[i] - maximum);
        probabilities.emplace_back(probability, i);
        sum += probability;
    }
    if (!std::isfinite(sum) || sum <= 0.0F)
        throw std::invalid_argument("invalid sampling probabilities");
    for (auto& probability : probabilities)
        probability.first /= sum;
    std::sort(probabilities.begin(), probabilities.end(),
              [](const auto& left, const auto& right) { return left.first > right.first; });
    std::vector<float> kept_probabilities;
    std::vector<std::int64_t> kept_indices;
    kept_probabilities.reserve(top_k);
    kept_indices.reserve(top_k);
    float cumulative = 0.0F;
    for (const auto& probability : probabilities) {
        if (static_cast<std::int64_t>(kept_probabilities.size()) < minimum_keep ||
            (cumulative < static_cast<float>(top_p) && static_cast<std::int64_t>(kept_probabilities.size()) < top_k)) {
            cumulative += probability.first;
            kept_probabilities.push_back(probability.first);
            kept_indices.push_back(probability.second);
        } else
            break;
    }
    const float kept_sum = std::accumulate(kept_probabilities.begin(), kept_probabilities.end(), 0.0F);
    for (auto& probability : kept_probabilities)
        probability /= kept_sum;
    std::uniform_real_distribution<float> distribution(0.0F, 1.0F);
    const float sample = distribution(rng);
    float selected_sum = 0.0F;
    for (std::size_t i = 0; i < kept_probabilities.size(); ++i) {
        selected_sum += kept_probabilities[i];
        if (sample <= selected_sum)
            return kept_indices[i];
    }
    return kept_indices.back();
}

class Sampler {
  public:
    using Params = SamplingParams;

    explicit Sampler(Params params, tensor::Device device)
        : params_(std::move(params)), rng_(params_.seed),
          random_host_(ops::empty(
              {1},
              tensor::TensorOptions().dtype(tensor::kFloat32).device(tensor::kCPU).pinned_memory(device.is_cuda()))),
          random_device_(ops::empty({1}, tensor::TensorOptions().dtype(tensor::kFloat32).device(device))) {
        if (params_.top_k < 0)
            throw std::invalid_argument("top_k must be non-negative");
    }

    const Params& params() const noexcept { return params_; }
    bool greedy() const noexcept { return params_.temperature <= 0.0 || params_.top_k == 1; }
    bool has_penalties() const noexcept {
        return params_.presence_penalty != 0.0 || params_.frequency_penalty != 0.0 || params_.repetition_penalty != 1.0;
    }
    void reset_seed(std::uint64_t seed) {
        params_.seed = seed;
        rng_.seed(seed);
    }
    void discard_random(std::uint64_t draws) { rng_.discard(draws); }
    float next_uniform_float() {
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        return uniform(rng_);
    }
    double next_uniform() { return std::generate_canonical<double, 53>(rng_); }
    tensor::Tensor& random_host() noexcept { return random_host_; }
    const tensor::Tensor& device_random() const noexcept { return random_device_; }
    const tensor::Tensor& next_random() {
        ops::fill(random_host_, next_uniform_float());
        return random_host_;
    }
    tensor::Tensor sample(const tensor::Tensor& logits) {
        if (greedy())
            return ops::sample_greedy(logits);
        const auto& random = next_random();
        if (random_device_.device().is_metal())
            random_device_ = ops::copy(random, random_device_.device());
        else
            ops::copy_into(random_device_, random);
        return ops::sample_stochastic(logits, random_device_, params_.temperature, params_.top_k, params_.top_p);
    }
    tensor::Tensor sample(tensor::Tensor& logits, const tensor::Tensor& counts) {
        if (has_penalties())
            apply_penalties(logits, counts);
        return sample(logits);
    }
    void apply_penalties(tensor::Tensor& logits, const tensor::Tensor& counts) {
        ops::apply_penalties(logits, counts, params_.presence_penalty, params_.frequency_penalty,
                             params_.repetition_penalty);
    }

  private:
    Params params_;
    std::mt19937_64 rng_;
    tensor::Tensor random_host_, random_device_;
};

inline tensor::Tensor sample_logits(Sampler& sampler, tensor::Tensor logits, const tensor::Tensor& counts,
                                    const TokenConstraintPtr& token_constraint = {}) {
    logits = ops::reshape(ops::contiguous(logits), {1, -1});
    if (sampler.has_penalties())
        sampler.apply_penalties(logits, counts);

    if (!token_constraint)
        return sampler.sample(logits);

    // A legal argmax is unchanged by masking. Stochastic truncation must
    // instead rank only legal tokens, and consume exactly one draw.
    if (sampler.greedy()) {
        auto next = sampler.sample(logits);
        const auto token = ops::item(next);
        if (token_constraint->allows(token)) {
            token_constraint->accept(token);
            return next;
        }
    }
    auto masked = ops::constrain(logits, token_constraint);
    auto next = sampler.sample(ops::contiguous(ops::copy(masked, logits.device())));
    const auto token = ops::item(next);
    if (!token_constraint->allows(token))
        throw std::runtime_error("constrained sampler returned an invalid token");
    token_constraint->accept(token);
    return next;
}

// Condition each target distribution on its proposed prefix before computing
// acceptance and residual probabilities. Only the verifier advances the live
// cursor. Transfer the whole window once, including the bonus row.
inline tensor::Tensor constrain_verification(const tensor::Tensor& logits, std::span<const std::int32_t> drafts,
                                             const TokenConstraintPtr& constraint) {
    if (logits.dim() != 2 || logits.size(0) != std::int64_t(drafts.size()) + 1 || logits.size(1) <= 0)
        throw std::invalid_argument("invalid constrained verification window");
    const auto vocab = logits.size(1);
    auto cursor = constraint->clone();
    if (!cursor)
        throw std::logic_error("verification constraint cursor is unavailable");
    auto rows = ops::read_floats(logits);
    for (std::size_t i = 0; i <= drafts.size(); ++i) {
        cursor->apply(rows.data() + i * vocab, vocab);
        // The first illegal draft has zero acceptance probability.
        if (i == drafts.size() || !cursor->allows(drafts[i]))
            break;
        cursor->accept(drafts[i]);
    }
    return ops::reshape(ops::tensor(rows, logits.device()), {logits.size(0), vocab});
}

} // namespace tyloi::engine
