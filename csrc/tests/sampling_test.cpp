#include "engine/generation/sampling.h"

#include <array>
#include <cstdint>
#include <stdexcept>

namespace {

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

} // namespace

int main() {
    using tyloi::engine::Sampler;
    const tyloi::tensor::Device cpu(tyloi::tensor::DeviceType::cpu);
    tyloi::engine::SamplingParams stochastic;
    stochastic.seed = 42;
    Sampler first(stochastic, cpu), second(stochastic, cpu);
    require(!first.greedy() && !first.has_penalties(), "ordinary sampler selected an unexpected policy");
    require(first.next_uniform_float() == second.next_uniform_float() && first.next_uniform() == second.next_uniform(),
            "equal seeds produced different draws");
    first.reset_seed(42);
    second.reset_seed(42);
    first.discard_random(1);
    (void)second.next_uniform_float();
    require(first.next_uniform_float() == second.next_uniform_float(), "skipping one draw changed the random sequence");

    stochastic.presence_penalty = 1.0;
    require(Sampler(stochastic, cpu).has_penalties(), "presence penalty was ignored");
    stochastic.presence_penalty = 0.0;
    stochastic.frequency_penalty = 1.0;
    require(Sampler(stochastic, cpu).has_penalties(), "frequency penalty was ignored");
    stochastic.frequency_penalty = 0.0;
    stochastic.repetition_penalty = 1.25;
    require(Sampler(stochastic, cpu).has_penalties(), "repetition penalty was ignored");

    tyloi::engine::SamplingParams greedy;
    greedy.top_k = 1;
    require(Sampler(greedy, cpu).greedy(), "top-k one did not select greedy sampling");
    greedy.top_k = 3;
    greedy.temperature = 0;
    require(Sampler(greedy, cpu).greedy(), "zero temperature did not select greedy sampling");
    const std::array<float, 3> logits{1.0f, 2.0f, 9.0f};
    std::mt19937_64 rng(7);
    require(tyloi::engine::sample_top_k_top_p(logits, 3, 0.1, 1, rng) == 2,
            "probability cutoff did not select the dominant token");
}
