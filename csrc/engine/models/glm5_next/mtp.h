#pragma once

#include "engine/models/common/mtp.h"
#include "engine/models/glm5_next/model.h"
#include "engine/models/glm5_next/config.h"
#include "engine/models/glm5_next/state.h"

namespace tyloi::weights {
struct Loader;
}

namespace tyloi::cuda::glm5_next {
class SparseMla;

struct PredictorState final : tyloi::models::MtpState {
    explicit PredictorState(const tyloi::models::Mtp& owner) : MtpState(owner) {}

    int64_t position() const noexcept override { return lengths.empty() ? 0 : lengths.front(); }

    std::vector<MlaState> states;
    std::vector<int64_t> lengths;
    int64_t batch = 0;
};

struct Mtp final : tyloi::models::Mtp {
    using DenseTensor = tensor::DenseTensor;
    using Parameter = tensor::Tensor;
    struct Layer {
        Parameter attention_norm, ffn_norm;
        std::unique_ptr<SparseMla> attention;
        tyloi::models::Ffn ffn;
    };

    tyloi::models::glm5_next::Config config;
    Parameter embedding_norm, hidden_norm, output_norm;
    Linear fusion;
    std::vector<Layer> layers;

    Mtp(tensor::Tensor embedding, int primary);
    ~Mtp() override;
    Mtp(Mtp&&) noexcept;

    bool load_weights(const ::tyloi::weights::Loader& weights, const tyloi::models::glm5_next::Config& main);

    std::unique_ptr<tyloi::models::MtpState> make_state() const override {
        auto result = std::make_unique<PredictorState>(*this);
        result->states.reserve(layers.size());
        for (size_t i = 0; i < layers.size(); ++i)
            result->states.emplace_back(config.maximum, config.latent, config.index_width);
        result->lengths.assign(layers.size(), 0);
        return result;
    }

    void reset(tyloi::models::MtpState& state, int64_t next_batch = 1) const override;

    std::pair<tensor::DenseTensor, tensor::DenseTensor>
    evaluate(tyloi::models::MtpState& state, const tensor::DenseTensor& hidden, const tensor::DenseTensor& ids,
             int64_t depth = 0, bool cache = true, const tensor::DenseTensor& supplied_positions = {},
             const tensor::DenseTensor& supplied_embeddings = {}) const;

    tyloi::models::MtpStep step(tyloi::models::MtpState& state, const tensor::Tensor& hidden, const tensor::Tensor& ids,
                                const tensor::Tensor& positions = {},
                                const tyloi::models::ForwardOptions& = {}) const override;

    void trim_cache_to(tyloi::models::MtpState& state, int64_t position) const override;

    bool teacher_forced_prompt_prime() const noexcept override;

    bool target_bootstrap_decode() const noexcept override;

    bool preserve_output_dtype() const noexcept override;

  private:
    tensor::Tensor embedding_;
    int primary_;
};

} // namespace tyloi::cuda::glm5_next
