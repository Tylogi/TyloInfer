#include "mtp_policy_cases.h"
#include "engine/models/common/mtp.h"

namespace tyloi::test {

namespace {

struct DeferredPredictorFixture : tyloi::models::Mtp {
    int loaded = 0;
    std::unique_ptr<tyloi::models::MtpState> make_state() const override { return {}; }
    void reset(tyloi::models::MtpState&, std::int64_t) const override {}
    tyloi::models::MtpStep step(tyloi::models::MtpState&, const tyloi::tensor::Tensor&, const tyloi::tensor::Tensor&,
                                const tyloi::tensor::Tensor&, const tyloi::models::ForwardOptions&) const override {
        return {};
    }
    void trim_cache_to(tyloi::models::MtpState&, std::int64_t) const override {}
    bool teacher_forced_prompt_prime() const noexcept override { return true; }
    bool target_bootstrap_decode() const noexcept override { return false; }
    bool preserve_output_dtype() const noexcept override { return true; }
};

} // namespace

void check_deferred_predictor_weights() {
    using namespace tyloi;
    DeferredPredictorFixture predictor;
    models::Mtp* const identity = &predictor;
    int attempts = 0;
    auto owner = std::make_shared<int>(7);
    const std::weak_ptr<int> lifetime = owner;
    predictor.defer_weights(
        {{tyloi::tensor::Device(tyloi::tensor::kCPU), 4096}},
        [owner, &attempts, identity](models::Mtp& target, const std::function<void()>& before_publish) {
            require(&target == identity && !target.weights_ready());
            if (++attempts == 1)
                throw std::runtime_error("injected predictor load failure");
            DeferredPredictorFixture loaded;
            loaded.loaded = *owner;
            before_publish();
            static_cast<DeferredPredictorFixture&>(target) = std::move(loaded);
            require(*owner == 7);
        });
    owner.reset();
    require(!predictor.weights_ready() && predictor.weight_growth().size() == 1);
    require(predictor.weight_growth()[0].second == 4096 && attempts == 0);
    require(predictor.teacher_forced_prompt_prime() && attempts == 0);
    rejects([&] { predictor.prepare_weights(); });
    require(!predictor.weights_ready() && attempts == 1 && !lifetime.expired());
    require(predictor.weight_growth()[0].second == 4096);
    rejects([&] {
        predictor.prepare_weights([&] {
            require(!predictor.weights_ready() && predictor.loaded == 0);
            throw std::runtime_error("injected shared source commit failure");
        });
    });
    require(!predictor.weights_ready() && attempts == 2 && predictor.loaded == 0 && !lifetime.expired());
    require(predictor.weight_growth()[0].second == 4096);
    predictor.prepare_weights();
    require(predictor.weights_ready() && predictor.weight_growth().empty());
    require(predictor.loaded == 7 && identity == &predictor && attempts == 3 && lifetime.expired());
    predictor.prepare_weights();
    require(attempts == 3);

    DeferredPredictorFixture recursive;
    recursive.defer_weights({}, [](models::Mtp& target, const std::function<void()>&) { target.prepare_weights(); });
    rejects([&] { recursive.prepare_weights(); });
    require(!recursive.weights_ready());
}

} // namespace tyloi::test
