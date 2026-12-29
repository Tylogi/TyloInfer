#include "tests/support/check.h"
#include "engine/models/qwen4/model.h"
#include "engine/models/qwen4/state.h"
#include "engine/requests/media.h"

#include <stdexcept>
#include <string_view>
#include <utility>

using namespace tyloi::models::qwen4;

using tyloi::test::require;

static void expect_mismatch(auto call) {
    try {
        call();
    } catch (const std::invalid_argument& error) {
        // An empty model may also reject input for lack of vision or weights.
        require(std::string_view(error.what()).find("state") != std::string_view::npos,
                "Qwen4 used the input before checking state ownership");
        return;
    }
    throw std::runtime_error("Qwen4 accepted an incompatible state");
}

static void reject_foreign_state(const Model& owner, const Model& other) {
    auto state = owner.make_state();
    state->advance(3);
    require(state->belongs_to(owner), "State lost its owner");
    require(!state->belongs_to(other), "State matched a foreign owner");
    auto& typed = tyloi::models::checked_state<State>(*state, owner);
    require(&typed == state.get(), "Downcast changed state identity");
    require(&tyloi::models::checked_state<State>(std::as_const(*state), owner) == &typed,
            "Const downcast changed state identity");
    struct OtherState : State {};
    expect_mismatch([&] { tyloi::models::checked_state<OtherState>(*state, owner); });
    expect_mismatch([&] { other.prepare({}, {}, *state).next(); });
    expect_mismatch([&] { other.forward({}, *state); });
    expect_mismatch([&] { other.prefetch_token_rows(typed, {}); });
    expect_mismatch([&] { other.prefill_plan(*state, {}); });
    expect_mismatch([&] { other.prefill({}, *state, {}, {}).next(); });
    expect_mismatch([&] { other.decode({}, *state, {}, {}).next(); });
    expect_mismatch([&] { other.warmup(*state, {}).next(); });
    require(state->position() == 3, "Foreign model changed state position");

    tyloi::models::BatchConfig config;
    config.slots = 1;
    auto batch = owner.make_batch(config);
    auto foreign = other.make_batch(config);
    auto row = foreign->make_state(0);
    const tyloi::models::BatchGrowthRow growth{row.get(), 1};
    const tyloi::models::BatchRow active{row.get(), 1, row->position(), 1, true, false};
    require(!batch->supports_tree_verification(*row, 1), "Tree verification accepted a foreign row");
    expect_mismatch([&] { batch->step_growth({&growth, 1}, {}); });
    expect_mismatch([&] { batch->prefill({row.get()}, {}).next(); });
    expect_mismatch([&] { batch->verify({row.get()}, {}, {}).next(); });
    expect_mismatch([&] { batch->decode({&active, 1}, {}, {}); });
    expect_mismatch([&] { batch->prefill({nullptr}, {}).next(); });
    require(row->position() == active.position, "Foreign batch changed row position");
}

int main() {
    for (auto variant : {Variant::released, Variant::preview}) {
        Model owner(variant);
        reject_foreign_state(owner, Model(Variant::released));
        reject_foreign_state(owner, Model(Variant::preview));
    }
}
