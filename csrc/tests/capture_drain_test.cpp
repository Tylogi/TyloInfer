#include "tests/support/check.h"
#include "engine/generation/drain.h"

#include <stdexcept>
#include <string_view>

using tyloi::test::require;

namespace {
struct Drainable {
    int calls = 0;
    bool fail = false;
    void drain() {
        ++calls;
        if (fail)
            throw std::runtime_error("root");
    }
};

struct Executor {
    Drainable owned;
    int calls = 0;
    bool fail = false;
    Drainable& residency() { return owned; }
    void drain() {
        ++calls;
        owned.drain();
        if (fail)
            throw std::runtime_error("predictor");
    }
};
} // namespace

int main() {
    Executor shared;
    tyloi::engine::drain_owners(shared, shared.residency());
    require(shared.calls == 1 && shared.owned.calls == 1);

    for (bool root_failure : {false, true}) {
        for (bool predictor_failure : {false, true}) {
            Executor predictor;
            predictor.fail = predictor_failure;
            Drainable root{0, root_failure};
            try {
                tyloi::engine::drain_owners(predictor, root);
                require(!root_failure && !predictor_failure);
            } catch (const std::runtime_error& error) {
                require(root_failure || predictor_failure);
                require(std::string_view(error.what()) == (root_failure ? "root" : "predictor"));
            }
            require(root.calls == 1 && predictor.calls == 1 && predictor.owned.calls == 1);
        }
    }
}
