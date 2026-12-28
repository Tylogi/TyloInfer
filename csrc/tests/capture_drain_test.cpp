#include "engine/generation/drain.h"

#include <cassert>
#include <stdexcept>
#include <string_view>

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
    assert(shared.calls == 1 && shared.owned.calls == 1);

    for (bool root_failure : {false, true}) {
        for (bool predictor_failure : {false, true}) {
            Executor predictor;
            predictor.fail = predictor_failure;
            Drainable root{0, root_failure};
            try {
                tyloi::engine::drain_owners(predictor, root);
                assert(!root_failure && !predictor_failure);
            } catch (const std::runtime_error& error) {
                assert(root_failure || predictor_failure);
                assert(std::string_view(error.what()) == (root_failure ? "root" : "predictor"));
            }
            assert(root.calls == 1 && predictor.calls == 1 && predictor.owned.calls == 1);
        }
    }
}
