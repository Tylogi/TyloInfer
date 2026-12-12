#include "engine/scheduler/execution_group.h"

#include <cassert>
#include <iostream>

int main() {
    using Group = tyloi::engine::ExecutionGroup;
    {
        const auto idle_group = std::make_shared<Group>();
        auto idle = idle_group->join(Group::Role::primary, Group::Priority::primary);
        auto auxiliary = idle_group->join(Group::Role::auxiliary, Group::Priority::primary);
        auxiliary->demand(true);
        assert(!auxiliary->acquire());
        assert(!idle->acquire());
        idle->release();
        assert(auxiliary->acquire());
        auxiliary->demand(false);
        auxiliary->release();
        assert(idle->acquire());
    }
    const auto group = std::make_shared<Group>();
    auto first = group->join(Group::Role::primary, Group::Priority::primary);
    auto second = group->join(Group::Role::primary, Group::Priority::primary);
    auto background = group->join(Group::Role::auxiliary, Group::Priority::primary);
    auto urgent = group->join(Group::Role::auxiliary, Group::Priority::auxiliary);
    first->demand(true);
    second->demand(true);
    assert(first->acquire() && second->acquire());
    background->demand(true);
    assert(!background->acquire());
    assert(first->acquire() && second->acquire());
    urgent->demand(true);
    assert(!first->acquire() && !second->acquire());
    assert(!urgent->acquire());
    first->release();
    assert(!urgent->acquire());
    second->release();
    assert(urgent->acquire());
    assert(!first->acquire() && !background->acquire());
    urgent->demand(false);
    assert(!urgent->acquire());
    // Demand cancellation must not grant another turn before resources return.
    assert(!first->acquire());
    urgent->release();
    assert(first->acquire() && second->acquire());
    first->demand(false);
    second->demand(false);
    assert(!background->acquire());
    first->release();
    second->release();
    assert(background->acquire());
    first->demand(true);
    assert(!first->acquire());
    background->demand(false);
    background->release();
    assert(first->acquire());

    // A cancelled waiting auxiliary cannot leave primary schedulers paused.
    urgent->demand(true);
    assert(!first->acquire());
    urgent.reset();
    assert(first->acquire());
    first->demand(false);
    first->release();

    auto a = group->join(Group::Role::auxiliary, Group::Priority::auxiliary);
    auto b = group->join(Group::Role::auxiliary, Group::Priority::auxiliary);
    b->demand(true);
    a->demand(true);
    assert(!a->acquire() && b->acquire());
    b->demand(false);
    b->release();
    assert(a->acquire());
    a->demand(false);
    a->release();
    std::cout << "execution group priority, handoff, cancellation and FIFO checks passed\n";
}
