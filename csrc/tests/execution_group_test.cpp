#include "tests/support/check.h"
#include "engine/scheduler/execution_group.h"

#include <iostream>

using tyloi::test::require;

int main() {
    using Group = tyloi::engine::ExecutionGroup;
    {
        const auto idle_group = std::make_shared<Group>();
        auto idle = idle_group->join(Group::Role::primary, Group::Priority::primary);
        auto auxiliary = idle_group->join(Group::Role::auxiliary, Group::Priority::primary);
        auxiliary->demand(true);
        require(!auxiliary->acquire());
        require(!idle->acquire());
        idle->release();
        require(auxiliary->acquire());
        auxiliary->demand(false);
        auxiliary->release();
        require(idle->acquire());
    }
    const auto group = std::make_shared<Group>();
    auto first = group->join(Group::Role::primary, Group::Priority::primary);
    auto second = group->join(Group::Role::primary, Group::Priority::primary);
    auto background = group->join(Group::Role::auxiliary, Group::Priority::primary);
    auto urgent = group->join(Group::Role::auxiliary, Group::Priority::auxiliary);
    first->demand(true);
    second->demand(true);
    require(first->acquire() && second->acquire());
    background->demand(true);
    require(!background->acquire());
    require(first->acquire() && second->acquire());
    urgent->demand(true);
    require(!first->acquire() && !second->acquire());
    require(!urgent->acquire());
    first->release();
    require(!urgent->acquire());
    second->release();
    require(urgent->acquire());
    require(!first->acquire() && !background->acquire());
    urgent->demand(false);
    require(!urgent->acquire());
    // Demand cancellation must not grant another turn before resources return.
    require(!first->acquire());
    urgent->release();
    require(first->acquire() && second->acquire());
    first->demand(false);
    second->demand(false);
    require(!background->acquire());
    first->release();
    second->release();
    require(background->acquire());
    first->demand(true);
    require(!first->acquire());
    background->demand(false);
    background->release();
    require(first->acquire());

    // A cancelled waiting auxiliary cannot leave primary schedulers paused.
    urgent->demand(true);
    require(!first->acquire());
    urgent.reset();
    require(first->acquire());
    first->demand(false);
    first->release();

    auto a = group->join(Group::Role::auxiliary, Group::Priority::auxiliary);
    auto b = group->join(Group::Role::auxiliary, Group::Priority::auxiliary);
    b->demand(true);
    a->demand(true);
    require(!a->acquire() && b->acquire());
    b->demand(false);
    b->release();
    require(a->acquire());
    a->demand(false);
    a->release();
    std::cout << "execution group priority, handoff, cancellation and FIFO checks passed\n";
}
