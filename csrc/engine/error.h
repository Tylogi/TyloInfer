#pragma once

#include <stdexcept>

namespace tyloi::engine {

class ResourceExhausted : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

// The graph reservation failed before execution, so successful batch cleanup permits retry.
class GraphMemoryBudgetExceeded final : public ResourceExhausted {
  public:
    using ResourceExhausted::ResourceExhausted;
};

} // namespace tyloi::engine
