#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi::ops {
// State restoration may defer copies until the active state-copy batch is
// flushed. General tensor copies retain their normal stream ordering.
void copy_state_into(tensor::Tensor destination, const tensor::Tensor& source);
} // namespace tyloi::ops
