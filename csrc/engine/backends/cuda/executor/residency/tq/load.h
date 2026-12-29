#pragma once

#include "engine/weights/source/source.h"
#include "engine/tensor/encoding/tq/tensor.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/** Load a TQ projection into the requested device representation. */
::tyloi::encoding::TqTensor load_tq_weight(const tyloi::source::Source&, const std::string&, int device,
                                           bool cuda = true);
