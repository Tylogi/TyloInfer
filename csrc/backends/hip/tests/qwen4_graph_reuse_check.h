#pragma once
#include "backend.h"
#include "engine/weights/source/metadata.h"
#include <vector>
namespace mfq::cuda::tests {
std::vector<Tensor> qwen4_graph_reuse(const tyloi::Metadata&);
}
