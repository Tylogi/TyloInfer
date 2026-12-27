#pragma once
#include "backend.h"
#include "engine/weights/source/metadata.h"
#include <vector>
namespace mfq::cuda::tests {
std::vector<Tensor> qwen4_predictor_graph_check(const std::vector<Tensor>&, const tyloi::Metadata&);
}
