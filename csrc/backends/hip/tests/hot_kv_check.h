#pragma once
#include "backend.h"
#include "engine/weights/source/metadata.h"
#include <string>
#include <vector>
namespace mfq::cuda::tests {
std::vector<mfq_tensor_backend::Tensor> hot_kv_check(const std::string&, const std::vector<mfq_tensor_backend::Tensor>&,
                                                     const tyloi::Metadata&);
}
