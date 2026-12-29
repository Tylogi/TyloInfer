#pragma once
#include "backend.h"
#include "engine/weights/source/meta.h"
#include <vector>
namespace mfq::cuda::tests {
std::vector<Tensor> qwen4_session_check(const tyloi::Metadata&);
}
