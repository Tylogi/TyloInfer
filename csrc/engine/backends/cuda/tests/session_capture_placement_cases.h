#pragma once

#include "tests/support/check.h"

namespace tyloi {
namespace tensor {
class Tensor;
}
} // namespace tyloi

namespace tyloi::cuda::test {
void verify_session_capture_placement();
namespace session_capture_placement_detail {
using tyloi::test::require;
void same(const tensor::Tensor& actual, const tensor::Tensor& expected);
void qwen4_cases();
} // namespace session_capture_placement_detail
} // namespace tyloi::cuda::test
