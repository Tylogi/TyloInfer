#pragma once

namespace tyloi {
class Tensor;
}

namespace tyloi::cuda::test {
void verify_session_capture_placement();
namespace session_capture_placement_detail {
void require(bool value, const char* message);
void same(const Tensor& actual, const Tensor& expected);
void qwen4_cases();
} // namespace session_capture_placement_detail
} // namespace tyloi::cuda::test
