#pragma once

#include <cstdint>
#include <memory>

struct TestExecution;
namespace tyloi {
class RowResidualFile;
}

namespace tyloi::cuda::test::gguf_row_correction {
constexpr std::int64_t width = 256;
void check_dense(::TestExecution& execution, std::shared_ptr<const ::tyloi::RowResidualFile> residual);
void check_routed(::TestExecution& execution, std::shared_ptr<const ::tyloi::RowResidualFile> residual,
                  bool predictor = false);
} // namespace tyloi::cuda::test::gguf_row_correction
