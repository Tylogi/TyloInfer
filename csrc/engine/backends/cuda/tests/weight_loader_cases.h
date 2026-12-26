#pragma once

void check_floating_expert_graph();
void check_gguf_row_correction(int argc, char** argv);
void check_native_expert_sources();

namespace tyloi::cuda::test::weight_loader_cases {
void run();
}
