#pragma once

namespace tyloi::encoding {
class GgmlQuantizedTensor;
}

namespace gguf_dense_pairs_test {
void shared_rows(tyloi::encoding::GgmlQuantizedTensor& a, tyloi::encoding::GgmlQuantizedTensor& b);
void run_m1_affine_k();
void run_aligned_m1();
void run_dense_format_pairs();
void run_long_dense_pairs();
} // namespace gguf_dense_pairs_test
