#pragma once
namespace tyloi::optimizations::qwen4 {
bool available() noexcept;
int decode_scratch_words(int rows, int columns, int count);
bool supports_prefill(int rows, int columns, int major, int minor, int patch);
bool supports_fixed_experts(int input, int hidden, int output, int routes);
bool supports_shared_gate(int width);
} // namespace tyloi::optimizations::qwen4
