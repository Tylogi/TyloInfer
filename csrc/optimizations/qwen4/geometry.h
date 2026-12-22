#pragma once

namespace tyloi::optimizations::qwen4 {
inline constexpr int scratch_words(int rows, int columns, int count) {
    if (count == 1)
        return rows == 2048 && (columns == 4096 || columns == 8192) ? columns / 16 * 6 : 0;
    return count >= 2 && count <= 8 && columns == 2048 && rows >= 512 && rows <= 12288
        ? columns / 16 * 6 : 0;
}
} // namespace tyloi::optimizations::qwen4
