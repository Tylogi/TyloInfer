#pragma once
#include <cstddef>
#include <cstdint>

// Shared device job layouts. No runtime entry points or ownership cross this boundary.
// Ordinary 2D projection view. No routing, expert axes or cache ownership.
// All row descriptors select their own 1..8-bit precision and packed offset.
struct TrellisProjectionView {
    const uint32_t* words;
    const uint64_t* descriptors;
    const void* scales;
    const void* relative;
    const float* bias;
    int rows;
    int stored_columns; // Encoded width; RTRELL06 retains a short final ring.
    int input_columns;  // Logical input width; padding is masked in the kernel.
    int gslog;
    int columns;           // 0: subgroup selectors; 1: FP16 input-column scales.
    int column_offset = 0; // Sparse embedding phase in an intact encoded ring.
};

// A zero-copy execution plan for independent projections sharing an input.
// block_end is the cumulative number of ceil(weight.rows/GROUP_ROWS) blocks.
// output_offset and strides count elements. Views may have different row
// precisions, scale modes, subgroup sizes and output lengths. Callers validate
// the plan and keep its weights alive; no per-matrix precision is involved.
inline constexpr int TRELLIS_GROUP_ROWS = 4;
struct TrellisProjectionJob {
    TrellisProjectionView weight;
    int64_t output_offset;
    int block_end;
};

// Indexed execution over ordinary TQ projections. One decoded row serves up
// to four arbitrary input vectors. Offsets count elements in the caller's
// input/output arrays. The optional second projection is used by SwiGLU only.
// The caller validates device plans: 1 <= count <= token_tile <= 4,
// offsets are nonnegative,
// output ranges do not overlap, views have at most max_rows rows, and the two
// SwiGLU views have identical dimensions. All referenced storage stays alive
// until execution completes. This plan never changes weight storage/layout.
struct TrellisIndexedProjectionJob {
    TrellisProjectionView weight, second;
    int64_t input_offsets[4], output_offsets[4];
    int count;
};

// A single ordinary projection reused across up to eight input rows. Dropping
// the unused SwiGLU view keeps this plan as small as the four-row pair plan.
struct TrellisIndexedWideProjectionJob {
    TrellisProjectionView weight;
    int64_t input_offsets[8], output_offsets[8];
    int count;
};

static_assert(sizeof(TrellisProjectionView) == 64 && alignof(TrellisProjectionView) == 8);
static_assert(offsetof(TrellisProjectionView, words) == 0 && offsetof(TrellisProjectionView, descriptors) == 8 &&
              offsetof(TrellisProjectionView, scales) == 16 && offsetof(TrellisProjectionView, relative) == 24 &&
              offsetof(TrellisProjectionView, bias) == 32 && offsetof(TrellisProjectionView, rows) == 40 &&
              offsetof(TrellisProjectionView, stored_columns) == 44 &&
              offsetof(TrellisProjectionView, input_columns) == 48 && offsetof(TrellisProjectionView, gslog) == 52 &&
              offsetof(TrellisProjectionView, columns) == 56 && offsetof(TrellisProjectionView, column_offset) == 60);
static_assert(sizeof(TrellisIndexedWideProjectionJob) == 200 && alignof(TrellisIndexedWideProjectionJob) == 8);
static_assert(offsetof(TrellisIndexedWideProjectionJob, weight) == 0 &&
              offsetof(TrellisIndexedWideProjectionJob, input_offsets) == 64 &&
              offsetof(TrellisIndexedWideProjectionJob, output_offsets) == 128 &&
              offsetof(TrellisIndexedWideProjectionJob, count) == 192);
static_assert(sizeof(TrellisIndexedProjectionJob) == 200 && alignof(TrellisIndexedProjectionJob) == 8);
static_assert(offsetof(TrellisIndexedProjectionJob, second) == 64 &&
              offsetof(TrellisIndexedProjectionJob, input_offsets) == 128 &&
              offsetof(TrellisIndexedProjectionJob, output_offsets) == 160 &&
              offsetof(TrellisIndexedProjectionJob, count) == 192);
