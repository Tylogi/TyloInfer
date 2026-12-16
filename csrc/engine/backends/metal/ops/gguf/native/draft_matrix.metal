// Adapted from Splash 1.8.1 (Apache-2.0), runtime/metal/kernels/
// common/gguf_matrix_tile.h and decode/linear_gguf_matrix.metal.
// BF16 activations with affine 4-bit draft weights or Q8_0 output projections.
// Eight SIMD groups split K inside a threadgroup and reduce directly to BF16.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
namespace draft_matrix {
#pragma clang fp reassociate(off)
constant constexpr ushort kMatrixFragmentRows = 16, kMatrixStep = 16;
constexpr constant ushort columns = 32;

inline ushort2 matrix_coord(ushort lane) {
  return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

template <class F, ushort Fragments, bool Tail, class Fold>
inline void matrix_sums(device const bfloat *x, uint input_size, uint count, device uchar *w0, device uchar *w1, device uchar *meta,
                        uint column0, uint sg, ushort lane,
                        Fold fold) {
  constexpr auto descriptor = matmul2d_descriptor(kMatrixFragmentRows, columns, kMatrixStep, false, true,
                                                  false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  // A step's 16 inputs of a fragment's 16 rows, a tensor of static extents at its offset (no bounds to check).
  device bfloat *rows = const_cast<device bfloat *>(x);
  const array<int, 2> strides{1, int(input_size)};
  const auto step = [&](uint input, ushort fi) __attribute__((always_inline)) {
    // In a partial second fragment, move the read window back to the
    // last 16 valid rows. The epilogue discards the overlapping prefix.
    uint first = uint(fi) * kMatrixFragmentRows;
    if constexpr (Tail && Fragments == 2) first = min(first, count - kMatrixFragmentRows);
    return tensor(rows + input + ulong(first) * input_size,
                  extents<int, kMatrixStep, kMatrixFragmentRows>(), strides);
  };
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto slice = step(0, 0);
  // A cooperative tensor is no array element: the fragments' sums are four tensors, those past Fragments unused.
  auto s0 = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
  auto s1 = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
  auto s2 = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
  auto s3 = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(ushort(0), s0);
    if constexpr (Fragments > 1) fn(ushort(1), s1);
    if constexpr (Fragments > 2) fn(ushort(2), s2);
    if constexpr (Fragments > 3) fn(ushort(3), s3);
  };
  each([&](ushort, thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
  });
  const ushort2 coord = matrix_coord(lane);
  const ushort chunk = coord.x / 4;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  // The lane's columns y + 8 j of the 32 from column0 (a multiple of 32) lie in one plane tile of QUANT_TILE_ROWS
  // ([N / 64][G][64][P]): one address a plane, column j's 8 j plane rows on.
  const uint plane_tile = column0 / QUANT_TILE_ROWS, plane_row = column0 % QUANT_TILE_ROWS + coord.y;
  device uchar *c0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *c1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *cm = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  for (uint g = sg; g < groups; g += 8) {
    device uchar *g0 = c0 + ulong(g) * QUANT_TILE_ROWS * F::P0, *g1 = c1 + ulong(g) * QUANT_TILE_ROWS * F::P1,
                 *gm = cm + ulong(g / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const typename F::Chunk q = F::loadChunk(g0 + 8 * j * F::P0, g1 + 8 * j * F::P1, chunk);
      const typename F::Meta m = F::loadMeta(gm + 8 * j * F::MetaBytes);
      const auto k = F::coef(m, ushort(g % F::MetaGroups));
      half4 lo, hi;
      if constexpr (F::Kind == QuantInt8) {
        lo = half4(as_type<char4>(q.x)) * half(k.s.x);
        hi = half4(as_type<char4>(q.y)) * half(k.s.y);
      } else {
        const uint4 p = F::codes(q);
        lo = half4(staged_linear<F>(p.x, k.s.x, k.m.x), staged_linear<F>(p.y, k.s.x, k.m.x));
        hi = half4(staged_linear<F>(p.z, k.s.y, k.m.y), staged_linear<F>(p.w, k.s.y, k.m.y));
      }
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        first[4 * j + i] = lo[i];
        second[4 * j + i] = hi[i];
      }
    }
    each([&](ushort fi, thread auto &sums) __attribute__((always_inline)) {
      if constexpr (Tail && Fragments == 1) {
        // With fewer than 16 rows there is no full window. Duplicate
        // the final input row in registers and suppress the extra stores.
        auto low = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
        auto high = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
#pragma unroll
        for (ushort r = 0; r < 2; ++r) {
          const uint row = min(count - 1u, uint(coord.y) + 8u * r);
          const device bfloat* origin = x + ulong(row) * input_size + g * 32 + coord.x;
#pragma unroll
          for (ushort e = 0; e < 4; ++e) {
            low[r * 4 + e] = origin[e];
            high[r * 4 + e] = origin[kMatrixStep + e];
          }
        }
        op.run(low, first, sums);
        op.run(high, second, sums);
      } else {
        auto a = step(g * 32, fi);
        op.run(a, first, sums);
        auto b = step(g * 32 + kMatrixStep, fi);
        op.run(b, second, sums);
      }
    });
  }
  each([&](ushort fi, thread auto &sums) __attribute__((always_inline)) {
    fold(fi, [&](auto write) __attribute__((always_inline)) {
#pragma unroll
      for (ushort e = 0; e < 16; ++e)
        write(uint(coord.y + 8 * ((e >> 2) & 1)), uint(coord.x + 16 * (e >> 3) + (e & 3)), float(sums[e]));
    });
  });
}

// The eight SIMD groups split K and reduce one tile of 16x32 at a time.
template <GgufEpilogue Ep, ushort Fragments, class F, bool Tail>
inline void project(device const bfloat* input, device uchar* w0, device uchar* w1, device uchar* meta,
                    device bfloat* output, device const bfloat* gate, uint4 p, uint tile, uint sg, uint lane,
                    threadgroup float* parts) {
  const uint col0 = tile * columns, tid = sg * 32 + lane;
  matrix_sums<F, Fragments, Tail>(input, p.y, p.x, w0, w1, meta, col0, sg, ushort(lane),
      [&](ushort fi, auto elements) __attribute__((always_inline)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        elements([&](uint row, uint col, float v) __attribute__((always_inline)) {
          parts[sg * 512 + row * columns + col] = v;
        });
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint i = 0; i < 2; ++i) {
          const uint t = tid + i * 256;
          uint row = fi * kMatrixFragmentRows + t / columns;
          if constexpr (Tail && Fragments == 1) {
            if (row >= p.x) continue;
          } else if constexpr (Tail && Fragments == 2) {
            if (fi != 0) {
              row -= 2 * kMatrixFragmentRows - p.x;
              if (row < kMatrixFragmentRows) continue;
            }
          }
          float sum = 0.f;
          for (uint j = 0; j < 8; ++j) sum += parts[j * 512 + t];
          const ulong at = ulong(row) * p.z + p.w + col0 + t % columns;
          output[at] = gguf_epilogue<Ep>(sum, gate, at);
        }
      });
}
} // namespace draft_matrix

#define DRAFT_MATRIX(NAME, EP, FRAGMENTS, FMT, TAIL) \
kernel void NAME(device const bfloat* input [[buffer(0)]], device uchar* w0 [[buffer(1)]], \
                 device uchar* w1 [[buffer(2)]], device uchar* meta [[buffer(3)]], \
                 device bfloat* output [[buffer(4)]], device const bfloat* gate [[buffer(5)]], \
                 constant uint4& shape [[buffer(6)]], uint3 pos [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float parts[8 * 512]; \
  draft_matrix::project<EP, FRAGMENTS, FMT, TAIL>(input, w0, w1, meta, output, gate, shape, pos.x, sg, lane, parts); \
}
DRAFT_MATRIX(draft_affine_m32, EpNone, 2, FmtAF4G64, false)
DRAFT_MATRIX(draft_affine_gate_m32, EpUpWithGate, 2, FmtAF4G64, false)
DRAFT_MATRIX(draft_affine_m48, EpNone, 3, FmtAF4G64, false)
DRAFT_MATRIX(draft_affine_gate_m48, EpUpWithGate, 3, FmtAF4G64, false)
DRAFT_MATRIX(draft_affine_m64, EpNone, 4, FmtAF4G64, false)
DRAFT_MATRIX(draft_affine_gate_m64, EpUpWithGate, 4, FmtAF4G64, false)
DRAFT_MATRIX(gguf_matrix_q80_m16, EpNone, 1, FmtQ80, false)
DRAFT_MATRIX(gguf_matrix_q80_m32, EpNone, 2, FmtQ80, false)
DRAFT_MATRIX(gguf_matrix_q80_tail16, EpNone, 1, FmtQ80, true)
DRAFT_MATRIX(gguf_matrix_q80_tail32, EpNone, 2, FmtQ80, true)
#undef DRAFT_MATRIX
