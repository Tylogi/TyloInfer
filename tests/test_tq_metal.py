"""Check the native Metal TQ decoder against the Python format reference."""

import numpy as np
import pytest
from pathlib import Path

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal unavailable", allow_module_level=True)

from tyloinfer.formats.tq import RELATIVE, TQTensor, fixed_codebook


TQ_HEADER = Path(__file__).resolve().parents[1] / "csrc/engine/backends/metal/kernels/tq/tq_decode.h"


def fixture(rows, width, columns=False, seed=7, gs=512, *, bits=(1, 8), byte_budget=None):
    rng = np.random.default_rng(seed)
    width = (width + 255) // 256 * 256
    qs = rng.integers(bits[0], bits[1] + 1, rows, dtype=np.uint64)
    if byte_budget is not None:
        overhead = 64 + rows * 8 + (width * 2 if columns else (rows * ((width + gs - 1) // gs) + 1) // 2)
        target = round((byte_budget - overhead) * 8 / width)
        if not rows * bits[0] <= target <= rows * bits[1]:
            raise ValueError("reference byte budget is outside the requested TQ range")
        delta = target - int(qs.sum())
        while delta:
            eligible = np.flatnonzero(qs < bits[1] if delta > 0 else qs > bits[0])
            chosen = rng.permutation(eligible)[:min(abs(delta), len(eligible))]
            if delta > 0:
                qs[chosen] += 1
                delta -= len(chosen)
            else:
                qs[chosen] -= 1
                delta += len(chosen)
    desc = np.r_[np.uint64(0), np.cumsum(width * qs[:-1] // 32)]
    desc |= (qs - 1) << np.uint64(32)
    desc |= np.uint64(np.float16(.015).view(np.uint16)) << np.uint64(40)
    n = (rows * ((width + gs - 1) // gs) + 1) // 2
    scales = np.ones(width, np.float16) if columns else rng.integers(0, 256, n, dtype=np.uint8)
    data = rng.integers(0, 256, int((width * qs // 8).sum()), dtype=np.uint8)
    return TQTensor(rows, width, gs, columns, desc, scales, data)


def test_fixed_book_all_states():
    kernel = mx.fast.metal_kernel(name="tq_book_all_states", input_names=["states"],
        output_names=["values"], header=TQ_HEADER.read_text(),
        source="uint i = thread_position_in_grid.x; ((device half4*)values)[i] = tq_book(((device const uint4*)states)[i]);")
    result = kernel(inputs=[mx.arange(65536, dtype=mx.uint32)], grid=(16384, 1, 1),
        threadgroup=(128, 1, 1), output_shapes=[(65536,)], output_dtypes=[mx.float16])[0]
    np.testing.assert_array_equal(np.array(result), fixed_codebook())


@pytest.mark.parametrize("columns,gs", [(False, 16), (False, 32), (False, 512), (True, 512)])
@pytest.mark.parametrize("bits", range(1, 9))
def test_decode_eight_ring_wrap(columns, gs, bits):
    tensor = fixture(9, 768, seed=341, bits=(bits, bits), gs=gs, columns=columns)
    kernel = mx.fast.metal_kernel(name="tq_decode_eight_reference", input_names=["words", "desc", "scales", "relative"],
        output_names=["y"], header=TQ_HEADER.read_text(),
        source="""
uint row = thread_position_in_grid.y, col = thread_position_in_grid.x * 8u;
TqDecoded8 value = tq_decode8<COLUMNS, 768, GS>(words, desc[row], scales, relative, row, col);
*(device half4*)(y + row * 768u + col) = value.first;
*(device half4*)(y + row * 768u + col + 4u) = value.second;
""")
    result = kernel(inputs=[mx.array(tensor.packed.view(np.uint32)), mx.array(tensor.descriptors),
                            mx.array(tensor.scales), mx.array(RELATIVE)],
        grid=(96, 9, 1), threadgroup=(32, 1, 1), output_shapes=[(9, 768)], output_dtypes=[mx.float16],
        template=[("COLUMNS", columns), ("GS", gs)])[0]
    np.testing.assert_array_equal(np.array(result), tensor.dequantize())


@pytest.mark.parametrize("mean", [1.1, 2.3, 4.5, 7.9])
def test_fake_tensor_byte_budget(mean):
    rows, width = 128, 768
    overhead = 64 + rows * 8 + (rows * 2 + 1) // 2
    target = round(overhead + rows * width * mean / 8)
    tensor = fixture(rows, width, seed=42, byte_budget=target)
    assert abs(tensor.nbytes - target) <= width / 16
    assert np.unique(tensor.bits).size > 1
    with pytest.raises(ValueError, match="outside"):
        fixture(rows, width, seed=42, byte_budget=overhead)
