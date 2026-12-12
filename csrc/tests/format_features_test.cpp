#include "engine/weights/encoding/tensor_dtype.h"

#include <cassert>

int main() {
    for (const auto dtype : {"TQ", "BF16", "F16", "F32", "MXFP4", "MXFP8", "F8_E4M3"})
        assert(tyloi::supported_tensor_dtype(dtype));
    for (const auto dtype : {"NINT", "NINT8-0", "NVQ", "MFE", "MFED", "NPQ", "NEPQ",
            "MXFP4-SQ", "MXFP8-SQ", "FP8-128SQ"})
        assert(!tyloi::supported_tensor_dtype(dtype));
    for (const auto dtype : {"NINTv2", "NINT5", "NVQ3J-L", "NINTM", "MXFP4-SQ3"})
        assert(!tyloi::supported_tensor_dtype(dtype));
    assert(!tyloi::supported_tensor_dtype("not-a-format"));
}
