#pragma once
#include "engine/backends/cpu/ops/projection/packed_nint.h"
#include "engine/backends/cpu/ops/projection/nvq_group.h"
#include "engine/weights/prepare/nint.h"
#include "engine/weights/prepare/vq.h"
#include "engine/weights/prepare/mx.h"
#include <functional>

// The plan borrows an immutable expert lease. It never converts activations
// to integer codes, expands weights, or launches another thread pool.
struct CpuProjectionRows {
    int width = 0, outputs = 0;
    tyloi::cpu::PackedNintView nint;
    tyloi::cpu::NvqDecodeView nvq{};
    tyloi::cpu::PackedNintRows nint_rows = nullptr;
    tyloi::cpu::NvqRowsDot nvq_rows = nullptr;
    std::function<void(const float*, int, int, float*, int, int, int)> scalar_rows;
    void run(const float* input, int batch, int input_stride, float* output, int output_stride, int begin,
             int end) const {
        if (nint_rows)
            nint_rows(nint, input, batch, input_stride, output, output_stride, begin, end);
        else if (nvq_rows)
            nvq_rows(nvq, input, batch, input_stride, output, output_stride, begin, end);
        else
            scalar_rows(input, batch, input_stride, output, output_stride, begin, end);
    }
};
CpuProjectionRows make_cpu_projection_rows(const tyloi::NintTensor&);
CpuProjectionRows make_cpu_projection_rows(const tyloi::NvqTensor&);
CpuProjectionRows make_cpu_projection_rows(const tyloi::Mxfp4Tensor&);
