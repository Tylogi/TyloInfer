#pragma once
#include "engine/weights/loader.h"
#include <stdexcept>
#include <atomic>
#include "engine/backends/cuda/ops/projection/quant_linear.h"
#include "engine/backends/cuda/native/memory.h"
#include <cstring>
#include <memory>

// Storage strategy adapted from Strata's NativeEmbed::load/gather_dev
// in src/core/native_head.cpp, MIT license in
// LICENSES/Strata-MIT.txt. Preserve MFQ's native floating dtype
// and gather kernel; only the read-only embedding table changes placement.
namespace tyloi::cuda {
inline std::atomic<std::uint64_t> mapped_embedding_host_bytes{0};
}
inline ::tyloi::Tensor map_dense_embedding(const ::tyloi::DenseTensor& cpu, int device,
                                           bool device_read_control = false) {
    if (!(cpu.dim() == 2 && (cpu.scalar_type() == ::tyloi::kFloat16 || cpu.scalar_type() == ::tyloi::kBFloat16 ||
                             cpu.scalar_type() == ::tyloi::kFloat32)))
        throw std::runtime_error("mapped embedding requires a rank-2 floating table");
    return std::make_shared<::tyloi::DenseTensor>(
        tyloi::weights::Loader::map_embedding_storage(cpu, device, device_read_control));
}
