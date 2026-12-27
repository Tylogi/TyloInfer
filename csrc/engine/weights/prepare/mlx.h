#pragma once

#include "engine/weights/source/metadata.h"
#include "engine/weights/encoding/mx/affine.h"
#include "engine/weights/source/safetensors.h"

namespace tyloi {

struct MlxAffineBinding {
    MlxAffineLayout layout;
    std::vector<std::byte> prefix;
    std::string scales, biases;
};

MlxAffineBinding mlx_affine_binding(const tyloi::Safetensors& source, const Metadata& quantization,
                                    const tyloi::TensorMetadata& values);

} // namespace tyloi
