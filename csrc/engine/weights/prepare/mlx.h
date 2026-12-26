#pragma once

#include "engine/weights/encoding/mx/affine.h"
#include "engine/weights/source/safetensors.h"
#include "nlohmann/json.hpp"

namespace tyloi {

struct MlxAffineBinding {
    MlxAffineLayout layout;
    std::vector<std::byte> prefix;
    std::string scales, biases;
};

MlxAffineBinding mlx_affine_binding(const tyloi::Safetensors& source, const nlohmann::json& quantization,
                                    const tyloi::TensorMetadata& values);

} // namespace tyloi
