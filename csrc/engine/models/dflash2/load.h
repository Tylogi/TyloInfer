#pragma once

#include "engine/models/common/mtp.h"
#include <filesystem>

namespace tyloi::models::dflash2 {
std::unique_ptr<Mtp> load_predictor(const CausalModel&, const std::filesystem::path&, tensor::Device,
                                    std::int64_t hidden, std::int64_t vocabulary, std::int64_t target_layers,
                                    std::string_view feature_key = {});
}
