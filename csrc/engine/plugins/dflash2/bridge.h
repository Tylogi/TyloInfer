#pragma once
#include "engine/models/dflash2/model.h"
#include "plugins/dflash2.h"

namespace tyloi::optimizations::dflash2 {
bool selected(const models::dflash2::Draft&) noexcept;
const TyloInferDFlash2V1* resolve() noexcept;
std::unique_ptr<models::dflash2::Draft> make_draft(const models::CausalModel&, const models::dflash2::Config&,
                                                   tensor::Device);
} // namespace tyloi::optimizations::dflash2
