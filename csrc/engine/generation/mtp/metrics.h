#pragma once

#include "engine/memory/policy.h"
#include "engine/requests/result.h"

#include <string>
#include <utility>
#include <vector>

namespace tyloi::engine::mtp {

static_assert(kReportedDraftDepth == memory::kMaximumReportedDraftDepth,
              "MTP GenerationStats array width must match kMaximumReportedDraftDepth");

void append_generation_metrics(std::vector<std::pair<std::string, double>>& metrics, const GenerationStats& stats);

} // namespace tyloi::engine::mtp
