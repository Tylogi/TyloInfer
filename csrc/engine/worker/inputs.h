#pragma once

#include "engine/load.h"
#include "engine/requests/media.h"
#include "inference.pb.h"
#include "spec.pb.h"

#include <string>

namespace tyloi::worker {

std::string decision_request_json(const DecideRequest& request);
void merge_media(engine::MultimodalInput& destination, engine::MultimodalInput source);
void apply_kv_input(const KvCacheSpec& spec, engine::KvLoadOptions& options);

} // namespace tyloi::worker
