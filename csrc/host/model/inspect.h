#pragma once

#include "transport/rpc/convert.h"

namespace tyloi {
class ModelSource;
}

namespace tyloi::host::model {
using rpc::DecodeRequest;
using rpc::Inspection;
using rpc::InspectRequest;
using rpc::TensorEntry;

planning::Model planning_metadata(const InspectRequest& request);
Inspection inspect_model(const InspectRequest& request);
Inspection inspect_source(const ModelSource& source, const InspectRequest& request);
std::string decode_tokens(const DecodeRequest& request);

} // namespace tyloi::host::model
