#include "engine/models/source/model.h"
#include "engine/ops/ops.h"
#include "engine/models/common/load.h"
#include "engine/models/common/attention.h"
#include "engine/models/source/model_graph.h"
#include "engine/weights/moe/prepare/load.h"
#include "engine/weights/loader.h"
#include "engine/weights/prepare/quant.h"
#include "engine/weights/moe/experts.h"

#include <stdexcept>
#include <string>
#include <cstdio>

std::vector<std::int64_t> TransformerWeightLoader::shape(const ::tyloi::DenseTensor& value) { return value.sizes().vec(); }
int64_t TransformerWeightLoader::elements(const ::tyloi::DenseTensor& value) { return value.numel(); }

tyloi::models::Moe load_moe_weights(const tyloi::weights::Loader& weights,
                     std::string_view prefix, const MoeWeightLoadOptions& options) {
    TransformerWeightLoader loader{weights};
    loader.keep_quantized_router=true;
    loader.cpu_offloaded = options.cpu_offloaded;
    loader.shared_gate_up_compatible_prefix = options.shared_gate_up_compatible_prefix;
    auto result=tyloi::models::load_moe_weights(
        loader, std::string(prefix), options.layer, options.router_bias_required,
        options.ungated_experts, options.ungated_shared);
    tyloi::weights::validate_expert_geometry(result.gate_up, result.down, options.ungated_experts);
    return result;
}
