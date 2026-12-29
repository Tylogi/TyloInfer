#pragma once

#include "mfq_container.h"
#include "mlx_gguf.h"
#include "mlx_tensor.h"
#include "mlx_transformer.h"
#include "engine/models/source/gguf_source.h"
#include "engine/models/source/gguf.h"

#include <string>

namespace tyloi::metal {

class MlxGgufLayerTensors {
  public:
    MlxGgufLayerTensors(const MfqContainer& model, const models::GgufSource& source, int layer)
        : model_(model), source_(source), prefix_("blk." + std::to_string(layer) + ".") {}

    bool has(const std::string& name) const {
        return source_.find_tensor(prefix_ + name) || model_.contains(canonical(name, false));
    }
    MlxLinear linear(const std::string& name) const {
        return MlxLinear::load(model_, canonical(name), MlxLinear::GgufAccess::projection_only);
    }
    MlxGgufWeight experts(const std::string& name) const { return MlxGgufWeight::load(model_, canonical(name)); }
    mlx::core::array dense(const std::string& name, mlx::core::Dtype dtype = mlx::core::float32) const {
        const auto key = canonical(name);
        return mlx::core::astype(load_dense_array(model_.record(key).dtype, model_.read(key)), dtype);
    }
    MlxRmsNorm norm(const std::string& name, float eps) const { return MlxRmsNorm(dense(name), eps); }

  private:
    std::string canonical(const std::string& name, bool required = true) const {
        try {
            return models::gguf_name(prefix_ + name, source_.architecture());
        } catch (const std::invalid_argument&) {
            if (required)
                throw;
            return prefix_ + name;
        }
    }
    const MfqContainer& model_;
    const models::GgufSource& source_;
    std::string prefix_;
};

} // namespace tyloi::metal
