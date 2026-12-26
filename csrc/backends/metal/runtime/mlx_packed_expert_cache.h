#pragma once

#include "engine/weights/cache/activity.h"

#include "mlx_ssd_expert_cache.h"

namespace tyloi::metal {
class MlxPackedExpertCache {
  public:
    virtual ~MlxPackedExpertCache() = default;
    virtual mlx::core::array apply_ffn(std::size_t layer, const mlx::core::array& input, const mlx::core::array& ids,
                                       const mlx::core::array& weights, const mlx::core::array* parallel = nullptr,
                                       float swiglu_limit = 0.f) = 0;
    virtual mlx::core::array apply_unique_ffn(std::size_t layer, const mlx::core::array& input,
                                              const mlx::core::array& ids, const mlx::core::array& weights,
                                              float swiglu_limit = 0.f) {
        return apply_ffn(layer, input, ids, weights, nullptr, swiglu_limit);
    }
    virtual void validate_layer(std::size_t layer, int experts, int input, int intermediate) const = 0;
    virtual void prepare_layer(std::size_t layer, int top_k, float swiglu_limit = 0.f) const = 0;
    virtual void preload() = 0;
    virtual void drain() = 0;
    virtual bool preserves_activation_dtype() const noexcept { return false; }
    virtual bool requires_row_admission() const noexcept { return true; }
    virtual std::size_t limit_bytes() const noexcept = 0;
    virtual std::size_t backing_bytes() const noexcept = 0;
    virtual std::size_t resident_bytes() const noexcept = 0;
    virtual std::size_t set_limit(std::size_t bytes) = 0;
    std::size_t trim(std::size_t bytes) { return set_limit(bytes); }
    virtual weights::ExpertActivitySnapshot expert_activity() const = 0;
    virtual MlxSsdExpertCacheStats stats() const = 0;
    virtual void clear() = 0;
};
} // namespace tyloi::metal
