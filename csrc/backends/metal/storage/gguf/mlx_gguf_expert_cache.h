#pragma once

#include "mlx_gguf.h"
#include "mlx_packed_expert_cache.h"
#include "engine/backends/metal/ops/gguf/native/mlx_native_gguf.h"

#include <memory>
#include <string>
#include <vector>

namespace tyloi::weights {
class Source;
}
namespace tyloi::metal {
class MfqContainer;

class MlxGgufExpertCache final : public MlxPackedExpertCache {
  public:
    class Plan {
      public:
        struct Impl;
        Plan(Plan&&) noexcept;
        Plan& operator=(Plan&&) noexcept;
        ~Plan();
        Plan(const Plan&) = delete;
        Plan& operator=(const Plan&) = delete;
        std::size_t minimum() const noexcept;
        std::size_t capacity() const noexcept;

      private:
        explicit Plan(std::unique_ptr<Impl>);
        std::unique_ptr<Impl> impl_;
        friend class MlxGgufExpertCache;
    };
    static Plan plan(const tyloi::weights::Source& source, const std::vector<std::string>& prefixes);
    MlxGgufExpertCache(Plan plan, std::size_t budget, int workers = 8);
    MlxGgufExpertCache(const MfqContainer& model, const std::vector<std::string>& prefixes, std::size_t budget,
                       int workers = 8);
    MlxGgufExpertCache(const tyloi::weights::Source& source, const std::vector<std::string>& prefixes,
                       std::size_t budget, int workers = 8);
    mlx::core::array apply_ffn(std::size_t layer, const mlx::core::array& input, const mlx::core::array& ids,
                               const mlx::core::array& weights, const mlx::core::array* parallel = nullptr,
                               float swiglu_limit = 0.f) override;
    mlx::core::array apply_unique_ffn(std::size_t layer, const mlx::core::array& input, const mlx::core::array& ids,
                                      const mlx::core::array& weights, float swiglu_limit = 0.f) override;
    void validate_layer(std::size_t layer, int experts, int input, int intermediate) const override;
    void prepare_layer(std::size_t layer, int top_k, float swiglu_limit = 0.f) const override;
    void preload() override;
    void drain() override;
    void set_prefill_next_rows(std::size_t layer, std::size_t rows);
    std::size_t limit_bytes() const noexcept override;
    std::size_t backing_bytes() const noexcept override;
    std::size_t resident_bytes() const noexcept override;
    std::size_t set_limit(std::size_t bytes) override;
    weights::ExpertActivitySnapshot expert_activity() const override;
    MlxSsdExpertCacheStats stats() const override;
    void clear() override;
    bool requires_row_admission() const noexcept override;
    bool prepare_fused(std::size_t layer);
    std::optional<mlx::core::array> apply_fused(std::size_t layer, const mlx::core::array& input,
                                                const std::array<MlxNativeGgufWeight, 3>& shared,
                                                const mlx::core::array& router, const mlx::core::array& scalar_gate,
                                                const mlx::core::array& slots, int top_k,
                                                bool uniform_expert_rows = false, bool short_expert_tiles = false);

  private:
    mlx::core::array apply_ffn_impl(std::size_t layer, const mlx::core::array& input, const mlx::core::array& ids,
                                    const mlx::core::array& weights, const mlx::core::array* parallel,
                                    float swiglu_limit, bool unique_per_token);
    static Plan plan_legacy(const MfqContainer& model, const std::vector<std::string>& prefixes);
    struct Impl;
    std::shared_ptr<Impl> impl_;
};
} // namespace tyloi::metal
