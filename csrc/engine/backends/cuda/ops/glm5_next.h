#pragma once

#include "backend.h"

#include <optional>
#include <vector>

namespace mfq_glm5_next {
using tyloi::tensor::DenseTensor;

/** Normalize residual streams and compute their Sinkhorn mixing and collapsed input. */
std::vector<tyloi::tensor::DenseTensor> mhc_pre(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                                const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                                int64_t sinkhorn_iterations, double hc_eps, double rms_eps);
/** Mix the residual streams with the projected mHC branch. */
tyloi::tensor::DenseTensor mhc_post(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                    const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&);
/** Compute bounded per-head KDA forget gates from two projections. */
tyloi::tensor::DenseTensor kda_forget_gate(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                           const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                           const tyloi::tensor::DenseTensor&, int64_t num_heads, int64_t head_dim,
                                           double lower_bound);
/** Score pooled keys with normalized per-head weights. */
tyloi::tensor::DenseTensor kpool_scores(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                        const tyloi::tensor::DenseTensor&);
/** Pool complete key blocks using gated softmax weights. */
tyloi::tensor::DenseTensor kpool_states(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                        const tyloi::tensor::DenseTensor&, int64_t pool);
/** Run causal MLA over the complete retained latent cache. */
tyloi::tensor::DenseTensor dense_mla_attention(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                               int64_t offset, std::optional<double> scale = std::nullopt);
/** Run MLA over the caller's selected latent cache rows. */
tyloi::tensor::DenseTensor sparse_mla_attention(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                                const tyloi::tensor::DenseTensor& indices,
                                                std::optional<double> scale = std::nullopt);

} // namespace mfq_glm5_next
