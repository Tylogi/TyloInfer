#pragma once

#include <cstdint>

namespace tyloi::cpu {

void qsa_indexer_topk(const float* queries, const std::int64_t* positions, int query_count, int heads, int width,
                      const std::int16_t* codes, const std::uint16_t* scales, const std::int16_t* zero, int pools,
                      int budget, int threads, std::int32_t* selected);

// Records hold code words, the FP16 scale word and the affine zero point.
void weighted_indexer_topk(const float* queries, const float* weights, const std::int64_t* positions, int query_count,
                           int heads, int width, const std::int16_t* records, int pools, int group, bool keep_tail,
                           int count, int threads, std::int32_t* selected);

} // namespace tyloi::cpu
