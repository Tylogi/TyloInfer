#pragma once

#include <string>

namespace qsa_tq_cache_runtime {

void check_attention_capability_errors();
int planned_attention_partitions(int queries, int heads, int kv_heads, int padded, int count, bool fp16, bool fp16_math,
                                 bool snapshots = false);
void check_attention_partitions();
void check_mass_observation();
void check_selected_blocks();
void set_directory(const std::string& path);
void check(int heads, int width, bool gated = false, bool half = false, bool ssd = true);
void check_pending_graph(int heads, int width, bool ssd = true, bool wrap = false, bool nonzero = false);
void check_batch_graph(int heads, int width, int bits);
void check_canonical_parity();
void check_pending_commit();
void check_causal_pending_views();
void check_eager_causality(int bits, int heads, int count);
void check_accepted_prefix_rollback(int bits);
void check_async_history(int ram_bits = 0);
void check_nonzero_attention(int heads, int kh, int width);
void check_nonzero_attention_geometries();
void check_packed_decode_windows();
void check_shared_ram_kv_growth();
void check_staged_ram_kv_graph();
void check_graph_signal_completion();
void check_latent_query_storage();
void check_latent_windows();

} // namespace qsa_tq_cache_runtime
