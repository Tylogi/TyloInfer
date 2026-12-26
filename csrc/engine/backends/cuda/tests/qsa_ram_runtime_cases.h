#pragma once

#include <cstddef>
#include <optional>
#include <string>

namespace qsa_ram_runtime {

void check_batch_plan_reuse();
void check_qsa_publication_batch();
void setting(const char* name, const std::string& value);
void run(int bits, int heads, int width, std::size_t cache_bytes, bool fixed_precision = false);
void snapshot_roundtrip(int bits);
void pressure(const std::string& directory);
void prefill_pinning();
void reclaimer_lifetime();
void combined_ram_caps(const std::string& directory);
void failed_ssd_copy(const std::string& directory);
void prefill_layer_bytes(const std::string& directory);
void prefill_pressure_recheck(const std::string& directory);
void shared_cache_late_session();
void prefill_recall_arena();
void packed_spill_cache(const std::string& directory);
void graph_source_transaction();
void ram_pressure_retained_graph();
void restore_reservation_and_idle_release();
void fragmented_ram_capacity(const std::string& directory, bool foreground);
void ssd_kv_preserves_expert_ram(const std::string& directory);
void shared_stage_admission_lifetime(const std::string& directory);
void mixed_prefix_graph(const std::string& directory, std::optional<int> fixed = {},
                        std::optional<bool> host_metadata = {}, bool cpu_indexer = false, bool scalar_indexer = false);
void graph_capability_is_read_only(const std::string& directory);
void prefill_loan_lifetime();
bool prefill_allocation_plan_regression();
void long_prefill_operand_reuse();
void cpu_indexer_prefill();
void offload_ram_lru(const std::string& directory);
void packed_latent_offload();
void weighted_indexer_parity();

} // namespace qsa_ram_runtime
