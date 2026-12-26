#pragma once

namespace tyloi::cuda::test::deepseek_v41_ced {
void check_tail_rope();
void check_modality_routing();
void check_ordinary_prefill_workspace_loan();
void check_session_snapshots();
void check_paged_sessions();
void check_prefix_tail_retention();
void check_exact_short();
void check_short_prefill_tiles(int tile_tokens = 8);
void check_long_and_cancel();
void check_retained_prefix();
void run_dspark_self_check();
} // namespace tyloi::cuda::test::deepseek_v41_ced
