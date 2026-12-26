#pragma once
#include "execution_fixture.h"
#include "engine/backends/cuda/ops/attention/launch.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/generation/prefill/prefill.h"
#include "engine/models/deepseek_v41/ops.h"
#include "engine/models/deepseek_v41/session_codec.h"
#include "engine/models/deepseek_v41/vision.h"
#include "engine/models/session/cache.h"
#include "engine/requests/output.h"
#include "engine/requests/request.h"
#include "engine/state/session/sessions.h"
#include "engine/weights/cache/workspace.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/cache/routed_images.h"
#include "engine/weights/encoding/dense/blob.h"
#include "engine/weights/encoding/gguf_quant.h"
#include "engine/weights/moe/ggml_bank.h"
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace tyloi::cuda::test::deepseek_v41_ced {
namespace model_impl = tyloi::cuda::deepseek_v41;

void require(bool value, const char* message);
tyloi::DenseTensor fp32(std::vector<std::int64_t> shape);
tyloi::Tensor matrix(int out, int in);

struct CedFixture {
    ::TestExecution& execution;
    std::unique_ptr<model_impl::Model> model;
    std::unique_ptr<tyloi::models::State> request;

    model_impl::State& state() const;
    tyloi::DenseTensor forward(const tyloi::DenseTensor& tokens, tyloi::DenseTensor* raw = nullptr,
                               std::int64_t confirmed = 0, bool suffix = false);
    tyloi::DenseTensor prefill(const tyloi::DenseTensor& tokens, std::int64_t compute,
                               tyloi::DenseTensor* raw = nullptr, int cancel_after = 0);
    ::TextSessionState snapshot(const std::vector<std::int64_t>& tokens) const;
    void restore(const ::TextSessionState& snapshot);
    std::size_t restore_best(tyloi::engine::SessionCache& cache, const std::vector<std::int64_t>& prompt,
                             std::size_t limit, const std::string& image = {});
};

struct TestDirectory {
    std::filesystem::path path;
    TestDirectory();
    ~TestDirectory();
};

void clear_ram_prefix(tyloi::engine::SessionCache& cache, tyloi::cache::PagedPrefixCache& paged);
bool same_payload(const tyloi::Tensor& lhs, const tyloi::Tensor& rhs);
CedFixture make_model(::TestExecution& execution, int ratio = 2);
tyloi::DenseTensor ids(int tokens);
void check_positions(const CedFixture& model, std::int64_t expected);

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
