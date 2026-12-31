#include "deepseek_v41_ced_fixture.h"
#include "tensor_comparison.h"
#include "engine/state/session/sessions.h"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace tyloi::cuda::test::deepseek_v41_ced {
namespace tb = tyloi::cuda;
using namespace tyloi;
using namespace tyloi::cuda;
using namespace tyloi::cuda::deepseek_v41_runtime;

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
tensor::DenseTensor fp32(std::vector<int64_t> shape) {
    return tb::ones(shape, tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kFloat32));
}
tensor::Tensor matrix(int out, int in) {
    return (tb::randn({out, in}, fp32({1}).options()) / std::sqrt(double(in))).to(tensor::kFloat16).contiguous();
}

model_impl::State& CedFixture::state() const { return static_cast<model_impl::State&>(*request); }

tensor::DenseTensor CedFixture::forward(const tensor::DenseTensor& tokens, tensor::DenseTensor* raw,
                                        std::int64_t confirmed, bool suffix) {
    tensor::Tensor raw_output;
    auto hidden = model
                      ->forward(
                          {
                              .ids = tokens,
                              .raw_hidden = raw ? &raw_output : nullptr,
                              .advance = true,
                              .confirmed = confirmed,
                              .suffix = suffix,
                          },
                          state())
                      .dense();
    if (raw)
        *raw = raw_output.dense();
    return hidden;
}

tensor::DenseTensor CedFixture::prefill(const tensor::DenseTensor& tokens, std::int64_t compute,
                                        tensor::DenseTensor* raw, int cancel_after) {
    tensor::Tensor raw_output;
    const tyloi::models::PrefillOptions options{
        .tokens = tokens.size(1), .compute = compute, .retained = state().position() > 0};
    require(model->prefill_plan(state(), options).layered, "CED prefill plan was not selected");
    auto steps = model->prefill(
        {
            .ids = tokens,
            .raw_hidden = raw ? &raw_output : nullptr,
        },
        state(), {}, options);
    int advanced = 0;
    while (auto step = steps.next()) {
        if (step.graph) {
            require(step.graph->phase == GraphPhase::admit, "Unexpected CED Graph phase");
            execution.budget.reserve(step.graph->growth, true);
        } else if (step.value && step.value->phase == tyloi::models::Prefill::Phase::complete) {
            if (raw)
                *raw = raw_output.dense();
            return step.value->hidden.dense();
        } else if (!step.value && cancel_after && ++advanced == cancel_after) {
            return {};
        }
    }
    throw std::runtime_error("CED finished without a result");
}

TextSessionState CedFixture::snapshot(const std::vector<std::int64_t>& tokens) const {
    return state().capture_text_session_state(tokens);
}

void CedFixture::restore(const TextSessionState& snapshot) {
    tyloi::state::restore(state(), snapshot, execution.executor, execution.weights, execution.budget, nullptr);
}

std::size_t CedFixture::restore_best(tyloi::engine::SessionCache& cache, const std::vector<std::int64_t>& prompt,
                                     std::size_t limit, const std::string& image) {
    return cache
        .restore_best(state(), execution.executor, execution.weights, execution.budget, nullptr, "", prompt, limit,
                      image)
        .tokens;
}

TestDirectory::TestDirectory()
    : path(std::filesystem::temp_directory_path() /
           ("mfq-v41-prefix-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {}

TestDirectory::~TestDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
}

void clear_ram_prefix(tyloi::engine::SessionCache& cache, tyloi::cache::PagedPrefixCache& paged) {
    tyloi::engine::SessionCommand budget{};
    budget.kind = tyloi::engine::SessionCommand::Kind::budget;
    budget.ram_bytes = 0;
    (void)cache.control(budget);
    paged.blocks.flush();
}

bool same_payload(const tensor::Tensor& lhs, const tensor::Tensor& rhs) {
    const auto left = lhs.dense().to(tensor::kCPU).contiguous();
    const auto right = rhs.dense().to(tensor::kCPU).contiguous();
    return same_host_tensor(left, right);
}

CedFixture make_model(TestExecution& execution, int ratio) {
    tb::manual_seed(91);
    auto owned = std::make_unique<model_impl::Model>();
    auto& model = *owned;
    model.primary_device = execution.device.index;
    auto& c = model.config;
    c.hidden = 64;
    c.vocab = 8;
    c.n_layers = 4;
    c.causal_encoder_layers = 2;
    c.hc_mult = 4;
    c.hc_sinkhorn_iters = 20;
    c.hc_eps = 1.e-6;
    c.n_heads = 64;
    c.n_kv_heads = 1;
    c.head_dim = 512;
    c.rope_head_dim = 64;
    c.q_lora_rank = 32;
    c.o_groups = 8;
    c.o_lora_rank = 8;
    c.index_n_heads = 32;
    c.index_head_dim = 128;
    c.index_topk = 16;
    c.candidate_source_layer = 2;
    c.candidate_block_size = 8;
    c.candidate_topk_blocks = 8;
    c.compress_ratios = {0, ratio, 1, 1};
    c.kv_source_layers = {1, 2};
    c.index_source_layers = {1, 2, 3};
    c.sliding_window = 128;
    c.max_position_embeddings = 1024;
    c.dspark_target_layer_ids = {2, 3};
    model.metadata.hidden_size = c.hidden;
    model.metadata.vocab_size = c.vocab;
    model.metadata.num_hidden_layers = c.n_layers;
    model.metadata.hc_mult = 4;
    model.metadata.max_position_embeddings = c.max_position_embeddings;
    model.metadata.rms_norm_eps = c.rms_eps;
    model.embed = matrix(c.vocab, c.hidden);
    model.output_norm = fp32({c.hidden});
    model.tables.engram_parameters = std::make_shared<const EngramHashState::Parameters>(EngramHashState::Parameters{
        8, 3, 2, 0, {1}, {36}, {5, 7, 11, 13}, {0, 5, 12, 23}, {3, 5, 7}, {0, 1, 2, 3, 4, 5, 6, 7}});
    for (int layer = 0; layer < c.n_layers; ++layer) {
        auto block = std::make_unique<Block>();
        auto& b = *block;
        b.config = c;
        b.cuda_device = execution.device.index;
        b.layer = layer;
        b.ratio = c.compress_ratios[layer];
        b.max_context = c.max_position_embeddings;
        b.attention_norm = b.mlp_norm = fp32({c.hidden});
        b.query_a_norm = fp32({c.q_lora_rank});
        b.key_value_norm = b.compressor_norm = fp32({512});
        b.index_key_norm = fp32({128});
        b.sinks = tb::zeros({64}, fp32({1}).options());
        b.attention_mhc_function = tb::randn({24, 4 * c.hidden}, fp32({1}).options()) * .03;
        b.mlp_mhc_function = tb::randn({24, 4 * c.hidden}, fp32({1}).options()) * .03;
        b.attention_mhc_scale = b.mlp_mhc_scale = fp32({3});
        b.attention_mhc_base = b.mlp_mhc_base = tb::zeros({24}, fp32({1}).options());
        b.query_a = matrix(c.q_lora_rank, c.hidden);
        b.query_b = matrix(64 * 512, c.q_lora_rank);
        b.key_value = matrix(512, c.hidden);
        b.output_a = matrix(8 * 8, 64 * 512 / 8);
        b.output_b = matrix(c.hidden, 8 * 8);
        b.compressor_key_value = matrix(512, c.hidden);
        b.compressor_gate = matrix(512, c.hidden);
        b.index_key = matrix(128, 512);
        b.index_query = matrix(32 * 128, c.q_lora_rank);
        b.index_score = matrix(32, c.hidden);
        b.mlp.shared.gate_up().push_back(matrix(128, c.hidden));
        b.mlp.shared.gate_up().push_back(matrix(128, c.hidden));
        b.mlp.shared.down() = matrix(c.hidden, 128);
        // The current block always uses the common MoE operator. A zero-valued
        // routed expert keeps this fixture's original shared-only output.
        const auto half = fp32({1}).options().dtype(tensor::kFloat16);
        b.mlp.router = tb::zeros({1, c.hidden}, half.dtype(tensor::kFloat32));
        b.mlp.top_k = 1;
        b.mlp.gate_up = {tb::zeros({1, 128, c.hidden}, half), tb::zeros({1, 128, c.hidden}, half)};
        b.mlp.down = tb::zeros({1, c.hidden, 128}, half);
        b.rope = tyloi::ops::tail_rope_table(c.max_position_embeddings, c.rope_theta, b.ratio, execution.device,
                                             c.compress_rope_theta);
        model.blocks.push_back(std::move(block));
    }
    auto request = model.make_state();
    request->reset(1);
    return {execution, std::move(owned), std::move(request)};
}
tensor::DenseTensor ids(int tokens) {
    return tb::arange(tokens, tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kInt64))
        .remainder(8.)
        .to(tensor::kInt64)
        .reshape({1, tokens})
        .contiguous();
}
void check_positions(const CedFixture& model, int64_t expected) {
    require(model.state().position() == expected, "CED logical cache position changed");
    for (const auto& block : model.model->blocks) {
        const auto& layer = model.state().shared->layers.at(static_cast<std::size_t>(block->layer));
        require(layer.position == expected, "CED physical cache position changed");
        if (block->kv_source())
            require(layer.compressed_length == expected / block->ratio, "CED duplicated or lost global KV rows");
    }
}

} // namespace tyloi::cuda::test::deepseek_v41_ced
