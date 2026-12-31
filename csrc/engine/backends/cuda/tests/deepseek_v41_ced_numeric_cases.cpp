#include "engine/weights/loader.h"
#include "deepseek_v41_ced_cases.h"
#include "deepseek_v41_ced_fixture.h"
#include "routed_loader_integration_cases.h"
#include "engine/backends/cuda/ops/attention/launch.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/models/deepseek_v41/dspark.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <variant>

namespace tyloi::cuda::test::deepseek_v41_ced {
namespace tb = tyloi::cuda;
using namespace tyloi;
using namespace tyloi::cuda;
using namespace tyloi::cuda::deepseek_v41_runtime;
namespace codec = tyloi::models::deepseek_v41;

void run_dspark_self_check() {
    TestExecution execution;
    auto target = make_model(execution);
    auto config = target.model->config;
    config.hidden = 32;
    config.n_mtp_layers = 1;
    config.dspark_block_size = 4;
    config.dspark_noise_token_id = 7;
    config.dspark_markov_rank = 8;
    config.dspark_n_experts = config.dspark_top_k = 1;

    tyloi::cuda::test::RoutedLoaderSource source;
    const std::string stage = "predictor.stage.0.";
    const auto f32 = tensor::TensorOptions().device(execution.device).dtype(tensor::kFloat32);
    const auto add = [&](const std::string& name, const tensor::DenseTensor& value) {
        source.add_dense(stage + name, value.to(tensor::kCPU).contiguous());
    };
    const auto random = [&](const std::string& name, int out, int in) { add(name, matrix(out, in).dense()); };
    random("main_projection.weight", 32, 64);
    random("attention.key_value.weight", 512, 32);
    random("attention.query_a.weight", 32, 32);
    random("attention.query_b.weight", 64 * 512, 32);
    random("attention.output_a.weight", 64, 64 * 512 / 8);
    random("attention.output_b.weight", 32, 64);
    random("markov.embedding.weight", 8, 8);
    random("markov.output.weight", 8, 8);
    random("confidence.projection.weight", 1, 40);
    for (const auto* key : {"main_norm.weight", "output_norm.weight", "attention.norm.weight", "mlp.norm.weight",
                            "attention.query_a_norm.weight"})
        add(key, tb::ones({32}, f32));
    add("attention.key_value_norm.weight", tb::ones({512}, f32));
    add("attention.sink", tb::zeros({64}, f32));
    for (const std::string branch : {"attention", "mlp"}) {
        // Source names are canonical; MHC state fields have no weight suffix.
        add(branch + ".mhc.pre.function", tb::randn({24, 128}, f32) * .03);
        add(branch + ".mhc.pre.scale", tb::ones({3}, f32));
        add(branch + ".mhc.pre.base", tb::zeros({24}, f32));
    }
    add("mlp.router.weight", tb::zeros({1, 32}, f32));
    add("mlp.router.bias", tb::zeros({1}, f32));
    add("mlp.experts.gate.weight", tb::zeros({1, 32, 32}, f32.dtype(tensor::kFloat16)));
    add("mlp.experts.up.weight", tb::zeros({1, 32, 32}, f32.dtype(tensor::kFloat16)));
    add("mlp.experts.down.weight", tb::zeros({1, 32, 32}, f32.dtype(tensor::kFloat16)));
    random("mlp.shared_expert.gate.weight", 32, 32);
    random("mlp.shared_expert.up.weight", 32, 32);
    random("mlp.shared_expert.down.weight", 32, 32);

    const auto loader = tyloi::weights::Loader(source, execution.weights, {}, {.target = execution.device});
    auto mtp = load_dspark_if_present(loader, config, matrix(8, 32), matrix(8, 32), 0.0);
    require(bool(mtp), "DSpark fixture did not load its predictor weights");
    auto state = mtp->make_state();
    const auto history = tb::randn({1, 257, 64}, f32).to(tensor::kFloat16);
    const auto tail = history.narrow(1, 129, 128).contiguous();
    const auto last = history.narrow(1, 256, 1).contiguous();
    const auto next = history.narrow(1, 0, 1).contiguous();
    const auto ring = [](const MtpSessionState& snapshot) {
        return std::get<codec::MtpSnapshot>(snapshot.payload).rings.front();
    };
    const auto snapshot = [&] { return mtp->capture_session_state(*state, state->position(), last); };
    const auto restore = [&](const MtpSessionState& saved) {
        auto transaction = mtp->prepare_restore(*state, saved);
        execution.budget.reserve(transaction->growth());
        transaction->stage();
        execution.executor.submit(transaction->storage());
        execution.executor.drain();
        transaction->publish();
    };
    const auto draft = [&] {
        tensor::Tensor logits;
        auto steps = mtp->draft_block(*state, ids(1), 2, false, {});
        while (auto step = steps.next()) {
            if (step.graph)
                execution.budget.reserve(step.graph->growth);
            if (step.value)
                logits = std::move(*step.value);
        }
        require(logits && logits.dense().sizes() == tensor::IntArrayRef({1, 2, 8}) &&
                    std::isfinite(logits.dense().abs().max().item<float>()),
                "DSpark padded attention draft returned invalid logits");
        return logits;
    };

    mtp->reset(*state);
    mtp->append_target_context(*state, history, 0);
    const auto full = snapshot();
    const auto expected_draft = draft();
    mtp->reset(*state);
    mtp->seed_target_context(*state, tail, 257);
    const auto saved = snapshot();
    require(state->position() == 257 && same_payload(ring(saved), ring(full)) && same_payload(draft(), expected_draft),
            "DSpark bounded prompt seed changed the ring or padded attention draft");
    mtp->append_target_context(*state, next, 257);
    require(state->position() == 258, "DSpark append changed the next absolute position");
    const auto advanced = snapshot();
    restore(saved);
    require(state->position() == 257 && same_payload(ring(snapshot()), ring(full)),
            "DSpark session restore lost its committed ring");
    mtp->append_target_context(*state, next, 257);
    require(same_payload(ring(snapshot()), ring(advanced)) && same_payload(ring(saved), ring(full)),
            "DSpark session changed continuation or modified an immutable snapshot");

    auto broken = saved;
    auto& bad_ring = std::get<codec::MtpSnapshot>(broken.payload).rings.front();
    bad_ring = tyloi::ops::slice(bad_ring, 1, 0, 127);
    bool rejected = false;
    try {
        restore(broken);
    } catch (const CudaSessionStateError&) {
        rejected = true;
    }
    require(rejected && state->position() == 258 && same_payload(ring(snapshot()), ring(advanced)),
            "DSpark restore accepted an incompatible ring or changed active history");

    mtp->append_target_context(*state, tail, 400);
    const auto skipped = snapshot();
    mtp->reset(*state);
    mtp->seed_target_context(*state, tail, 528);
    require(state->position() == 528 && same_payload(ring(skipped), ring(snapshot())),
            "DSpark replacement window did not preserve absolute ring positions");
    rejected = false;
    try {
        mtp->append_target_context(*state, next, 600);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected && state->position() == 528, "DSpark skipped live history without a complete replacement window");

    target.model->config.hidden = 2;
    target.model->config.dspark_target_layer_ids = {3, 1};
    target.state().begin_forward(true);
    auto& shared = *target.state().shared;
    const auto first = tb::arange(8, f32).reshape({1, 1, 4, 2});
    shared.capture_dspark_target(1, target.model->config, first + 8.0);
    shared.capture_dspark_target(3, target.model->config, first);
    const auto captured = shared.dspark_target_hidden().to(tensor::kCPU).contiguous();
    require(captured.sizes() == tensor::IntArrayRef({1, 1, 4}) && captured.data_ptr<float>()[0] == 3.0f &&
                captured.data_ptr<float>()[2] == 11.0f,
            "DSpark target order changed");
}

void check_tail_rope() {
    TestExecution execution;
    const auto options = tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kFloat32);
    int cases = 0;
    // 1024 * 64 * (512 / 2) pairs still exceed the 65535-block grid by one block.
    constexpr int large = 1024;
    for (auto dtype : {tensor::kFloat16, tensor::kFloat32})
        for (int tokens : {1, 6, 129, large}) {
            const int heads = tokens == large ? 64 : 3, width = tokens == large ? 512 : 96;
            auto x = tb::full({1, tokens, heads, width}, .25, options.dtype(dtype)).transpose(1, 2);
            auto positions = tb::arange(tokens, options.dtype(tensor::kInt64));
            auto angles = tb::arange(tokens * 32, options).reshape({tokens, 32}) * .013;
            auto cosine = tb::cos(angles), sine = tb::sin(angles);
            auto head = x.slice(-1, 0, width - 64).contiguous(), tail = x.slice(-1, width - 64, width).contiguous();
            auto rotated = glm_interleaved_rope_cuda(tail, positions, cosine, sine, 64);
            auto expected = tb::cat({head, rotated}, -1).contiguous();
            auto actual = dsv4_tail_rope_cuda(x, positions, cosine, sine, 64);
            require(actual.equal(expected), "fused strided tail RoPE differs from materialized rotation");
            ++cases;
        }
    std::cout << "tail_rope_cases=" << cases << " FP16/FP32 strided/large-grid exact PASS\n";
}

void check_modality_routing() {
    TestExecution execution;
    int cases = 0;
    for (auto dtype : {tensor::kFloat16, tensor::kFloat32})
        for (int experts : {384, 641})
            for (int rows : {2, 5}) {
                auto options = tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kFloat32);
                auto logits = (tb::arange(int64_t(rows) * experts, options) * .001)
                                  .reshape({rows, experts})
                                  .to(dtype)
                                  .contiguous();
                std::vector<float> biases(rows * experts, 0.f);
                for (int row = 0; row < rows; ++row)
                    biases[row * experts + (row * 53 + 7) % experts] = 1000.f;
                auto bias = tb::tensor(biases, options).reshape({rows, experts});
                auto batch = moe_topk_cuda(logits, 6, false, true, true, false, bias, 1e-20, 1.0);
                auto shared_bias = bias.narrow(0, 0, 1).contiguous();
                auto shared = moe_topk_cuda(logits, 6, false, true, true, false, shared_bias, 1e-20, 1.0);
                auto flat_bias =
                    moe_topk_cuda(logits, 6, false, true, true, false, shared_bias.reshape({experts}), 1e-20, 1.0);
                require(
                    (shared[0].to(tensor::kFloat32) - flat_bias[0].to(tensor::kFloat32)).abs().max().item<float>() ==
                            0 &&
                        (shared[1] - flat_bias[1]).abs().max().item<float>() < 1e-6,
                    "per-token routing removed the existing shared correction bias broadcast");
                for (int row = 0; row < rows; ++row) {
                    auto expected = moe_topk_cuda(logits.narrow(0, row, 1).contiguous(), 6, false, true, true, false,
                                                  bias.narrow(0, row, 1).reshape({experts}), 1e-20, 1.0);
                    require((batch[0].narrow(0, row, 1).to(tensor::kFloat32) - expected[0].to(tensor::kFloat32))
                                    .abs()
                                    .max()
                                    .item<float>() == 0,
                            "per-token vision bias selected another token's experts");
                    require((batch[1].narrow(0, row, 1) - expected[1]).abs().max().item<float>() < 1e-6,
                            "vision correction bias changed unbiased routing weights");
                }
                ++cases;
            }
    std::cout << "modality_router_cases=" << cases << " cached/generic FP16/FP32 PASS\n";
}

} // namespace tyloi::cuda::test::deepseek_v41_ced
