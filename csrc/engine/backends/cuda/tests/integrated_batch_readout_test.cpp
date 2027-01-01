// Local graph-shell contract: synthetic identity embeddings/head, no transformer
// blocks or checkpoint/model loader. Exercises the actual production batch owner.
#include "execution_fixture.h"
#include "engine/error.h"
#include "engine/generation/batch/batch.h"
#include "engine/generation/batch/ops.h"
#include "engine/generation/output.h"
#include "engine/models/qwen35/batch.h"
#include "paged_quantized_attention_rows_cases.h"
#include "engine/models/qwen4/components.h"
#include "engine/models/qwen4/cuda.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/models/qwen4_exp/components.h"
#include "engine/models/qwen4_exp/cuda.h"
#include "engine/models/qwen4_exp/predictor.h"
#include "engine/ops/residual.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/weights/source/meta.h"
#include <iostream>
#include <cmath>
#include <cstring>
using namespace tyloi;
namespace tb = tyloi::cuda;
std::string phase;
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void refuse_raw(TestExecution& ex, const GraphRequest& request, std::size_t bytes) {
    require(request.phase == GraphPhase::admit && request.growth == models::BatchGrowth{{ex.device, bytes}},
            "missing independent raw buffer admission");
    const auto limit = tb::default_context(ex.device.index)->memory_stats().limit;
    auto growth = request.growth;
    growth.emplace_back(ex.device, limit);
    try {
        ex.budget.reserve_graph(growth, true);
    } catch (const engine::InferenceInputError& error) {
        require(error.code == engine::InferenceInputErrorCode::ContextLength, "unexpected graph refusal");
        return;
    }
    throw std::runtime_error("admitted output beyond remaining budget");
}

void refuse_allocation(auto& job, tyloi::tensor::Device device) {
    const auto context = tb::default_context(device.index);
    const auto stats = context->memory_stats();
    context->set_memory_limit(std::max(stats.allocated, context->local_memory_usage()));
    bool rejected = false;
    try {
        (void)job.next();
    } catch (const engine::GraphMemoryBudgetExceeded&) {
        rejected = true;
    }
    context->set_memory_limit(stats.limit);
    require(rejected, "pre-replay allocation was not classified as a graph refusal");
}

void pinned_admission(TestExecution& ex) {
    const auto bytes = std::size_t{1} << 60;
    try {
        ex.budget.reserve_host_pinning(ex.device, bytes);
        throw std::runtime_error("oversized pin admitted");
    } catch (const engine::GraphMemoryBudgetExceeded&) {
        throw;
    } catch (const engine::ResourceExhausted&) {
        try {
            ex.budget.reserve_graph({}, false, models::BatchGrowth{{ex.device, bytes}});
        } catch (const engine::GraphMemoryBudgetExceeded& error) {
            require(std::string(error.what()).find(std::to_string(bytes)) != std::string::npos,
                    "lost pinning diagnostic");
            return;
        }
    }
    throw std::runtime_error("graph accepted oversized pin");
}

models::qwen35::Model qwen35_fixture_model(tyloi::tensor::Device device) {
    namespace fixture = paged_quantized_attention_rows_test;
    models::qwen35::Model model;
    model.device = device;
    model.metadata.max_position_embeddings = 96;
    model.metadata.hidden_size = model.metadata.vocab_size = 32;
    model.embed = model.lm_head = fixture::data({32, 32}, 9, device, tyloi::tensor::kFloat16);
    models::qwen35::Full layer;
    layer.attention = fixture::attention(device);
    layer.attention.no_rope = true;
    model.output_norm = layer.ffn_norm = layer.attention.attn_norm;
    auto& mlp = std::get<models::Mlp>(layer.ffn);
    mlp.gate_up() = {model.embed, model.embed};
    mlp.down() = model.embed;
    model.layers.push_back({std::move(layer), device, {}});
    return model;
}

void qwen35_retention(TestExecution& ex) {
    phase = "qwen35 retention";
    auto model = qwen35_fixture_model(ex.device);
    auto batch = model.make_batch({.slots = 2, .preallocate = true, .graph = true});
    batch->initialize();
    auto a = batch->make_state(1), b = batch->make_state(1);
    a->initialize();
    b->initialize();
    tyloi::tensor::Tensor left, right;
    const auto run = [&](int token, bool refuse) {
        const auto pos = a->position();
        models::BatchRow rows[]{{a.get(), token, pos, 32, true, false, &left},
                                {b.get(), token + 1, pos, 32, true, false, &right}};
        batch->prepare_decode(rows);
        auto planning = batch->plan(rows, false);
        std::unique_ptr<models::Batch::Plan> plan;
        while (auto step = planning.next())
            if (step.value)
                plan = std::move(*step.value);
        require(plan && plan->rebuild == !pos, "Qwen3.5 replay missed graph");
        ex.budget.reserve_graph(plan->growth, false, plan->pinned_growth);
        tyloi::tensor::Tensor host;
        auto job = batch->capture(rows, host, false, *plan);
        bool admitted = false;
        while (auto step = job.next())
            if (step.graph) {
                if (step.graph->phase == GraphPhase::admit) {
                    require(a->position() == pos && b->position() == pos, "late raw admission");
                    if (refuse) {
                        refuse_raw(ex, *step.graph, left.nbytes() + right.nbytes());
                        refuse_allocation(job, ex.device);
                        return;
                    }
                    admitted = true;
                }
                ex.budget.reserve_graph(step.graph->growth, step.graph->measured, step.graph->pinned_growth);
            }
        require(!refuse && admitted && left && right && a->position() == pos + 1 && b->position() == pos + 1,
                "missing Qwen3.5 retained output");
    };
    run(1, false);
    const auto peer = right, saved = ops::clone(right);
    run(3, true);
    require(a->position() == 1 && b->position() == 1, "refusal advanced Qwen3.5 state");
    run(3, false);
    paged_quantized_attention_rows_test::exact(peer, saved, "Qwen3.5 peer history overwritten by replay");
    require(ops::read_floats(peer) != ops::read_floats(right), "replay did not change Qwen3.5 output");
}

void qwen35_paged_unload(TestExecution& ex) {
    phase = "qwen35 paged unload";
    auto model = qwen35_fixture_model(ex.device);

    engine::Config config;
    config.device = ex.device;
    config.continuous_batch.max_sequences = 1;
    config.continuous_batch.prefill_token_budget = 8;
    config.continuous_batch.packed_tokens = 8;
    config.continuous_batch.paged_kv = true;
    config.continuous_batch.preallocate = true;
    config.continuous_batch.cuda_graph = false;
    config.continuous_batch.packed_prefill = false;
    config.generation.prefill_chunk_size = 8;
    auto batch = engine::make_batch(model, ex.executor, ex.weights, ex.budget, ex.sessions, config, {}, nullptr);
    require(batch != nullptr, "Qwen3.5 continuous batch was not created");

    engine::InferenceRequest request;
    request.prompt = {1};
    request.sampling.max_tokens = 1;
    request.sampling.temperature = 0;
    engine::InferenceOutput output(request, nullptr, "qwen35-paged-unload");
    {
        auto generation = batch->generate("qwen35-paged-unload", request, output);
        auto step = generation.next();
        for (int iteration = 0; iteration < 64 && step; ++iteration) {
            batch->step({"qwen35-paged-unload"});
            step = generation.next();
        }
        require(!step, "Qwen3.5 continuous generation did not finish");
    }
    // The completed request leaves a reusable paged state in Ops. Unloading
    // must release that state before its model-owned PagedKv pool.
    batch.reset();
}

template <class Model, class State, class Graph, class Predictor> void contract(const char* name, TestExecution& ex) {
    phase = std::string(name) + ":initialize";
    Model model;
    model.device = ex.device;
    model.activation_type = tyloi::tensor::kFloat32;
    model.config = {};
    model.config.maximum = 8192;
    model.config.hidden = 32;
    model.config.vocab = 32;
    model.metadata.hidden_size = 32;
    model.metadata.vocab_size = 32;
    model.metadata.hc_mult = 1;
    std::vector<float> eye(1024);
    for (int i = 0; i < 32; ++i)
        eye[i * 32 + i] = 1.f;
    model.embed = tb::tensor(eye).reshape({32, 32}).to(tyloi::tensor::kCUDA);
    model.lm_head = model.embed;
    ops::ResidualWeights rw{
        tb::ones({32}, tyloi::tensor::TensorOptions().device(ex.device).dtype(tyloi::tensor::kFloat32)), {}, {}, {}};
    model.final_mixer = std::make_unique<ops::Residual>(rw, ops::ResidualConfig{32, 1, 1e-6, true, ex.device});
    State first(model), replacement(model), second(model);
    first.batch = replacement.batch = second.batch = 1;
    auto seed = [&](State& s, int p) {
        s.cache_pos = p;
        s.positions = tb::arange(p, tyloi::tensor::TensorOptions().device(ex.device).dtype(tyloi::tensor::kInt64));
        s.speculative_start = -1;
    };
    seed(first, 1);
    seed(replacement, 1);
    seed(second, 1);
    Graph graph(model);
    int checks = 0, rebuilds = 0, reuses = 0;
    std::vector<std::int64_t> last_expected;
    std::vector<tyloi::tensor::Tensor> retained;
    std::vector<std::vector<std::int64_t>> retained_ids;
    auto handle = [&](const GraphRequest& g) {
        ex.budget.reserve_graph(g.growth, g.measured, g.pinned_growth);
        if (g.prepared)
            *g.prepared = true;
    };
    bool retain_raw = false;
    auto plan = [&](const std::vector<State*>& rows, bool greedy, int width) {
        auto seq = graph.plan(rows, greedy, width ? std::vector<int64_t>(rows.size(), width) : std::vector<int64_t>{},
                              retain_raw);
        std::optional<typename Graph::Plan> value;
        while (auto step = seq.next()) {
            if (step.graph)
                handle(*step.graph);
            if (step.value)
                value = std::move(step.value);
        }
        require(value.has_value(), "missing synthetic graph plan");
        return std::move(*value);
    };
    auto execute = [&](std::vector<State*> rows, bool greedy, int width, int epoch, bool expected_rebuild,
                       int64_t* fixed_cpu = nullptr, int64_t* fixed_pin = nullptr) {
        phase = std::string(name) + ":plan epoch=" + std::to_string(epoch);
        auto p = plan(rows, greedy, width);
        require(p.rebuild == expected_rebuild, "unexpected variant reuse/rebuild");
        p.rebuild ? ++rebuilds : ++reuses;
        ex.budget.reserve_graph(p.growth, false, p.pinned_growth);
        const int tokens = width ? width : 1;
        std::vector<int64_t> ids(rows.size() * tokens);
        for (size_t i = 0; i < ids.size(); ++i)
            ids[i] = (epoch * 7 + i * 3) % 32;
        tyloi::tensor::Tensor input =
            tb::tensor(ids, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt64))
                .reshape({int64_t(rows.size()), tokens});
        phase = std::string(name) + ":run epoch=" + std::to_string(epoch);
        auto seq = graph.run(rows, input, greedy, p, false);
        std::optional<typename Graph::Output> out;
        bool fixed = false;
        while (auto step = seq.next()) {
            if (step.graph) {
                phase = std::string(name) + ":run epoch=" + std::to_string(epoch) +
                        " phase=" + std::to_string(int(step.graph->phase));
                if (!fixed && step.graph->phase == GraphPhase::admit) {
                    fixed = true;
                    if (fixed_cpu) {
                        *fixed_cpu = 0;
                        for (auto [d, n] : step.graph->growth)
                            if (d.is_cpu())
                                *fixed_cpu += n;
                    }
                    if (fixed_pin) {
                        *fixed_pin = 0;
                        for (auto [d, n] : step.graph->pinned_growth)
                            *fixed_pin += n;
                    }
                }
                handle(*step.graph);
            }
            if (step.value)
                out = std::move(step.value);
        }
        require(out.has_value(), "missing batch output");
        auto& v = out->logits;
        require(out->raw.defined() == (width > 0 || retain_raw), "unexpected MTP batch output");
        if (greedy && !width) {
            require(v.device().is_cpu() && v.scalar_type() == tyloi::tensor::kInt64, "greedy output is not host int64");
            require(ops::read_integers(v) == ids, "stale batch host token");
            last_expected = ids;
        } else {
            require(v.device().is_cuda() && v.scalar_type() == tyloi::tensor::kFloat32,
                    "logits/verification inherited greedy packet");
            require(v.numel() == int64_t(ids.size() * 32), "logits shape");
            tyloi::tensor::DenseTensor host = v.dense().cpu().contiguous();
            for (size_t row = 0; row < ids.size(); ++row) {
                int best = 0;
                for (int col = 0; col < 32; ++col) {
                    float x = host.data_ptr<float>()[row * 32 + col];
                    require(std::isfinite(x), "nonfinite graph logits");
                    if (x > host.data_ptr<float>()[row * 32 + best])
                        best = col;
                }
                require(best == ids[row], "logits/verification argmax");
            }
        }
        ++checks;
        return std::move(*out);
    };
    int64_t logits_cpu = 0, logits_pin = 0, greedy_cpu = 0, greedy_pin = 0;
    execute({&first}, false, 0, 1, true, &logits_cpu, &logits_pin);
    graph.clear();
    auto surviving = execute({&first}, true, 0, 2, true, &greedy_cpu, &greedy_pin).logits;
    require(greedy_cpu - logits_cpu == 8 && greedy_pin - logits_pin == 8,
            "greedy pinned admission is not 8 bytes per row");
    execute({&first}, true, 0, 3, false);
    execute({&first}, false, 0, 4, true);
    execute({&first}, true, 1, 5, true);
    execute({&first}, true, 0, 6, false);
    execute({&first}, false, 0, 7, false);
    execute({&first}, true, 1, 8, false);
    // Wider verification must preserve device logits and its own captured program.
    execute({&first}, true, 2, 9, true);
    first.speculative_start = -1;
    execute({&first}, true, 0, 10, false);
    retained.push_back(surviving);
    retained_ids.push_back(last_expected);
    // Crossing capacity clears variants; old owning host views remain readable.
    seed(first, 256);
    execute({&first}, true, 0, 11, true);
    require(ops::read_integers(retained.back()) == retained_ids.back(), "capacity replacement freed prior output");
    surviving = execute({&replacement}, true, 0, 12, true).logits;
    auto replaced_expected = last_expected;
    execute({&first, &second}, true, 0, 13, true);
    require(ops::read_integers(surviving) == replaced_expected, "request replacement freed prior output");
    execute({&first, &second}, false, 0, 14, true);
    execute({&first, &second}, true, 0, 15, false);
    // Invalid input is rejected without a published result or position advance.
    auto p = plan({&first, &second}, true, 0);
    auto before = first.cache_pos;
    bool rejected = false;
    std::vector<State*> invalid_rows{&first, &second};
    tyloi::tensor::Tensor bad_input =
        tb::zeros({2, 1}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
    try {
        auto seq = graph.run(invalid_rows, bad_input, true, p, false);
        while (auto s = seq.next())
            if (s.graph)
                handle(*s.graph);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && first.cache_pos == before, "invalid input changed state or produced success");
    // Cancel coroutine during admission, then clear and retry using a new plan.
    graph.clear();
    auto cancelled = plan({&first}, true, 0);
    {
        std::vector<State*> cancel_rows{&first};
        tyloi::tensor::Tensor input = tb::tensor(std::vector<int64_t>{17}).reshape({1, 1});
        auto seq = graph.run(cancel_rows, input, true, cancelled, false);
        auto step = seq.next();
        require(step.graph.has_value(), "cancel point absent");
    }
    graph.clear();
    execute({&first}, true, 0, 16, true);
    auto tail = execute({&first}, true, 0, 17, false).logits;
    auto tail_ids = last_expected;
    graph.release(first);
    require(ops::read_integers(tail) == tail_ids, "release invalidated returned packet");
    graph.clear();
    require(ops::read_integers(tail) == tail_ids, "clear invalidated returned packet");
    // Replay with different tokens to deterministically overwrite the captured workspace.
    model.parts = std::make_unique<typename decltype(model.parts)::element_type>();
    model.parts->mtp = std::make_unique<Predictor>();
    execute({&first, &second}, false, 0, 18, true);
    for (int width : {0, 1}) {
        retain_raw = width == 0;
        const auto saved = execute({&first, &second}, false, width, 19, width != 0).raw;
        const auto snapshot = saved.dense().cpu().contiguous();
        {
            const auto before_left = first.cache_pos, before_right = second.cache_pos;
            std::vector<State*> rows{&first, &second};
            auto replay = plan(rows, false, width);
            require(!replay.rebuild, "expected cached plan");
            tyloi::tensor::Tensor input = tb::tensor(std::vector<int64_t>{4, 7}).reshape({2, 1});
            auto job = graph.run(rows, input, false, replay, false);
            bool refused = false;
            while (auto step = job.next()) {
                require(step.graph.has_value(), "cached replay skipped output admission");
                if (step.graph->growth == models::BatchGrowth{{ex.device, saved.nbytes()}}) {
                    refuse_raw(ex, *step.graph, saved.nbytes());
                    refuse_allocation(job, ex.device);
                    refused = true;
                    break;
                }
                handle(*step.graph);
            }
            require(refused, "missing raw admission");
            require(first.cache_pos == before_left && second.cache_pos == before_right, "raw refusal advanced state");
        }
        execute({&first, &second}, false, width, 20, false);
        const auto after = saved.dense().cpu().contiguous();
        require(snapshot.numel() == 64 && !std::memcmp(snapshot.data_ptr(), after.data_ptr(), snapshot.nbytes()),
                "replay overwrote retained MTP batch rows");
    }
    for (size_t i = 0; i < retained.size(); ++i)
        require(ops::read_integers(retained[i]) == retained_ids[i], "old retained packet mutated");
    std::cout << tyloi::weights::Metadata{{"suite", "production_batch_graph_shell"},
                                          {"model", name},
                                          {"checks", checks},
                                          {"rebuilds", rebuilds},
                                          {"reuses", reuses},
                                          {"captures", graph.captures()},
                                          {"replays", graph.replays()},
                                          {"greedy_extra_cpu_bytes", greedy_cpu - logits_cpu},
                                          {"greedy_extra_pinned_bytes", greedy_pin - logits_pin},
                                          {"capacity_replacement", true},
                                          {"request_replacement", true},
                                          {"invalid_input_rejected", rejected},
                                          {"cancel_admission_retry", true},
                                          {"status", "PASS"},
                                          {"model_requests", 0}}
                     .dump()
              << std::endl;
}
int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices || !mfq_cuda_graph_capture_supported())
        return 77;
    const MfqCudaGuard guard(0);
    TestExecution ex;
    tb::default_context(0)->set_memory_limit(28ULL << 30);
    models::BatchGrowth checkpoint;
    const tyloi::tensor::Device other(tyloi::tensor::kCUDA, 1);
    tb::add_gdn_checkpoint_growth(checkpoint, other, 2, 3);
    require(checkpoint == models::BatchGrowth{{other, 96}, {tyloi::tensor::Device(tyloi::tensor::kCPU), 96}},
            "wrong GDN checkpoint device");
    pinned_admission(ex);
    qwen35_retention(ex);
    qwen35_paged_unload(ex);
    contract<models::qwen4::Model, models::qwen4::State, models::qwen4::Qwen4BatchDecodeGraph,
             models::qwen4::Predictor>("qwen4", ex);
    contract<models::qwen4_exp::Model, models::qwen4_exp::State, models::qwen4_exp::Qwen4BatchDecodeGraph,
             models::qwen4_exp::Predictor>("qwen4_exp", ex);
    return 0;
} catch (const std::exception& e) {
    std::cerr << phase << ": " << e.what() << '\n';
    return 1;
}
