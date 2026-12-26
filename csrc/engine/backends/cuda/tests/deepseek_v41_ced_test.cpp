#include "execution_fixture.h"
#include "routed_loader_integration_test.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/env.h"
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
#include "engine/weights/encoding/dense/blob.h"
#include "engine/weights/encoding/gguf_quant.h"
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <system_error>

namespace {
namespace tb = tyloi::cuda;
using namespace tyloi::cuda;
using namespace tyloi;
using namespace tyloi::cuda::deepseek_v41_runtime;
namespace model_impl = tyloi::cuda::deepseek_v41;
namespace codec = tyloi::models::deepseek_v41;

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
DenseTensor fp32(std::vector<int64_t> shape) {
    return tb::ones(shape, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat32));
}
Tensor matrix(int out, int in) {
    return (tb::randn({out, in}, fp32({1}).options()) / std::sqrt(double(in))).to(tyloi::kFloat16).contiguous();
}

struct CedFixture {
    TestExecution& execution;
    std::unique_ptr<model_impl::Model> model;
    std::unique_ptr<tyloi::models::State> request;

    model_impl::State& state() const { return static_cast<model_impl::State&>(*request); }

    DenseTensor forward(const DenseTensor& tokens, DenseTensor* raw = nullptr, std::int64_t confirmed = 0,
                        bool suffix = false) {
        Tensor raw_output;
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

    DenseTensor prefill(const DenseTensor& tokens, std::int64_t compute, DenseTensor* raw = nullptr,
                        int cancel_after = 0) {
        Tensor raw_output;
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

    TextSessionState snapshot(const std::vector<std::int64_t>& tokens) const {
        return state().capture_text_session_state(tokens);
    }

    void restore(const TextSessionState& snapshot) {
        tyloi::state::restore(state(), snapshot, execution.executor, execution.weights, execution.budget, nullptr);
    }

    std::size_t restore_best(tyloi::engine::SessionCache& cache, const std::vector<std::int64_t>& prompt,
                             std::size_t limit, const std::string& image = {}) {
        return cache
            .restore_best(state(), execution.executor, execution.weights, execution.budget, nullptr, "", prompt, limit,
                          image)
            .tokens;
    }
};

struct TestDirectory {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("mfq-v41-prefix-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~TestDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

void clear_ram_prefix(tyloi::engine::SessionCache& cache, tyloi::cache::PagedPrefixCache& paged) {
    tyloi::engine::SessionCommand budget{};
    budget.kind = tyloi::engine::SessionCommand::Kind::budget;
    budget.ram_bytes = 0;
    (void)cache.control(budget);
    paged.blocks.flush();
}

bool same_payload(const Tensor& lhs, const Tensor& rhs) {
    const auto left = lhs.dense().to(kCPU).contiguous();
    const auto right = rhs.dense().to(kCPU).contiguous();
    if (left.sizes() != right.sizes() || left.scalar_type() != right.scalar_type())
        return false;
    return !left.nbytes() || std::memcmp(left.data_ptr(), right.data_ptr(), left.nbytes()) == 0;
}

void check_tail_rope() {
    TestExecution execution;
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat32);
    int cases = 0;
    for (auto dtype : {tyloi::kFloat16, tyloi::kFloat32})
        for (int tokens : {1, 6, 129, 4080}) {
            const int heads = tokens == 4080 ? 64 : 3, width = tokens == 4080 ? 512 : 96;
            auto x = tb::full({1, tokens, heads, width}, .25, options.dtype(dtype)).transpose(1, 2);
            auto positions = tb::arange(tokens, options.dtype(tyloi::kInt64));
            auto angles = tb::arange(tokens * 32, options).reshape({tokens, 32}) * .013;
            auto cosine = tb::cos(angles), sine = tb::sin(angles);
            auto head = x.slice(-1, 0, width - 64).contiguous(), tail = x.slice(-1, width - 64, width).contiguous();
            auto rotated = glm_interleaved_rope_cuda(tail, positions, cosine, sine, 64);
            auto expected = tb::cat({head, rotated}, -1).contiguous();
            auto actual = dsv4_tail_rope_cuda(x, positions, cosine, sine, 64);
            require((actual.to(tyloi::kFloat32) - expected.to(tyloi::kFloat32)).abs().max().item<float>() == 0,
                    "fused strided tail RoPE differs from materialized rotation");
            ++cases;
        }
    std::cout << "tail_rope_cases=" << cases << " FP16/FP32 strided/large-grid exact PASS\n";
}

void check_modality_routing() {
    TestExecution execution;
    int cases = 0;
    for (auto dtype : {tyloi::kFloat16, tyloi::kFloat32})
        for (int experts : {384, 641})
            for (int rows : {2, 5}) {
                auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat32);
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
                require((shared[0].to(tyloi::kFloat32) - flat_bias[0].to(tyloi::kFloat32)).abs().max().item<float>() ==
                                0 &&
                            (shared[1] - flat_bias[1]).abs().max().item<float>() < 1e-6,
                        "per-token routing removed the existing shared correction bias broadcast");
                for (int row = 0; row < rows; ++row) {
                    auto expected = moe_topk_cuda(logits.narrow(0, row, 1).contiguous(), 6, false, true, true, false,
                                                  bias.narrow(0, row, 1).reshape({experts}), 1e-20, 1.0);
                    require((batch[0].narrow(0, row, 1).to(tyloi::kFloat32) - expected[0].to(tyloi::kFloat32))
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

CedFixture make_model(TestExecution& execution, int ratio = 2) {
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
        const auto half = fp32({1}).options().dtype(kFloat16);
        b.mlp.router = tb::zeros({1, c.hidden}, half.dtype(kFloat32));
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
DenseTensor ids(int tokens) {
    return tb::arange(tokens, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kInt64))
        .remainder(8.)
        .to(tyloi::kInt64)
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

void check_ordinary_prefill_workspace_loan() {
    TestExecution execution;
    auto reference = make_model(execution), candidate = make_model(execution);
    candidate.model->config.causal_encoder_layers = 0;
    const auto prompt = ids(17);
    Tensor expected_raw, raw;
    models::Input::Trace expected_trace, trace{prompt};
    const auto expected = reference.model->forward(
        {
            .ids = prompt,
            .trace = &expected_trace,
            .raw_hidden = &expected_raw,
            .advance = true,
        },
        reference.state());

    tyloi::cuda::test::RoutedLoaderSource source;
    constexpr std::int64_t width = 256, rows = 8192;
    const auto bytes = rows * tyloi::gguf::row_bytes(GGML_TYPE_Q4_K, width);
    source.add("workspace.experts.gate.weight", "GGUF_Q4_K", {1, rows, width},
               tyloi::cuda::test::RoutedLoaderSource::Bytes(bytes));
    auto& weights = execution.weights;
    weights.begin_load();
    const auto loader = weights.loader(source, {}, {.target = execution.device});
    const auto donor = loader.routed("workspace.experts.gate.weight", 0, 1, rows, width);
    const auto* bank = donor.representation<GgmlExpertBank>();
    require(bank, "DeepSeek workspace donor did not load as a routed bank");
    weights.finalize(bytes);
    weights.resize(bytes);
    {
        const std::array<std::int64_t, 1> selected{0};
        auto image = bank->cache->prepare(*bank, selected);
        image.wait();
        image.retire();
    }

    struct ForceBorrow {
        const char* name = "TYLOINFER_PREFILL_BORROW";
        std::optional<std::string> previous = tb::env_value(name);
        ForceBorrow() { tb::env_set(name, "force"); }
        ~ForceBorrow() {
            if (previous)
                tb::env_set(name, previous->c_str());
            else
                tb::env_clear(name);
        }
    } force;
    tyloi::weights::Loan loan(weights);
    require(loan.begin(1) > 0, "DeepSeek ordinary prefill fixture did not borrow routed storage");
    const auto context = tb::default_context(execution.device.index);

    engine::InferenceRequest request;
    request.sampling.max_tokens = 1;
    engine::InferenceOutput output(request, nullptr, "workspace-loan");
    auto result =
        engine::prefill(*candidate.model, candidate.state(), execution.executor, weights, execution.budget, {},
                        {
                            .ids = prompt,
                            .trace = &trace,
                            .raw_hidden = &raw,
                            .advance = true,
                        },
                        prompt.size(1), output);
    require(context->workspace_loan_active() && !context->workspace_touched_regions().empty(),
            "DeepSeek ordinary prefill did not consume its borrowed storage");
    for (const auto& value : candidate.state().storage()) {
        const auto* dense = value.representation<DenseTensor>();
        require(!dense || !dense->storage() || !context->owns_workspace_allocation(dense->storage()->base),
                "DeepSeek ordinary prefill retained a borrowed state allocation");
    }
    require(trace.size() == expected_trace.size() + 1 && trace.front().dense().data_ptr() == prompt.data_ptr(),
            "DeepSeek ordinary prefill changed the preexisting trace entry");
    std::vector<Tensor*> outputs{&result.hidden, &result.raw};
    for (std::size_t i = 1; i < trace.size(); ++i)
        outputs.push_back(&trace[i]);
    loan.detach(outputs);
    raw = result.raw;
    loan.finish();
    require(!context->workspace_loan_active(), "DeepSeek ordinary prefill could not return its workspace loan");
    const auto same = [](const Tensor& result, const Tensor& expected, const char* message) {
        require(result.dense().sizes() == expected.dense().sizes(), message);
        if (result.numel() == 0)
            return;
        const auto actual_cpu = result.dense().to(kCPU).contiguous();
        const auto expected_cpu = expected.dense().to(kCPU).contiguous();
        require(actual_cpu.scalar_type() == expected_cpu.scalar_type() &&
                    std::memcmp(actual_cpu.data_ptr(), expected_cpu.data_ptr(), actual_cpu.nbytes()) == 0,
                message);
    };
    same(result.hidden, expected, "DeepSeek ordinary prefill loan changed hidden output");
    same(raw, expected_raw, "DeepSeek ordinary prefill loan changed DSpark history");
    for (std::size_t i = 0; i < expected_trace.size(); ++i)
        same(trace[i + 1], expected_trace[i], "DeepSeek ordinary prefill loan changed a trace tensor");
    check_positions(candidate, prompt.size(1));
    const auto& expected_layers = reference.state().shared->layers;
    const auto& layers = candidate.state().shared->layers;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        same(layers[i].local_kv, expected_layers[i].local_kv, "DeepSeek ordinary prefill loan changed local KV");
        if (expected_layers[i].compressed_kv.defined()) {
            same(layers[i].compressed_kv, expected_layers[i].compressed_kv,
                 "DeepSeek ordinary prefill loan changed compressed KV");
            same(layers[i].index_k, expected_layers[i].index_k, "DeepSeek ordinary prefill loan changed index KV");
        }
        if (expected_layers[i].partial_kv.defined()) {
            same(layers[i].partial_kv, expected_layers[i].partial_kv,
                 "DeepSeek ordinary prefill loan changed partial KV");
            same(layers[i].partial_score, expected_layers[i].partial_score,
                 "DeepSeek ordinary prefill loan changed partial scores");
        }
    }
    same(candidate.forward(ids(1)), reference.forward(ids(1)), "DeepSeek ordinary prefill loan changed next decode");
    std::cout << "DeepSeek ordinary prefill routed workspace loan and retained state PASS\n";
}

void check_session_snapshots() {
    TestExecution execution;
    int cases = 0;
    for (int ratio : {1, 2, 16})
        for (int length : {3, 257}) {
            auto model = make_model(execution, ratio);
            model.prefill(ids(length), 64);
            std::vector<int64_t> tokens(length);
            for (int i = 0; i < length; ++i)
                tokens[i] = i % 8;
            auto saved = model.snapshot(tokens);
            require(saved.kind() == TextSessionStateKind::DeepseekV41 && saved.bytes > 0,
                    "DeepSeek-V4.1 session support or byte accounting is missing");
            auto expected = model.forward(ids(3));
            const auto expected_hashes = model.state().shared->engram_hashes.values;
            model.state().reset(1);
            model.forward(ids(11));
            model.restore(saved);
            check_positions(model, length);
            auto actual = model.forward(ids(3));
            require(actual.equal(expected) && model.state().shared->engram_hashes.values == expected_hashes,
                    "DeepSeek-V4.1 restored attention or Engram changed continuation");
            model.restore(saved);
            require(model.forward(ids(3)).equal(expected), "session restore modified its immutable snapshot");
            auto broken = saved;
            auto& layer = std::get<codec::Snapshot>(broken.payload).blocks.front();
            layer.local_kv = tyloi::ops::slice(layer.local_kv, 1, 0, 127);
            bool rejected = false;
            try {
                model.restore(broken);
            } catch (const CudaSessionStateError&) {
                rejected = true;
            }
            require(rejected && model.state().position() == length + 3,
                    "invalid session geometry changed the active model");
            auto hash = *std::get<codec::Snapshot>(saved.payload).engram;
            model.state().shared->engram_hash->restore(hash);
            hash.context.push_back(0);
            rejected = false;
            try {
                model.state().shared->engram_hash->restore(hash);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected && model.state().shared->engram_hash->snapshot().position == length,
                    "invalid Engram snapshot changed rolling history");
            ++cases;
        }
    tyloi::models::deepseek_v41::EngramHashState hash(8, 3, 2, 0, {1}, {36}, {5, 7, 11, 13}, {0, 5, 12, 23}, {3, 5, 7},
                                                      {0, 1, 2, 3, 4, 5, 6, 7});
    const std::array<int64_t, 3> prefix{1, 2, 3};
    const std::array<uint8_t, 3> image{0, 1, 0};
    hash.forward(prefix.data(), 1, 3, 0, image.data());
    auto saved = hash.snapshot();
    const std::array<int64_t, 2> suffix{4, 5};
    auto expected = hash.forward(suffix.data(), 1, 2, 3);
    hash.restore(saved);
    auto actual = hash.forward(suffix.data(), 1, 2, 3);
    require(expected.values == actual.values && saved.context.front() == tyloi::models::deepseek_v41::kDeadToken,
            "Engram session lost an image-span ngram boundary");
    std::cout << "session_snapshot_cases=" << cases << " compressor/ring/Engram/immutable/rejection PASS\n";
}
void check_paged_sessions() {
    TestExecution execution;
    const TestDirectory directory;
    int cases = 0;
    for (int ratio : {1, 2, 16})
        for (int length : {3, 128, 257}) {
            auto model = make_model(execution, ratio);
            model.prefill(ids(length), 64);
            std::vector<int64_t> tokens(length);
            for (int i = 0; i < length; ++i)
                tokens[i] = i % 8;
            auto saved = model.snapshot(tokens);
            auto expected = model.forward(ids(3));
            const auto hashes = model.state().shared->engram_hashes.values;
            for (size_t block : {64, 128}) {
                std::vector<SessionBlockPayload> payloads;
                for (size_t i = 0; i < (tokens.size() - 1) / block + 1; ++i)
                    payloads.push_back(codec::encode_block(saved, block, i));
                auto decoded = codec::decode_session(payloads, tokens, block);
                require(decoded.bytes == saved.bytes, "paged DeepSeek-V4.1 byte accounting changed");
                model.restore(decoded);
                require(model.forward(ids(3)).equal(expected) && model.state().shared->engram_hashes.values == hashes,
                        "paged DeepSeek-V4.1 changed continuation or Engram history");
                auto truncated = std::make_shared<std::vector<uint8_t>>(*payloads.back());
                truncated->pop_back();
                auto broken = payloads;
                broken.back() = truncated;
                bool rejected = false;
                try {
                    codec::decode_session(broken, tokens, block);
                } catch (const CudaSessionStateError&) {
                    rejected = true;
                }
                require(rejected, "truncated DeepSeek-V4.1 prefix was accepted");
                payloads.pop_back();
                require(tyloi::models::SessionOps::decodable_blocks(payloads) == 0,
                        "compressed KV without a local/Engram checkpoint was restored");
            }
            // Real tier transitions, including complete RAM eviction with SSD disabled.
            for (int storage : {0, 1, 2, 3}) {
                tyloi::cache::PrefixBlockStoreConfig config;
                config.cache_dir = directory.path / (std::to_string(ratio) + "-" + std::to_string(length) + "-" +
                                                     std::to_string(storage));
                config.compatibility_key = "cuda-v41-prefix-test";
                config.block_size_tokens = 64;
                config.spill_hot_on_eviction = true;
                config.max_hot_bytes = 32ULL << 20;
                config.max_disk_bytes = (storage & 1) ? 64ULL << 20 : 0;
                auto paged = std::make_shared<tyloi::cache::PagedPrefixCache>(config);
                tyloi::engine::PrefixCacheConfig prefix;
                prefix.hot_bytes = 0;
                prefix.ram_bytes = config.max_hot_bytes;
                prefix.disk_bytes = config.max_disk_bytes;
                tyloi::engine::SessionCache cache({}, prefix, paged, true, 0, true);
                auto state = saved;
                if (storage >= 2)
                    state.input_key = "image-A";
                cache.store("", state);
                auto prompt = tokens;
                prompt.push_back(7);
                require(model.restore_best(cache, prompt, tokens.size(), state.input_key) == tokens.size(),
                        "DeepSeek-V4.1 RAM prefix restore failed");
                require(model.forward(ids(3)).equal(expected), "RAM prefix changed continuation");
                tyloi::engine::SessionCache unified({}, prefix, paged, true, 0, false);
                require(model.restore_best(unified, prompt, tokens.size(), state.input_key) == tokens.size(),
                        "unified CUDA prefix lookup missed a paged checkpoint");
                require(model.restore_best(cache, prompt, tokens.size(), "different-image") == 0,
                        "DeepSeek-V4.1 prefix crossed image identities");
                auto& mtp = state.mtp.emplace();
                mtp.cache_pos = length;
                mtp.last_target_hidden = tb::ones({1, 1, 128}, fp32({1}).options().dtype(tyloi::kFloat16));
                auto& predictor = mtp.payload.emplace<codec::MtpSnapshot>();
                predictor.rings = {tb::ones({1, 128, 512}, mtp.last_target_hidden.dense().options())};
                mtp.bytes =
                    session_tensor_bytes(mtp.last_target_hidden) + session_tensor_bytes(predictor.rings.front());
                state.bytes += mtp.bytes;
                cache.store("", state);
                const auto match = paged->match(tokens, state.input_key, false);
                auto payloads = paged->blocks.load_prefix(match.blocks);
                require(!payloads.empty() && !codec::checkpoint_needs_update(payloads.back(), state),
                        "existing prefix was not upgraded with DSpark state");
                auto decoded = codec::decode_session(payloads, tokens, 64);
                require(decoded.mtp && decoded.mtp->cache_pos == length &&
                            same_payload(decoded.mtp->last_target_hidden, mtp.last_target_hidden) &&
                            same_payload(std::get<codec::MtpSnapshot>(decoded.mtp->payload).rings.front(),
                                         predictor.rings.front()),
                        "paged DSpark state changed");
                clear_ram_prefix(cache, *paged);
                require(model.restore_best(cache, prompt, tokens.size(), state.input_key) ==
                            ((storage & 1) ? tokens.size() : 0),
                        "RAM eviction did not spill or discard DeepSeek-V4.1 prefix");
                if (storage & 1) {
                    require(model.forward(ids(3)).equal(expected), "SSD prefix changed continuation");
                    config.max_hot_bytes = 0;
                    auto reopened = std::make_shared<tyloi::cache::PagedPrefixCache>(config);
                    tyloi::engine::SessionCache restored({}, prefix, reopened, true, 0, true);
                    require(model.restore_best(restored, prompt, tokens.size(), state.input_key) == tokens.size(),
                            "persisted DeepSeek-V4.1 prefix was not reusable after reopening");
                }
            }
            ++cases;
        }
    std::cout << "paged_session_cases=" << cases
              << " compression/ring/Engram/RAM/SSD/media/MTP-upgrade/corruption PASS\n";
}
void check_prefix_tail_retention() {
    TestExecution execution;
    auto model = make_model(execution);
    std::vector<int64_t> tokens(62);
    for (int i = 0; i < 62; ++i)
        tokens[i] = i % 8;
    model.prefill(ids(62), 64);
    tyloi::cache::PrefixBlockStoreConfig config;
    const TestDirectory directory;
    config.cache_dir = directory.path;
    config.compatibility_key = "v41-checkpoint-retention";
    config.block_size_tokens = 64;
    config.max_hot_bytes = 32ULL << 20;
    config.max_disk_bytes = 64ULL << 20;
    config.spill_hot_on_eviction = true;
    config.retain_tail_versions = 0;
    auto paged = std::make_shared<tyloi::cache::PagedPrefixCache>(config);
    tyloi::engine::PrefixCacheConfig prefix;
    prefix.hot_bytes = 0;
    prefix.ram_bytes = config.max_hot_bytes;
    prefix.disk_bytes = config.max_disk_bytes;
    tyloi::engine::SessionCache cache({}, prefix, paged, true, 0, true);
    cache.store("", model.snapshot(tokens));
    model.forward(ids(1));
    tokens.push_back(0);
    auto saved = model.snapshot(tokens);
    cache.store("", saved);
    const auto prompt = tokens;
    auto expected = model.forward(ids(1));
    tokens.push_back(0);
    cache.store("", model.snapshot(tokens));
    model.forward(ids(1));
    tokens.push_back(0);
    cache.store("", model.snapshot(tokens));
    // Extending a generation must preserve the reusable prompt boundary,
    // even with a longer old tail and a new full block under the same parent.
    auto retry = prompt;
    retry.push_back(0);
    for (bool disk : {false, true}) {
        if (disk) {
            clear_ram_prefix(cache, *paged);
        }
        require(model.restore_best(cache, retry, prompt.size()) == prompt.size(),
                "generation extension discarded the exact prompt checkpoint");
        require(model.forward(ids(1)).equal(expected), "retained prompt checkpoint changed the next token");
    }
    std::cout << "prefix_tail_retention RAM/SSD/short-checkpoint/full-block/retry PASS\n";
}
void check_exact_short() {
    TestExecution execution;
    auto model = make_model(execution);
    auto input = ids(17);
    auto expected = model.forward(input);
    model.state().reset(1);
    auto actual = model.prefill(input, 17);
    require(actual.sizes() == expected.sizes(), "CED short prompt geometry changed");
    const auto error = (actual.to(tyloi::kFloat32) - expected.to(tyloi::kFloat32)).abs().max().item<double>();
    std::cerr << "CED short maximum error=" << error << '\n';
    require(std::isfinite(error) && error < .003, "CED short prompt differs from complete forward");
    check_positions(model, 17);
    model.forward(ids(1));
    check_positions(model, 18);
}
void check_short_prefill_tiles(int tile_tokens = 8) {
    TestExecution execution;
    int cases = 0;
    for (int ratio : {2, 16})
        for (int context : {127, 128, 129})
            for (int tokens : {9, 15, 32, 128}) {
                auto reference = make_model(execution, ratio), candidate = make_model(execution, ratio);
                auto prompt = ids(context), suffix = ids(tokens);
                reference.forward(prompt);
                candidate.forward(prompt);
                std::vector<DenseTensor> hidden, raw, expected, expected_raw;
                for (int offset = 0; offset < tokens; offset += tile_tokens) {
                    auto tile = suffix.narrow(1, offset, std::min(tile_tokens, tokens - offset));
                    DenseTensor wanted_raw, tile_raw;
                    expected.push_back(reference.forward(tile, &wanted_raw));
                    expected_raw.push_back(std::move(wanted_raw));
                    hidden.push_back(candidate.prefill(tile, tile_tokens, &tile_raw));
                    raw.push_back(std::move(tile_raw));
                }
                const auto same = [](const DenseTensor& actual, const DenseTensor& wanted) {
                    require(actual.sizes() == wanted.sizes(),
                            "retained short-prefill geometry differs from ordinary tiles");
                    const auto error =
                        (actual.to(tyloi::kFloat32) - wanted.to(tyloi::kFloat32)).abs().max().item<double>();
                    require(std::isfinite(error) && error < .003,
                            "retained short-prefill differs from ordinary causal forward or DSpark history");
                };
                same(tb::cat(hidden, 1), tb::cat(expected, 1));
                same(tb::cat(raw, 1), tb::cat(expected_raw, 1));
                check_positions(candidate, context + tokens);
                same(candidate.forward(ids(1)), reference.forward(ids(1)));
                require(candidate.state().shared->engram_hashes.values ==
                            reference.state().shared->engram_hashes.values,
                        "retained short-prefill tiles changed Engram history");
                ++cases;
            }
    std::cout << "short_prefill_tile_cases=" << cases << " tile_tokens=" << tile_tokens
              << " ring/compressor/Engram/DSpark/decode PASS\n";
}
void check_long_and_cancel() {
    TestExecution execution;
    auto model = make_model(execution);
    DenseTensor raw;
    auto result = model.prefill(ids(257), 64, &raw);
    require(raw.sizes() == IntArrayRef({1, 128, 2 * 64}), "CED DSpark target tail geometry changed");
    require(result.size(1) == 128, "CED did not limit Decoder replay to the local window");
    require(std::isfinite(result.to(tyloi::kFloat32).abs().max().item<double>()), "CED output is not finite");
    check_positions(model, 257);
    model.forward(ids(1));
    check_positions(model, 258);
    model.prefill(ids(3), 2);
    check_positions(model, 261);
    auto cancelled = model.prefill(ids(129), 32, nullptr, 4);
    require(!cancelled.defined(), "CED cancellation returned partial output");
    check_positions(model, 0);
}
void check_retained_prefix() {
    TestExecution execution;
    int cases = 0;
    const auto same = [](const DenseTensor& a, const DenseTensor& b, const char* message) {
        const auto error = (a.to(tyloi::kFloat32) - b.to(tyloi::kFloat32)).abs().max().item<double>();
        require(std::isfinite(error) && error < .005, message);
    };
    for (bool joint : {false, true})
        for (int ratio : {2, 4})
            for (int context : {15, 16, 127, 128, 129})
                for (int kept : {0, 1, 2, 3}) {
                    auto reference = make_model(execution, ratio), candidate = make_model(execution, ratio);
                    const int confirmed = joint ? 1 : 0;
                    auto prompt = ids(context), draft = ids(3 + confirmed);
                    reference.forward(prompt);
                    candidate.forward(prompt);
                    DenseTensor expected, pending, verified;
                    if (joint)
                        pending = reference.forward(draft.narrow(1, 0, 1));
                    if (kept)
                        expected = reference.forward(draft.narrow(1, confirmed, kept));
                    if (joint) {
                        verified = candidate.forward(draft, nullptr, 1);
                        same(verified.narrow(1, 0, 1), pending, "joint verification changed the confirmed token");
                    } else {
                        candidate.state().begin_speculative_suffix(3);
                        verified = candidate.forward(draft, nullptr, 0, true);
                    }
                    if (kept)
                        same(verified.narrow(1, confirmed, kept), expected,
                             "verified retained prefix differs from causal forward");
                    if (joint && kept == 3)
                        candidate.state().commit_speculative();
                    else
                        candidate.state().rollback_speculative(kept);
                    check_positions(candidate, context + confirmed + kept);
                    for (std::size_t layer = 0; layer < candidate.model->blocks.size(); ++layer) {
                        const auto& actual = candidate.state().shared->layers.at(layer);
                        const auto& wanted = reference.state().shared->layers.at(layer);
                        const int64_t end = context + confirmed + kept, begin = std::max<int64_t>(0, end - 128);
                        auto slots = tb::arange(begin, end, actual.local_kv.options().dtype(tyloi::kInt64))
                                         .remainder(128.)
                                         .to(tyloi::kInt64);
                        same(actual.local_kv.index_select(1, slots), wanted.local_kv.index_select(1, slots),
                             "retained local KV ring changed accepted rows");
                        if (candidate.model->blocks[layer]->kv_source()) {
                            require(actual.partial_length == wanted.partial_length &&
                                        actual.compressed_length == wanted.compressed_length,
                                    "retained compressor count differs");
                            const auto count = actual.compressed_length;
                            if (count > 0) {
                                same(actual.compressed_kv.narrow(1, 0, count), wanted.compressed_kv.narrow(1, 0, count),
                                     "retained compressed KV rows changed");
                                same(actual.index_k.narrow(1, 0, count), wanted.index_k.narrow(1, 0, count),
                                     "retained indexer rows changed");
                            }
                            if (actual.partial_length) {
                                same(actual.partial_kv.narrow(1, 0, actual.partial_length),
                                     wanted.partial_kv.narrow(1, 0, wanted.partial_length),
                                     "retained partial KV differs");
                                same(actual.partial_score.narrow(1, 0, actual.partial_length),
                                     wanted.partial_score.narrow(1, 0, wanted.partial_length),
                                     "retained partial scores differ");
                            }
                        }
                    }
                    same(candidate.forward(ids(1)), reference.forward(ids(1)),
                         "decode after retained speculative prefix differs");
                    require(candidate.state().shared->engram_hashes.values ==
                                reference.state().shared->engram_hashes.values,
                            "retained prefix changed Engram ngram history");
                    ++cases;
                }
    std::cout << "retained_prefix_cases=" << cases << " suffix/joint compressor/ring/Engram/decode PASS\n";
}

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
    const auto f32 = TensorOptions().device(execution.device).dtype(kFloat32);
    const auto add = [&](const std::string& name, const DenseTensor& value) {
        const auto shape = value.sizes().vec();
        const auto data = value.to(kCPU).contiguous();
        const auto header = tyloi::dense::prefix(shape);
        std::vector<std::uint8_t> bytes(header.size() + data.nbytes());
        std::memcpy(bytes.data(), header.data(), header.size());
        std::memcpy(bytes.data() + header.size(), data.data_ptr(), data.nbytes());
        source.add(stage + name, value.scalar_type() == kFloat16 ? "F16" : "F32", shape, std::move(bytes));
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
    add("mlp.experts.gate.weight", tb::zeros({1, 32, 32}, f32.dtype(kFloat16)));
    add("mlp.experts.up.weight", tb::zeros({1, 32, 32}, f32.dtype(kFloat16)));
    add("mlp.experts.down.weight", tb::zeros({1, 32, 32}, f32.dtype(kFloat16)));
    random("mlp.shared_expert.gate.weight", 32, 32);
    random("mlp.shared_expert.up.weight", 32, 32);
    random("mlp.shared_expert.down.weight", 32, 32);

    const auto loader = execution.weights.loader(source, {}, {.target = execution.device});
    auto mtp = load_dspark_if_present(loader, config, matrix(8, 32), matrix(8, 32), 0.0);
    require(bool(mtp), "DSpark fixture did not load its predictor weights");
    auto state = mtp->make_state();
    const auto history = tb::randn({1, 257, 64}, f32).to(kFloat16);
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
        Tensor logits;
        auto steps = mtp->draft_block(*state, ids(1), 2, false, {});
        while (auto step = steps.next()) {
            if (step.graph)
                execution.budget.reserve(step.graph->growth);
            if (step.value)
                logits = std::move(*step.value);
        }
        require(logits && logits.dense().sizes() == IntArrayRef({1, 2, 8}) &&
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
    const auto captured = shared.dspark_target_hidden().to(kCPU).contiguous();
    require(captured.sizes() == IntArrayRef({1, 1, 4}) && captured.data_ptr<float>()[0] == 3.0f &&
                captured.data_ptr<float>()[2] == 11.0f,
            "DSpark target order changed");
}
} // namespace
int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    if (argc == 2 && std::string(argv[1]) == "--modality-routing-check") {
        check_modality_routing();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--session-check") {
        check_session_snapshots();
        run_dspark_self_check();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--paged-session-check") {
        check_paged_sessions();
        run_dspark_self_check();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--prefix-retention-check") {
        check_prefix_tail_retention();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--short-prefill-check") {
        check_short_prefill_tiles();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--short-prefill-four-check") {
        check_short_prefill_tiles(4);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--ordinary-prefill-loan-check") {
        check_ordinary_prefill_workspace_loan();
        return 0;
    }
    check_ordinary_prefill_workspace_loan();
    check_modality_routing();
    check_tail_rope();
    check_exact_short();
    check_short_prefill_tiles();
    check_short_prefill_tiles(4);
    check_long_and_cancel();
    check_retained_prefix();
    check_session_snapshots();
    check_paged_sessions();
    check_prefix_tail_retention();
    run_dspark_self_check();
    std::cout << "DeepSeek-V4.1 CED numerical/cache tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
