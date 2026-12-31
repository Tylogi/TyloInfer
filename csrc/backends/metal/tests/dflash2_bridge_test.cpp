#include "qwen35_native_fixture.h"
#include "engine/backends/metal/executor/executor.h"
#include "engine/backends/metal/native/stream.h"
#include "engine/backends/metal/ops/gguf/native/mlx_native_gguf.h"
#include "engine/backends/metal/ops/mlx/mlx_affine.h"
#include "engine/generation/mtp/sampling.h"
#include "engine/models/dflash2/load.h"
#include "engine/backends/metal/ops/decode/dflash2_tree_policy.h"
#include "engine/backends/metal/ops/decode/dflash2_sampling.h"
#include "engine/backends/metal/ops/decode/mlx_dflash2.h"
#include "engine/weights/memory.h"
#include "engine/weights/source/meta.h"
#include <mlx/io.h>
#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <fstream>
#include <iostream>
#include <unistd.h>

namespace {
namespace mx = mlx::core;
using namespace tyloi;
const tyloi::tensor::Device device{tyloi::tensor::DeviceType::metal};
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void compare(const tyloi::tensor::Tensor& a, const tyloi::tensor::Tensor& b, const char* message) {
    auto x = metal::as_array(a), y = metal::as_array(b);
    require(x.shape() == y.shape() && mx::all(x == y).item<bool>(), message);
}
tyloi::tensor::Tensor greedy(const models::Mtp& draft, const models::CausalModel& target, models::MtpState& state,
                             const tyloi::tensor::Tensor& anchor, int depth) {
    auto job = draft.greedy_draft(target, {&state, {}, anchor, {}}, depth, {});
    tyloi::tensor::Tensor result;
    while (auto step = job.next()) {
        require(!step.graph && !step.workspace, "Metal draft requested CUDA graph capture");
        if (step.value)
            result = step.value->ids;
    }
    require(result.defined(), "Metal block draft returned no proposals");
    return result;
}

void check_sampled_tree() {
    using namespace metal::dflash2;
    const std::array<Draw, 2> siblings{Draw{0, 0, 0, {{0, 1}, {.6f, .4f}}}, Draw{0, 0, 1, {{1}, {1.f}}}};
    SampleHistory isolated;
    require(select_child(
                {{0, 1, 2}, {.1f, .2f, .7f}}, siblings, 0, [] { return .9; }, isolated) == 2,
            "tree failed to remove rejected sibling mass");

    std::mt19937_64 rng(42);
    const auto uniform = [&] { return std::generate_canonical<double, 53>(rng); };
    const models::MtpTreeInput input{7, 8, {}, {}, 1., uniform};
    std::array<std::uint32_t, 7 * 16> ids;
    std::array<float, 7 * 16 * 16> scores;
    for (int i = 0; i < int(ids.size()); ++i)
        ids[i] = i % 16;
    for (int i = 0; i < int(scores.size()); ++i)
        scores[i] = i % 16 < 3 ? 1.f - .3f * (i % 16) : -6.f;
    const Distribution target{{0, 1, 2, 31}, {.12f, .28f, .17f, .43f}};
    const std::vector<Distribution> targets(8, target);
    const auto history = std::make_shared<SampleHistory>();
    bool branched = false;
    for (int width : {2, 4, 8}) {
        std::array<int, 32> counts{};
        constexpr int trials = 10000;
        for (int trial = 0; trial < trials; ++trial) {
            const auto tree = sampled_tree(42, input, ids, scores, history);
            for (int i = 1; i < width; ++i)
                for (int j = 1; j < i; ++j) {
                    if (tree.parents[i] != tree.parents[j])
                        continue;
                    branched = true;
                    require(tree.tokens[i] != tree.tokens[j], "sampled sibling was drawn twice");
                }
            const auto tokens = tree.sample(std::span(targets).first(width), uniform);
            require(int(tokens.size()) == width && target.probability(tokens[0]) > 0,
                    "sampled tree emitted a token outside the target");
            ++counts[tokens[0]];
            for (int i = 1; i < width; ++i) {
                const bool on_path = tokens[tree.parents[i]] == tree.tokens[i];
                require(on_path ? target.probability(tokens[i]) > 0 : tokens[i] == -1,
                        "sampled verification visited a rejected branch");
            }
        }
        for (int token : target.tokens)
            require(std::abs(double(counts[token]) / trials - target.probability(token)) < .02,
                    "sampled tree pruning changed the target distribution");
    }
    require(branched, "sampled tree never considered siblings");
}

void check_compact_sampling() {
    namespace mtp = tyloi::engine::mtp;
    engine::SamplingParams params;
    params.temperature = 1.;
    params.top_p = .95;
    for (int k : {64, 65, 100, 128, 129}) {
        params.top_k = k;
        require(mtp::compact_sampling(params, device) == (k <= 128), "Metal speculative top-k capability mismatch");
    }
    // Exercise a partial tile, multiple reduction passes, ties, and a
    // verification batch whose rows have different sampling parameters.
    constexpr int rows = 3, vocab = 16391;
    std::vector<float> data(rows * vocab);
    for (int i = 0; i < rows * vocab; ++i)
        data[i] = float((i * 97 + i / 31) % 997) / 64;
    const std::array<int, rows> widths{64, 100, 128};
    std::array<engine::SamplingParams, rows> sampling;
    for (int r = 0; r < rows; ++r) {
        sampling[r] = params;
        sampling[r].top_k = widths[r];
    }
    const auto logits = metal::tensor(mx::array(data.data(), {rows, vocab}));
    const auto compact = mtp::compact_rows(logits, sampling);
    const auto [values, ids] = ops::read_topk(logits, 100);
    for (int r = 0; r < rows; ++r) {
        const auto* row = data.data() + r * vocab;
        std::vector<int> sorted(vocab);
        std::iota(sorted.begin(), sorted.end(), 0);
        std::partial_sort(sorted.begin(), sorted.begin() + 100, sorted.end(),
                          [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
        for (int i = 0; i < 100; ++i)
            require(ids[r * 100 + i] == sorted[i] && values[r * 100 + i] == row[sorted[i]],
                    "Metal top-k rank or tie mismatch");
        const auto expected =
            mtp::distribution(std::vector<float>(row, row + vocab), params.temperature, widths[r], params.top_p);
        for (int token = 0; token < vocab; ++token)
            require(std::abs(compact[r].probability(token) - expected[token]) < 1e-6f,
                    "Metal compact verification changed sampling probabilities");
    }
}

void check_tree_policy() {
    const auto trees = [](float probability, bool initialized = false) {
        std::vector<tyloi::models::MtpTree> result(3);
        for (auto& tree : result) {
            tree.tokens = {0, 1, 2, 3, 4, 5, 6, 7};
            tree.parents = {-1, 0, 1, 2, 3, 4, 5, 6};
            tree.reach = {1, probability, probability, probability, probability, probability, probability, probability};
            tree.initialized = initialized;
        }
        return result;
    };
    metal::DFlash2TreePolicy compact(true);
    const auto kept = [&](float probability, int lanes = 8) {
        std::vector<tyloi::models::MtpTree> batch(lanes, trees(probability).front());
        compact.choose(batch, false, false, {});
        int total = 0;
        for (const auto& row : batch)
            total += int(row.tokens.size());
        return total;
    };
    for (int lanes = 1; lanes <= 4; ++lanes)
        require(kept(.30f, lanes) == 8 * lanes, "compact pricing trimmed valuable rows");
    for (int lanes = 5; lanes < 8; ++lanes) {
        for (int i = 0; i < 4; ++i) {
            require(kept(.99f, lanes) == 32, "wide greedy probe crossed a tile boundary");
            compact.observe(lanes, 32, 32.);
        }
        require(kept(.99f, lanes) == 8 * lanes, "probe limit affected a measured tree");
        std::vector<tyloi::models::MtpTree> sampled(lanes, trees(.1f).front());
        for (auto& tree : sampled)
            tree.sample = [](auto, const auto&) { return std::vector<std::int32_t>{}; };
        compact.choose(sampled);
        for (const auto& tree : sampled)
            require(tree.tokens.size() == 8, "sampled probe was trimmed");
    }
    require(kept(.10f, 3) == 16, "compact greedy tree missed the 16-row boundary");
    for (int i = 0; i < 15; ++i)
        require(kept(.0001f, 3) == 3, "compact greedy tree kept low-value rows");
    require(kept(.0001f, 3) == 24 && kept(.0001f, 3) == 3, "compact greedy tree did not retry after repeated anchors");
    require(kept(.0001f, 4) == 32, "three-lane pricing affected the four-lane probe");
    auto sampled = trees(.0001f);
    for (auto& tree : sampled)
        tree.sample = [](auto, const auto&) { return std::vector<std::int32_t>{}; };
    compact.choose(sampled, false, false, {});
    for (const auto& tree : sampled)
        require(tree.tokens.size() == 8, "sampled tree lost its initial probe");
    require(kept(.30f) == 32, "compact pricing missed the verification tile boundary");
    require(kept(.99f) == 64, "compact pricing must allow valuable wide rows");
    for (int i = 0; i < 15; ++i)
        require(kept(.0001f) == 8, "low-value compact rows survived");
    require(kept(.0001f) == 64 && kept(.0001f) == 8, "compact anchor-only retry failed");
    // A slow warmup at the wider shape must not force all subsequent
    // requests down to their anchors at this width.
    for (int i = 0; i < 3; ++i) {
        compact.observe(8, 15, 22., false);
        compact.observe(8, 32, 64., false);
    }
    require(kept(.9f) > 8, "warmup starved eight-lane draft verification");
    metal::DFlash2TreePolicy clean, cold;
    auto initializing = trees(.5f, true);
    cold.choose(initializing, false, false, {});
    cold.observe(3, 24, 500., false);
    for (int step = 0; step < 32; ++step) {
        auto expected = trees(.5f), actual = trees(.5f);
        clean.choose(expected, false, false, {});
        cold.choose(actual, false, false, {});
        int rows = 0;
        for (int lane = 0; lane < 3; ++lane) {
            require(expected[lane].tokens == actual[lane].tokens, "initialization polluted Metal tree costs");
            rows += int(actual[lane].tokens.size());
        }
        clean.observe(3, rows, 18. + rows * .3, false);
        cold.observe(3, rows, 18. + rows * .3, false);
    }
    metal::DFlash2TreePolicy retry;
    for (int step = 0; step < 4; ++step) {
        auto batch = trees(.0001f);
        retry.choose(batch, false, false, {});
        retry.observe(3, 24, 30., false);
    }
    bool plain = false, reprobed = false;
    for (int step = 0; step < 16; ++step) {
        auto batch = trees(.0001f);
        retry.choose(batch, false, false, {});
        const bool anchor_only = batch.front().tokens.size() == 1;
        plain |= anchor_only;
        reprobed |= plain && !anchor_only;
        // Anchor-only decode deliberately supplies no tree observation.
    }
    require(plain && reprobed, "Metal tree policy cannot leave anchor-only decode");
}

void check_ring(const mx::array& x, const mx::array& y, std::size_t i, std::int64_t position) {
    require(x.shape() == y.shape(), "batched context changed ring geometry");
    const auto reference = mx::astype(y, mx::float32);
    const auto error = mx::abs(mx::astype(x, mx::float32) - reference);
    const auto scale = std::max(1.f, mx::max(mx::abs(reference)).item<float>());
    const auto relative =
        mx::sqrt(mx::sum(error * error) / mx::maximum(mx::sum(reference * reference), mx::array(1e-12f))).item<float>();
    // BF16 GEMV and packed GEMM may round before rotary cancellation.
    // Bound both peak error and whole-ring relative error instead of
    // dividing by individual near-zero rotated coordinates.
    if (!(mx::max(error).item<float>() <= .02f * scale && relative <= .01f)) {
        const auto index = mx::argmax(mx::reshape(error, {-1})).item<std::uint32_t>();
        std::cerr << "context buffer=" << i << " position=" << position << " max_error=" << mx::max(error).item<float>()
                  << " relative=" << relative << " index=" << index << " actual="
                  << mx::take(mx::reshape(mx::astype(x, mx::float32), {-1}), mx::array(index)).item<float>()
                  << " expected="
                  << mx::take(mx::reshape(mx::astype(y, mx::float32), {-1}), mx::array(index)).item<float>() << '\n';
        require(false, "batched context changed ring keys or values");
    }
}

void check_draft_affine_projections(int width) {
    using namespace mx;
    using namespace tyloi::metal;
    const auto compare = [](const array& actual, const array& expected, float tolerance, const std::string& label) {
        const auto error = max(abs(astype(actual, float32) - expected)).item<float>();
        const auto scale = max(abs(expected)).item<float>();
        if (actual.shape() != expected.shape() || actual.dtype() != bfloat16 ||
            !(error <= tolerance * std::max(1.f, scale)))
            throw std::runtime_error(label + " error=" + std::to_string(error) + " scale=" + std::to_string(scale));
    };
    std::vector<array> dense;
    std::vector<MlxNativeGgufWeight> weights;
    for (const int outputs : {256, 256, 128}) {
        const auto i = arange(outputs * width, float32);
        const auto w = reshape(sin(i * .07352f + .18f * weights.size()) * cos(i * .11f) * .061f, {outputs, width});
        const auto q = quantize(astype(w, bfloat16), 64, 4, "affine");
        auto value = MlxAffineWeight::from_arrays(q[0], q[1], q[2], 4, 64);
        // A float32 output alone still rounds the affine multiply and add
        // with BF16 coefficients. Promote both operands before dequantizing.
        auto reference = dequantize(q[0], astype(q[1], float32), astype(q[2], float32), 64, 4, "affine");
        dense.push_back(transpose(reference));
        value.prepare_native(/*draft=*/true);
        if (!value.native_weight_ref() || !value.native_weight_ref()->draft)
            throw std::runtime_error("missing draft affine weight");
        weights.push_back(*value.native_weight_ref());
    }
    // Include the decode boundary, a partial 16-row tile for each kernel, and the prefill fallback.
    for (const int lanes : {2, 3, 4, 5, 6, 7, 8, 9}) {
        const auto i = arange(lanes * 8 * width, float32);
        const auto x = astype(reshape(cos(i * .0031f) * sin(i * .071f) + sin(i * .47f), {lanes, 8, width}), bfloat16);
        const auto projections = mlx_native_gguf_project(weights, x);
        std::vector<array> expected;
        for (std::size_t j = 0; j < weights.size(); ++j) {
            expected.push_back(matmul(astype(x, float32), dense[j]));
            compare(projections.at(j), expected.back(), .01f, "draft affine QKV lanes=" + std::to_string(lanes));
        }
        compare(mlx_native_gguf_swiglu(weights[0], weights[1], x), expected[0] * sigmoid(expected[0]) * expected[1],
                .025f, "draft affine Gate/Up lanes=" + std::to_string(lanes));
    }
}

void check_ring_attention() {
    require(!metal::detail::dflash2_tiles({}) && !metal::detail::dflash2_tiles(std::array{-1, 10}) &&
                !metal::detail::dflash2_tiles(std::array<int, 9>{}),
            "invalid tiled attention bounds");
    const auto columns = [](int a, int b, int window = 2048) {
        return metal::detail::dflash2_history_columns(window, std::array{a, b});
    };
    require(columns(0, 0) == 128 && columns(128, 3) == 128 && columns(1, 129) == 256 && columns(2047, 167) == 2048 &&
                columns(0, 2048) == 2048 && columns(2049, 1) == 2048 && columns(16, 32, 512) == 512,
            "DFlash2 history width omitted a live or wrapped slot");
    for (const int heads : {16, 32})
        for (const int lanes : {1, 2, 3, 4, 8}) {
            const int kv = heads == 16 ? 2 : 8;
            const auto signal = [](mx::Shape shape, float offset) {
                int count = 1;
                for (const int size : shape)
                    count *= size;
                return mx::astype(mx::reshape(mx::sin(mx::arange(count, mx::float32) * .013f + offset), shape),
                                  mx::bfloat16);
            };
            const auto query = signal({lanes, heads, 8, 128}, .2f);
            const auto key = signal({lanes, kv, 8, 128}, .5f);
            const auto value = signal({lanes, kv, 8, 128}, .9f);
            std::vector<mx::array> keys, values;
            for (int lane = 0; lane < lanes; ++lane) {
                keys.push_back(signal({1, kv, 2048, 128}, lane * .3f));
                values.push_back(signal({1, kv, 2048, 128}, lane * .2f + 1.f));
            }
            for (const int position :
                 {0, 24, 25, 128, 129, 167, 513, 1016, 1017, 2040, 2041, 2047, 2048, 2049, 65537}) {
                if (heads != 16 && position > 2047)
                    continue;
                std::vector<int> offsets;
                std::vector<mx::array> masks;
                for (int lane = 0; lane < lanes; ++lane) {
                    const int end = std::max(0, position - lane * 7);
                    offsets.push_back(end);
                    const auto lower =
                        mx::reshape(mx::maximum(mx::arange(8, mx::int32) + end - 2047, mx::array(0)), {8, 1});
                    const auto physical = mx::expand_dims(mx::arange(2048, mx::int32), 0);
                    // Recover absolute token indices in physical cache order.
                    const auto slots = end <= 2048
                                           ? physical
                                           : mx::where(physical < mx::array(end % 2048), physical + (end / 2048) * 2048,
                                                       physical + (end / 2048 - 1) * 2048);
                    masks.push_back(mx::reshape(
                        mx::concatenate({(slots >= lower) & (slots < mx::array(end)), mx::ones({8, 8}, mx::bool_)}, 1),
                        {1, 1, 8, 2056}));
                }
                const auto full_keys = mx::concatenate({mx::concatenate(keys, 0), key}, 2);
                const auto full_values = mx::concatenate({mx::concatenate(values, 0), value}, 2);
                const auto full_mask = mx::concatenate(masks, 0);
                auto expected = mx::fast::scaled_dot_product_attention(query, full_keys, full_values,
                                                                       1.f / std::sqrt(128.f), "", full_mask);
                // The short and long BF16 attention paths can use different
                // reductions. Check against the same full-window FP32 calculation.
                const auto reference = mx::fast::scaled_dot_product_attention(
                    mx::astype(query, mx::float32), mx::astype(full_keys, mx::float32),
                    mx::astype(full_values, mx::float32), 1.f / std::sqrt(128.f), "", full_mask);
                if (auto tiles = metal::detail::dflash2_tiles(offsets); tiles && heads == 16) {
                    const auto out = tiles->attention(query, key, value, keys, values);
                    const auto expected_rows = mx::reshape(mx::transpose(reference, {0, 2, 1, 3}), {lanes, 8, 2048});
                    const auto delta = mx::astype(out, mx::float32) - expected_rows;
                    const auto peak = mx::max(mx::abs(delta)).item<float>();
                    const auto rms = mx::sqrt(mx::mean(delta * delta)).item<float>();
                    require(std::isfinite(peak) && peak <= .012f && rms <= .002f,
                            "DFlash2 tiled attention differs from FP32 masked reference");
                }
                if (position < 2041) {
                    const int live = metal::detail::dflash2_history_columns(2048, offsets);
                    const auto pack = [&](const auto& history, const auto& next) {
                        std::vector<mx::array> pieces;
                        for (const auto& ring : history)
                            pieces.push_back(mx::slice(ring, {0, 0, 0, 0}, {1, kv, live, 128}));
                        return mx::concatenate({mx::concatenate(pieces, 0), next}, 2);
                    };
                    auto valid = mx::slice(full_mask, {0, 0, 0, 0}, {lanes, 1, 8, live});
                    auto mask = mx::concatenate({valid, mx::ones({lanes, 1, 8, 8}, mx::bool_)}, 3);
                    auto trimmed = mx::fast::scaled_dot_product_attention(query, pack(keys, key), pack(values, value),
                                                                          1.f / std::sqrt(128.f), "", mask);
                    if (heads == 16) {
                        const auto delta = mx::astype(trimmed, mx::float32) - mx::astype(expected, mx::float32);
                        require(mx::max(mx::abs(delta)).item<float>() < .002f,
                                "DFlash2 compact 16-head BF16 attention");
                    }
                    const auto diff = mx::abs(mx::astype(trimmed, mx::float32) - reference);
                    const auto peak = mx::max(diff).item<float>();
                    const auto rms = std::sqrt(mx::mean(diff * diff).item<float>());
                    require(std::isfinite(peak) && peak <= .012f && rms <= .002f,
                            "DFlash2 compact history differs from FP32 masked reference");
                }
                if (position >= 2048 || lanes == 1 || (lanes > 4 && position > 512))
                    continue;
                const auto actual = metal::detail::dflash2_ring_attention(
                    query, key, value, keys, values, mx::array(offsets.begin(), {lanes}, mx::int32));
                expected = mx::reshape(mx::transpose(expected, {0, 2, 1, 3}), {lanes, 8, heads * 128});
                const auto error = mx::abs(mx::astype(actual, mx::float32) - mx::astype(expected, mx::float32));
                const float peak = mx::max(error).item<float>();
                const float rms = std::sqrt(mx::mean(error * error).item<float>());
                if (!std::isfinite(peak) || peak > .012f || rms > .002f) {
                    std::cerr << "ring attention heads=" << heads << " lanes=" << lanes << " position=" << position
                              << " peak=" << peak << " rms=" << rms << '\n';
                    require(false, "DFlash2 ring attention differs from masked reference");
                }
            }
        }
}

void write_fixture(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    tyloi::weights::Metadata config{{"model_type", "qwen3"},
                                    {"hidden_size", 64},
                                    {"vocab_size", 19},
                                    {"num_hidden_layers", 1},
                                    {"intermediate_size", 64},
                                    {"num_attention_heads", 1},
                                    {"num_key_value_heads", 1},
                                    {"head_dim", 64},
                                    {"sliding_window", 16},
                                    {"rms_norm_eps", 1e-6},
                                    {"rope_parameters", tyloi::weights::Metadata{{"rope_theta", 10000}}}};
    config["dflash_config"] = tyloi::weights::Metadata{{"block_size", 8},
                                                       {"conv_group_size", 16},
                                                       {"conv_kernel_size", 2},
                                                       {"mask_token_id", 18},
                                                       {"selector_rank", 32},
                                                       {"selector_top_k", 16},
                                                       {"target_layer_ids", tyloi::weights::Metadata::Array{0}}};
    std::ofstream(directory / "config.json") << config.dump();
    std::unordered_map<std::string, mx::array> weights;
    const auto dense = [&](const std::string& name, mx::Shape shape, float value = 0.f) {
        weights.emplace(name, mx::full(shape, value, mx::bfloat16));
    };
    dense("fc.weight", {64, 64});
    dense("hidden_norm.weight", {64}, 1);
    dense("norm.weight", {64}, 1);
    dense("candidate_selector.hidden_projection.weight", {32, 64}, .01f);
    dense("candidate_selector.predecessor_codebook", {19, 32}, 1);
    weights.emplace("candidate_selector.successor_codebook",
                    mx::astype(mx::reshape(mx::arange(19 * 32, mx::float32) * .01f, {19, 32}), mx::bfloat16));
    const std::string p = "layers.0.";
    for (const auto* name : {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"})
        dense(p + name + ".weight", {64}, 1);
    for (const auto* name : {"attention_conv", "mlp_conv"}) {
        dense(p + name + ".base_kernel", {2, 2, 64});
        dense(p + name + ".kernel_projection.weight", {16, 64});
    }
    for (const auto* name : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"})
        dense(p + name + ".weight", {64, 64});
    weights.at("fc.weight") = mx::eye(64, mx::bfloat16);
    weights.at(p + "self_attn.k_proj.weight") = mx::eye(64, mx::bfloat16);
    weights.at(p + "self_attn.v_proj.weight") = mx::eye(64, mx::bfloat16);
    mx::save_safetensors((directory / "model.safetensors").string(), weights);
}
void check(const std::filesystem::path& directory, metal::Executor& executor) {
    auto target = metal::test::qwen35_model(64);
    weights::Memory memory;
    weights::LoadScope loading(memory);
    auto draft = models::dflash2::load_predictor(*target, directory, device, 64, 19, 2);
    require(memory.resident_bytes(device) > 0, "Metal draft weights escaped the shared memory ledger");
    require(draft->blockwise_drafting() && draft->maximum_draft_depth() == 7 && !draft->session_cache_key().empty(),
            "Metal draft capabilities or cache identity missing");
    auto a = draft->make_state(), b = draft->make_state();
    draft->reset(*a, 1);
    draft->reset(*b, 1);
    auto hidden = metal::tensor(mx::reshape(mx::arange(17 * 64, mx::float32) * .001f, {1, 17, 64}));
    draft->seed_target_context(*a, hidden, 17);
    draft->seed_target_context(*b, hidden, 17);
    const auto anchor = metal::tensor(mx::full({1, 1}, 3, mx::int64));
    auto expected = greedy(*draft, *target, *a, anchor, 7);
    auto core = metal::MlxDFlash2::load(directory);
    metal::MlxDFlash2Context context;
    core.reset(context);
    core.append_context(context, metal::as_array(hidden), 0);
    // Both lanes reach position 17 in a 16-slot ring. The first write
    // crosses the seam, while the second starts exactly at slot zero.
    metal::MlxDFlash2Context crossing, aligned;
    core.reset(crossing);
    core.reset(aligned);
    const auto features = [&](int begin, int end) { return metal::as_array(ops::slice(hidden, 1, begin, end)); };
    core.append_context(crossing, features(0, 15), 0);
    core.append_context(aligned, features(0, 16), 0);
    const auto aligned_prefix = aligned, crossing_prefix = crossing;
    auto single = aligned;
    core.append_context(single, features(16, 17), 16);
    using Commit = metal::MlxDFlash2::ContextCommit;
    const std::array updates{Commit{&crossing, features(15, 17), 15}, Commit{&aligned, features(16, 17), 16}};
    core.append_context_batch(updates);
    for (const auto* lane : {&crossing, &aligned, &single}) {
        require(lane->position == 17, "incorrect DFlash2 ring position");
        for (std::size_t i = 0; i < context.layers.size(); ++i) {
            const auto& ring = lane->layers.at(i);
            const auto& ref = context.layers[i];
            check_ring(*ring.keys, *ref.keys, i, lane->position);
            check_ring(*ring.values, *ref.values, i, lane->position);
            // Only slots 15 and 0 (crossing) or slot 0 (aligned) change.
            const auto& before = (lane == &crossing ? crossing_prefix : aligned_prefix).layers.at(i);
            const auto untouched = [&](const mx::array& buffer) {
                auto end = buffer.shape();
                if (lane == &crossing)
                    --end[2];
                return mx::slice(buffer, {0, 0, 1, 0}, end);
            };
            require(mx::array_equal(untouched(*ring.keys), untouched(*before.keys)).item<bool>() &&
                        mx::array_equal(untouched(*ring.values), untouched(*before.values)).item<bool>(),
                    "DFlash2 update modified another ring slot");
        }
    }
    // Different start positions and acceptance lengths must keep their own
    // absolute RoPE offsets, even when the first request wraps its ring.
    const std::array prefixes{crossing_prefix, aligned_prefix, context};
    auto packed_contexts = prefixes;
    const std::array suffixes{features(0, 5), features(6, 7), features(8, 11)};
    std::vector<Commit> commits_by_lane;
    int total = 0;
    for (std::size_t i = 0; i < prefixes.size(); ++i) {
        commits_by_lane.push_back({&packed_contexts[i], suffixes[i], prefixes[i].position});
        total += suffixes[i].shape(1);
    }
    core.append_context_batch(commits_by_lane);
    for (std::size_t i = 0; i < prefixes.size(); ++i) {
        // Match the projection size so GEMV/GEMM rounding cannot obscure an
        // offset error. Compare just the suffix, excluding the reference padding.
        auto reference = prefixes[i];
        const int start = reference.position, count = suffixes[i].shape(1);
        const auto padded = mx::concatenate({suffixes[i], features(0, total - count)}, 1);
        core.append_context(reference, padded, start);
        require(packed_contexts[i].position == start + count, "packed context advanced a different lane");
        const auto window = core.config().window;
        const auto slots = mx::remainder(mx::arange(start, start + count, mx::int32), mx::array(window, mx::int32));
        for (std::size_t j = 0; j < context.layers.size(); ++j) {
            const auto& actual = packed_contexts[i].layers[j];
            const auto& expected = reference.layers[j];
            const auto compare_slots = [&](const mx::array& x, const mx::array& y) {
                check_ring(mx::take(x, slots, 2), mx::take(y, slots, 2), j, start + count);
            };
            compare_slots(*actual.keys, *expected.keys);
            compare_slots(*actual.values, *expected.values);
        }
    }
    auto input = mx::concatenate({metal::as_array(anchor), mx::full({1, 7}, 18, mx::int64)}, 1);
    auto embeddings = metal::as_array(target->embedding(metal::tensor(input)));
    const auto head = [&](const mx::array& value) { return metal::as_array(target->logits(metal::tensor(value))); };
    // The 19-token fixture leaves empty shards. Equal scores must return
    // the lowest 16 IDs in order, including at the selection boundary.
    const auto tied = core.block(context, embeddings, [](const mx::array& value) {
        return mx::zeros({value.shape(0), value.shape(1), 19}, mx::bfloat16);
    });
    const auto top = mx::broadcast_to(mx::arange(16, mx::uint32), {7, 16});
    require(mx::array_equal(tied.candidates, top).item<bool>(), "Metal DFlash2 candidate tie order differs");
    const auto native = core.propose(context, 3, embeddings, head);
    compare(ops::slice(expected, 1, 1, 8), metal::tensor(mx::reshape(mx::astype(native.tokens, mx::int64), {1, 7})),
            "shared draft differs from rebased core selector");
    auto second = context;
    core.append_context(second, metal::as_array(ops::slice(hidden, 1, 0, 2)), 17);
    const metal::MlxDFlash2Context* contexts[]{&context, &second};
    const std::int32_t anchors[]{3, 3};
    const int depths[]{7, 3};
    const auto batched =
        core.propose_batch(contexts, anchors, mx::concatenate({embeddings, embeddings}, 0), head, depths);
    compare(metal::tensor(mx::slice(batched.tokens, {0, 0}, {1, 7})), metal::tensor(mx::reshape(native.tokens, {1, 7})),
            "rebased batch changed first proposal lane");
    const auto native_second = core.propose(second, 3, embeddings, head);
    compare(metal::tensor(mx::slice(batched.tokens, {1, 0}, {2, 3})),
            metal::tensor(mx::reshape(mx::slice(native_second.tokens, {0}, {3}), {1, 3})),
            "rebased ragged batch changed second proposal lane");
    auto c = draft->make_state();
    draft->reset(*c, 1);
    draft->seed_target_context(*c, hidden, 17);
    draft->append_target_context(*c, ops::slice(hidden, 1, 0, 2), 17);
    const std::array rows{models::MtpGreedyRow{a.get(), {}, 3, 7, {}}, models::MtpGreedyRow{c.get(), {}, 5, 3, {}}};
    auto batch_job = draft->greedy_draft_batch(*target, rows, {});
    std::vector<models::MtpDraft> proposals;
    while (auto step = batch_job.next()) {
        require(!step.graph && !step.workspace, "Metal greedy batch requested graph capture");
        if (step.value)
            proposals = std::move(*step.value);
    }
    require(proposals.size() == 2, "shared greedy batch omitted a request");
    compare(proposals[0].ids, expected, "shared greedy batch changed the first lane");
    const auto second_input = mx::concatenate({mx::full({1, 1}, 5, mx::int64), mx::full({1, 7}, 18, mx::int64)}, 1);
    const auto second_embedding = metal::as_array(target->embedding(metal::tensor(second_input)));
    const auto second_reference = core.propose(second, 5, second_embedding, head);
    compare(proposals[1].ids,
            metal::tensor(mx::concatenate(
                {mx::full({1, 1}, 5, mx::int64),
                 mx::reshape(mx::astype(mx::slice(second_reference.tokens, {0}, {3}), mx::int64), {1, 3})},
                1)),
            "shared greedy batch mixed anchors or ragged depths");
    require(a->position() == 17 && c->position() == 19, "shared greedy batch changed committed positions");
    for (const int depth : {1, 3, 7}) {
        const std::array single{models::MtpGreedyRow{a.get(), {}, 3, depth, {}}};
        auto job = draft->greedy_draft_batch(*target, single, {});
        std::vector<models::MtpDraft> result;
        while (auto step = job.next())
            if (step.value)
                result = std::move(*step.value);
        require(result.size() == 1, "single-request batch omitted its proposal");
        compare(result.front().ids, ops::slice(expected, 1, 0, depth + 1),
                "packed single-request draft changed the selector prefix");
    }
    require(draft->queues_greedy_tree(), "shared DFlash2 omitted tree proposals");
    const std::array tree_input{
        models::MtpTreeInput{7, 16, {5, 4, 3}, {{.95f, .2f, .1f, .7f}, {.9f, .2f, .1f, .7f}, {.8f, .2f, .1f, .7f}}},
        models::MtpTreeInput{3, 4, {}, {}}};
    auto tree_job = draft->greedy_tree_batch(*target, rows, tree_input, {});
    std::vector<models::MtpTree> trees;
    while (auto step = tree_job.next())
        if (step.value)
            trees = std::move(*step.value);
    const std::array core_input{metal::MlxDFlash2TreeInput{7, 16, tree_input[0].lookup, tree_input[0].lookup_rates},
                                metal::MlxDFlash2TreeInput{3, 4, {}, {}}};
    const std::int32_t tree_anchors[]{3, 5};
    const auto reference_trees = core.propose_tree_batch(
        contexts, tree_anchors, mx::concatenate({embeddings, second_embedding}, 0), head, core_input);
    require(trees.size() == 2 && a->position() == 17 && c->position() == 19,
            "shared tree proposals changed committed context");
    for (std::size_t lane = 0; lane < trees.size(); ++lane)
        require(trees[lane].tokens == reference_trees[lane].tokens &&
                    trees[lane].parents == reference_trees[lane].parents &&
                    trees[lane].reach == reference_trees[lane].reach,
                "shared tree proposals lost lookup, branch reach or independent anchors");
    require(draft->queues_sampled_tree(), "Metal DFlash2 omitted sampled tree proposals");
    auto sampled = tree_input;
    for (auto& input : sampled) {
        input.rows = input.depth + 1;
        input.temperature = .9;
        input.uniform = [] { return .42; };
    }
    auto sampled_job = draft->greedy_tree_batch(*target, rows, sampled, {});
    trees.clear();
    while (auto step = sampled_job.next())
        if (step.value)
            trees = std::move(*step.value);
    require(trees.size() == 2 && trees[0].sample && trees[1].sample && trees[0].tokens.size() == 8 &&
                trees[1].tokens.size() == 4 && a->position() == 17 && c->position() == 19,
            "sampled tree lost lane depths or changed committed context");
    const std::array duplicate{rows[0], rows[0]};
    bool repeated = false;
    try {
        auto invalid = draft->greedy_draft_batch(*target, duplicate, {});
        (void)invalid.next();
    } catch (const std::invalid_argument&) {
        repeated = true;
    }
    require(repeated && a->position() == 17, "shared greedy batch accepted the same state twice");
    auto block = draft->draft_block(*b, anchor, 7, false, {});
    tyloi::tensor::Tensor logits;
    while (auto step = block.next())
        if (step.value)
            logits = *step.value;
    require(logits && logits.size(1) == 7, "Metal draft sampling block has wrong depth");
    tyloi::tensor::Tensor previous = anchor;
    std::vector<tyloi::tensor::Tensor> ids{anchor};
    for (int row = 0; row < 7; ++row) {
        auto selected = draft->draft_next(*b, ops::slice(logits, 1, row, row + 1), previous);
        previous = ops::cast(ops::argmax(selected, -1, false), tyloi::tensor::kInt64);
        ids.push_back(previous);
    }
    compare(expected, ops::cat(ids, 1), "sampled selector disagrees with fused greedy chain");
    require(a->position() == 17 && b->position() == 17, "draft generation advanced committed context");
    const auto last = ops::slice(hidden, 1, 16, 17);
    for (bool host : {false, true}) {
        auto saved =
            host ? *draft->capture_host_session_state(*a, 17, last) : draft->capture_session_state(*a, 17, last);
        require(std::get<std::vector<KvSnapshot>>(saved.payload).size() == 1,
                "shared snapshot retained the retired hidden window");
        auto restored = draft->make_state();
        auto restore = draft->prepare_restore(*restored, saved);
        restore->stage();
        executor.submit(restore->storage());
        executor.drain();
        restore->publish();
        require(restored->position() == 17, "DFlash2 prefix restore lost its position");
        compare(greedy(*draft, *target, *restored, anchor, 7), expected, "DFlash2 prefix restore changed proposals");
        auto suffix = ops::slice(hidden, 1, 0, 2);
        draft->append_target_context(*restored, suffix, 17);
        require(a->position() == 17 && restored->position() == 19, "DFlash2 requests share context state");
        compare(greedy(*draft, *target, *a, anchor, 7), expected, "DFlash2 suffix changed cached prefix");
        auto invalid = saved;
        invalid.cache_pos = -1;
        bool rejected = false;
        try {
            (void)draft->prepare_restore(*restored, invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected && restored->position() == 19, "invalid DFlash2 snapshot changed the live request");
    }
    auto independent = draft->make_state();
    draft->reset(*independent, 1);
    draft->seed_target_context(*independent, hidden, 17);
    const auto first_suffix = ops::slice(hidden, 1, 0, 2);
    const auto second_suffix = ops::slice(hidden, 1, 3, 4);
    draft->append_target_context(*independent, first_suffix, 17);
    const auto retained = draft->capture_session_state(*a, 17, last);
    const std::array commits{models::MtpContextRow{a.get(), first_suffix, 17},
                             models::MtpContextRow{c.get(), second_suffix, 19}};
    draft->append_target_context_batch(commits);
    draft->append_target_context(*b, first_suffix, 17);
    draft->append_target_context(*independent, second_suffix, 19);
    require(a->position() == 19 && c->position() == 20, "batch context lost independent positions");
    const auto compare_context = [&](const models::MtpState& left, const models::MtpState& right) {
        const auto actual = left.storage(), expected = right.storage();
        require(actual.size() == expected.size(), "batch context storage count differs");
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const auto x = metal::as_array(actual[i]), y = metal::as_array(expected[i]);
            check_ring(x, y, i, left.position());
        }
    };
    compare_context(*a, *b);
    compare_context(*c, *independent);
    const std::array bad{models::MtpContextRow{a.get(), second_suffix, 19},
                         models::MtpContextRow{c.get(), second_suffix, 19}};
    bool invalid_batch = false;
    try {
        draft->append_target_context_batch(bad);
    } catch (const std::invalid_argument&) {
        invalid_batch = true;
    }
    require(invalid_batch && a->position() == 19 && c->position() == 20,
            "invalid context batch partially committed a request");
    auto restored = draft->make_state();
    auto restore = draft->prepare_restore(*restored, retained);
    restore->stage();
    executor.submit(restore->storage());
    executor.drain();
    restore->publish();
    compare(greedy(*draft, *target, *restored, anchor, 7), expected, "batch append mutated a captured prefix");
}
} // namespace
int main() {
    const auto directory =
        std::filesystem::temp_directory_path() / ("tyloinfer-dflash2-bridge-" + std::to_string(getpid()));
    try {
        check_tree_policy();
        check_sampled_tree();
        mx::set_default_device(mx::Device::gpu);
        auto stream = std::make_shared<tyloi::metal::Stream>(mx::default_stream(mx::Device::gpu));
        tyloi::metal::Executor executor(stream);
        auto scope = executor.enter();
        check_compact_sampling();
        check_draft_affine_projections(512);
        check_draft_affine_projections(2048);
        check_ring_attention();
        write_fixture(directory);
        check(directory, executor);
        executor.drain();
        std::filesystem::remove_all(directory);
        std::cout << "Metal DFlash2 shared factory: selector, request isolation and host/device prefix restore PASS\n";
    } catch (const std::exception& error) {
        std::filesystem::remove_all(directory);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
