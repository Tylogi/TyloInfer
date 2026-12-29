#include "engine/weights/loader.h"
#include "deepseek_v41_ced_cases.h"
#include "deepseek_v41_ced_fixture.h"
#include "routed_loader_integration_cases.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/generation/prefill/prefill.h"
#include "engine/models/deepseek_v41/session_codec.h"
#include "engine/models/session/cache.h"
#include "engine/requests/output.h"
#include "engine/requests/request.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/tensor/encoding/ggml/quant.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

namespace tyloi::cuda::test::deepseek_v41_ced {
namespace tb = tyloi::cuda;
using namespace tyloi;
using namespace tyloi::cuda;
using namespace tyloi::cuda::deepseek_v41_runtime;
namespace codec = tyloi::models::deepseek_v41;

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
    const auto loader = tyloi::weights::Loader(source, weights, {}, {.target = execution.device});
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
        require(same_payload(result, expected), message);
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
void check_short_prefill_tiles(int tile_tokens) {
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

} // namespace tyloi::cuda::test::deepseek_v41_ced
