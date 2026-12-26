#include "deepseek_v41_ced_cases.h"
#include "routed_loader_integration_cases.h"

namespace tyloi::cuda::test::deepseek_v41_ced {
namespace tb = tyloi::cuda;
using namespace tyloi;
using namespace tyloi::cuda;
using namespace tyloi::cuda::deepseek_v41_runtime;
namespace model_impl = tyloi::cuda::deepseek_v41;
namespace codec = tyloi::models::deepseek_v41;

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
