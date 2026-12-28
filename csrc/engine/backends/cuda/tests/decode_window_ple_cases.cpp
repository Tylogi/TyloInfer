#include "decode_window_cases.h"

#include "capture_fixture.h"
#include "attention_window_fixture.h"
#include "execution_fixture.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/models/qwen4_exp/model.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/models/source/model.h"
#include "attention_runtime_fixture.h"
#include "engine/backends/cuda/executor/residency/tq/device.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/ops/ops.h"
#include "engine/weights/tables/rows.h"
#include "tests/packed_tq_fixture.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <cstdlib>

namespace tyloi::cuda::test::decode_window_ple {
namespace tb = ::tyloi::cuda;
using ::tyloi::DenseTensor;
using namespace ::tyloi::cuda;
using namespace ::tyloi;
using namespace ::tyloi::models::qwen4_exp;
using ::tyloi::cuda::test::attention_window::Cell;
using ::tyloi::cuda::test::attention_window::data;
using ::tyloi::cuda::test::attention_window::equal;
using ::tyloi::cuda::test::attention_window::linear;

struct PleTqFixture {
    std::shared_ptr<tyloi::weights::Rows> rows;
    tyloi::Tensor reference;
    DenseTensor lookup(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
                       tyloi::Device device) const {
        return tyloi::ops::embedding(tb::tensor(ids).reshape(shape).to(device), reference).dense();
    }
};
PleTqFixture ple_tq_fixture() {
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(tyloi::test::packed_tq::Fixture(529, 160, true, 5).wire());
    auto rows = std::make_shared<tyloi::TqRows>(bytes->size(),
                                                [bytes](std::uint64_t offset, std::byte* output, std::size_t count) {
                                                    if (offset > bytes->size() || count > bytes->size() - offset)
                                                        throw std::out_of_range("PLE fixture read exceeds its image");
                                                    std::memcpy(output, bytes->data() + offset, count);
                                                });
    auto table = std::make_shared<tyloi::TqTable>(std::vector{rows}, 160, 529, bytes->size());
    return {std::make_shared<tyloi::weights::Rows>(table),
            std::make_shared<tyloi::encoding::TqTensor>(to_device_tq(*bytes, 160, mfq_current_cuda_device()))};
}
void ple_prefix_context_case() {
    const auto fixture = ple_tq_fixture();
    const std::vector<int64_t> multipliers = {1237, 8713, 16381}, offsets = {0, 100, 200, 300}, vocab(4, 97);
    const tyloi::Device device{tyloi::kCUDA, mfq_current_cuda_device()};
    int cases = 0;
    for (int tokens : {2, 3, 4, 6, 8})
        for (bool eos : {false, true}) {
            NgramEmbedding embedding({fixture.rows}, 529, 160, 3, 2, 999, multipliers, offsets, vocab);
            NgramEmbedding::State embedding_state;
            NgramEmbedding::Context context{1, {17, eos ? 999 : 31}};
            embedding.restore(embedding_state, context);
            std::vector<int64_t> ids(tokens);
            for (int i = 0; i < tokens; ++i)
                ids[i] = i == 1 ? 999 : 43 + i;
            const auto host = tb::tensor(ids).reshape({1, tokens});
            embedding.prefetch(embedding_state, host.narrow(1, 0, 1), true);
            if (embedding.context(embedding_state).batch != context.batch ||
                embedding.context(embedding_state).tokens != context.tokens)
                throw std::runtime_error("early PLE advanced the committed ngram context");
            for (int prefix = 2; prefix < tokens; ++prefix)
                embedding.prefetch(embedding_state, host.narrow(1, 0, prefix), true);
            if (embedding.context(embedding_state).tokens != context.tokens)
                throw std::runtime_error("draft PLE prefix advanced the committed ngram context");
            const auto hashes = tyloi::models::qwen4_exp::ngram_hashes(ids.data(), 1, tokens, 3, 2, 999, multipliers,
                                                                       offsets, vocab, context, true);
            const auto accepted = embedding.prefix_context(embedding_state, host, 1);
            auto stage = embedding.graph_stage(embedding_state, 1, tokens, device);
            embedding.upload_graph(embedding_state, host, *stage);
            stage->decode();
            auto actual = stage->output().dense().cpu().contiguous();
            auto expected = fixture.lookup(hashes.ids, {1, tokens, 4}, device).cpu().contiguous();
            if (embedding.context(embedding_state).tokens != hashes.next.tokens || actual.sizes() != expected.sizes() ||
                std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.numel() * actual.element_size()))
                throw std::runtime_error("early PLE changed window rows or final ngram context");
            // A rejected suffix restores the committed context before the next hint.
            embedding.restore(embedding_state, accepted);
            embedding.prefetch(embedding_state, host.narrow(1, 1, 1), true);
            if (embedding.context(embedding_state).tokens != accepted.tokens)
                throw std::runtime_error("PLE hint changed a restored context");
            ++cases;
        }
    std::cout << "MFQ PLE early-prefix ngram context and EOS exact PASS cases=" << cases << '\n';
}
void ple_graph_batch_case() {
    const auto fixture = ple_tq_fixture();
    constexpr int hidden = 256, streams = 2, width = hidden * streams, history = 4;
    NgramEmbedding embedding({fixture.rows}, 529, 160, 3, 2, 999, {1237, 8713, 16381}, {0, 100, 200, 300},
                             {97, 97, 97, 97});
    PleWeights weights{data({width, hidden}, 1).to(kBFloat16),
                       data({hidden, hidden}, 2).to(kBFloat16),
                       data({width}, 3),
                       data({width}, 4),
                       data({width}, 5),
                       data({width, 3}, 6)};
    Ple block(std::move(embedding), std::move(weights), hidden, streams, 2, 1e-6);
    constexpr auto fusion = "TYLOINFER_PLE_NATIVE_FUSION";
    const auto previous = tb::env_value(fusion);
    for (auto dtype : {kFloat16, kFloat32})
        for (int tokens : {33, 257, 513}) {
            Ple::State reference, candidate;
            reference.conv = data({1, history, width}, 31).to(kFloat32);
            candidate.conv = reference.conv.dense().clone();
            for (int length : {tokens, 1}) {
                auto x = data({1, length, width}, 17).to(dtype);
                auto rows = data({1, length, hidden}, 18);
                tb::env_set(fusion, "0");
                const auto expected = block.forward_chunk(reference, x, {}, true, {}, rows);
                tb::env_set(fusion, "1");
                const auto actual = block.forward_chunk(candidate, x, {}, true, {}, rows);
                if (previous)
                    tb::env_set(fusion, previous->c_str());
                else
                    tb::env_clear(fusion);
                const auto tolerance = dtype == kFloat16 ? 1e-3 : 1e-5;
                equal(actual.dense(), expected.dense(), "PLE prefill and append", tolerance, tolerance);
                equal(candidate.conv.dense(), reference.conv.dense(), "PLE retained state", 1e-5, 1e-5);
            }
        }
    for (int batch : {2, 4}) {
        std::vector<Ple::State> states(batch), reference(batch);
        std::vector<Ple::GraphRow> lanes;
        std::vector<DenseTensor> original;
        auto x = data({batch, 1, width}, 17), rows = data({batch, 1, hidden}, 18), out = tb::empty_like(x);
        for (int i = 0; i < batch; ++i) {
            original.push_back(data({1, history, width}, 19 + i).to(kFloat32));
            states[i].conv = original.back();
            reference[i].conv = original.back().clone();
            lanes.push_back({&states[i], x.narrow(0, i, 1), {}, rows.narrow(0, i, 1), 0, nullptr});
        }
        DecodeWindow window(mfq_current_cuda_stream());
        const auto restore = [&] {
            for (int i = 0; i < batch; ++i)
                original[i].copy_(reference[i].conv.dense());
        };
        tyloi::cuda::test::capture_test_window(
            window, [&] { out.copy_(block.forward_graph_rows(x, lanes, 0).dense()); }, restore);
        restore();
        for (int step = 0; step < history + 2; ++step) {
            x.copy_(data({batch, 1, width}, 29 + step));
            rows.copy_(data({batch, 1, hidden}, 51 + step));
            window.run();
            for (int i = 0; i < batch; ++i) {
                const auto expected =
                    block.forward_chunk(reference[i], lanes[i].input, {}, true, {}, lanes[i].embeddings);
                equal(out.narrow(0, i, 1), expected.dense(), "PLE batch output", 0, 0);
                equal(states[i].conv.dense(), reference[i].conv.dense(), "PLE batch history", 0, 0);
                if (states[i].conv.dense().data_ptr() != original[i].data_ptr())
                    throw std::runtime_error("PLE graph replaced a lane history");
            }
        }
    }
    std::cout << "PLE graph changing inputs and independent histories exact PASS\n";
}
void ple_hash_lifecycle_case() {
    ple_graph_batch_case();
    const auto fixture = ple_tq_fixture();
    const std::vector<int64_t> multipliers = {1237, 8713, 16381}, offsets = {0, 100, 200, 300}, vocab(4, 97);
    const tyloi::Device device{tyloi::kCUDA, mfq_current_cuda_device()};
    int cases = 0;
    for (int batch : {1, 2})
        for (int tokens : {1, 2, 4, 8, 9}) {
            NgramEmbedding embedding({fixture.rows}, 529, 160, 3, 2, 999, multipliers, offsets, vocab);
            NgramEmbedding::State embedding_state;
            NgramEmbedding::Context expected_context{batch, std::vector<int64_t>(batch * 2, 17)};
            embedding.restore(embedding_state, expected_context);
            std::vector<int64_t> ids(batch * tokens);
            for (std::size_t i = 0; i < ids.size(); ++i)
                ids[i] = 43 + int64_t(i);
            auto host = tb::tensor(ids).reshape({batch, tokens});
            auto stage = embedding.graph_stage(embedding_state, batch, tokens, device);
            const auto hashes = [&](const std::vector<int64_t>& values, bool cache) {
                return tyloi::models::qwen4_exp::ngram_hashes(values.data(), batch, tokens, 3, 2, 999, multipliers,
                                                              offsets, vocab, expected_context, cache);
            };
            for (int step = 0; step < 7; ++step) {
                embedding.prefetch(embedding_state, host, true);
                embedding.prefetch(embedding_state, host, true);
                if (step == 2) {
                    expected_context = {batch, std::vector<int64_t>(batch * 2, 999)};
                    embedding.restore(embedding_state, expected_context);
                } else if (step == 3) {
                    ids[0] = 999;
                    host.data_ptr<int64_t>()[0] = 999;
                } else if (step == 4) {
                    embedding.reset(embedding_state);
                    expected_context = {};
                } else if (step == 5 || step == 6) {
                    auto alternate = ids;
                    for (auto& id : alternate)
                        id += 13;
                    const bool commit = step == 5;
                    const auto expected = hashes(alternate, commit);
                    const auto alternate_host = tb::tensor(alternate).reshape({batch, tokens});
                    auto actual =
                        embedding.forward(embedding_state, alternate_host.to(device), commit, nullptr, alternate_host)
                            .dense()
                            .cpu()
                            .contiguous();
                    auto reference = fixture.lookup(expected.ids, {batch, tokens, 4}, device)
                                         .reshape({batch, tokens, 640})
                                         .cpu()
                                         .contiguous();
                    if (std::memcmp(actual.data_ptr(), reference.data_ptr(), actual.numel() * actual.element_size()))
                        throw std::runtime_error("PLE eager/cache hash lifecycle output differs");
                    if (commit)
                        expected_context = expected.next;
                }
                if (embedding.context(embedding_state).batch != expected_context.batch ||
                    embedding.context(embedding_state).tokens != expected_context.tokens)
                    throw std::runtime_error("PLE hash lifecycle mutated committed context before upload");
                const auto expected = hashes(ids, true);
                embedding.upload_graph(embedding_state, host, *stage);
                stage->decode();
                auto actual = stage->output().dense().cpu().contiguous();
                auto reference = fixture.lookup(expected.ids, {batch, tokens, 4}, device).cpu().contiguous();
                if (actual.sizes() != reference.sizes() ||
                    std::memcmp(actual.data_ptr(), reference.data_ptr(), actual.numel() * actual.element_size()) ||
                    embedding.context(embedding_state).batch != expected.next.batch ||
                    embedding.context(embedding_state).tokens != expected.next.tokens)
                    throw std::runtime_error("PLE hash reuse retained stale token IDs or context");
                expected_context = expected.next;
                ++cases;
            }
        }
    std::cout << "MFQ PLE hash lifecycle exact PASS cases=" << cases
              << " commit/reset/restore/mutation/eager/stateless/batch/long-window\n";
}
} // namespace tyloi::cuda::test::decode_window_ple
