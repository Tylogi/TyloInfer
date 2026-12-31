#include "dflash2_cases.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/plugins/dflash2/bridge.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/attention/dflash2/attention.h"
#include <bit>
#include <cmath>
#include <climits>
#include <cstring>
#include <iostream>
#include <limits>

namespace dflash2_test {
void check_greedy_selector_walk() {
    const auto* api = tyloi::optimizations::dflash2::resolve();
    namespace df = tyloi::cuda::dflash2;
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    constexpr int vocabulary = 1024;
    int cases = 0;
    for (int rank : {1, 33, 256})
        for (int count : {1, 16, 17, 33, 64})
            for (int rows : {1, 3, 7}) {
                auto table = ::tyloi::cuda::empty({2, vocabulary, rank}, options);
                for (int64_t i = 0; i < table.numel(); ++i)
                    table.data_ptr<float>()[i] = .05f * std::sin(float(i) * .17f);
                const auto books = table.to(tyloi::tensor::kBFloat16).to(tyloi::tensor::kCUDA);
                const auto pred = books.select(0, 0), succ = books.select(0, 1);
                auto compact_host = ::tyloi::cuda::empty({rows, count}, options.dtype(tyloi::tensor::kInt64));
                auto compact = compact_host.to(tyloi::tensor::kCUDA);
                auto hidden_host = ::tyloi::cuda::empty({rows, rank}, options),
                     hidden = hidden_host.to(tyloi::tensor::kCUDA);
                auto anchor_host = ::tyloi::cuda::empty({1}, options.dtype(tyloi::tensor::kInt64)),
                     anchor = anchor_host.to(tyloi::tensor::kCUDA);
                auto staged = ::tyloi::cuda::empty({rows, count, rank}, books.options()),
                     selected = ::tyloi::cuda::empty({rows}, anchor.options());
                auto edges = ::tyloi::cuda::empty({1 + (rows - 1) * count, count}, anchor.options());
                auto plugin_edges = ::tyloi::cuda::empty({1 + (rows - 1) * count, count}, anchor.options());
                auto plugin_walk = ::tyloi::cuda::empty({rows}, anchor.options());
                auto window = ::tyloi::cuda::empty({rows + 1}, anchor.options());
                for (bool packed : {false, true})
                    for (bool probability : {false, true}) {
                        cudaGraph_t graph = nullptr;
                        cudaGraphExec_t executable = nullptr;
                        const auto stream = mfq_current_cuda_stream();
                        TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                        const auto* before = static_cast<const uint16_t*>(pred.data_ptr());
                        const auto* after = static_cast<const uint16_t*>(packed ? staged.data_ptr() : succ.data_ptr());
                        const auto launch = [&](uint32_t mode, int64_t* output) {
                            const TyloInferDFlash2BlockV1 block{compact.data_ptr<int64_t>(),
                                                                anchor.data_ptr<int64_t>(),
                                                                before,
                                                                after,
                                                                hidden.data_ptr<float>(),
                                                                output,
                                                                stream,
                                                                rows,
                                                                count,
                                                                rank,
                                                                vocabulary,
                                                                packed,
                                                                mode};
                            char error[256]{};
                            require(api->select_cuda(&block, error, sizeof(error)) == 1,
                                    "DFlash2 plugin launch rejected");
                        };
                        df::selector_greedy_walk(compact.data_ptr<int64_t>(), rows, count, anchor.data_ptr<int64_t>(),
                                                 before, after, hidden.data_ptr<float>(), selected.data_ptr<int64_t>(),
                                                 rank, vocabulary, stream, packed, probability);
                        df::selector_edges(compact.data_ptr<int64_t>(), rows, count, anchor.data_ptr<int64_t>(), before,
                                           after, hidden.data_ptr<float>(), edges.data_ptr<int64_t>(), rank, vocabulary,
                                           stream, packed);
                        if (api) {
                            launch(TYLOINFER_DFLASH2_CONFIDENCE, plugin_walk.data_ptr<int64_t>());
                            launch(TYLOINFER_DFLASH2_WINDOW, window.data_ptr<int64_t>());
                            launch(TYLOINFER_DFLASH2_EDGES, plugin_edges.data_ptr<int64_t>());
                        }
                        TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                        TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
                        for (int pass = 0; pass < 3; ++pass) {
                            anchor_host.data_ptr<int64_t>()[0] = pass == 2 ? vocabulary : 17;
                            for (int64_t i = 0; i < hidden_host.numel(); ++i)
                                hidden_host.data_ptr<float>()[i] = pass == 1 ? 0.f : .1f * std::cos(float(i) * .13f);
                            std::vector<int64_t> ids(rows * count);
                            for (int row = 0; row < rows; ++row)
                                for (int c = 0; c < count; ++c) {
                                    const int token = (c * 13 + row * 17 + 7 + pass * 19) % vocabulary;
                                    const float score = pass == 1 ? 0.f : .2f * std::sin(float(c + row * count) * .37f);
                                    uint32_t bits;
                                    std::memcpy(&bits, &score, sizeof(bits));
                                    const auto at = row * count + c;
                                    compact_host.data_ptr<int64_t>()[at] =
                                        int64_t((uint64_t(bits) << 32) | uint32_t(token));
                                    ids[at] = token;
                                }
                            if (pass == 2)
                                compact_host.data_ptr<int64_t>()[0] = int64_t(uint64_t(0xffffffffu));
                            compact.copy_(compact_host);
                            hidden.copy_(hidden_host);
                            anchor.copy_(anchor_host);
                            if (packed)
                                staged.copy_(succ.index_select(0, ::tyloi::cuda::tensor(
                                                                      ids, anchor.options().device(tyloi::tensor::kCPU))
                                                                      .to(tyloi::tensor::kCUDA))
                                                 .reshape({rows, count, rank}));
                            TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
                            const auto actual = selected.cpu();
                            auto previous = anchor.clone();
                            const auto transitions = edges.cpu();
                            if (api) {
                                const auto optimized = plugin_edges.cpu();
                                require(
                                    !std::memcmp(optimized.data_ptr(), transitions.data_ptr(), transitions.nbytes()),
                                    "DFlash2 plugin changed conditional edge scores");
                                if (probability) {
                                    const auto walk = plugin_walk.cpu();
                                    require(!std::memcmp(walk.data_ptr(), actual.data_ptr(), actual.nbytes()),
                                            "DFlash2 plugin changed greedy confidence");
                                }
                            }
                            const auto ids_with_anchor = api ? window.cpu() : tyloi::tensor::DenseTensor{};
                            if (api)
                                require(ids_with_anchor.data_ptr<int64_t>()[0] == anchor_host.data_ptr<int64_t>()[0],
                                        "DFlash2 fused window lost its anchor");
                            int edge_row = 0;
                            if (pass == 2)
                                require(transitions.data_ptr<int64_t>()[0] == -1,
                                        "invalid predecessor must invalidate its edges");
                            for (int row = 0; row < rows; ++row) {
                                auto logits = ::tyloi::cuda::full({vocabulary}, -std::numeric_limits<float>::infinity(),
                                                                  hidden.options());
                                df::selector_logits(
                                    compact.data_ptr<int64_t>() + row * count, count, previous.data_ptr<int64_t>(),
                                    static_cast<const uint16_t*>(pred.data_ptr()),
                                    static_cast<const uint16_t*>(packed ? staged.data_ptr() : succ.data_ptr()) +
                                        (packed ? int64_t(row) * count * rank : 0),
                                    hidden.data_ptr<float>() + int64_t(row) * rank, logits.data_ptr<float>(), rank,
                                    vocabulary, stream, packed);
                                const auto scores = logits.cpu();
                                int64_t best = 0;
                                float value = -std::numeric_limits<float>::infinity();
                                for (int token = 0; token < vocabulary; ++token)
                                    if (scores.data_ptr<float>()[token] > value) {
                                        best = token;
                                        value = scores.data_ptr<float>()[token];
                                    }
                                if (api)
                                    require(ids_with_anchor.data_ptr<int64_t>()[row + 1] == best,
                                            "DFlash2 fused window differs from sequential selection");
                                if (pass != 2) {
                                    int next_row = 0;
                                    for (int c = 0; c < count; ++c) {
                                        const auto token = ids[row * count + c];
                                        const auto word =
                                            uint64_t(transitions.data_ptr<int64_t>()[edge_row * count + c]);
                                        require(uint32_t(word) == uint32_t(token) &&
                                                    uint32_t(word >> 32) ==
                                                        std::bit_cast<uint32_t>(scores.data_ptr<float>()[token]),
                                                "conditional candidate differs from sequential selector");
                                        if (token == best)
                                            next_row = 1 + row * count + c;
                                    }
                                    edge_row = next_row;
                                }
                                const auto packet = uint64_t(actual.data_ptr<int64_t>()[row]);
                                require(int64_t(uint32_t(packet)) == best,
                                        "DFlash2 GPU greedy walk differs from sequential dense selector or vocabulary "
                                        "tie rule");
                                if (probability) {
                                    double mass = 0.;
                                    if (std::isfinite(value))
                                        for (int token = 0; token < vocabulary; ++token)
                                            mass += std::exp(double(scores.data_ptr<float>()[token]) - value);
                                    const float expected = mass > 0. ? float(1. / mass) : 0.f;
                                    const float reported = std::bit_cast<float>(uint32_t(packet >> 32));
                                    require(std::abs(reported - expected) < 2e-6f,
                                            "DFlash2 greedy confidence differs from full selector softmax");
                                } else
                                    require(packet == uint64_t(best),
                                            "disabled DFlash2 confidence changed token packet");
                                auto next = ::tyloi::cuda::tensor(std::vector<int64_t>{best}, anchor_host.options());
                                previous.copy_(next);
                            }
                            ++cases;
                        }
                        TYLOINFER_CUDA_CHECK(cudaGraphExecDestroy(executable));
                        TYLOINFER_CUDA_CHECK(cudaGraphDestroy(graph));
                    }
            }
    std::cout << "DFlash2 GPU greedy walk exact sequential reference/ties/invalid IDs/changing graphs cases=" << cases
              << " PASS\n";
}
tyloi::tensor::DenseTensor pattern(std::vector<int64_t> shape, float phase) {
    auto x = ::tyloi::cuda::empty(
        shape, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
    for (int64_t i = 0; i < x.numel(); ++i)
        x.data_ptr<float>()[i] = std::sin(float(i) * .13f + phase) * .35f;
    return x;
}
void check_mapped_selector(bool staged) {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::dflash2;
    int capable = 0;
    if (!staged) {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&capable, cudaDevAttrCanMapHostMemory, 0));
        if (!capable) {
            std::cout << "DFlash2 mapped selector skipped: host mapping unavailable\n";
            return;
        }
    }
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    int checked = 0;
    for (int rank : {1, 33, 256})
        for (int count : {1, 16, 64}) {
            constexpr int vocab = 1024;
            auto source = pattern({2, vocab, rank}).to(tyloi::tensor::kBFloat16);
            tyloi::tensor::DenseTensor pinned;
            void* alias = nullptr;
            if (!staged) {
                pinned = ::tyloi::cuda::empty(source.sizes(), source.options().pinned_memory(true));
                pinned.copy_(source);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&alias, pinned.data_ptr(), 0));
            }
            const auto* mapped = static_cast<const std::uint16_t*>(alias);
            auto resident = source.to(tyloi::tensor::kCUDA), hidden = pattern({rank}, .7f).to(tyloi::tensor::kCUDA);
            auto staged_host = ::tyloi::cuda::empty({count, rank}, source.options()),
                 staged_device = staged_host.to(tyloi::tensor::kCUDA);
            auto compact_host = ::tyloi::cuda::empty({count}, source.options().dtype(tyloi::tensor::kInt64));
            for (int i = 0; i < count; ++i) {
                const auto score = std::bit_cast<std::uint32_t>(float(i) * .01f);
                compact_host.data_ptr<std::int64_t>()[i] =
                    std::int64_t((std::uint64_t(score) << 32) | std::uint32_t((i * 13 + 7) % vocab));
            }
            auto compact = compact_host.to(tyloi::tensor::kCUDA),
                 previous = ::tyloi::cuda::zeros({1}, compact.options());
            auto actual = ::tyloi::cuda::full({vocab}, -INFINITY, hidden.options()),
                 expected = ::tyloi::cuda::empty_like(actual);
            const auto launch = [&](const std::uint16_t* pre, const std::uint16_t* post,
                                    tyloi::tensor::DenseTensor& out, bool compact_successor = false) {
                selector_logits(compact.data_ptr<std::int64_t>(), count, previous.data_ptr<std::int64_t>(), pre, post,
                                hidden.data_ptr<float>(), out.data_ptr<float>(), rank, vocab, stream,
                                compact_successor);
            };
            const auto* gpu = static_cast<const std::uint16_t*>(resident.data_ptr());
            Graph graph;
            graph.capture_begin();
            if (staged)
                launch(gpu, static_cast<const std::uint16_t*>(staged_device.data_ptr()), actual, true);
            else
                launch(mapped, mapped + vocab * rank, actual);
            graph.capture_end();
            for (int prev : {0, 17, vocab - 1}) {
                for (int i = 0; i < count; ++i) {
                    const auto score = std::bit_cast<std::uint32_t>(float(i) * .01f);
                    int token = (i * 13 + prev + 7) % vocab;
                    if (staged && prev == 17 && i == 0)
                        token = -1;
                    if (staged && prev == vocab - 1 && i == count - 1)
                        token = vocab;
                    compact_host.data_ptr<int64_t>()[i] = int64_t((uint64_t(score) << 32) | uint32_t(token));
                    auto* row = static_cast<std::uint16_t*>(staged_host.data_ptr()) + i * rank;
                    if (token >= 0 && token < vocab)
                        std::memcpy(row, static_cast<const std::uint16_t*>(source.data_ptr()) + (vocab + token) * rank,
                                    rank * sizeof(std::uint16_t));
                    else
                        std::memset(row, 0, rank * sizeof(std::uint16_t));
                }
                compact.copy_(compact_host);
                if (staged)
                    staged_device.copy_(staged_host);
                previous.fill_(prev);
                actual.fill_(-INFINITY);
                expected.fill_(-INFINITY);
                graph.replay();
                launch(gpu, gpu + vocab * rank, expected);
                const auto a = actual.cpu(), b = expected.cpu();
                require(a.data_ptr() && b.data_ptr() && a.nbytes() == b.nbytes() &&
                            !std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()),
                        "DFlash2 alternate codebook storage changed selector logits");
                ++checked;
            }
        }
    std::cout << "DFlash2 " << (staged ? "staged" : "mapped") << " selector exact changing graph cases=" << checked
              << " PASS\n";
}
} // namespace dflash2_test
