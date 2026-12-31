#include "engine/weights/loader.h"
#include "gguf_runtime_cases.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include <iostream>
#include "gguf_runtime_contract_fixture.h"
#include "gguf_storage_fixture.h"
#include "gguf_dense_pairs_cases.h"
#include "routed_unique_coverage_cases.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/ops/ffn.h"

namespace tyloi::cuda::test::gguf_runtime_contract {
using gguf_storage_test::require;
namespace gg = tyloi::cuda::gguf;

void verify_partial_batch_retry() {
    Source source;
    source.enable_batches();
    source.add("bank", {5, 7, 256});
    Residency owner;
    owner.begin_load();
    owner.configure(0, {}, false, {});
    auto loader =
        tyloi::weights::Loader(source, owner, {}, {.target = tensor::Device(tensor::kCUDA, mfq_current_cuda_device())});
    const auto bank = loader.routed("bank", 0, 5, 7, 256, "gate");
    const auto* images = weights::expert_images(bank, bank.device());
    require(images && images->cache, "partial-batch fixture has no public byte cache");
    images->cache->resize(0);
    const auto x = input(1, 3, false);
    // Nonadjacent experts require distinct source spans. Fail after writing
    // the first span, then require the entire selection to be read again.
    const auto ids = routes(1, 0) * 2;
    const auto project = Executor::current().projector(Executor::current_ffn());
    const auto before = source.batch_calls();
    source.fail_next_batch();
    bool failed = false;
    try {
        (void)project.run(bank, x, ids);
    } catch (const std::runtime_error& error) {
        failed = std::string(error.what()) == "fixture batch read failure";
    }
    require(failed, "public batch reader did not propagate its partial-write failure");
    const auto actual = project.run(bank, x, ids).to(tensor::kCPU, tensor::kFloat32).contiguous();
    require(source.batch_calls() == before + 2, "public cache retained an incompletely read expert batch");
    const auto values = source.decoded("bank"), activation = x.cpu(), selected = ids.cpu();
    for (int slot = 0; slot < 3; ++slot)
        for (int row = 0; row < 7; ++row) {
            const auto expert = selected.data_ptr<std::int64_t>()[slot];
            double expected = 0, magnitude = 0;
            for (int col = 0; col < 256; ++col) {
                const double product = double(values.data_ptr<float>()[(expert * 7 + row) * 256 + col]) *
                                       activation.data_ptr<float>()[col];
                expected += product;
                magnitude += std::abs(product);
            }
            require(std::abs(actual.data_ptr<float>()[slot * 7 + row] - expected) < magnitude * .008 + 1e-6,
                    "retried public expert batch changed its independent projection reference");
        }
}

void verify_projection_subsets() {
    const auto project = Executor::current().projector(Executor::current_ffn());
    for (bool mixed : {false, true}) {
        Source source;
        source.add("q", {7, 256}, mixed ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0);
        source.add("k", {9, 256}, mixed ? GGML_TYPE_Q5_0 : GGML_TYPE_Q8_0);
        source.add("v", {11, 256}, GGML_TYPE_Q8_0);
        source.add("gate", {13, 256}, GGML_TYPE_Q8_0);
        std::vector<tensor::Tensor> weights;
        std::vector<const void*> pointers;
        for (const auto* name : {"q", "k", "v", "gate"}) {
            auto image = std::make_shared<encoding::GgmlQuantizedTensor>(load(source, name));
            pointers.push_back(image->packed.data_ptr());
            weights.emplace_back(std::move(image));
        }
        // The old arbitrary callback returned a row sum. A public dense
        // projection expresses that same operation without a private runner.
        weights.emplace_back(
            cuda::ones({1, 256}, tensor::TensorOptions{}.device(tensor::kCUDA).dtype(tensor::kFloat32)));
        for (std::size_t prefix : {1u, 3u})
            for (int rows : {1, 2, 3, 4, 8, 33}) {
                const auto x = input(rows, 1, false).to(tensor::kFloat16).reshape({1, rows, 256});
                const auto actual = project.run(weights, x, prefix);
                std::vector<tensor::DenseTensor> expected;
                for (const auto& weight : weights)
                    expected.push_back(project.run(weight, x));
                if (prefix == 3)
                    expected = {cuda::cat({expected[0], expected[1], expected[2]}, -1), expected[3], expected[4]};
                require(actual.size() == expected.size(), "public joined Q/K/V changed output boundaries");
                for (std::size_t i = 0; i < actual.size(); ++i)
                    require(actual[i].sizes() == expected[i].sizes() &&
                                (actual[i].to(tensor::kFloat32) - expected[i].to(tensor::kFloat32))
                                        .abs()
                                        .max()
                                        .item<float>() < 1e-6f,
                            "public projection group changed a quantized member or dense auxiliary output");
                for (std::size_t i = 0; i < pointers.size(); ++i)
                    require(weights[i].representation<encoding::GgmlQuantizedTensor>()->packed.data_ptr() ==
                                pointers[i],
                            "public projection group replaced an existing weight image");
            }
    }
    for (int columns : {256, 4096})
        for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS}) {
            Source source;
            source.add("query", {33, columns}, type);
            const auto weight = load(source, "query");
            for (int rows : {2, 3, 4})
                for (auto dtype : {tensor::kFloat16, tensor::kFloat32}) {
                    auto host = cuda::empty({1, rows, columns},
                                            tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32));
                    for (std::int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = std::sin(i * .17f) * .3f;
                    const auto x = host.to(tensor::kCUDA, dtype);
                    const auto batch =
                        gg::project(weight, x).narrow(1, rows - 1, 1).to(tensor::kCPU, tensor::kFloat32).contiguous();
                    const auto tail =
                        gg::project(weight, x.narrow(1, rows - 1, 1)).to(tensor::kCPU, tensor::kFloat32).contiguous();
                    for (std::int64_t i = 0; i < batch.numel(); ++i) {
                        const auto error = std::abs(double(batch.data_ptr<float>()[i]) - tail.data_ptr<float>()[i]);
                        require(std::isfinite(error) && error <= (dtype == tensor::kFloat16 ? .002 : .0001) *
                                                                     (1. + std::abs(batch.data_ptr<float>()[i])),
                                "public query tail exceeds the original scalar/batched rounding allowance");
                    }
                }
        }
}

void verify_shared_canonical_rows() {
    for (const auto type : {
#define TYLOINFER_GGUF_JOIN_FORMAT(name) GGML_TYPE_##name,
             TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_JOIN_FORMAT)
#undef TYLOINFER_GGUF_JOIN_FORMAT
         }) {
        gguf_storage_test::Source source;
        source.add("a", {7, 256}, type);
        source.add("b", {9, 256}, type);
        auto a = gguf_storage_test::load_canonical(source, "a", mfq_current_cuda_device());
        auto b = gguf_storage_test::load_canonical(source, "b", mfq_current_cuda_device());
        const auto x = input(4, 1, false).to(tensor::kFloat16);
        const auto expected = cuda::cat({gg::project(a, x), gg::project(b, x)}, -1);
        const auto original = cuda::cat({a.packed.cpu(), b.packed.cpu()}, 0).contiguous();
        gguf_dense_pairs_test::shared_rows(a, b);
        auto joined = a;
        joined.out = a.out + b.out;
        auto view = a.packed.view_descriptor();
        view.sizes[0] = original.numel();
        joined.packed = a.packed.alias(view, a.packed.byte_offset());
        const auto canonical = gg::canonical_packed(joined).cpu().contiguous();
        require(canonical.nbytes() == original.nbytes() &&
                    !std::memcmp(canonical.data_ptr(), original.data_ptr(), original.nbytes()),
                "shared canonical rows changed compressed bytes at an odd row boundary");
        require((gg::project(joined, x) - expected).abs().max().item<float>() == 0,
                "shared canonical rows changed the original joined projection rounding");
    }
}

void verify_direct_chain() {
    Source source;
    source.add("gate", {3, 256, 256}, GGML_TYPE_Q4_0);
    source.add("up", {3, 256, 256}, GGML_TYPE_Q5_0);
    source.add("down", {3, 256, 256}, GGML_TYPE_Q8_0);
    Layer banks(source);
    std::size_t budget = 0;
    for (const auto& weight : {banks.gate_up[0], banks.gate_up[1], banks.down})
        budget += weights::routed_upload_stride(weights::expert_images(weight, weight.device())->bytes(0));
    banks.cache->resize(budget);
    const auto x = input(2, 1, false);
    auto first = cuda::zeros({2, 1}, x.options().dtype(tensor::kInt64)), second = first.clone();
    const auto scores = cuda::full({2, 1}, .3, x.options());
    const auto forward = [&](const tensor::DenseTensor& value, const tensor::DenseTensor& ids, std::int64_t visit) {
        // These are two ordered visits of the same weights in one window.
        const auto pairs = ::tyloi::ops::routed_activated_pairs(
            banks.gate_up, banks.down, ids, value,
            [&](const tensor::DenseTensor& gate, const tensor::DenseTensor& up) {
                return gguf_combined_contract_detail::activate(gate, up, value.scalar_type(), 0);
            },
            0, static_cast<int>(value.size(0)), visit, 2);
        require(pairs.defined(), "public activated pairs rejected a chained weight visit");
        return moe_weighted_reduce_cuda(pairs, scores);
    };
    tensor::DenseTensor actual;
    DecodeWindow window(mfq_current_cuda_stream());
    gguf_storage_test::capture_window(
        window, [&] { actual = forward(forward(x, first, 0), second, 1); }, [&] { actual = {}; });
    for (int expert : {0, 1, 1, 2, 2}) {
        first.fill_(expert);
        second.fill_(expert);
        window.run();
        const auto expected = forward(forward(x, first, 0), second, 1);
        require((actual - expected).abs().max().item<float>() < 1e-5f,
                "public Graph reused a layer transfer workspace before its consumer completed");
        require(banks.cache->resident_bytes() <= budget, "public chained FFN exceeded its expert budget");
    }
    second.fill_(99);
    bool rejected = false;
    try {
        window.run();
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    require(rejected, "public chained Graph accepted an invalid second-layer expert");
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
}

void verify_uneven_prefill() {
    Source source;
    source.add("gate", {9, 256, 256}, GGML_TYPE_Q4_0);
    source.add("up", {9, 256, 256}, GGML_TYPE_Q5_0);
    source.add("down", {9, 256, 256}, GGML_TYPE_Q8_0);
    Layer banks(source);
    const std::array counts{512, 384, 256, 192, 128, 96, 64, 48, 48};
    const auto tokens = std::accumulate(counts.begin(), counts.end(), 0);
    const auto x = input(tokens, 1, false).to(tensor::kFloat16);
    auto selected = cuda::empty({tokens, 1}, x.options().device(tensor::kCPU).dtype(tensor::kInt64));
    const auto scores = cuda::full({tokens, 1}, .3, x.options().dtype(tensor::kFloat32));
    for (int rotation : {0, 1}) {
        std::int64_t offset = 0;
        for (int expert = 0; expert < 9; ++expert)
            for (int j = 0; j < counts[expert]; ++j)
                selected.data_ptr<std::int64_t>()[offset++] = (expert + rotation) % 9;
        const auto ids = selected.to(x.device());
        check_moe(banks.forward(x, ids, scores), banks, x, ids, scores);
        require(banks.cache->resident_bytes() == 0,
                "zero-budget uneven prefill admitted expert images to persistent GPU storage");
    }
}

void verify_three_image_coverage() {
    routed_coverage_fixture::Fixture fixture(tensor::Device(tensor::kCUDA, mfq_current_cuda_device()), 1, 1, 2, 3);
    for (const int expert : {0, 1, 2, 0, 1, 2, 0}) {
        fixture.verify(expert, true);
        if (routed_coverage_fixture::metric(*fixture.cache, "ssd_expert_read_count") >= 3)
            fixture.covered();
    }
    fixture.covered();
    require(routed_coverage_fixture::metric(*fixture.cache, "ssd_expert_read_count") == 3,
            "three experts fitting across public RAM/GPU storage were reread");
    // Individual backup operations depend on which recoverable image the
    // shared policy retains. The unique-coverage helper separately verifies
    // backup contents, completion and ownership across real eviction paths.
}

void verify_aggregate_edges() {
    verify_partial_batch_retry();
    verify_projection_subsets();
    verify_shared_canonical_rows();
    verify_direct_chain();
    verify_uneven_prefill();
    verify_three_image_coverage();
    std::cout << "public aggregate partial-batch retry/subsets/shared rows/strict two-layer Graph PASS\n";
}
} // namespace tyloi::cuda::test::gguf_runtime_contract
