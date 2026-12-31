#include "gguf_storage_cases.h"
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/executor/residency/prepare/load.h"
#include <iostream>

namespace gguf_storage_test {

void run_quad_compute_storage() {
    progress("allocation_ledger");
    const Execution execution;
    namespace gg = tyloi::cuda::gguf;
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const ggml_type formats[] = {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                                 GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_Q2_K};
    const auto cpu = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    {
        tyloi::weights::AllocationScope::Log allocations;
        const tyloi::weights::AllocationScope track(allocations);
        Source source;
        source.add("w", {16, 4096}, GGML_TYPE_IQ2_XXS);
        auto weight = load_quad(source, "w", mfq_current_cuda_device());
        const auto bytes = weight.packed.nbytes();
        const auto check_resident = [&] {
            std::vector<std::shared_ptr<tyloi::tensor::TensorStorage>> live;
            for (const auto& weak : allocations)
                if (auto storage = weak.lock(); storage && storage->device.is_cuda())
                    live.push_back(std::move(storage));
            require(allocations.size() >= 2 && allocations.front().lock() == weight.packed.storage() &&
                        live.size() == 1 && tyloi::tensor::backing_bytes(live) == bytes &&
                        live.front() == weight.packed.storage(),
                    "GGUF in-place Loader retained a second resident weight image or omitted its allocation");
        };
        require(weight.quad_storage_rows == 16, "GGUF Loader did not prepare its compute layout");
        check_resident();
        const auto address = weight.packed.data_ptr();
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto same = std::dynamic_pointer_cast<tyloi::encoding::GgmlQuantizedTensor>(
                weight.relocated(weight.packed.device()));
            require(same && same->packed.data_ptr() == address && same->packed.nbytes() == bytes &&
                        same->quad_storage_rows == weight.quad_storage_rows,
                    "GGUF same-device preparation changed the in-place image");
            check_resident();
        }
    }
    const auto close = [](const tyloi::tensor::DenseTensor& actual, const tyloi::tensor::DenseTensor& reference,
                          bool exact) {
        auto a = actual.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
        auto b = reference.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
        require(a.sizes() == b.sizes(), "GGUF compute-layout result shape changed");
        for (int64_t i = 0; i < a.numel(); ++i) {
            const auto x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
            if (!std::isfinite(x) || std::abs(x - y) > (exact ? 0.f : 1.e-5f + 2.e-3f * std::abs(y)))
                std::cerr << "GGUF compute-layout mismatch index=" << i << " actual=" << x << " reference=" << y
                          << " abs_error=" << std::abs(x - y) << " exact=" << exact << '\n';
            require(std::isfinite(x) && std::abs(x - y) <= (exact ? 0.f : 1.e-5f + 2.e-3f * std::abs(y)),
                    "GGUF compute-layout result differs from canonical projection");
        }
    };
    progress("canonical_projections");
    int cases = 0;
    for (auto type : formats)
        for (int columns : {256, 768, 4096, 6144, 16640})
            for (int rows : {4, 7, 16}) {
                if (columns == 256 && rows == 4)
                    std::cerr << "quad_storage_test format=" << ggml_type_name(type) << std::endl;
                Source source;
                source.add("w", {rows, columns}, type);
                const auto native = load_canonical(source, "w", mfq_current_cuda_device());
                auto weight = load_quad(source, "w", mfq_current_cuda_device());
                const auto address = weight.packed.data_ptr();
                const auto bytes = weight.packed.nbytes();
                for (int repeat = 0; repeat < 2; ++repeat) {
                    const auto same = std::dynamic_pointer_cast<tyloi::encoding::GgmlQuantizedTensor>(
                        weight.relocated(weight.packed.device()));
                    require(same && same->packed.data_ptr() == address && same->quad_storage_rows == rows,
                            "GGUF prepared storage was copied or prepared twice");
                }
                require(weight.quad_storage_rows == rows && weight.packed.data_ptr() == address &&
                            weight.packed.nbytes() == bytes,
                        "GGUF in-place conversion changed its allocation or byte count");
                const auto original = native.packed.cpu(), restored = gg::canonical_packed(weight).cpu();
                require(std::memcmp(original.data_ptr(), restored.data_ptr(), bytes) == 0,
                        "GGUF compute storage did not restore the original encoded bytes");
                close(gg::dequantize(weight), gg::dequantize(native), true);
                const auto ids = tyloi::cuda::tensor(std::vector<int64_t>{rows - 1, 0, -1, rows, rows / 2,
                                                                          std::numeric_limits<int64_t>::min(),
                                                                          std::numeric_limits<int64_t>::max()},
                                                     cpu.dtype(tyloi::tensor::kInt64));
                close(gg::embedding(weight, ids), gg::embedding(native, ids), true);
                for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
                    for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 64}) {
                        if ((tokens == 5 || tokens == 7) && (columns != 768 || rows != 16))
                            continue;
                        auto host = tyloi::cuda::empty({tokens, columns}, cpu);
                        for (int64_t i = 0; i < host.numel(); ++i)
                            host.data_ptr<float>()[i] = .13f * std::sin(float(i) * .173f);
                        auto x = host.to(tyloi::tensor::kCUDA, dtype);
                        // Q2_K joins subscale sums in integer arithmetic before FP32
                        // scaling, as its M=1 kernel does; the final rounding tree differs.
                        const bool same_tree =
                            tokens != 1 && !(type == GGML_TYPE_Q2_K && tokens <= 8 && complete_quad_rows(weight));
                        close(gg::project(weight, x), gg::project(native, x), same_tree);
                        if (rows == 16 && (tokens == 1 || (tokens <= 8 && columns == 768))) {
                            tyloi::tensor::DenseTensor output;
                            tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
                            capture_window(graph, [&] { output = gg::project(weight, x); }, [&] { output = {}; });
                            for (int step = 0; step < 3; ++step) {
                                x.copy_(x * .91f);
                                graph.run();
                                close(output, gg::project(weight, x), true);
                            }
                        }
                        ++cases;
                    }
            }
    // Join odd-sized matrices, then use both the joined image and unaligned
    // component views. They must retain one allocation and their own rows.
    progress("joined_views");
    for (auto type : formats) {
        Source source;
        source.add("a", {7, 768}, type);
        source.add("b", {9, 768}, type);
        auto a = load_canonical(source, "a", 0), b = load_canonical(source, "b", 0);
        auto x = tyloi::cuda::ones({3, 768}, cpu.device(tyloi::tensor::kCUDA));
        auto expected = tyloi::cuda::cat({gg::project(a, x), gg::project(b, x)}, -1);
        source.join("joined", "a", "b", type);
        const auto joined = load_quad(source, "joined", mfq_current_cuda_device());
        a = joined;
        a.out = 7;
        a.quad_row_begin = 0;
        b = joined;
        b.out = 9;
        b.quad_row_begin = 7;
        require(a.packed.data_ptr() == joined.packed.data_ptr() && b.packed.data_ptr() == joined.packed.data_ptr() &&
                    a.quad_row_begin == 0 && b.quad_row_begin == 7 && joined.packed.nbytes() == 16 * a.row_bytes,
                "GGUF combined compute-layout views do not share one exact-size allocation");
        close(gg::project(joined, x), expected, type != GGML_TYPE_Q2_K);
        close(tyloi::cuda::cat({gg::project(a, x), gg::project(b, x)}, -1), expected, true);
        ++cases;
    }
    progress("mixed_quad_groups");
    for (auto first : formats)
        for (auto second : formats) {
            Source source;
            source.add("a", {16, 4096}, first);
            source.add("b", {8, 4096}, second);
            auto a = load_canonical(source, "a", 0), b = load_canonical(source, "b", 0);
            auto x = tyloi::cuda::ones({1, 4096}, cpu.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat16));
            auto multi = tyloi::cuda::ones({3, 4096}, x.options());
            auto expected = gg::project_group({a, b}, x), expected_multi = gg::project_group({a, b}, multi);
            a = load_quad(source, "a", 0);
            b = load_quad(source, "b", 0);
            auto actual = gg::project_group({a, b}, x);
            close(actual[0], expected[0], false);
            close(actual[1], expected[1], false);
            ++cases;
            auto actual_multi = gg::project_group({a, b}, multi);
            close(actual_multi[0], expected_multi[0], first != GGML_TYPE_Q2_K);
            close(actual_multi[1], expected_multi[1], second != GGML_TYPE_Q2_K);
            ++cases;
        }
    progress("native_quad_groups");
    for (auto native_type :
         {GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_0}) {
        Source source;
        source.add("q", {24, 4096}, native_type);
        source.add("k", {8, 4096}, GGML_TYPE_IQ1_M);
        source.add("v", {8, 4096}, GGML_TYPE_Q4_K);
        auto q = load_canonical(source, "q", 0), k = load_canonical(source, "k", 0), v = load_canonical(source, "v", 0);
        auto x = tyloi::cuda::ones({1, 4096}, cpu.device(tyloi::tensor::kCUDA));
        auto expected = gg::project_group({q, k, v}, x);
        k = load_quad(source, "k", 0);
        auto actual = gg::project_group({q, k, v}, x);
        for (size_t i = 0; i < actual.size(); ++i)
            close(actual[i], expected[i], false);
        ++cases;
    }
    // An odd or tiny Q2 row view remains canonical beside an encoded peer.
    // Exercise both orders, activation layouts and three reduction lengths.
    progress("odd_q2_views");
    for (auto peer : {GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS})
        for (int columns : {256, 4096, 6144})
            for (int rows : {1, 3, 7, 9})
                for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
                    Source source;
                    source.add("a", {rows, columns}, GGML_TYPE_Q2_K);
                    source.add("b", {16, columns}, peer);
                    auto a = load_canonical(source, "a", 0), b = load_canonical(source, "b", 0);
                    auto host = tyloi::cuda::empty({1, columns}, cpu);
                    for (int i = 0; i < columns; ++i)
                        host.data_ptr<float>()[i] = .13f * std::sin(float(i) * .173f);
                    auto x = host.to(tyloi::tensor::kCUDA, dtype);
                    auto expected = gg::project_group({a, b}, x), reverse = gg::project_group({b, a}, x);
                    b = load_quad(source, "b", 0);
                    auto actual = gg::project_group({a, b}, x), actual_reverse = gg::project_group({b, a}, x);
                    close(actual[0], expected[0], false);
                    close(actual[1], expected[1], false);
                    close(actual_reverse[0], reverse[0], false);
                    close(actual_reverse[1], reverse[1], false);
                    cases += 2;
                }
    // Real bounded readers retain the original file stride for row/column
    // slices. Both full quads and odd row tails enter the public Projector.
    progress("sliced_readers");
    const auto projector = tyloi::cuda::Executor::current().projector(tyloi::cuda::Executor::current_ffn());
    for (auto type : formats)
        for (int begin : {0, 1, 6})
            for (int rows : {1, 7, 8})
                for (int first : {0, 256}) {
                    Source source;
                    source.add("slice", {17, 768}, type);
                    const auto original = load_canonical(source, "slice", mfq_current_cuda_device());
                    const auto stride = original.row_bytes;
                    const auto offset = tyloi::encoding::ggml::row_bytes(type, 256) * (first / 256);
                    const auto bytes = tyloi::encoding::ggml::row_bytes(type, 768 - first);
                    source.reads->clear();
                    const auto weight = tyloi::weights::load_gguf(source, "slice", original.packed.device(), begin,
                                                                  begin + rows, first, 768);
                    require(source.reads->size() == std::size_t(first ? rows : 1),
                            "sliced GGUF Loader read an entire source tensor");
                    for (std::size_t row = 0; row < source.reads->size(); ++row) {
                        const auto& read = source.reads->at(row);
                        require(read.name == "slice" && read.offset == std::uint64_t(begin + row) * stride + offset &&
                                    read.bytes == std::size_t(first ? bytes : bytes * rows),
                                "sliced GGUF reader lost its row/column bounds");
                    }
                    auto native = original;
                    native.out = rows;
                    native.neuron_len = 768 - first;
                    native.row_bytes = bytes;
                    native.packed = original.packed.reshape({17, std::int64_t(stride)})
                                        .narrow(0, begin, rows)
                                        .narrow(1, offset, bytes)
                                        .contiguous()
                                        .reshape({std::int64_t(rows * bytes)});
                    require(weight.quad_storage_rows == (rows >= 4 ? rows : 0) &&
                                weight.packed.nbytes() == rows * bytes,
                            "sliced GGUF Loader expanded its physical image or lost its compute layout");
                    const tyloi::tensor::Tensor encoded =
                        std::make_shared<tyloi::encoding::GgmlQuantizedTensor>(weight);
                    for (int tokens : {1, 3, 64})
                        for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
                            auto host = tyloi::cuda::empty({tokens, 768 - first}, cpu);
                            for (int64_t i = 0; i < host.numel(); ++i)
                                host.data_ptr<float>()[i] = .13f * std::sin(float(i) * .173f);
                            auto x = host.to(weight.packed.device(), dtype);
                            const bool same_tree =
                                tokens != 1 && !(type == GGML_TYPE_Q2_K && tokens <= 8 && complete_quad_rows(weight));
                            close(projector.run(encoded, x), gg::project(native, x), same_tree);
                            if (begin == 1 && rows == 8 && first == 256 && tokens == 3) {
                                tyloi::tensor::DenseTensor output;
                                tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
                                capture_window(
                                    graph, [&] { output = projector.run(encoded, x); }, [&] { output = {}; });
                                for (float scale : {0.f, -.3f, 1.2f}) {
                                    x.copy_(host.to(x.device(), dtype) * scale);
                                    graph.run();
                                    close(output, projector.run(encoded, x), true);
                                    close(output, gg::project(native, x), same_tree);
                                }
                            }
                            ++cases;
                        }
                }
    // Neuron corrections use logical output rows and the original activation,
    // independently of the compressed base's physical storage layout.
    progress("row_corrections");
    for (auto type : formats)
        for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
            for (int tokens : {1, 2, 3, 4, 6, 8})
                for (bool rotated : {false, true}) {
                    Source source;
                    source.add("w", {16, 768}, type);
                    const auto native = load_canonical(source, "w", mfq_current_cuda_device());
                    auto weight = load_quad(source, "w", mfq_current_cuda_device());
                    auto host = tyloi::cuda::empty({tokens, 768}, cpu);
                    for (int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = .13f * std::sin(float(i) * .173f);
                    auto x = host.to(tyloi::tensor::kCUDA, dtype);
                    const auto row_correction = correction(16, 768, x.device());
                    if (rotated) {
                        tyloi::encoding::GgmlInputRotation rotation;
                        rotation.block = 32;
                        rotation.signs_cpu.resize(768);
                        for (int column = 0; column < 768; ++column)
                            rotation.signs_cpu[column] = column % 3 ? 1 : -1;
                        rotation.signs_device =
                            tyloi::cuda::tensor(rotation.signs_cpu, cpu.dtype(tyloi::tensor::kInt8)).to(x.device());
                        weight.rotation = std::move(rotation);
                    }
                    // Explicitly apply one correction to the canonical base. Public single
                    // and grouped projection rotate only the base input; the correction
                    // consumes the original input and is applied exactly once.
                    const auto reference = [&] {
                        auto base_input = weight.rotation ? gg::apply_rotation(*weight.rotation, x) : x;
                        return gg::add_correction(row_correction, x, gg::project(native, base_input));
                    };
                    const auto expected = reference();
                    weight.correction = row_correction;
                    const bool same_tree = tokens != 1 && !(type == GGML_TYPE_Q2_K && tokens <= 8);
                    close(gg::project(weight, x), expected, same_tree);
                    require(weight.quad_storage_rows == 16, "GGUF row correction discarded the prepared base layout");
                    auto grouped = gg::project_group({weight}, x);
                    close(grouped.at(0), expected, same_tree);
                    // Isolate the correction from a potentially large base so a missing or
                    // repeated application cannot hide inside the existing M1 allowance.
                    auto zero = weight;
                    zero.packed = tyloi::cuda::zeros_like(weight.packed);
                    const auto one =
                        gg::add_correction(row_correction, x, tyloi::cuda::zeros({tokens, 16}, x.options()));
                    require(one.abs().sum().item<float>() > 0.f,
                            "row correction fixture did not exercise an active correction");
                    close(gg::project(zero, x), one, true);
                    close(gg::project_group({zero}, x).at(0), one, true);
                    if (tokens == 1 || tokens == 3) {
                        tyloi::tensor::DenseTensor output, group_output, zero_output, zero_group_output;
                        tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
                        capture_window(
                            graph,
                            [&] {
                                output = gg::project(weight, x);
                                group_output = gg::project_group({weight}, x).at(0);
                                zero_output = gg::project(zero, x);
                                zero_group_output = gg::project_group({zero}, x).at(0);
                            },
                            [&] {
                                output = {};
                                group_output = {};
                                zero_output = {};
                                zero_group_output = {};
                            });
                        for (float scale : {0.f, -.3f, 1.2f}) {
                            x.copy_(host.to(x.device(), dtype) * scale);
                            graph.run();
                            const auto expected = reference();
                            const auto once =
                                gg::add_correction(row_correction, x, tyloi::cuda::zeros({tokens, 16}, x.options()));
                            close(output, expected, same_tree);
                            close(group_output, expected, same_tree);
                            close(zero_output, once, true);
                            close(zero_group_output, once, true);
                        }
                    }
                    ++cases;
                }
    progress("split_activation");
    cases += run_quad_split_activation_checks();
    std::cout
        << "GGUF exact-size in-place storage, projections, prefill, views, neuron corrections and changing graphs: "
        << cases << " cases PASS\n";
}
} // namespace gguf_storage_test
