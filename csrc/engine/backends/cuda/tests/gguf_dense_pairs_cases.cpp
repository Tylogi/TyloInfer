#include "gguf_dense_pairs_cases.h"

#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/executor/residency/prepare/load.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/kernels/projection/gguf/input.h"
#include <iostream>
#include <cmath>
#include <cstring>

namespace gguf_dense_pairs_test {
using gguf_storage_test::load_canonical;
using gguf_storage_test::require;
using gguf_storage_test::Source;

struct CapturedPair {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    ~CapturedPair() {
        if (executable)
            (void)cudaGraphExecDestroy(executable);
        if (graph)
            (void)cudaGraphDestroy(graph);
    }
};

// These numerical kernels take canonical rows. Keep both odd-row matrices in
// one allocation, including the second view's unaligned row boundary.
void shared_rows(tyloi::encoding::GgmlQuantizedTensor& a, tyloi::encoding::GgmlQuantizedTensor& b) {
    const auto joined = tyloi::cuda::cat({a.packed, b.packed}, 0);
    const auto split = std::int64_t(a.out * a.row_bytes);
    a.packed = joined.narrow(0, 0, split);
    b.packed = joined.narrow(0, split, std::int64_t(b.out * b.row_bytes));
    require(a.packed.storage() == b.packed.storage() && b.packed.byte_offset() == a.packed.byte_offset() + split &&
                !a.quad_storage_rows && !b.quad_storage_rows,
            "dense-pair fixture lost canonical shared row storage");
}

// Independent FP64 accumulation uses CPU canonical weights and the actual
// Q8 packet. Preserve partial output tiles and the wide-K reduction boundary.
void run_m1_affine_k() {
    const gguf_storage_test::Execution execution;
    namespace gg = tyloi::cuda::gguf;
    int cases = 0;
    int device = 0, processors = 0, resident_threads = 0;
    require(cudaGetDevice(&device) == cudaSuccess &&
                cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
                cudaDeviceGetAttribute(&resident_threads, cudaDevAttrMaxThreadsPerMultiProcessor, device) ==
                    cudaSuccess,
            "M=1 test could not query resident-row capacity");
    for (auto format : {GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS})
        for (int columns : {256, 768, 2560, 4096, 6144, 16640})
            for (int row_case : {0, 1, 2, 3}) {
                // The extra case exceeds the device's possible resident-row grid.
                // It covers standalone IQ4 cooperation when occupancy is already full.
                if (row_case == 3 && (format != GGML_TYPE_IQ4_XS || columns != 4096))
                    continue;
                const int rows = row_case == 0   ? 1
                                 : row_case == 1 ? 7
                                 : row_case == 2 ? 9
                                                 : processors * (resident_threads / 128) * 8 + 1;
                try {
                    Source source;
                    source.add("w", {rows, columns}, format);
                    auto weight = load_canonical(source, "w", mfq_current_cuda_device());
                    const auto canonical = gg::dequantize(tyloi::weights::load_gguf(
                                                              source, "w", tyloi::tensor::Device(tyloi::tensor::kCPU)))
                                               .contiguous();
                    auto host = ::tyloi::cuda::empty(
                        {1, columns},
                        tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
                    for (int i = 0; i < columns; ++i)
                        host.data_ptr<float>()[i] = .13f * std::sin(float(i) * .173f);
                    auto x = host.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device())),
                         q = ::tyloi::cuda::empty({int64_t(gg::q8_row_bytes(columns))},
                                                  x.options().dtype(tyloi::tensor::kUInt8));
                    gg::quantize_input(x.data_ptr<float>(), 1, columns, q.data_ptr(), mfq_current_cuda_stream());
                    const auto packed = q.cpu();
                    const auto* activation = static_cast<const block_q8_1*>(packed.data_ptr());
                    auto guarded = ::tyloi::cuda::full({rows + 2}, -12345.f, x.options()),
                         output = guarded.narrow(0, 1, rows);
                    gg::matvec_q8(format, weight.packed.data_ptr(), weight.row_bytes, rows, columns, q.data_ptr(), 1,
                                  output.data_ptr<float>(), mfq_current_cuda_stream());
                    const auto actual = guarded.cpu();
                    require(actual.data_ptr<float>()[0] == -12345.f && actual.data_ptr<float>()[rows + 1] == -12345.f,
                            "M=1 affine K projection overwrote its output boundary");
                    for (int r = 0; r < rows; ++r) {
                        double reference = 0, magnitude = 0;
                        for (int k = 0; k < columns; ++k) {
                            float scale;
                            ggml_fp16_to_fp32_row(&activation[k / 32].d, &scale, 1);
                            const double term = double(canonical.data_ptr<float>()[r * columns + k]) * scale *
                                                activation[k / 32].qs[k % 32];
                            reference += term;
                            magnitude += std::abs(term);
                        }
                        const double value = actual.data_ptr<float>()[r + 1];
                        require(std::isfinite(value) && std::abs(value - reference) <= 2.e-6 * magnitude + 1.e-7,
                                "M=1 affine K projection disagrees with canonical GGUF and Q8 activations");
                    }
                    ++cases;
                } catch (const std::exception& error) {
                    throw std::runtime_error("M=1 format=" + std::to_string(int(format)) +
                                             " K=" + std::to_string(columns) + " rows=" + std::to_string(rows) + ": " +
                                             error.what());
                }
            }
    std::cout << "M=1 affine K/IQ4_XS, canonical CPU reference and output boundaries: " << cases << " cases PASS\n";
}
void run_aligned_m1() {
    const gguf_storage_test::Execution execution;
    namespace gg = tyloi::cuda::gguf;
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    int packets = 0, pairs = 0;
    const auto equal_packet = [&](const tyloi::tensor::DenseTensor& native, const tyloi::tensor::DenseTensor& aligned,
                                  int width) {
        auto n = native.cpu(), a = aligned.cpu();
        const auto* blocks = static_cast<const block_q8_1*>(n.data_ptr());
        const auto* bytes = a.data_ptr<uint8_t>();
        for (int i = 0; i < width; ++i)
            require(blocks[i / 32].qs[i % 32] == reinterpret_cast<const int8_t*>(bytes)[i],
                    "Aligned M=1 changed Q8 coordinates");
        for (int b = 0; b < width / 32; ++b)
            require(std::memcmp(&blocks[b].ds, bytes + width + 4 * b, 4) == 0,
                    "Aligned M=1 changed half-rounded scale/sum");
        ++packets;
    };
    const auto equal_tensor = [](const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b, int width,
                                 const std::string& stage) {
        const auto x = a.cpu(), y = b.cpu();
        if (x.nbytes() == y.nbytes() && !std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()))
            return;
        const auto* p = static_cast<const unsigned char*>(x.data_ptr());
        const auto* q = static_cast<const unsigned char*>(y.data_ptr());
        std::size_t at = 0;
        while (at < std::min(x.nbytes(), y.nbytes()) && p[at] == q[at])
            ++at;
        throw std::runtime_error("Aligned M=1 " + stage + " differs at byte " + std::to_string(at) +
                                 " K=" + std::to_string(width) + " dtype=" + std::to_string(int(a.scalar_type())));
    };
    for (int width : {256, 768, 4096, 16640})
        for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
            auto h = ::tyloi::cuda::empty(
                {1, width}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
            for (int j = 0; j < width; ++j)
                h.data_ptr<float>()[j] = .13f * std::sin(float(j) * .173f);
            auto x = h.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()), dtype);
            tyloi::tensor::DenseTensor gate;
            // Populate gates on CPU; avoid relying on scalar CPU tensor kernels.
            auto gate_host = h.clone();
            for (int j = 0; j < width; ++j)
                gate_host.data_ptr<float>()[j] = .3f * std::cos(float(j) * .217f);
            gate = gate_host.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()), dtype);
            auto n = ::tyloi::cuda::empty({int64_t(gg::q8_row_bytes(width))}, x.options().dtype(tyloi::tensor::kUInt8)),
                 a = ::tyloi::cuda::empty_like(n);
            if (dtype == tyloi::tensor::kFloat16)
                gg::quantize_input_f16(x.data_ptr(), 1, width, n.data_ptr(), stream);
            else
                gg::quantize_input(x.data_ptr<float>(), 1, width, n.data_ptr(), stream);
            gg::quantize_input_m1_aligned(x.data_ptr(), dtype == tyloi::tensor::kFloat16, width, a.data_ptr(), stream);
            equal_packet(n, a, width);
            for (bool silu : {false, true}) {
                gg::quantize_gated_input(x.data_ptr(), gate.data_ptr(), dtype == tyloi::tensor::kFloat16, 1, width,
                                         silu, n.data_ptr(), stream);
                gg::quantize_gated_input_m1_aligned(x.data_ptr(), gate.data_ptr(), dtype == tyloi::tensor::kFloat16, 1,
                                                    width, silu, a.data_ptr(), stream);
                equal_packet(n, a, width);
            }
            auto weight = ::tyloi::cuda::ones({width}, x.options().dtype(tyloi::tensor::kFloat32)),
                 yn = ::tyloi::cuda::empty({1, width}, weight.options()), ya = ::tyloi::cuda::empty_like(yn);
            gg::quantize_rms_input(x.data_ptr(), dtype == tyloi::tensor::kFloat16, weight.data_ptr<float>(), 1, width,
                                   1.e-6f, .25f, yn.data_ptr<float>(), n.data_ptr(), stream);
            gg::quantize_rms_input_m1_aligned(x.data_ptr(), dtype == tyloi::tensor::kFloat16, weight.data_ptr<float>(),
                                              1, width, 1.e-6f, .25f, ya.data_ptr<float>(), a.data_ptr(), stream);
            equal_packet(n, a, width);
            equal_tensor(yn, ya, width, "RMS");
            auto residual = x.to(tyloi::tensor::kFloat16), sn = ::tyloi::cuda::empty_like(residual),
                 sa = ::tyloi::cuda::empty_like(residual), rn = ::tyloi::cuda::empty_like(residual),
                 ra = ::tyloi::cuda::empty_like(residual);
            gg::quantize_acc_rms_input(residual.data_ptr(), gate.data_ptr(), dtype == tyloi::tensor::kFloat32,
                                       weight.data_ptr<float>(), 1, width, 1.e-6f, .25f, sn.data_ptr(), rn.data_ptr(),
                                       n.data_ptr(), stream);
            gg::quantize_acc_rms_input_m1_aligned(residual.data_ptr(), gate.data_ptr(),
                                                  dtype == tyloi::tensor::kFloat32, weight.data_ptr<float>(), 1, width,
                                                  1.e-6f, .25f, sa.data_ptr(), ra.data_ptr(), a.data_ptr(), stream);
            equal_packet(n, a, width);
            equal_tensor(sn, sa, width, "sum");
            equal_tensor(rn, ra, width, "residual");
        }
    const ggml_type formats[] = {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                                 GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_Q2_K,
                                 GGML_TYPE_Q4_K,  GGML_TYPE_Q5_K,    GGML_TYPE_Q6_K,    GGML_TYPE_IQ4_XS};
    for (int width : {768, 1536, 2560, 4096, 6144, 16640}) {
        Source source;
        std::vector<tyloi::encoding::GgmlQuantizedTensor> wa, wb;
        for (auto format : formats) {
            const auto name = std::to_string(int(format));
            source.add("a" + name, {7, width}, format);
            source.add("b" + name, {9, width}, format);
            wa.push_back(load_canonical(source, "a" + name, mfq_current_cuda_device()));
            wb.push_back(load_canonical(source, "b" + name, mfq_current_cuda_device()));
            shared_rows(wa.back(), wb.back());
        }
        for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
            auto h = ::tyloi::cuda::empty(
                {1, width}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
            for (int j = 0; j < width; ++j)
                h.data_ptr<float>()[j] = .13f * std::sin(float(j) * .173f);
            auto x = h.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()), dtype),
                 n = ::tyloi::cuda::empty({int64_t(gg::q8_row_bytes(width))}, x.options().dtype(tyloi::tensor::kUInt8)),
                 a = ::tyloi::cuda::empty_like(n);
            if (dtype == tyloi::tensor::kFloat16)
                gg::quantize_input_f16(x.data_ptr(), 1, width, n.data_ptr(), stream);
            else
                gg::quantize_input(x.data_ptr<float>(), 1, width, n.data_ptr(), stream);
            gg::quantize_input_m1_aligned(x.data_ptr(), dtype == tyloi::tensor::kFloat16, width, a.data_ptr(), stream);
            std::vector<tyloi::tensor::DenseTensor> ea, eb;
            const auto reference = [&](const tyloi::encoding::GgmlQuantizedTensor& w) {
                auto y = ::tyloi::cuda::empty({w.out}, x.options());
                if (dtype == tyloi::tensor::kFloat16)
                    gg::matvec_q8_f16(w.type, w.packed.data_ptr(), w.row_bytes, w.out, width, n.data_ptr(), 1,
                                      y.data_ptr(), stream);
                else
                    gg::matvec_q8(w.type, w.packed.data_ptr(), w.row_bytes, w.out, width, n.data_ptr(), 1,
                                  y.data_ptr<float>(), stream);
                return y.cpu();
            };
            for (const auto& w : wa)
                ea.push_back(reference(w));
            for (const auto& w : wb)
                eb.push_back(reference(w));
            auto guarded_a = ::tyloi::cuda::full({9}, -123., x.options()),
                 guarded_b = ::tyloi::cuda::full({11}, -123., x.options());
            auto ya = guarded_a.narrow(0, 1, 7), yb = guarded_b.narrow(0, 1, 9);
            for (size_t i = 0; i < wa.size(); ++i)
                for (size_t j = 0; j < wb.size(); ++j) {
                    const gg::DenseProjection p[] = {
                        {wa[i].packed.data_ptr(), wa[i].row_bytes, 7, ya.data_ptr(), wa[i].type},
                        {wb[j].packed.data_ptr(), wb[j].row_bytes, 9, yb.data_ptr(), wb[j].type}};
                    ya.fill_(NAN);
                    yb.fill_(NAN);
                    gg::matvec_group_m1_aligned(p, 2, width, a.data_ptr(), dtype == tyloi::tensor::kFloat16, stream);
                    equal_tensor(ya, ea[i], width, "pair A type=" + std::to_string(int(wa[i].type)));
                    equal_tensor(yb, eb[j], width, "pair B type=" + std::to_string(int(wb[j].type)));
                    auto ga = guarded_a.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32),
                         gb = guarded_b.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
                    require(ga.data_ptr<float>()[0] == -123 && ga.data_ptr<float>()[8] == -123 &&
                                gb.data_ptr<float>()[0] == -123 && gb.data_ptr<float>()[10] == -123,
                            "Aligned M=1 overwrote output boundaries");
                    ++pairs;
                }
            // More than one packet, with empty entries between live members.
            std::vector<tyloi::tensor::DenseTensor> extra;
            std::vector<gg::DenseProjection> descriptors;
            for (size_t i = 0; i < wa.size(); ++i) {
                extra.push_back(::tyloi::cuda::empty({7}, x.options()));
                descriptors.push_back(
                    {wa[i].packed.data_ptr(), wa[i].row_bytes, 7, extra.back().data_ptr(), wa[i].type});
                if (i % 3 == 0)
                    descriptors.push_back({nullptr, 0, 0, nullptr, wa[i].type});
            }
            gg::matvec_group_m1_aligned(descriptors.data(), descriptors.size(), width, a.data_ptr(),
                                        dtype == tyloi::tensor::kFloat16, stream);
            for (size_t i = 0; i < extra.size(); ++i)
                equal_tensor(extra[i], ea[i], width, "group type=" + std::to_string(int(wa[i].type)));
        }
    }
    std::cout << "Aligned M=1 native packet bits, fused producers, mixed-format tails and multi-packet groups: "
              << packets << " packets, " << pairs << " pairs PASS\n";
}

void run_dense_format_pairs() {
    const gguf_storage_test::Execution execution;
    namespace gg = tyloi::cuda::gguf;
    const ggml_type formats[] = {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                                 GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_Q2_K,
                                 GGML_TYPE_Q4_K,  GGML_TYPE_Q5_K,    GGML_TYPE_Q6_K,    GGML_TYPE_IQ4_XS};
    int cases = 0;
    for (int width : {768, 2560, 4096, 6144, 16640}) {
        Source source;
        std::vector<tyloi::encoding::GgmlQuantizedTensor> first, second;
        for (auto type : formats) {
            const auto name = std::to_string(int(type));
            source.add("a" + name, {7, width}, type);
            source.add("b" + name, {9, width}, type);
            first.push_back(load_canonical(source, "a" + name, mfq_current_cuda_device()));
            second.push_back(load_canonical(source, "b" + name, mfq_current_cuda_device()));
            // This API consumes canonical GGUF rows. Loading/combining may
            // repack low-bit weights; retain shared-allocation tail coverage
            // without passing that internal layout to the canonical reader.
            shared_rows(first.back(), second.back());
        }
        for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
            auto host = ::tyloi::cuda::empty(
                {1, width}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
            for (int i = 0; i < width; ++i)
                host.data_ptr<float>()[i] = std::sin(float(i) * .173f) * .01f;
            auto x = host.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()), dtype),
                 q = ::tyloi::cuda::empty({int64_t(gg::q8_row_bytes(width))}, x.options().dtype(tyloi::tensor::kUInt8));
            if (dtype == tyloi::tensor::kFloat16)
                gg::quantize_input_f16(x.data_ptr(), 1, width, q.data_ptr(), mfq_current_cuda_stream());
            else
                gg::quantize_input(x.data_ptr<float>(), 1, width, q.data_ptr(), mfq_current_cuda_stream());
            std::vector<tyloi::tensor::DenseTensor> expected_first, expected_second;
            for (const auto& w : first)
                expected_first.push_back(gg::project(w, x).to(dtype).cpu());
            for (const auto& w : second)
                expected_second.push_back(gg::project(w, x).to(dtype).cpu());
            auto a = ::tyloi::cuda::empty({1, 7}, x.options()), b = ::tyloi::cuda::empty({1, 9}, x.options());
            for (std::size_t i = 0; i < first.size(); ++i)
                for (std::size_t j = 0; j < second.size(); ++j) {
                    a.fill_(NAN);
                    b.fill_(NAN);
                    const auto& wa = first[i];
                    const auto& wb = second[j];
                    const gg::DenseProjection projections[] = {
                        {wa.packed.data_ptr(), wa.row_bytes, wa.out, a.data_ptr(), wa.type},
                        {wb.packed.data_ptr(), wb.row_bytes, wb.out, b.data_ptr(), wb.type}};
                    gg::matvec_group(projections, 2, width, q.data_ptr(), nullptr, 1, dtype == tyloi::tensor::kFloat16,
                                     mfq_current_cuda_stream());
                    const auto ah = a.cpu(), bh = b.cpu();
                    const auto matches = [&](const tyloi::tensor::DenseTensor& actual,
                                             const tyloi::tensor::DenseTensor& expected) {
                        if (!actual.data_ptr() || !expected.data_ptr() || actual.nbytes() != expected.nbytes())
                            return false;
                        if (std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes()) == 0)
                            return true;
                        // Homogeneous underfilled Q6 groups deliberately use more
                        // K warps. Check their changed FP32 addition tree within
                        // FP32 error / one final FP16 ULP; other pairs stay exact.
                        if (wa.type != GGML_TYPE_Q6_K || wb.type != GGML_TYPE_Q6_K)
                            return false;
                        const auto av = actual.to(tyloi::tensor::kFloat32), ev = expected.to(tyloi::tensor::kFloat32);
                        float scale = 0, error = 0;
                        for (int64_t r = 0; r < av.numel(); ++r) {
                            const float value = av.data_ptr<float>()[r], reference = ev.data_ptr<float>()[r];
                            if (!std::isfinite(value) || !std::isfinite(reference))
                                return false;
                            scale = std::max(scale, std::abs(reference));
                            error = std::max(error, std::abs(value - reference));
                        }
                        return error <= scale * (dtype == tyloi::tensor::kFloat16 ? 1.f / 1024 : 2.e-6f) + 1.e-7f;
                    };
                    require(matches(ah, expected_first[i]) && matches(bh, expected_second[j]),
                            ("GGUF format-pair kernel changed projection bits/boundaries: K=" + std::to_string(width) +
                             " formats=" + std::to_string(int(wa.type)) + "/" + std::to_string(int(wb.type)) +
                             " half=" + std::to_string(dtype == tyloi::tensor::kFloat16))
                                .c_str());
                    ++cases;
                }
        }
    }
    std::cout << "GGUF format pairs, FP16/FP32, short/wide/long K and shared-allocation tails: " << cases
              << " cases PASS (Q6 homogeneous reductions tolerate roundoff)\n";
}

void run_long_dense_pairs() {
    const gguf_storage_test::Execution execution;
    namespace gg = tyloi::cuda::gguf;
    int device = 0, processors = 0, resident_threads = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetDevice(&device));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device));
    TYLOINFER_NATIVE_CUDA_CHECK(
        cudaDeviceGetAttribute(&resident_threads, cudaDevAttrMaxThreadsPerMultiProcessor, device));
    const auto context = tyloi::cuda::default_context(device);
    // Exceed the possible resident grid to exercise the ordinary typed pair,
    // independent of the test device's model or occupancy characteristics.
    const int rows = processors * (resident_threads / 128) * 8 + 1, columns = 4096;
    const ggml_type formats[] = {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                                 GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_Q2_K,
                                 GGML_TYPE_Q4_K,  GGML_TYPE_Q5_K,    GGML_TYPE_Q6_K,    GGML_TYPE_IQ4_XS};
    int cases = 0;
    double peak_relative = 0;
    for (size_t i = 0; i < std::size(formats); ++i) {
        Source source;
        source.add("a", {rows, columns}, formats[i]);
        source.add("b", {rows - 2, columns}, formats[(i + 1) % std::size(formats)]);
        auto a = load_canonical(source, "a", device), b = load_canonical(source, "b", device);
        auto host = ::tyloi::cuda::zeros(
            {columns}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
        auto x = host.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device())),
             q = ::tyloi::cuda::empty({int64_t(gg::q8_row_bytes(columns))}, x.options().dtype(tyloi::tensor::kUInt8)),
             aligned = ::tyloi::cuda::empty_like(q);
        auto ra = ::tyloi::cuda::empty({a.out}, x.options()), rb = ::tyloi::cuda::empty({b.out}, x.options());
        for (auto dtype : {tyloi::tensor::kFloat32, tyloi::tensor::kFloat16}) {
            std::vector<tyloi::tensor::DenseTensor> guarded, output;
            for (int layout = 0; layout < 2; ++layout)
                for (int j = 0; j < 2; ++j) {
                    const auto count = j ? b.out : a.out;
                    guarded.push_back(::tyloi::cuda::full({count + 2}, -123.f, x.options().dtype(dtype)));
                    output.push_back(guarded.back().narrow(0, 1, count));
                }
            const auto stream_owner = mfq_get_current_cuda_stream(device);
            const auto stream = stream_owner.stream();
            CapturedPair graph;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int layout = 0; layout < 2; ++layout) {
                const gg::DenseProjection p[] = {
                    {a.packed.data_ptr(), a.row_bytes, a.out, output[2 * layout].data_ptr(), a.type},
                    {b.packed.data_ptr(), b.row_bytes, b.out, output[2 * layout + 1].data_ptr(), b.type}};
                if (layout)
                    gg::matvec_group_m1_aligned(p, 2, columns, aligned.data_ptr(), dtype == tyloi::tensor::kFloat16,
                                                stream);
                else
                    gg::matvec_group(p, 2, columns, q.data_ptr(), nullptr, 1, dtype == tyloi::tensor::kFloat16, stream);
            }
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamEndCapture(stream, &graph.graph));
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphInstantiate(&graph.executable, graph.graph, 0));

            for (int step = 0; step < 2; ++step) {
                for (int k = 0; k < columns; ++k)
                    host.data_ptr<float>()[k] = .13f * std::sin(float(k) * .173f + step);
                x.copy_(host.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device())));
                gg::quantize_input(x.data_ptr<float>(), 1, columns, q.data_ptr(), stream);
                gg::quantize_input_m1_aligned(x.data_ptr(), false, columns, aligned.data_ptr(), stream);
                gg::matvec_q8(a.type, a.packed.data_ptr(), a.row_bytes, a.out, columns, q.data_ptr(), 1,
                              ra.data_ptr<float>(), stream);
                gg::matvec_q8(b.type, b.packed.data_ptr(), b.row_bytes, b.out, columns, q.data_ptr(), 1,
                              rb.data_ptr<float>(), stream);
                for (auto& value : output)
                    value.fill_(NAN);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphLaunch(graph.executable, stream));
                const tyloi::tensor::DenseTensor refs[] = {ra.to(dtype).to(tyloi::tensor::kFloat32).cpu(),
                                                           rb.to(dtype).to(tyloi::tensor::kFloat32).cpu()};
                for (size_t j = 0; j < output.size(); ++j) {
                    const auto actual = output[j].to(tyloi::tensor::kFloat32).cpu(),
                               guard = guarded[j].to(tyloi::tensor::kFloat32).cpu();
                    require(guard.data_ptr<float>()[0] == -123.f &&
                                guard.data_ptr<float>()[guard.numel() - 1] == -123.f,
                            "Long dense pair overwrote output guards");
                    double error = 0, norm = 0;
                    for (int64_t r = 0; r < actual.numel(); ++r) {
                        const float ref = refs[j % 2].data_ptr<float>()[r], value = actual.data_ptr<float>()[r];
                        require(std::isfinite(value), "Long dense pair produced nonfinite output");
                        const double delta = double(value) - ref;
                        error += delta * delta;
                        norm += double(ref) * ref;
                        if (dtype == tyloi::tensor::kFloat16) {
                            // A reassociated FP32 sum can cross one FP16 rounding
                            // boundary. Permit at most one adjacent FP16 value.
                            const float ulp =
                                std::ldexp(1.f, std::max(-24, ref == 0.f ? -24 : std::ilogb(std::abs(ref)) - 10));
                            require(std::abs(delta) <= ulp, "Long dense pair exceeded one FP16 rounding step");
                        }
                    }
                    if (dtype == tyloi::tensor::kFloat32) {
                        const double relative = std::sqrt(error / std::max(norm, 1.e-30));
                        require(relative <= 2.e-6, "Long dense pair changed projection beyond FP32 reduction error");
                        peak_relative = std::max(peak_relative, relative);
                    }
                    ++cases;
                }
            }
        }
    }
    std::cout << "Long dense pairs, native/aligned Q8, changing Graph inputs, FP32/FP16 and odd-row guards: " << cases
              << " cases max_FP32_relative_L2=" << peak_relative << " PASS\n";
}

} // namespace gguf_dense_pairs_test
