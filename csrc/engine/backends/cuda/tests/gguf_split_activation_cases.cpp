#include "gguf_storage_cases.h"
#include "gguf_storage_fixture.h"

namespace gguf_storage_test {

// The full verification window keeps the native Q8 codes and half2 metadata;
// only its two 16-byte code planes differ. In particular, choosing this packet
// must preserve the native fused residual/RMS reduction, not the short-window
// standalone RMS reduction.
int run_quad_split_activation_checks() {
    const Execution execution;
    namespace gg = tyloi::cuda::gguf;
    const auto device = mfq_current_cuda_device();
    const auto stream = mfq_get_current_cuda_stream(device).stream();
    const auto cpu = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    const auto same = [&](const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b) {
        const auto x = a.cpu(), y = b.cpu();
        require(x.data_ptr() && y.data_ptr() && x.nbytes() == y.nbytes() &&
                    !std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()),
                "Full-window split activation changed native arithmetic");
    };
    const auto packets = [&](const tyloi::tensor::DenseTensor& alternate, const tyloi::tensor::DenseTensor& native,
                             int columns, int tokens) {
        const auto a = alternate.cpu(), n = native.cpu();
        const auto* p = static_cast<const uint8_t*>(a.data_ptr());
        const auto* q = static_cast<const uint8_t*>(n.data_ptr());
        for (int i = 0; i < tokens * columns / 32; ++i) {
            require(!std::memcmp(p + tokens * columns + i * 4, q + i * 36, 4), "Split Q8 scale/sum differs");
            for (int lane = 0; lane < 32; ++lane)
                require(p[(lane / 16) * (tokens * columns / 2) + i * 16 + lane % 16] == q[i * 36 + 4 + lane],
                        "Split Q8 coordinates differ");
        }
    };
    int cases = 0;
    for (int tokens : {5, 6, 7, 8})
        for (int columns : {256, 4096, 5120, 17408})
            for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
                auto host = tyloi::cuda::empty({tokens, columns}, cpu);
                for (int64_t i = 0; i < host.numel(); ++i) {
                    unsigned v = unsigned(i) + 174139u;
                    v = (v ^ (v >> 16)) * 0x45d9f3bu;
                    v = (v ^ (v >> 16)) * 0x45d9f3bu;
                    v ^= v >> 16;
                    host.data_ptr<float>()[i] = float(int(v & 65535) - 32768) / 8192.f * ((v & 31) == 0 ? 128.f : 1.f);
                }
                auto x = host.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, device), dtype);
                auto native = tyloi::cuda::empty({int64_t(tokens * gg::q8_row_bytes(columns))},
                                                 x.options().dtype(tyloi::tensor::kUInt8));
                auto reference = tyloi::cuda::empty_like(native);
                auto alternate =
                    tyloi::cuda::empty({int64_t(gg::interleaved_activation_bytes(tokens, columns))}, native.options());
                if (dtype == tyloi::tensor::kFloat16)
                    gg::quantize_input_f16(x.data_ptr(), tokens, columns, reference.data_ptr(), stream);
                else
                    gg::quantize_input(x.data_ptr<float>(), tokens, columns, reference.data_ptr(), stream);
                gg::quantize_input_interleaved(x.data_ptr(), dtype == tyloi::tensor::kFloat16, tokens, columns,
                                               alternate.data_ptr(), native.data_ptr(), stream);
                same(native, reference);
                packets(alternate, reference, columns, tokens);
                ++cases;

                auto residual = x.to(tyloi::tensor::kFloat16),
                     norm = tyloi::cuda::ones({columns}, x.options().dtype(tyloi::tensor::kFloat32));
                auto sum = tyloi::cuda::empty_like(residual), old_sum = tyloi::cuda::empty_like(residual);
                auto normalized = tyloi::cuda::empty_like(residual), old_normalized = tyloi::cuda::empty_like(residual);
                gg::quantize_acc_rms_input(residual.data_ptr(), x.data_ptr(), dtype == tyloi::tensor::kFloat32,
                                           norm.data_ptr<float>(), tokens, columns, 1e-6f, .01f, old_sum.data_ptr(),
                                           old_normalized.data_ptr(), reference.data_ptr(), stream);
                gg::quantize_acc_rms_input_interleaved(residual.data_ptr(), x.data_ptr(),
                                                       dtype == tyloi::tensor::kFloat32, norm.data_ptr<float>(), tokens,
                                                       columns, 1e-6f, .01f, sum.data_ptr(), normalized.data_ptr(),
                                                       alternate.data_ptr(), native.data_ptr(), stream);
                same(sum, old_sum);
                same(normalized, old_normalized);
                same(native, reference);
                packets(alternate, reference, columns, tokens);
                ++cases;
            }
    for (auto type :
         {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_Q2_K})
        for (int tokens : {5, 6, 7, 8})
            for (int rows : {4, 12, 20})
                for (int columns : {256, 5120}) {
                    Source source;
                    source.add("w", {rows, columns}, type);
                    auto canonical = load_canonical(source, "w", device), weight = load_quad(source, "w", device);
                    require(gg::position_major_q8(weight, tokens) && !gg::position_major_q8(canonical, tokens),
                            "Split activation selection must follow the actual compute layout");
                    auto x = tyloi::cuda::ones({tokens, columns},
                                               cpu.device(tyloi::tensor::Device(tyloi::tensor::kCUDA, device)));
                    const auto prepared = gg::prepare_input({weight, canonical}, x);
                    require(prepared.native.defined() && prepared.interleaved.defined(),
                            "Mixed full-window projections need both packets from one producer");
                    packets(prepared.interleaved, prepared.native, columns, tokens);
                    same(gg::project_input(prepared, {weight}).front(),
                         gg::project_q8(weight, prepared.native, tokens, tyloi::tensor::kFloat32, false));
                    ++cases;
                }
    return cases;
}
} // namespace gguf_storage_test
