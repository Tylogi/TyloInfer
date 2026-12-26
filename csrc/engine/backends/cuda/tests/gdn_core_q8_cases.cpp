#include "decode_window_cases.h"

#include "capture_fixture.h"
#include "attention_window_fixture.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/ops/attention/gdn/launch.h"
#include "engine/backends/cuda/native/env.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::cuda::test::decode_gdn_q8 {
using namespace ::tyloi;
using namespace ::tyloi::cuda;
namespace tb = ::tyloi::cuda;
using attention_window::data;

void gdn_core_q8_case() {
    const auto set_tiles = [](const char* value) {
#ifdef _WIN32
        _putenv_s("TYLOINFER_GDN_DECODE_TILES", value ? value : "");
#else
        if (value)
            setenv("TYLOINFER_GDN_DECODE_TILES", value, 1);
        else
            unsetenv("TYLOINFER_GDN_DECODE_TILES");
#endif
    };
    const auto* old_tiles = tyloi::cuda::env_lookup("TYLOINFER_GDN_DECODE_TILES");
    const std::optional<std::string> saved_tiles = old_tiles ? std::optional<std::string>(old_tiles) : std::nullopt;
    struct RestoreTiles {
        const decltype(set_tiles)& set;
        const std::optional<std::string>& saved;
        ~RestoreTiles() { set(saved ? saved->c_str() : nullptr); }
    } restore_tiles{set_tiles, saved_tiles};
    const auto bits = [](const tyloi::DenseTensor& a, const tyloi::DenseTensor& b, const char* label) {
        const auto x = a.cpu().contiguous(), y = b.cpu().contiguous();
        if (x.sizes() != y.sizes() || x.scalar_type() != y.scalar_type() ||
            std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()))
            throw std::runtime_error(label);
    };
    int checked = 0;
    for (const char* tiles : {"1", "2", "4"})
        for (int width : {32, 64, 128})
            for (bool half : {false, true})
                for (bool output_half : {false, true})
                    for (bool transpose : {false, true})
                        for (bool snapshot : {false, true}) {
                            set_tiles(tiles);
                            const int batch = width == 64 ? 2 : 1, nk = 2, nv = 6, channels = (2 * nk + nv) * width;
                            const bool tiled = half, silu = output_half, inplace = *tiles != '1';
                            const auto dtype = half ? tyloi::kFloat16 : tyloi::kFloat32;
                            auto qkv = data({batch, 1, channels + 17}, 491, .4f).to(dtype).narrow(2, 0, channels);
                            auto gate = data({batch, 1, nv * width + 13}, 492, 2.f)
                                            .to(half ? tyloi::kFloat32 : tyloi::kFloat16)
                                            .narrow(2, 0, nv * width);
                            auto alpha = data({batch, 1, nv + 3}, 493, .3f).to(gate.scalar_type()).narrow(2, 0, nv);
                            auto beta = data({batch, 1, nv + 3}, 494, .3f).to(gate.scalar_type()).narrow(2, 0, nv);
                            auto initial_conv = data({batch, 3, channels}, 495, .3f).to(tyloi::kFloat32),
                                 initial_state = data({batch, nv, width, width}, 496, .1f).to(tyloi::kFloat32);
                            auto conv = initial_conv.clone(), state = initial_state.clone();
                            auto reference_conv = initial_conv.clone(), reference_state = initial_state.clone();
                            auto weight = data({channels, 1, 4}, 497, .2f).to(tyloi::kFloat32),
                                 bias = data({nv}, 498, .1f).to(tyloi::kFloat32),
                                 a = data({nv}, 499, .2f).to(tyloi::kFloat32),
                                 norm = data({width}, 500, 1.3f).to(tyloi::kFloat32);
                            auto workspace = tb::zeros({batch, nv, width + 1}, state.options()),
                                 reference_workspace = tb::zeros_like(workspace);
                            auto saved_conv = tb::empty_like(conv), saved_state = tb::empty_like(state);
                            auto reference_saved_conv = tb::empty_like(conv),
                                 reference_saved_state = tb::empty_like(state);
                            const auto decode = [&](bool prepared) {
                                auto c = prepared ? conv : reference_conv, s = prepared ? state : reference_state;
                                auto w = prepared ? workspace : reference_workspace;
                                if (snapshot)
                                    return gdn_decode_core_checkpoint_cuda(
                                        qkv, gate, alpha, beta, c, s, weight, bias, a, norm, nk, nv, width, 1e-6,
                                        .013456789123, silu, output_half, transpose, w, inplace,
                                        prepared ? saved_conv : reference_saved_conv,
                                        prepared ? saved_state : reference_saved_state, tiled, prepared);
                                return gdn_decode_core_cuda(qkv, gate, alpha, beta, c, s, weight, bias, a, norm, nk, nv,
                                                            width, 1e-6, .013456789123, silu, output_half, transpose, w,
                                                            inplace, {}, tiled, prepared);
                            };
                            const auto reset = [&] {
                                conv.copy_(initial_conv);
                                state.copy_(initial_state);
                                workspace.zero_();
                                reference_conv.copy_(initial_conv);
                                reference_state.copy_(initial_state);
                                reference_workspace.zero_();
                            };
                            std::vector<tyloi::DenseTensor> actual;
                            DecodeWindow graph(mfq_current_cuda_stream());
                            tyloi::cuda::test::capture_test_window(
                                graph, [&] { actual = decode(true); }, reset, [&] { actual.clear(); });
                            const int repeats = width == 128 && *tiles == '4' ? 3 : 1;
                            for (int replay = 0; replay < repeats; ++replay) {
                                reset();
                                qkv.copy_(data(qkv.sizes().vec(), 501 + replay, .3f).to(dtype));
                                const auto expected = decode(false);
                                auto prepared =
                                    tb::empty({int64_t(batch * tyloi::cuda::gguf::q8_row_bytes(nv * width))},
                                              qkv.options().dtype(tyloi::kUInt8));
                                if (output_half)
                                    tyloi::cuda::gguf::quantize_input_f16(expected[0].data_ptr(), batch, nv * width,
                                                                          prepared.data_ptr(),
                                                                          mfq_current_cuda_stream());
                                else
                                    tyloi::cuda::gguf::quantize_input(expected[0].data_ptr<float>(), batch, nv * width,
                                                                      prepared.data_ptr(), mfq_current_cuda_stream());
                                graph.run();
                                bits(actual[0], prepared, "GDN core prepared output changed Q8 bytes");
                                bits(actual[1], expected[1], "GDN core prepared output changed convolution");
                                bits(actual[2], expected[2], "GDN core prepared output changed recurrence");
                                if (snapshot) {
                                    bits(saved_conv, reference_saved_conv,
                                         "GDN prepared output changed convolution snapshot");
                                    bits(saved_state, reference_saved_state,
                                         "GDN prepared output changed recurrent snapshot");
                                }
                                ++checked;
                            }
                        }
    std::cout << "GDN core prepared output Q8/state/snapshot changing-graph bitwise cases=" << checked << " PASS\n";
}

} // namespace tyloi::cuda::test::decode_gdn_q8
