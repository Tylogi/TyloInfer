#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/ops/attention/gdn/launch.h"
#include "engine/backends/cuda/ops/attention/gdn/replay.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include <array>
#include <vector>
#include <cmath>
#include <cstring>
#include <iostream>
#include <algorithm>
namespace tb = tyloi::cuda;
using Tensor = tyloi::DenseTensor;
Tensor data(std::vector<int64_t> shape, int salt, float scale, tyloi::ScalarType dtype = tyloi::kFloat32) {
    int64_t n = 1;
    for (auto d : shape)
        n *= d;
    std::vector<float> values(n);
    for (int64_t i = 0; i < n; ++i)
        values[i] = std::sin(float(i) * .173f + salt) * scale;
    return tb::tensor(values).reshape(shape).to(tyloi::kCUDA).to(dtype);
}
void exact(const Tensor& a, const Tensor& b, const char* label) {
    auto x = a.contiguous().cpu(), y = b.contiguous().cpu();
    if (x.scalar_type() != y.scalar_type() || x.sizes() != y.sizes())
        throw std::runtime_error(std::string(label) + " shape/dtype differs");
    if (std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes())) {
        auto xf = x.to(tyloi::kFloat32), yf = y.to(tyloi::kFloat32);
        int64_t first = 0;
        double peak = 0;
        for (int64_t i = 0; i < xf.numel(); ++i)
            if (xf.data_ptr<float>()[i] != yf.data_ptr<float>()[i]) {
                if (peak == 0)
                    first = i;
                peak = std::max(peak, std::abs(double(xf.data_ptr<float>()[i]) - yf.data_ptr<float>()[i]));
            }
        throw std::runtime_error(std::string(label) + " bytes differ first=" + std::to_string(first) +
                                 " max=" + std::to_string(peak));
    }
}
template <class Execute, class Restore>
void capture(tyloi::cuda::DecodeWindow& window, Execute execute, Restore restore) {
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            execute();
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (!warm)
            break;
        restore();
        recording->pause();
        recording->resume();
    }
    recording->complete();
}

void replay(tyloi::cuda::DecodeWindow& graph) {
    if (!graph.enqueue_if_device_only())
        throw std::logic_error("GDN test graph requires host work");
}

static void check_recurrent_snapshot_replay() {
    using tyloi::state::Recurrent;
    std::array<Recurrent, 2> states;
    for (int lane = 0; lane < 2; ++lane)
        states[lane].view() = {data({1, 3, 256}, lane, .5f), data({1, 2, 128, 128}, lane + 3, .7f), lane == 0};
    const std::array<const Recurrent*, 3> sources{&states[0], nullptr, &states[1]};
    std::vector<Recurrent::State> snapshots;
    tb::DecodeWindow graph(false, true);
    capture(graph, [&] { snapshots = tb::snapshot_recurrent_states(sources); }, [&] { snapshots.clear(); });
    for (float value : {1.f, 2.f}) {
        for (int lane = 0; lane < 2; ++lane) {
            states[lane].view().convolution.dense().fill_(value + lane);
            states[lane].view().recurrent.dense().fill_(value + lane + 1);
        }
        replay(graph);
        if (snapshots[1].defined())
            throw std::logic_error("ordinary lane has a recurrent checkpoint");
        for (int lane = 0; lane < 2; ++lane) {
            auto& state = states[lane];
            auto& saved = snapshots[lane * 2];
            exact(state.view().convolution.dense(), saved.convolution.dense(), "snapshot convolution");
            exact(state.view().recurrent.dense(), saved.recurrent.dense(), "snapshot recurrence");
            state.begin(4, 1, 2, saved);
            state.view().recurrent.dense().fill_(9.f);
            state.abort();
            exact(state.view().recurrent.dense(), saved.recurrent.dense(), "snapshot abort");
        }
    }
}

int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    const bool benchmark = argc == 2 && std::string(argv[1]) == "--bench";
    const bool replay_benchmark = argc == 2 && std::string(argv[1]) == "--replay-bench";
    const bool snapshot_benchmark = argc == 2 && std::string(argv[1]) == "--snapshot-bench";
    const bool recorded_benchmark = argc == 2 && std::string(argv[1]) == "--recorded-bench";
    const bool rank_benchmark = argc == 2 && std::string(argv[1]) == "--rank-bench";
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    const auto stream = mfq_current_cuda_stream();
    check_recurrent_snapshot_replay();
    int cases = 0, replays = 0;
    for (int tokens : {2, 3, 4, 5, 6, 7, 8})
        for (int combination = 0; combination < 128; ++combination) {
            const bool tiled = combination & 32;
            const int nk = combination & 1 ? 16 : 2,
                      nv = nk * (combination >= 64 ? 2
                                 : combination & 2 ? 3
                                                   : 1),
                      channels = (2 * nk + nv) * 128;
            const auto gate_type = combination & 4 ? tyloi::kFloat32 : tyloi::kFloat16;
            const bool output_half = !(combination & 8), transposed = !(combination & 8), silu = combination & 2;
            const int confirmed = combination & 8 ? 2 : 1;
            const double eps = combination & 8 ? .013456789123 : 1e-6;
            auto qkv =
                data({1, tokens, channels + 17}, 151, .4f, combination & 16 ? ::tyloi::kFloat32 : ::tyloi::kFloat16)
                    .narrow(2, 0, channels);
            auto gate = data({1, tokens, nv * 128 + 7}, 152, 88, gate_type).narrow(2, 0, nv * 128);
            const float gate_amplitude = gate_type == tyloi::kFloat32 ? 88.f : 4.f;
            auto alpha = data({1, tokens, nv * 2}, 153, gate_amplitude, gate_type).slice(2, 0, nv * 2, 2);
            auto beta = data({1, tokens, nv * 2}, 154, gate_amplitude, gate_type).slice(2, 0, nv * 2, 2);
            auto initial_conv = data({1, 3, channels}, 155, .3f), initial_state = data({1, nv, 128, 128}, 156, .17f);
            auto weight = data(
                combination & 8 ? std::vector<int64_t>{4, channels} : std::vector<int64_t>{channels, 1, 4}, 157, .19f);
            auto bias = data({nv}, 158, 1.3f), a = data({nv}, 159, .3f), norm = data({128}, 160, 1.3f);
            Tensor conv[2] = {initial_conv.clone(), initial_conv.clone()},
                   state[2] = {initial_state.clone(), initial_state.clone()};
            auto workspace = tb::zeros({1, nv, 129}, conv[0].options());
            std::vector<Tensor> cc[2], cs[2];
            for (int kind = 0; kind < 2; ++kind)
                for (int i = 0; i < tokens - confirmed; ++i) {
                    cc[kind].push_back(tb::empty_like(conv[kind]));
                    cs[kind].push_back(tb::empty_like(state[kind]));
                }
            const auto old = [&] {
                std::vector<Tensor> outputs;
                for (int t = 0; t < tokens; ++t) {
                    const int cp = t + 1 - confirmed;
                    auto result =
                        cp >= 0 && t + 1 < tokens
                            ? gdn_decode_core_checkpoint_cuda(
                                  qkv.narrow(1, t, 1), gate.narrow(1, t, 1), alpha.narrow(1, t, 1),
                                  beta.narrow(1, t, 1), conv[0], state[0], weight, bias, a, norm, nk, nv, 128, 1e-6,
                                  eps, silu, output_half, transposed, workspace, true, cc[0][cp], cs[0][cp], tiled)
                            : gdn_decode_core_cuda(qkv.narrow(1, t, 1), gate.narrow(1, t, 1), alpha.narrow(1, t, 1),
                                                   beta.narrow(1, t, 1), conv[0], state[0], weight, bias, a, norm, nk,
                                                   nv, 128, 1e-6, eps, silu, output_half, transposed, workspace, true,
                                                   {}, tiled);
                    if (result[1].data_ptr() != conv[0].data_ptr())
                        conv[0].copy_(result[1]);
                    outputs.push_back(result[0]);
                }
                return tb::cat(outputs, 1);
            };
            const auto candidate = [&](bool quantize = false, bool position_major = false) {
                auto result = gdn_decode_window_cuda(qkv, gate, alpha, beta, conv[1], state[1], weight, bias, a, norm,
                                                     nk, nv, confirmed, 1e-6, eps, silu, output_half, transposed, cc[1],
                                                     cs[1], tiled, quantize, position_major);
                conv[1].copy_(result[1]);
                return result[0];
            };
            const auto reset = [&](int k) {
                conv[k].copy_(initial_conv);
                state[k].copy_(initial_state);
            };
            const auto check = [&](const Tensor& actual, const Tensor& expected, bool position_major = false) {
                if (actual.scalar_type() == ::tyloi::kUInt8) {
                    auto reference = ::tyloi::cuda::empty(
                        {int64_t(position_major ? tyloi::cuda::gguf::interleaved_activation_bytes(tokens, nv * 128)
                                                : tokens * tyloi::cuda::gguf::q8_row_bytes(nv * 128))},
                        expected.options().dtype(::tyloi::kUInt8));
                    if (position_major)
                        tyloi::cuda::gguf::quantize_input_interleaved(expected.data_ptr(), output_half, tokens,
                                                                      nv * 128, reference.data_ptr(), nullptr, stream);
                    else if (output_half)
                        tyloi::cuda::gguf::quantize_input_f16(expected.data_ptr(), tokens, nv * 128,
                                                              reference.data_ptr(), stream);
                    else
                        tyloi::cuda::gguf::quantize_input(expected.data_ptr<float>(), tokens, nv * 128,
                                                          reference.data_ptr(), stream);
                    exact(actual, reference, "prepared snapshot output");
                } else
                    exact(actual, expected, "output");
                exact(state[1], state[0], "state");
                exact(conv[1], conv[0], "conv");
                for (int i = 0; i < tokens - confirmed; ++i) {
                    exact(cc[1][i], cc[0][i], "checkpoint conv");
                    exact(cs[1][i], cs[0][i], "checkpoint state");
                }
            };
            auto expected = old(), actual = candidate();
            check(actual, expected);
            ++cases;
            const auto saved_conv = initial_conv.clone(), saved_state = initial_state.clone();
            Tensor verification_updates;
            for (bool quantized : {false, true})
                for (bool position_major : {false, true}) {
                    if (position_major && !quantized)
                        continue;
                    auto separate = gdn_verify_window_cuda(qkv, gate, alpha, beta, initial_conv, initial_state, weight,
                                                           bias, a, norm, nk, nv, 1e-6, eps, silu, output_half,
                                                           transposed, tiled, quantized, position_major);
                    check(separate[0], expected, position_major);
                    exact(separate[1], conv[0], "separate final convolution");
                    exact(separate[2], state[0], "separate final recurrence");
                    exact(initial_conv, saved_conv, "verification changed initial convolution");
                    exact(initial_state, saved_state, "verification changed initial recurrence");
                    if (!verification_updates.defined())
                        verification_updates = separate[3];
                    else
                        exact(separate[3], verification_updates, "output packet changed verification updates");
                    ++cases;
                }
            auto updated_state = saved_state.clone();
            auto inplace =
                gdn_verify_window_cuda(qkv, gate, alpha, beta, initial_conv, updated_state, weight, bias, a, norm, nk,
                                       nv, 1e-6, eps, silu, output_half, transposed, tiled, false, false, {}, true);
            exact(inplace[0], expected, "in-place verification output");
            exact(inplace[1], conv[0], "in-place verification convolution");
            exact(updated_state, state[0], "in-place verification recurrence");
            exact(inplace[3], verification_updates, "in-place verification journal");
            ++cases;
            auto replay_conv = initial_conv.clone(), replay_state = initial_state.clone();
            if (combination & 8) {
                auto storage = ::tyloi::cuda::empty({initial_state.numel() + 1}, initial_state.options());
                replay_state = storage.narrow(0, 1, initial_state.numel()).reshape(initial_state.sizes());
                replay_state.copy_(initial_state);
            }
            const auto read_window = [&] {
                return gdn_replay_window_cuda(qkv, gate, alpha, beta, replay_conv, replay_state, weight, bias, a, norm,
                                              nk, nv, 1e-6, eps, silu, output_half, transposed, false, tiled);
            };
            auto read = read_window();
            exact(read[0], expected, "read-only output");
            exact(replay_conv, initial_conv, "read-only convolution");
            exact(replay_state, initial_state, "read-only state");
            auto recorded =
                gdn_replay_window_cuda(qkv, gate, alpha, beta, replay_conv, replay_state, weight, bias, a, norm, nk, nv,
                                       1e-6, eps, silu, output_half, transposed, false, tiled, true);
            exact(verification_updates, recorded[3], "fused verification update records differ");
            exact(recorded[0], read[0], "recorded-update output");
            auto prepared =
                gdn_replay_window_cuda(qkv, gate, alpha, beta, replay_conv, replay_state, weight, bias, a, norm, nk, nv,
                                       1e-6, eps, silu, output_half, transposed, false, tiled, true, true);
            auto quantized = ::tyloi::cuda::empty({int64_t(tokens * tyloi::cuda::gguf::q8_row_bytes(nv * 128))},
                                                  initial_state.options().dtype(::tyloi::kUInt8));
            if (output_half)
                tyloi::cuda::gguf::quantize_input_f16(read[0].data_ptr(), tokens, nv * 128, quantized.data_ptr(),
                                                      stream);
            else
                tyloi::cuda::gguf::quantize_input(read[0].data_ptr<float>(), tokens, nv * 128, quantized.data_ptr(),
                                                  stream);
            reset(1);
            check(candidate(true), expected);
            if (tokens <= 8) {
                reset(1);
                check(candidate(true, true), expected, true);
                auto interleaved = gdn_replay_window_cuda(qkv, gate, alpha, beta, replay_conv, replay_state, weight,
                                                          bias, a, norm, nk, nv, 1e-6, eps, silu, output_half,
                                                          transposed, false, tiled, true, true, true);
                auto reference = ::tyloi::cuda::empty(
                    {int64_t(tyloi::cuda::gguf::interleaved_activation_bytes(tokens, nv * 128))}, quantized.options());
                tyloi::cuda::gguf::quantize_input_interleaved(read[0].data_ptr(), output_half, tokens, nv * 128,
                                                              reference.data_ptr(), nullptr, stream);
                exact(interleaved[0], reference, "fused GDN position-major output packet");
                exact(interleaved[3], recorded[3], "position-major output changed update records");
            }
            exact(prepared[0], quantized, "fused GDN output Q8 packet");
            exact(prepared[3], recorded[3], "fused GDN output update records");
            exact(replay_conv, initial_conv, "recorded-update convolution");
            exact(replay_state, initial_state, "recorded-update state");
            auto next_conv = ::tyloi::cuda::empty_like(replay_conv);
            GdnReplayLayer update_layer{qkv.data_ptr(),
                                        alpha.data_ptr(),
                                        beta.data_ptr(),
                                        replay_conv.data_ptr<float>(),
                                        replay_state.data_ptr<float>(),
                                        next_conv.data_ptr<float>(),
                                        weight.data_ptr<float>(),
                                        bias.data_ptr<float>(),
                                        a.data_ptr<float>(),
                                        qkv.stride(1),
                                        alpha.stride(1),
                                        alpha.stride(2),
                                        beta.stride(1),
                                        beta.stride(2),
                                        nk,
                                        nv,
                                        channels,
                                        tokens,
                                        weight.dim() == 3 ? 0 : 1,
                                        int(transposed),
                                        int(tiled),
                                        int(qkv.scalar_type() == ::tyloi::kFloat32),
                                        int(gate_type == ::tyloi::kFloat32),
                                        1e-6f,
                                        recorded[3].data_ptr<float>()};
            auto host_update = ::tyloi::cuda::empty(
                {int64_t(sizeof(update_layer))}, initial_state.options().device(::tyloi::kCPU).dtype(::tyloi::kUInt8));
            std::memcpy(host_update.data_ptr(), &update_layer, sizeof(update_layer));
            auto update_descriptor = host_update.to(::tyloi::kCUDA);
            const auto commit_prefix = [&](int keep) {
                auto result =
                    gdn_replay_window_cuda(qkv.narrow(1, 0, keep), gate.narrow(1, 0, keep), alpha.narrow(1, 0, keep),
                                           beta.narrow(1, 0, keep), replay_conv, replay_state, weight, bias, a, norm,
                                           nk, nv, 1e-6, eps, silu, output_half, transposed, true, tiled);
                replay_conv.copy_(result[1]);
            };
            for (int keep = 1; keep <= tokens; ++keep) {
                replay_conv.copy_(initial_conv);
                replay_state.copy_(initial_state);
                commit_prefix(keep);
                const auto expected_conv = keep == tokens      ? conv[0]
                                           : keep >= confirmed ? cc[0][keep - confirmed]
                                                               : Tensor{};
                const auto expected_state = keep == tokens      ? state[0]
                                            : keep >= confirmed ? cs[0][keep - confirmed]
                                                                : Tensor{};
                if (expected_conv.defined()) {
                    exact(replay_conv, expected_conv, "replayed prefix convolution");
                    exact(replay_state, expected_state, "replayed prefix state");
                }
                auto legacy_conv = replay_conv.clone(), legacy_state = replay_state.clone();
                replay_conv.copy_(initial_conv);
                replay_state.copy_(initial_state);
                gdn_replay_commit_layers_cuda(update_descriptor, 1, nv, channels, keep, true);
                exact(replay_conv, legacy_conv, "recorded prefix convolution");
                exact(replay_state, legacy_state, "recorded prefix state");
                if (!try_gdn_replay_updates_cuda(qkv, verification_updates, initial_conv, initial_state, next_conv,
                                                 replay_state, keep, transposed))
                    throw std::runtime_error("recorded prefix disjoint dispatch failed");
                exact(next_conv, legacy_conv, "one-kernel disjoint prefix convolution");
                exact(replay_state, legacy_state, "one-kernel disjoint prefix state");
                replay_conv.copy_(initial_conv);
                replay_state.copy_(initial_state);
                if (!try_gdn_replay_updates_cuda(qkv, verification_updates, replay_conv, replay_state, replay_conv,
                                                 replay_state, keep, transposed))
                    throw std::runtime_error("recorded prefix inplace dispatch failed");
                exact(replay_conv, legacy_conv, "one-kernel inplace prefix convolution");
                exact(replay_state, legacy_state, "one-kernel inplace prefix state");
                exact(initial_conv, saved_conv, "prefix replay changed immutable convolution");
                exact(initial_state, saved_state, "prefix replay changed immutable state");
                cases += 2;
            }
            if (recorded_benchmark && tokens <= 4 && (combination == 3 || combination == 35)) {
                tyloi::cuda::DecodeWindow graph(stream);
                std::vector<Tensor> owned;
                const auto execute = [&] {
                    owned = gdn_replay_window_cuda(qkv, gate, alpha, beta, replay_conv, replay_state, weight, bias, a,
                                                   norm, nk, nv, 1e-6, eps, silu, output_half, transposed, false, tiled,
                                                   true, true, true);
                };
                capture(graph, execute, [&] {
                    owned.clear();
                    replay_conv.copy_(initial_conv);
                    replay_state.copy_(initial_state);
                });
                std::vector<float> samples(5);
                for (auto& sample : samples) {
                    cudaEvent_t begin, end;
                    TYLOINFER_CUDA_CHECK(cudaEventCreate(&begin));
                    TYLOINFER_CUDA_CHECK(cudaEventCreate(&end));
                    TYLOINFER_CUDA_CHECK(cudaEventRecord(begin, stream));
                    for (int i = 0; i < 100; ++i)
                        replay(graph);
                    TYLOINFER_CUDA_CHECK(cudaEventRecord(end, stream));
                    TYLOINFER_CUDA_CHECK(cudaEventSynchronize(end));
                    TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&sample, begin, end));
                    sample *= 10;
                    cudaEventDestroy(begin);
                    cudaEventDestroy(end);
                }
                std::sort(samples.begin(), samples.end());
                std::cout << "gdn_recorded_window tokens=" << tokens << " tiled=" << tiled << " heads=" << nv
                          << " verify_us=" << samples[2] << std::endl;
            }
            if ((replay_benchmark || snapshot_benchmark) && tokens <= 4 && (combination == 3 || combination == 35))
                for (int keep = 1; keep <= tokens; ++keep) {
                    tyloi::cuda::DecodeWindow graph(stream);
                    std::vector<Tensor> owned;
                    const auto execute = [&] {
                        if (snapshot_benchmark) {
                            owned = {candidate()};
                            if (keep < tokens) {
                                conv[1].copy_(cc[1][keep - confirmed]);
                                state[1].copy_(cs[1][keep - confirmed]);
                            }
                        } else {
                            owned = read_window();
                            commit_prefix(keep);
                        }
                    };
                    capture(graph, execute, [&] {
                        owned.clear();
                        replay_conv.copy_(initial_conv);
                        replay_state.copy_(initial_state);
                        reset(1);
                    });
                    std::vector<float> samples(5);
                    for (auto& sample : samples) {
                        cudaEvent_t begin, end;
                        TYLOINFER_CUDA_CHECK(cudaEventCreate(&begin));
                        TYLOINFER_CUDA_CHECK(cudaEventCreate(&end));
                        TYLOINFER_CUDA_CHECK(cudaEventRecord(begin, stream));
                        for (int i = 0; i < 100; ++i)
                            replay(graph);
                        TYLOINFER_CUDA_CHECK(cudaEventRecord(end, stream));
                        TYLOINFER_CUDA_CHECK(cudaEventSynchronize(end));
                        TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&sample, begin, end));
                        sample *= 10;
                        cudaEventDestroy(begin);
                        cudaEventDestroy(end);
                    }
                    std::sort(samples.begin(), samples.end());
                    std::cout << (snapshot_benchmark ? "gdn_snapshot_window" : "gdn_replay_window")
                              << " tokens=" << tokens << " keep=" << keep << " tiled=" << tiled << " heads=" << nv
                              << " read_and_commit_us=" << samples[2]
                              << " avoided_state_bytes=" << (tokens - 1) * initial_state.nbytes() << std::endl;
                }
            if (combination == 3 || combination == 35) {
                {
                    tyloi::cuda::DecodeWindow rank_graph(stream);
                    std::vector<Tensor> rank_owned;
                    auto rank_conv = ::tyloi::cuda::empty_like(initial_conv),
                         rank_state = ::tyloi::cuda::empty_like(initial_state);
                    const auto rank_execute = [&] {
                        rank_owned =
                            gdn_verify_window_cuda(qkv, gate, alpha, beta, initial_conv, initial_state, weight, bias, a,
                                                   norm, nk, nv, 1e-6, eps, silu, output_half, transposed, tiled);
                        if (!try_gdn_replay_updates_cuda(qkv, rank_owned[3], initial_conv, initial_state, rank_conv,
                                                         rank_state, tokens - 1, transposed))
                            throw std::runtime_error("rank-update Graph dispatch failed");
                    };
                    capture(rank_graph, rank_execute, [&] { rank_owned.clear(); });
                    auto rank_base = qkv.clone();
                    for (float amplitude : {.3f, .8f, 1.1f}) {
                        qkv.copy_(rank_base * amplitude);
                        replay(rank_graph);
                        auto reference_conv = initial_conv.clone(), reference_state = initial_state.clone();
                        const auto reference = gdn_replay_window_cuda(
                            qkv.narrow(1, 0, tokens - 1), gate.narrow(1, 0, tokens - 1), alpha.narrow(1, 0, tokens - 1),
                            beta.narrow(1, 0, tokens - 1), reference_conv, reference_state, weight, bias, a, norm, nk,
                            nv, 1e-6, eps, silu, output_half, transposed, true, tiled);
                        exact(rank_conv, reference[1], "changed-input rank Graph convolution");
                        exact(rank_state, reference_state, "changed-input rank Graph state");
                        ++replays;
                    }
                    qkv.copy_(rank_base);
                    if (rank_benchmark && tokens <= 4) {
                        std::vector<float> samples(5);
                        for (auto& sample : samples) {
                            cudaEvent_t begin, end;
                            TYLOINFER_CUDA_CHECK(cudaEventCreate(&begin));
                            TYLOINFER_CUDA_CHECK(cudaEventCreate(&end));
                            TYLOINFER_CUDA_CHECK(cudaEventRecord(begin, stream));
                            for (int i = 0; i < 100; ++i)
                                replay(rank_graph);
                            TYLOINFER_CUDA_CHECK(cudaEventRecord(end, stream));
                            TYLOINFER_CUDA_CHECK(cudaEventSynchronize(end));
                            TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&sample, begin, end));
                            sample *= 10;
                            cudaEventDestroy(begin);
                            cudaEventDestroy(end);
                        }
                        std::sort(samples.begin(), samples.end());
                        std::cout << "gdn_rank_window tokens=" << tokens << " keep=" << tokens - 1 << " tiled=" << tiled
                                  << " heads=" << nv << " read_and_commit_us=" << samples[2] << std::endl;
                    }
                }
                tyloi::cuda::DecodeWindow oldgraph(stream), newgraph(stream);
                Tensor oldout, newout;
                capture(
                    oldgraph, [&] { oldout = old(); },
                    [&] {
                        oldout = {};
                        reset(0);
                    });
                capture(
                    newgraph, [&] { newout = candidate(true, tokens <= 4); },
                    [&] {
                        newout = {};
                        reset(1);
                    });
                auto base = qkv.clone();
                reset(0);
                reset(1);
                for (float amplitude : {.3f, .8f, 1.1f}) {
                    qkv.copy_(base * amplitude);
                    replay(oldgraph);
                    replay(newgraph);
                    check(newout, oldout, tokens <= 4);
                    ++replays;
                }
                if (benchmark) {
                    std::vector<float> times[2];
                    for (int sample = 0; sample < 5; ++sample)
                        for (int order = 0; order < 2; ++order) {
                            const int kind = (sample + order) % 2;
                            reset(kind);
                            cudaStreamSynchronize(::tyloi::cuda::current_stream());
                            cudaEvent_t start, end;
                            TYLOINFER_CUDA_CHECK(cudaEventCreate(&start));
                            TYLOINFER_CUDA_CHECK(cudaEventCreate(&end));
                            TYLOINFER_CUDA_CHECK(cudaEventRecord(start, stream));
                            for (int i = 0; i < 100; ++i)
                                replay(kind ? newgraph : oldgraph);
                            TYLOINFER_CUDA_CHECK(cudaEventRecord(end, stream));
                            TYLOINFER_CUDA_CHECK(cudaEventSynchronize(end));
                            float ms;
                            TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
                            times[kind].push_back(ms * 10);
                            TYLOINFER_CUDA_CHECK(cudaEventDestroy(start));
                            TYLOINFER_CUDA_CHECK(cudaEventDestroy(end));
                        }
                    for (auto& v : times)
                        std::sort(v.begin(), v.end());
                    std::cout << "gdn_register_window tokens=" << tokens << " heads=" << nv << " old_us=" << times[0][2]
                              << " new_us=" << times[1][2] << std::endl;
                }
            }
        }
    for (const int batch : {2, 3})
        for (const int tokens : {2, 4}) {
            constexpr int nk = 2, nv = 6, channels = (2 * nk + nv) * 128, width = nv * 128;
            const int rows = batch * tokens;
            const bool position_major = rows <= 8;
            auto qkv = data({batch, tokens, channels + 17}, 211, .3f, tyloi::kFloat16).narrow(2, 0, channels);
            auto gate = data({batch, tokens, width + 5}, 212, 2.f, tyloi::kFloat16).narrow(2, 0, width);
            auto alpha = data({batch, tokens, nv * 2}, 213, .8f, tyloi::kFloat16).slice(2, 0, nv * 2, 2);
            auto beta = data({batch, tokens, nv * 2}, 214, .6f, tyloi::kFloat16).slice(2, 0, nv * 2, 2);
            auto weight = data({4, channels}, 215, .19f), bias = data({nv}, 216, 1.3f);
            auto a = data({nv}, 217, .3f), norm = data({128}, 218, 1.3f);
            std::vector<Tensor> conv(batch), state(batch), original_conv(batch), original_state(batch);
            std::vector<std::array<const Tensor*, 3>> pointers;
            for (int lane = 0; lane < batch; ++lane) {
                original_conv[lane] = data({1, 3, channels}, 230 + lane, .2f);
                original_state[lane] = data({1, nv, 128, 128}, 240 + lane, .1f);
                conv[lane] = original_conv[lane].clone();
                state[lane] = original_state[lane].clone();
                pointers.push_back({&conv[lane], &state[lane], nullptr});
            }
            auto addresses = gdn_decode_state_addresses(pointers, qkv.device());
            const auto run = [&](bool packed) {
                return gdn_verify_window_cuda(qkv, gate, alpha, beta, conv[0], state[0], weight, bias, a, norm, nk, nv,
                                              1e-6, 1e-6, true, true, true, true, packed, packed && position_major,
                                              addresses);
            };
            tyloi::cuda::DecodeWindow graph(stream);
            std::vector<Tensor> result, packed;
            capture(
                graph,
                [&] {
                    result = run(false);
                    packed = run(true);
                },
                [&] {
                    result.clear();
                    packed.clear();
                });
            const auto input = qkv.clone();
            for (float amplitude : {.3f, 1.1f}) {
                qkv.copy_(input * amplitude);
                replay(graph);
                std::vector<Tensor> reference;
                for (int lane = 0; lane < batch; ++lane) {
                    auto single = gdn_verify_window_cuda(qkv.narrow(0, lane, 1), gate.narrow(0, lane, 1),
                                                         alpha.narrow(0, lane, 1), beta.narrow(0, lane, 1), conv[lane],
                                                         state[lane], weight, bias, a, norm, nk, nv, 1e-6, 1e-6, true,
                                                         true, true, true);
                    reference.push_back(single[0]);
                    exact(result[0].narrow(0, lane, 1), single[0], "independent window output");
                    exact(result[3].narrow(0, lane, 1).reshape({tokens, nv, 257}), single[3],
                          "independent window journal");
                    exact(packed[3], result[3], "independent packed window journal");
                    exact(conv[lane], original_conv[lane], "independent convolution unchanged");
                    exact(state[lane], original_state[lane], "independent recurrence unchanged");
                }
                if (result[1].defined() || result[2].defined() || packed[1].defined() || packed[2].defined())
                    throw std::runtime_error("independent verification materialized full checkpoint state");
                auto projected = tb::cat(reference, 0);
                const auto bytes = position_major ? tb::gguf::interleaved_activation_bytes(rows, width)
                                                  : rows * tb::gguf::q8_row_bytes(width);
                auto expected = tb::empty({int64_t(bytes)}, projected.options().dtype(tyloi::kUInt8));
                if (position_major)
                    tb::gguf::quantize_input_interleaved(projected.data_ptr(), true, rows, width, expected.data_ptr(),
                                                         nullptr, stream);
                else
                    tb::gguf::quantize_input_f16(projected.data_ptr(), rows, width, expected.data_ptr(), stream);
                exact(packed[0], expected, "independent window Q8 output");
                for (bool output_q8 : {false, true}) {
                    auto inplace = gdn_verify_window_cuda(qkv, gate, alpha, beta, conv[0], state[0], weight, bias, a,
                                                          norm, nk, nv, 1e-6, 1e-6, true, true, true, true, output_q8,
                                                          output_q8 && position_major, addresses, true);
                    exact(inplace[0], output_q8 ? expected : result[0], "independent in-place verification output");
                    exact(inplace[3], result[3], "independent in-place verification journal");
                    for (int lane = 0; lane < batch; ++lane) {
                        const auto isolated = gdn_verify_window_cuda(
                            qkv.narrow(0, lane, 1), gate.narrow(0, lane, 1), alpha.narrow(0, lane, 1),
                            beta.narrow(0, lane, 1), original_conv[lane], original_state[lane], weight, bias, a, norm,
                            nk, nv, 1e-6, 1e-6, true, true, true, true);
                        exact(conv[lane], isolated[1], "independent in-place convolution");
                        exact(state[lane], isolated[2], "independent in-place recurrence");
                        if (output_q8) {
                            const int keep = tokens - 1;
                            const auto lane_qkv = qkv.narrow(0, lane, 1);
                            auto records = inplace[3].narrow(0, lane, 1).reshape({tokens, nv, 257});
                            if (!try_gdn_replay_updates_cuda(lane_qkv, records, original_conv[lane],
                                                             original_state[lane], conv[lane], state[lane], keep, true))
                                throw std::runtime_error("independent in-place Q8 rollback rejected");
                            auto reference_conv = original_conv[lane].clone(),
                                 reference_state = original_state[lane].clone();
                            const auto prefix = gdn_replay_window_cuda(
                                lane_qkv.narrow(1, 0, keep), gate.narrow(0, lane, 1).narrow(1, 0, keep),
                                alpha.narrow(0, lane, 1).narrow(1, 0, keep), beta.narrow(0, lane, 1).narrow(1, 0, keep),
                                reference_conv, reference_state, weight, bias, a, norm, nk, nv, 1e-6, 1e-6, true, true,
                                true, true, true);
                            exact(conv[lane], prefix[1], "partial Q8 verification convolution");
                            exact(state[lane], reference_state, "partial Q8 verification recurrence");
                        }
                        conv[lane].copy_(original_conv[lane]);
                        state[lane].copy_(original_state[lane]);
                    }
                }
                ++replays;
            }
        }
    {
        constexpr int tokens = 3, nv = 2, channels = 768;
        auto qkv = data({1, tokens, channels}, 201, .2f), updates = data({tokens, nv, 257}, 202, .1f);
        auto conv = data({1, 3, channels}, 203, .2f), state = data({1, nv, 128, 128}, 204, .1f);
        auto output_conv = conv.clone(), output_state = state.clone();
        const auto rejected = [&](const Tensor& input, const Tensor& records, const Tensor& ic, const Tensor& is,
                                  Tensor& oc, Tensor& os, int keep) {
            auto before_c = oc.clone(), before_s = os.clone();
            if (try_gdn_replay_updates_cuda(input, records, ic, is, oc, os, keep, true))
                throw std::runtime_error("invalid rank-update input accepted");
            exact(oc, before_c, "rejected rank input changed convolution");
            exact(os, before_s, "rejected rank input changed state");
            ++cases;
        };
        rejected(qkv, updates, conv, state, output_conv, output_state, 0);
        rejected(qkv, updates, conv, state, output_conv, output_state, tokens + 1);
        rejected(qkv, updates.narrow(2, 0, 256), conv, state, output_conv, output_state, 1);
        rejected(qkv.cpu(), updates, conv, state, output_conv, output_state, 1);
        auto ss = ::tyloi::cuda::empty({state.numel() + 1}, state.options());
        auto si = ss.narrow(0, 0, state.numel()).reshape(state.sizes());
        auto so = ss.narrow(0, 1, state.numel()).reshape(state.sizes());
        si.copy_(state);
        rejected(qkv, updates, conv, si, output_conv, so, 1);
        auto cs = ::tyloi::cuda::empty({conv.numel() + 1}, conv.options());
        auto ci = cs.narrow(0, 0, conv.numel()).reshape(conv.sizes());
        auto co = cs.narrow(0, 1, conv.numel()).reshape(conv.sizes());
        ci.copy_(conv);
        rejected(qkv, updates, ci, state, co, output_state, 1);
        auto shared = ::tyloi::cuda::empty({state.numel() + qkv.numel() + updates.numel()}, state.options());
        auto shared_state = shared.narrow(0, 0, state.numel()).reshape(state.sizes());
        auto shared_qkv = shared.narrow(0, 0, qkv.numel()).reshape(qkv.sizes());
        rejected(shared_qkv, updates, conv, state, output_conv, shared_state, 1);
        auto shared_updates = shared.narrow(0, 0, updates.numel()).reshape(updates.sizes());
        rejected(qkv, shared_updates, conv, state, output_conv, shared_state, 1);
    }
    {
        constexpr int batch = 3, tokens = 2, nk = 2, nv = 4, channels = (2 * nk + nv) * 128;
        for (bool transposed : {false, true}) {
            auto qkv = data({batch, tokens, channels + 17}, 301, .4f, tyloi::kFloat16).narrow(-1, 0, channels);
            auto gate = data({batch, tokens, nv * 128 + 13}, 302, 4, tyloi::kFloat16).narrow(-1, 0, nv * 128);
            auto alpha = data({batch, tokens, 2 * nv}, 303, 2, tyloi::kFloat16).slice(2, 0, 2 * nv, 2);
            auto beta = data({batch, tokens, 2 * nv}, 304, 2, tyloi::kFloat16).slice(2, 1, 2 * nv, 2);
            auto conv = data({batch, 3, channels}, 305, .3f), state = data({batch, nv, 128, 128}, 306, .17f);
            auto weight = data({4, channels}, 307, .19f), bias = data({nv}, 308, 1.3f);
            auto decay = data({nv}, 309, .3f), norm = data({128}, 310, 1.3f);
            auto before_conv = conv.clone(), before_state = state.clone();
            std::vector<Tensor> conv_views(batch), state_views(batch);
            std::vector<std::array<const Tensor*, 3>> pointers;
            for (int lane = 0; lane < batch; ++lane) {
                conv_views[lane] = conv.narrow(0, lane, 1);
                state_views[lane] = state.narrow(0, lane, 1);
                pointers.push_back({&conv_views[lane], &state_views[lane], nullptr});
            }
            const auto addresses = gdn_decode_state_addresses(pointers, qkv.device());
            const auto journal =
                gdn_verify_window_cuda(qkv, gate, alpha, beta, conv_views[0], state_views[0], weight, bias, decay, norm,
                                       nk, nv, 1e-6, 1e-6, true, true, transposed, true, false, false, addresses);
            exact(conv, before_conv, "batched verification changed convolution");
            exact(state, before_state, "batched verification changed state");
            const auto quantized =
                gdn_verify_window_cuda(qkv, gate, alpha, beta, conv_views[0], state_views[0], weight, bias, decay, norm,
                                       nk, nv, 1e-6, 1e-6, true, true, transposed, true, true, true, addresses);
            auto packet = tb::empty_like(quantized[0]);
            tyloi::cuda::gguf::quantize_input_interleaved(journal[0].data_ptr(), true, batch * tokens, nv * 128,
                                                          packet.data_ptr(), nullptr, stream);
            exact(quantized[0], packet, "batched verification packed output");
            auto keep = tb::tensor(std::vector<int64_t>{0, 1, 2}).to(tyloi::kCUDA);
            if (!try_gdn_replay_updates_cuda(qkv, journal[3], conv, state, conv, state, tokens, transposed, keep))
                throw std::runtime_error("batched GDN journal replay unavailable");
            for (int slot = 0; slot < batch; ++slot) {
                auto slice = [slot](const Tensor& x) { return x.narrow(0, slot, 1); };
                auto expected_conv = slice(before_conv), expected_state = slice(before_state);
                auto reference = gdn_verify_window_cuda(slice(qkv), slice(gate), slice(alpha), slice(beta),
                                                        expected_conv, expected_state, weight, bias, decay, norm, nk,
                                                        nv, 1e-6, 1e-6, true, true, transposed, true);
                exact(slice(journal[0]), reference[0], "batched verification output");
                exact(journal[3].select(0, slot), reference[3], "batched verification journal");
                if (slot && !try_gdn_replay_updates_cuda(slice(qkv), reference[3], expected_conv, expected_state,
                                                         expected_conv, expected_state, slot, transposed))
                    throw std::runtime_error("single-sequence GDN journal replay unavailable");
                exact(slice(conv), expected_conv, "batched replay convolution");
                exact(slice(state), expected_state, "batched replay state");
                ++cases;
            }
        }
    }
    mfq_cuda_synchronize();
    std::cout << "gdn_register_window exact_cases=" << cases << " changing_graph=" << replays << " PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
