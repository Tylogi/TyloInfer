#include "model_optimization_cases.h"
#include "plugins/cuda/qwen4/indexed.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4_exp/factory.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "capture_fixture.h"
#include "engine/backends/cuda/kernels/recurrent/gdn/raw.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/executor/residency/tq/device.h"
#include "tests/packed_tq_fixture.h"

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace model_optimization {
static void test_tq_gdn(const models::qwen4::Layer& layer, const char* option = "TYLOINFER_QWEN4_TQ_GDN") {
    ops::GdnWeights weights;
    layer.configure_gdn(weights);
    auto function = weights.decode;
    require(function != nullptr, "TQ GDN numeric callback missing");
    PackageEnvironment setting(option), fixed("TYLOINFER_GDN_FIXED_GEOMETRY"),
        normalization("TYLOINFER_GDN_BROADCAST_NORMALIZATION");
    fixed.set("1");
    normalization.set("2");
    setting.set("1");
    const auto stream = mfq_current_cuda_stream();
    const auto address = reinterpret_cast<std::uintptr_t>(stream);
    auto input = random_values({1, 1, 8192}, kFloat32, 11).dense(),
         gate = random_values({1, 1, 4096}, kFloat32, 12).dense();
    auto alpha = random_values({1, 1, 32}, kFloat32, 13).dense(),
         beta = random_values({1, 1, 32}, kFloat32, 14).dense();
    auto convolution = random_values({1, 3, 8192}, kFloat32, 15).dense(),
         state = random_values({1, 32, 128, 128}, kFloat32, 16).dense();
    auto weight = random_values({8192, 4}, kFloat32, 17).dense(), bias = random_values({32}, kFloat32, 18).dense();
    auto alog = random_values({32}, kFloat32, 19).dense(), norm = random_values({128}, kFloat32, 20).dense();
    for (bool tiled : {false, true})
        for (bool prepared : {false, true}) {
            auto ca = convolution.clone(), cb = convolution.clone(), sa = state.clone(), sb = state.clone();
            auto oa = prepared ? cuda::empty({4608}, input.options().dtype(kUInt8))
                               : cuda::empty({1, 1, 4096}, input.options());
            auto ob = cuda::empty_like(oa);
            auto wa = cuda::empty({1, 32, 129}, input.options()), wb = cuda::empty_like(wa);
            const auto reset = [&] {
                ca.copy_(convolution);
                cb.copy_(convolution);
                sa.copy_(state);
                sb.copy_(state);
                wa.fill_(0);
                wb.fill_(0);
            };
            reset();
            cuda::gdn_raw::Decode a{};
            a.qkv = input.data_ptr();
            a.gate = gate.data_ptr();
            a.alpha = alpha.data_ptr();
            a.beta = beta.data_ptr();
            a.conv_state = ca.data_ptr<float>();
            a.state = sa.data_ptr<float>();
            a.weight = weight.data_ptr<float>();
            a.dt_bias = bias.data_ptr<float>();
            a.a_log = alog.data_ptr<float>();
            a.norm = norm.data_ptr<float>();
            a.output = oa.data_ptr();
            a.conv_out = ca.data_ptr<float>();
            a.state_out = sa.data_ptr<float>();
            a.workspace = wa.data_ptr<float>();
            a.batch = 1;
            a.key_heads = 16;
            a.value_heads = 32;
            a.width = 128;
            a.taps = 4;
            a.tiles = 4;
            a.layout = 0;
            a.conv_eps = 1e-6f;
            a.norm_eps = .013456789123;
            a.quantize_output = prepared;
            a.transposed = true;
            a.inplace_conv = true;
            a.warp_reductions = true;
            a.tiled = tiled;
            a.qkv_float = true;
            a.alpha_stride0 = a.beta_stride0 = 32;
            a.alpha_stride2 = a.beta_stride2 = 1;
            a.qkv_stride0 = 8192;
            a.gate_stride0 = 4096;
            auto b = a;
            b.conv_state = cb.data_ptr<float>();
            b.conv_out = cb.data_ptr<float>();
            b.state = sb.data_ptr<float>();
            b.state_out = sb.data_ptr<float>();
            b.workspace = wb.data_ptr<float>();
            b.output = ob.data_ptr();
            const auto launch = [&] { require(function(&b, address), "TQ GDN candidate declined supported input"); };
            cuda::DecodeWindow graph(stream);
            cuda::test::capture_test_window(graph, launch, reset);
            require(graph.valid(), "TQ GDN graph capture failed");
            reset();
            for (int replay = 0; replay < 7; ++replay) {
                if (replay == 4)
                    input.fill_(0);
                else if (replay == 5)
                    input.fill_(INFINITY);
                else if (replay == 6)
                    input.fill_(NAN);
                else
                    input.copy_(random_values({1, 1, 8192}, kFloat32, 71 + replay).dense());
                cuda::gdn_raw::decode(a, stream);
                graph.run();
                same(oa, ob);
                same(ca, cb);
                same(sa, sb);
                same(wa, wb);
            }
            setting.set("0");
            require(!function(&b, address), "GDN package opt-out ignored");
            setting.set("1");
            fixed.set("0");
            require(!function(&b, address), "GDN fixed geometry opt-out ignored");
            fixed.set("1");
            normalization.set("0");
            require(!function(&b, address), "GDN normalization override ignored");
            normalization.set("2");
            auto bad = b;
            bad.batch = 2;
            require(!function(&bad, address), "GDN batch fallback ignored");
            bad = b;
            bad.tiles = 2;
            require(!function(&bad, address), "GDN tile fallback ignored");
            bad = b;
            bad.gate_half = true;
            require(!function(&bad, address), "GDN dtype fallback ignored");
            bad = b;
            bad.position_major = true;
            require(!function(&bad, address), "GDN position-major output fallback ignored");
            bad = b;
            bad.checkpoint_state = sb.data_ptr<float>();
            require(!function(&bad, address), "GDN checkpoint fallback ignored");
            bad = b;
            bad.state_addresses = reinterpret_cast<int64_t*>(sb.data_ptr());
            require(!function(&bad, address), "GDN independent state fallback ignored");
        }
    std::cout << "GDN: float and Q8 output/conv/recurrent/workspace bits, 28 changed graph replays, nonfinite and "
                 "fallback PASS\n";
}

static void test_tq_indexed_stage(const ops::ExpertSpec& spec) {
    if (!spec.stage_indexed_jobs)
        return;
    ::tyloi::test::packed_tq::Fixture fg(512, 2048, true, 6, 191), fu(512, 2048, true, 6, 193),
        fd(2048, 512, true, 6, 197);
    auto gate = to_device_tq(fg.wire(), 2048, 0), up = to_device_tq(fu.wire(), 2048, 0),
         down = to_device_tq(fd.wire(), 512, 0);
    std::vector<encoding::TqTensor> gates(8, gate), ups(8, up), downs(8, down);
    TqGemmResources resources(0);
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat16);
    for (int round = 0; round < 2; ++round) {
        std::vector<DenseTensor> inputs, hidden, actual, expected;
        std::vector<std::vector<std::vector<int64_t>>> routes;
        for (int batch = 0; batch < 6; ++batch) {
            const int step = round * 6 + batch;
            std::vector<std::vector<int64_t>> slots(8);
            int cursor = 0;
            for (int e = 0; e < 8; ++e)
                for (int t = 0; t < (e + step) % 13; ++t)
                    slots[e].push_back((cursor++ * 17 + step * 19) % 1024);
            routes.push_back(std::move(slots));
            inputs.push_back(random_values({128, 2048}, kFloat16, 211 + step).dense());
            hidden.push_back(cuda::empty({128, 8, 512}, options));
            actual.push_back(cuda::full({128, 8, 2048}, .25, options));
            expected.push_back(cuda::full({128, 8, 2048}, .25, options));
        }
        for (int batch = 0; batch < 6; ++batch)
            tq_ops::run_indexed(gates, ups, downs, routes[batch], 0, 8, inputs[batch], hidden[batch], expected[batch],
                                .05f, true);
        // Queue every changed plan before reading any output, so retirement
        // cannot depend on an intervening CPU comparison or input upload.
        for (int batch = 0; batch < 6; ++batch)
            tq_ops::run_indexed(gates, ups, downs, routes[batch], 0, 8, inputs[batch], hidden[batch], actual[batch],
                                .05f, true, {}, spec.indexed_down, spec.indexed_short, &resources);
        for (int batch = 0; batch < 6; ++batch)
            same(actual[batch], expected[batch]);
    }
    std::cout << "TQ indexed staging: 12 queued changed-input/route batches, exact outputs and fenced reuse PASS\n";
}

static void test_tq_indexed_short(ops::ExpertIndexedShort function) {
    require(function, "TQ indexed short callback missing");
    if (!optimizations::qwen4::tq_indexed_short_available()) {
        DenseTensor input, output;
        require(!function(nullptr, nullptr, 0, input, output, 0, 0, 0, false, 0, 0),
                "missing short ABI changed fallback");
        return;
    }
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_INDEXED_SHORT");
    const bool available = optimizations::qwen4::tq_indexed_short_available();
    const auto stream = mfq_current_cuda_stream();
    const auto address = reinterpret_cast<std::uintptr_t>(stream);
    for (bool pair : {false, true})
        for (bool with_bias : {false, true})
            for (int tile : {1, 2, 3, 4}) {
                const int rows = pair ? 512 : 2048, width = pair ? 2048 : 512;
                ::tyloi::test::packed_tq::Fixture fixture(rows, width, true, 6, 179), second(rows, width, true, 6, 181);
                auto weight = to_device_tq(fixture.wire(), width, 0), up = to_device_tq(second.wire(), width, 0);
                auto view = cuda::tq::view(weight), view2 = cuda::tq::view(up);
                auto bias = random_values({rows}, kFloat32, 173).dense();
                if (with_bias)
                    view.bias = bias.data_ptr<float>();
                std::vector<TrellisIndexedProjectionJob> jobs(16);
                const auto populate = [&](int step) {
                    for (int j = 0; j < 16; ++j) {
                        jobs[j].weight = view;
                        jobs[j].second = view2;
                        jobs[j].count = (j + step) % (tile + 1);
                        for (int t = 0; t < 4; ++t) {
                            jobs[j].input_offsets[t] = ((j * 4 + t * 3 + step) % 64) * width;
                            jobs[j].output_offsets[t] = (j * 4 + t) * rows;
                        }
                    }
                };
                populate(0);
                auto metadata = cuda::from_blob(jobs.data(), {int64_t(jobs.size() * sizeof(jobs[0]))},
                                                TensorOptions{}.dtype(kUInt8))
                                    .clone()
                                    .to(kCUDA);
                auto input = random_values({64, width}, kFloat16, 51).dense();
                auto actual = cuda::empty({16, 4, rows}, input.options()), expected = cuda::empty_like(actual);
                const float limit = with_bias ? .05f : 0.f;
                if (!available) {
                    require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(),
                                      rows, tile, pair, limit, address),
                            "unsupported indexed short arithmetic admitted");
                    continue;
                }
                const auto candidate = [&] {
                    require(function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(),
                                     rows, tile, pair, limit, address),
                            "indexed short declined supported jobs");
                };
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                cuda::DecodeWindow graph(stream);
                cuda::test::capture_test_window(graph, candidate, [] {});
                require(graph.valid(), "indexed short graph did not capture");
                for (int replay = 0; replay < 7; ++replay) {
                    populate(replay);
                    metadata.copy_(cuda::from_blob(jobs.data(), {int64_t(jobs.size() * sizeof(jobs[0]))},
                                                   TensorOptions{}.dtype(kUInt8)));
                    if (replay == 4)
                        input.fill_(0);
                    else if (replay == 5)
                        input.fill_(INFINITY);
                    else if (replay == 6)
                        input.fill_(NAN);
                    else
                        input.copy_(random_values({64, width}, kFloat16, 52 + replay).dense());
                    actual.fill_(.25);
                    expected.fill_(.25);
                    const int status =
                        pair ? mfq_tq_indexed_swiglu(metadata.data_ptr<TrellisIndexedProjectionJob>(), input.data_ptr(),
                                                     expected.data_ptr(), 16, rows, 0, tile, limit, stream)
                             : mfq_tq_indexed(metadata.data_ptr<TrellisIndexedProjectionJob>(), input.data_ptr(),
                                              expected.data_ptr(), 16, rows, 0, tile, stream);
                    require(status == 0, "indexed short baseline launch failed");
                    graph.run();
                    same(actual, expected);
                }
                const auto saved = jobs;
                for (int bad = 0; bad < 8; ++bad) {
                    jobs = saved;
                    auto& j = jobs[0];
                    j.count = tile;
                    if (bad == 0)
                        j.weight.columns = 0;
                    if (bad == 1)
                        j.weight.stored_columns += 32;
                    if (bad == 2)
                        j.weight.column_offset = 16;
                    if (bad == 3)
                        j.weight.rows--;
                    if (bad == 4)
                        j.input_offsets[0] |= 4;
                    if (bad == 5) {
                        if (pair)
                            j.second.columns = 0;
                        else
                            j.weight.scales = nullptr;
                    }
                    if (bad == 6)
                        j.count = tile + 1;
                    if (bad == 7)
                        j.weight.words = nullptr;
                    require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(),
                                      rows, tile, pair, limit, address),
                            "unsupported short job admitted");
                }
                jobs = saved;
                setting.set("0");
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), rows,
                                  tile, pair, limit, address),
                        "indexed short opt-out ignored");
                setting.set("1");
                auto odd = cuda::empty({64 * width + 1}, input.options()).narrow(0, 1, 64 * width);
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), odd, actual, jobs.size(), rows,
                                  tile, pair, limit, address),
                        "unaligned short input admitted");
                auto bf16 = input.to(kBFloat16);
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), bf16, actual, jobs.size(), rows,
                                  tile, pair, limit, address),
                        "BF16 short input admitted");
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]) - 8, input, actual, jobs.size(),
                                  rows, tile, pair, limit, address),
                        "wrong short ABI layout admitted");
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), rows,
                                  5, pair, limit, address),
                        "unsupported short tile admitted");
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), rows,
                                  tile, pair, NAN, address),
                        "nonfinite short limit admitted");
            }
    std::cout << (available ? "TQ indexed short: mixed 1..8-bit, 112 changed graph replays, bias/limit/nonfinite and "
                              "fallback PASS\n"
                            : "TQ indexed short: unsupported backend fallback PASS\n");
}

static void test_tq_indexed_down(ops::ExpertIndexedDown function) {
    require(function, "TQ indexed Down callback missing");
    if (!optimizations::qwen4::tq_indexed_down_available()) {
        DenseTensor input, output;
        require(!function(nullptr, nullptr, 0, input, output, 0, 0, 0), "missing indexed ABI changed fallback");
        return;
    }
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_INDEXED_DOWN");
    int major = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, mfq_current_cuda_device()));
    const bool available = major >= 8;
    const auto stream = mfq_current_cuda_stream();
    const auto address = reinterpret_cast<std::uintptr_t>(stream);
    for (bool with_bias : {false, true}) {
        ::tyloi::test::packed_tq::Fixture fixture(2048, 512, true, 6, 173);
        auto weight = to_device_tq(fixture.wire(), 512, 0);
        auto view = cuda::tq::view(weight);
        auto bias = random_values({2048}, kFloat32, 173).dense();
        if (with_bias)
            view.bias = bias.data_ptr<float>();
        std::vector<TrellisIndexedWideProjectionJob> jobs(16);
        const auto populate = [&](int step) {
            for (int j = 0; j < 16; ++j) {
                jobs[j].weight = view;
                jobs[j].count = (j + step) % 7 == 0 ? 0 : 5 + (j + step) % 4;
                for (int t = 0; t < 8; ++t) {
                    jobs[j].input_offsets[t] = ((j * 8 + t * 3 + step) % 128) * 512;
                    jobs[j].output_offsets[t] = (j * 8 + t) * 2048;
                }
            }
        };
        populate(0);
        auto metadata =
            cuda::from_blob(jobs.data(), {int64_t(jobs.size() * sizeof(jobs[0]))}, TensorOptions{}.dtype(kUInt8))
                .clone()
                .to(kCUDA);
        auto input = random_values({128, 512}, kFloat16, 51).dense();
        auto actual = cuda::empty({16, 8, 2048}, input.options()), expected = cuda::empty_like(actual);
        if (!available) {
            require(
                !function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), 2048, address),
                "unsupported indexed Down arithmetic admitted");
            require(cudaPeekAtLastError() == cudaSuccess, "unsupported indexed Down left a CUDA error");
            continue;
        }
        const auto candidate = [&] {
            require(
                function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), 2048, address),
                "indexed Down declined supported jobs");
        };
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        cuda::DecodeWindow graph(stream);
        cuda::test::capture_test_window(graph, candidate, [] {});
        require(graph.valid(), "indexed Down graph did not capture");
        for (int replay = 0; replay < 7; ++replay) {
            populate(replay);
            metadata.copy_(
                cuda::from_blob(jobs.data(), {int64_t(jobs.size() * sizeof(jobs[0]))}, TensorOptions{}.dtype(kUInt8)));
            if (replay == 4)
                input.fill_(0);
            else if (replay == 5)
                input.fill_(INFINITY);
            else if (replay == 6)
                input.fill_(NAN);
            else
                input.copy_(random_values({128, 512}, kFloat16, 52 + replay).dense());
            actual.fill_(.25);
            expected.fill_(.25);
            require(mfq_tq_indexed_wide(metadata.data_ptr<TrellisIndexedWideProjectionJob>(), input.data_ptr(),
                                        expected.data_ptr(), 16, 2048, 0, 8, stream) == 0,
                    "indexed baseline launch failed");
            graph.run();
            same(actual, expected);
        }
        const auto saved = jobs;
        for (int bad = 0; bad < 8; ++bad) {
            jobs = saved;
            auto& j = jobs[0];
            j.count = 8;
            if (bad == 0)
                j.weight.columns = 0;
            if (bad == 1)
                j.weight.stored_columns = 544;
            if (bad == 2)
                j.weight.column_offset = 16;
            if (bad == 3)
                j.weight.rows = 2047;
            if (bad == 4)
                j.input_offsets[0] |= 1;
            if (bad == 5)
                j.weight.scales = static_cast<const char*>(j.weight.scales) + 2;
            if (bad == 6)
                j.count = 4;
            if (bad == 7)
                j.weight.words = nullptr;
            require(
                !function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), 2048, address),
                "unsupported indexed job admitted");
        }
        jobs = saved;
        setting.set("0");
        require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), 2048, address),
                "indexed Down opt-out ignored");
        setting.set("1");
        auto odd = cuda::empty({128 * 512 + 1}, input.options()).narrow(0, 1, 128 * 512);
        require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), odd, actual, jobs.size(), 2048, address),
                "odd indexed input admitted");
    }
    std::cout << (available
                      ? "TQ indexed Down: mixed 1..8-bit, 14 changed graph replays, bias/nonfinite and fallback PASS\n"
                      : "TQ indexed Down: unsupported backend fallback PASS\n");
}

void test_tq_residual(models::qwen4::Model& model) {
    const auto saved = model.source;
    auto source = std::make_shared<PackageSource>();
    source->records.push_back({"projection.weight", "TQ", "TQ"});
    model.source = source;
    auto layer = model.layer_factory()();
    layer->device = Device(kCUDA, 0);
    ops::ExpertSpec experts;
    layer->configure_experts(experts);
    require(!experts.gate_up && !experts.down, "GGUF expert callbacks leaked into TQ");
    {
        PackageEnvironment stage("TYLOINFER_QWEN4_TQ_INDEXED_STAGE");
        stage.set("0");
        ops::ExpertSpec disabled;
        layer->configure_experts(disabled);
        require(!disabled.stage_indexed_jobs, "indexed staging opt-out ignored");
    }
    test_tq_indexed_stage(experts);
    test_tq_indexed_short(experts.indexed_short);
    test_tq_indexed_down(experts.indexed_down);
    test_tq_fixed(experts.fixed);
    test_tq_shared_scale(experts.shared_scale);
    test_tq_gdn(*layer);
    for (int hidden : {512, 2048}) {
        const int width = 4 * hidden;
        ops::ResidualWeights weights{random_values({width}, kFloat32, 8), random_values({256, width}, kBFloat16, 11),
                                     random_values({width, 256}, kBFloat16, 19),
                                     random_values({4, width}, kBFloat16, 23)};
        ops::ResidualConfig config{hidden, 4, 1e-6, false, Device(kCUDA, 0)};
        ops::Residual baseline(weights, config);
        layer->configure_residual(config);
        require(config.prepare != nullptr, "TQ GR callback missing");
        require(!config.reuse_projection_input, "GGUF residual reuse leaked into TQ");
        ops::Residual optimized(weights, config);
        const auto compare = [](const auto& a, const auto& b) {
            same(a.mixed, b.mixed);
            same(a.residual, b.residual);
            same(a.gate, b.gate);
        };
        for (int tokens : {1, 2, 7})
            for (auto dtype : {kFloat16, kFloat32}) {
                auto input = random_values({1, tokens, width}, dtype, 67);
                compare(optimized.pre(input), baseline.pre(input));
                if (hidden != 2048 || tokens != 1 || dtype != kFloat32)
                    require(!config.prepare(weights, 4, 1e-6, input, {}, {}).mixed,
                            "TQ GR unsupported shape/dtype did not decline");
                for (auto branch_type : {kFloat16, kFloat32}) {
                    auto branch = random_values({1, tokens, hidden}, branch_type, 31);
                    auto prior = random_values({1, tokens, 4}, kFloat32, 53);
                    compare(optimized.pre_after(branch, input, prior), baseline.pre_after(branch, input, prior));
                    if (tokens == 1 && hidden == 2048 && dtype == kFloat32) {
                        cuda::DecodeWindow graph(mfq_current_cuda_stream());
                        ops::ResidualResult actual;
                        cuda::test::capture_test_window(
                            graph, [&] { actual = optimized.pre_after(branch, input, prior); }, [] {},
                            [&] { actual = {}; });
                        require(graph.valid(), "TQ native GR failed to capture");
                        for (float value : {.013f, -.071f}) {
                            input.dense().fill_(value);
                            graph.run();
                            compare(actual, baseline.pre_after(branch, input, prior));
                        }
                    }
                }
            }
    }
    model.source = saved;
    (void)model.layer_factory();
}
} // namespace model_optimization
