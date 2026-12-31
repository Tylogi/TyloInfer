#include "qsa_tq_cache_cases.h"
#include "engine/state/kv/qsa/session.h"
#include "qsa_capture_fixture.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>

namespace qsa_tq_cache_runtime {

void check_pending_commit() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    namespace tq = tyloinfer::qsa;
    constexpr int heads = 2, query_heads = 6, iw = 37, slots = 3, tokens = 16;
    const auto f = tyloi::tensor::TensorOptions{}
                       .device(tyloi::tensor::Device{tyloi::tensor::kCUDA, mfq_current_cuda_device()})
                       .dtype(tyloi::tensor::kFloat32);
    const auto bytes = f.dtype(tyloi::tensor::kUInt8), h = f.dtype(tyloi::tensor::kFloat16);
    const auto checked = [](int error) {
        if (error)
            throw std::runtime_error(cudaGetErrorString(cudaError_t(error)));
    };
    const auto exact = [](const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b, const char* name) {
        const auto x = a.to(tyloi::tensor::kCPU), y = b.to(tyloi::tensor::kCPU);
        if (x.nbytes() != y.nbytes() || std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()))
            throw std::runtime_error(std::string("QSA fused pending commit differs: ") + name);
    };
    for (int width : {17, 128, 256, 257, 512, 1024})
        for (bool input_half : {false, true})
            for (bool image_half : {false, true})
                for (bool rotate_query : {false, true}) {
                    const int padded = width <= 256   ? 256
                                       : width <= 512 ? 512
                                                      : 1024,
                              rows = heads * 4 * (padded / 256);
                    const int image_bytes = image_half ? rows * 512 : ((3 * rows + 3) & ~3) + 256 * rows;
                    std::vector<float> values(std::max(query_heads * width, 4 * iw));
                    for (std::size_t i = 0; i < values.size(); ++i)
                        values[i] = std::sin(float(i) * .13f) * std::ldexp(1.f, int(i % 17) - 8);
                    auto input = gpu::tensor(values, f).to(input_half ? h : f);
                    std::vector<float> signs(padded);
                    for (int i = 0; i < padded; ++i)
                        signs[i] = i % 3 ? 1.f : -1.f;
                    const auto ks = gpu::tensor(signs, f);
                    for (int i = 0; i < padded; ++i)
                        signs[i] = i % 5 ? 1.f : -1.f;
                    const auto vs = gpu::tensor(signs, f);
                    auto position = gpu::zeros({1}, f.dtype(tyloi::tensor::kInt64));
                    struct State {
                        tyloi::tensor::DenseTensor tail_k, tail_v, tail_i, rotated_k, rotated_v, km, vm, pk, pv, views,
                            image, destinations, archive, query;
                    } state[2];
                    for (auto& s : state) {
                        s.tail_k = gpu::zeros({4, heads, width}, f);
                        s.tail_v = gpu::zeros_like(s.tail_k);
                        s.tail_i = gpu::zeros({4, iw}, f);
                        s.rotated_k = gpu::zeros({4, heads, padded}, f);
                        s.rotated_v = gpu::zeros_like(s.rotated_k);
                        s.km = gpu::zeros({rows * 256}, f);
                        s.vm = gpu::zeros_like(s.km);
                        s.pk = gpu::zeros({rows * 256}, h);
                        s.pv = gpu::zeros_like(s.pk);
                        s.views = gpu::zeros({int64_t(tokens / 4 * sizeof(tq::TqBlockView))}, bytes);
                        s.image = gpu::zeros({2 * slots * image_bytes}, bytes);
                        s.destinations = gpu::empty({int64_t(slots * sizeof(tq::TqBlockView))}, bytes);
                        s.archive = gpu::zeros({2 * image_bytes + 8 * iw}, bytes);
                        s.query = gpu::zeros({query_heads * padded}, f);
                        checked((image_half ? tq::tq_initialize_fp16_destinations : tq::tq_initialize_destinations)(
                            s.image.data_ptr<uint8_t>(), s.destinations.data_ptr<tq::TqBlockView>(), image_bytes, slots,
                            mfq_current_cuda_stream()));
                    }
                    gpu::DecodeWindow window[2]{gpu::DecodeWindow(mfq_current_cuda_stream()),
                                                gpu::DecodeWindow(mfq_current_cuda_stream())};
                    const auto execute = [&](int path) {
                        auto& s = state[path];
                        const tq::PendingQuery query{input.data_ptr(), s.query.data_ptr<float>(), query_heads, width,
                                                     input_half};
                        const tq::PendingCommit commit{s.destinations.data_ptr<tq::TqBlockView>(),
                                                       s.archive.data_ptr<uint8_t>(), slots};
                        checked(tq::tq_append_pending(
                            input.data_ptr(), input.data_ptr(), input.data_ptr(), input_half, input_half, input_half,
                            position.data_ptr<int64_t>(), s.tail_k.data_ptr<float>(), s.tail_v.data_ptr<float>(),
                            s.tail_i.data_ptr<float>(), s.rotated_k.data_ptr<float>(), s.rotated_v.data_ptr<float>(),
                            ks.data_ptr<float>(), vs.data_ptr<float>(), s.pk.data_ptr<uint16_t>(),
                            s.pv.data_ptr<uint16_t>(), s.views.data_ptr<tq::TqBlockView>(), heads, width, padded, iw,
                            width, width, mfq_current_cuda_stream(), s.km.data_ptr<float>(), s.vm.data_ptr<float>(),
                            rotate_query ? &query : nullptr, path ? commit : tq::PendingCommit{}));
                        if (!path)
                            checked(tq::tq_finalize_pending(
                                s.km.data_ptr<float>(), s.vm.data_ptr<float>(), s.tail_i.data_ptr<float>(),
                                s.destinations.data_ptr<tq::TqBlockView>(), s.views.data_ptr<tq::TqBlockView>(),
                                position.data_ptr<int64_t>(), s.archive.data_ptr<uint8_t>(), rows, iw, slots,
                                mfq_current_cuda_stream(), true));
                    };
                    for (int token = 0; token < tokens; ++token) {
                        for (std::size_t i = 0; i < values.size(); ++i)
                            values[i] = std::sin(float(i) * .13f + float(token) * .71f) *
                                        std::ldexp(1.f, int((i + token) % 17) - 8);
                        input.copy_(gpu::tensor(values, f).to(input_half ? h : f));
                        position.fill_(int64_t(token));
                        for (int path = 0; path < 2; ++path) {
                            if (!window[path].valid())
                                qsa_test::capture(window[path], [&] { execute(path); });
                            window[path].run();
                        }
                        for (auto member : {&State::tail_k, &State::tail_v, &State::tail_i, &State::rotated_k,
                                            &State::rotated_v, &State::km, &State::vm, &State::pk, &State::pv,
                                            &State::image, &State::archive, &State::query})
                            exact(state[0].*member, state[1].*member, "payload");
                        for (int path = 0; path < 2; ++path) {
                            const auto host = state[path].views.to(tyloi::tensor::kCPU);
                            const auto view = host.data_ptr<tq::TqBlockView>()[token / 4];
                            const auto* key =
                                token % 4 == 3
                                    ? state[path].image.data_ptr<uint8_t>() + 2 * ((token / 4) % slots) * image_bytes
                                    : reinterpret_cast<const uint8_t*>(state[path].pk.data_ptr<uint16_t>());
                            const auto* value =
                                token % 4 == 3 ? key + image_bytes
                                               : reinterpret_cast<const uint8_t*>(state[path].pv.data_ptr<uint16_t>());
                            const unsigned bits = token % 4 == 3 && !image_half ? 254 : 0;
                            if (view.key != key || view.value != value || view.key_bits != bits ||
                                view.value_bits != bits)
                                throw std::runtime_error("QSA pending commit published the wrong image");
                        }
                    }
                }
    std::cout << "QSA fused pending commit payloads, queries, ring slots and graph replays PASS\n";
}

void check_causal_pending_views() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    namespace tq = tyloinfer::qsa;
    constexpr int heads = 2, staged = 12, blocks = 8, count = 6, index_width = 13;
    const auto f = tyloi::tensor::TensorOptions{}
                       .device(tyloi::tensor::Device{tyloi::tensor::kCUDA, mfq_current_cuda_device()})
                       .dtype(tyloi::tensor::kFloat32);
    const auto h = f.dtype(tyloi::tensor::kFloat16), bytes = f.dtype(tyloi::tensor::kUInt8);
    const auto checked = [](int error) {
        if (error)
            throw std::runtime_error(cudaGetErrorString(cudaError_t(error)));
    };
    const auto upload = [&](const auto& values) {
        auto host = gpu::empty({int64_t(values.size() * sizeof(values[0]))}, bytes.device(tyloi::tensor::kCPU));
        std::memcpy(host.data_ptr(), values.data(), host.nbytes());
        return host.to(bytes);
    };
    const auto exact = [](const tyloi::tensor::DenseTensor& actual, const tyloi::tensor::DenseTensor& expected,
                          const std::string& context) {
        const auto host = actual.to(tyloi::tensor::kCPU).contiguous();
        if (host.sizes() != expected.sizes() || host.nbytes() != expected.nbytes() ||
            std::memcmp(host.data_ptr(), expected.data_ptr(), host.nbytes()))
            throw std::runtime_error(context);
    };
    int cases = 0, prefixes = 0;
    for (const int width : {17, 257, 769}) {
        const int padded = width <= 256 ? 256 : width <= 512 ? 512 : 1024;
        const int64_t image_elements = int64_t(heads) * 4 * padded;
        std::vector<float> input(staged * heads * width), key_signs(padded), value_signs(padded);
        for (std::size_t i = 0; i < input.size(); ++i) {
            const int row = int(i) / (heads * width);
            input[i] = (row % 4 == 3 ? 11.f : .3f) * std::sin(float(i) * .137f + .31f) + .000123f;
        }
        const auto keys = gpu::tensor(input, f).reshape({staged, heads, width});
        for (std::size_t i = 0; i < input.size(); ++i)
            input[i] = .7f * std::cos(float(i) * .193f) + input[i] * .11f;
        const auto values = gpu::tensor(input, f).reshape({staged, heads, width});
        for (int d = 0; d < padded; ++d) {
            key_signs[d] = (d % 3) ? 1.f : -1.f;
            value_signs[d] = (d % 5) ? -1.f : 1.f;
        }
        const auto ks = gpu::tensor(key_signs, f), vs = gpu::tensor(value_signs, f);
        const auto positions = gpu::arange(4, 4 + staged, f.dtype(tyloi::tensor::kInt64));
        const auto raw_index = gpu::zeros({index_width}, f);
        auto payload = gpu::zeros({8 * blocks * 16}, bytes);
        for (int phase = 0; phase < 4; ++phase)
            for (int tokens = 2; tokens <= 8; ++tokens) {
                auto tail_k = gpu::zeros({4, heads, width}, f), tail_v = gpu::zeros_like(tail_k);
                auto tail_i = gpu::zeros({4, index_width}, f);
                auto rotated_k = gpu::zeros({4, heads, padded}, f), rotated_v = gpu::zeros_like(rotated_k);
                auto pending_k = gpu::empty({image_elements}, h), pending_v = gpu::empty_like(pending_k);
                auto reference_views = gpu::zeros({int64_t(blocks * sizeof(tq::TqBlockView))}, bytes);
                const bool half_query = (phase & 1) != 0;
                const auto queries =
                    (half_query ? values.to(tyloi::tensor::kFloat16) : values).reshape({heads, staged, width});
                auto reference_q = gpu::empty({staged, heads, padded}, f), rotated_q = gpu::empty_like(reference_q);
                const auto append = [&](int row) {
                    const tq::PendingQuery q{queries.narrow(1, row, 1).data_ptr(),
                                             reference_q.data_ptr<float>() + int64_t(row) * heads * padded, heads,
                                             queries.stride(0), half_query};
                    checked(tq::tq_append_pending(
                        keys.data_ptr<float>() + int64_t(row) * heads * width,
                        values.data_ptr<float>() + int64_t(row) * heads * width, raw_index.data_ptr(), false, false,
                        false, positions.data_ptr<int64_t>() + row, tail_k.data_ptr<float>(), tail_v.data_ptr<float>(),
                        tail_i.data_ptr<float>(), rotated_k.data_ptr<float>(), rotated_v.data_ptr<float>(),
                        ks.data_ptr<float>(), vs.data_ptr<float>(), pending_k.data_ptr<uint16_t>(),
                        pending_v.data_ptr<uint16_t>(), reference_views.data_ptr<tq::TqBlockView>(), heads, width,
                        padded, index_width, width, width, mfq_current_cuda_stream(), nullptr, nullptr, &q));
                };
                for (int row = 0; row < phase; ++row)
                    append(row);
                const auto seed_k = rotated_k.clone(), seed_v = rotated_v.clone();
                const auto seed_k_host = seed_k.to(tyloi::tensor::kCPU), seed_v_host = seed_v.to(tyloi::tensor::kCPU);
                std::vector<tyloi::tensor::DenseTensor> expected_k(tokens), expected_v(tokens);
                for (int row = 0; row < tokens; ++row) {
                    append(phase + row);
                    if ((phase + row) % 4 != 3) {
                        expected_k[row] = pending_k.to(tyloi::tensor::kCPU);
                        expected_v[row] = pending_v.to(tyloi::tensor::kCPU);
                        ++prefixes;
                    }
                }
                const int remainder = (phase + tokens) % 4;
                tyloi::tensor::DenseTensor expected_rotated_k, expected_rotated_v;
                if (remainder) {
                    expected_rotated_k = rotated_k.narrow(0, 0, remainder).to(tyloi::tensor::kCPU).contiguous();
                    expected_rotated_v = rotated_v.narrow(0, 0, remainder).to(tyloi::tensor::kCPU).contiguous();
                }
                auto output_k = gpu::empty({tokens, image_elements}, h), output_v = gpu::empty_like(output_k);
                auto output_views = gpu::empty({int64_t(tokens * count * sizeof(tq::TqBlockView))}, bytes);
                auto committed_k = gpu::empty_like(rotated_k), committed_v = gpu::empty_like(rotated_v);
                for (const int rows : {tokens, 1, 0})
                    for (const bool snapshots : {false, true})
                        for (const uint32_t flags : {0u, 254u, tq::tq_precision_flags(4)}) {
                            const int first = rows == tokens ? 0 : tokens - 1;
                            std::vector<tq::TqBlockView> source(snapshots ? tokens * count : blocks);
                            for (std::size_t i = 0; i < source.size(); ++i)
                                source[i] = {payload.data_ptr<uint8_t>() + i * 8,
                                             payload.data_ptr<uint8_t>() + i * 8 + 4, flags, flags};
                            std::vector<tq::SelectedBlock> selection(std::max(1, rows) * count);
                            for (int query = 0; query < rows; ++query) {
                                const int current = (4 + phase + first + query) / 4;
                                const std::array<tq::SelectedBlock, count> row{
                                    {{0, 15}, {current, 15}, {current, 5}, {current + 1, 15}, {-1, 15}, {current, 0}}};
                                std::copy(row.begin(), row.end(), selection.begin() + query * count);
                            }
                            auto source_views = upload(source), selected = upload(selection);
                            committed_k.fill_(-123.f);
                            committed_v.fill_(-123.f);
                            tq::PendingBatchCausalViews b{};
                            b.append_position = positions.data_ptr<int64_t>() + phase;
                            b.query_positions = rows ? positions.data_ptr<int64_t>() + phase + first : nullptr;
                            b.raw_keys = keys.data_ptr<float>();
                            b.raw_values = values.data_ptr<float>();
                            b.previous_rotated_keys = seed_k.data_ptr<float>();
                            b.previous_rotated_values = seed_v.data_ptr<float>();
                            b.committed_rotated_keys = committed_k.data_ptr<float>();
                            b.committed_rotated_values = committed_v.data_ptr<float>();
                            b.key_signs = ks.data_ptr<float>();
                            b.value_signs = vs.data_ptr<float>();
                            b.source_views = rows ? source_views.data_ptr<tq::TqBlockView>() : nullptr;
                            b.selected = rows ? selected.data_ptr<tq::SelectedBlock>() : nullptr;
                            b.keys = rows ? output_k.data_ptr<uint16_t>() : nullptr;
                            b.values = rows ? output_v.data_ptr<uint16_t>() : nullptr;
                            b.views = rows ? output_views.data_ptr<tq::TqBlockView>() : nullptr;
                            b.tokens = tokens;
                            b.queries = rows;
                            b.heads = heads;
                            b.width = width;
                            b.padded_width = padded;
                            b.selected_blocks = rows ? count : 0;
                            b.source_snapshots = snapshots;
                            if (rows && snapshots) {
                                b.query = {queries.narrow(1, phase + first, rows).data_ptr(),
                                           rotated_q.data_ptr<float>(), heads, queries.stride(0), half_query};
                                b.query_stride = queries.stride(1);
                                rotated_q.fill_(-123.f);
                            }
                            const auto context =
                                "QSA causal pending phase=" + std::to_string(phase) + " M=" + std::to_string(tokens) +
                                " width=" + std::to_string(width) + " rows=" + std::to_string(rows) +
                                " snapshots=" + std::to_string(snapshots) + " flags=" + std::to_string(flags);
                            checked(tq::tq_batch_causal_views(b, mfq_current_cuda_stream()));
                            if (rows && snapshots)
                                exact(rotated_q.narrow(0, 0, rows),
                                      reference_q.narrow(0, phase + first, rows).to(tyloi::tensor::kCPU),
                                      context + " query rotation differs from M1");
                            if (remainder) {
                                exact(committed_k.narrow(0, 0, remainder), expected_rotated_k,
                                      context + " final K rotation differs from M1");
                                exact(committed_v.narrow(0, 0, remainder), expected_rotated_v,
                                      context + " final V rotation differs from M1");
                            }
                            const auto views_host = output_views.to(tyloi::tensor::kCPU);
                            const auto* views = views_host.data_ptr<tq::TqBlockView>();
                            for (int query = 0; query < rows; ++query) {
                                const int row = first + query, current = (4 + phase + row) / 4;
                                if (expected_k[row].defined()) {
                                    exact(output_k.narrow(0, query, 1).reshape({image_elements}), expected_k[row],
                                          context + " K bits differ from M1");
                                    exact(output_v.narrow(0, query, 1).reshape({image_elements}), expected_v[row],
                                          context + " V bits differ from M1");
                                }
                                for (int slot = 0; slot < count; ++slot) {
                                    const int at = query * count + slot;
                                    const auto block = selection[at];
                                    tq::TqBlockView expected;
                                    if (block.id >= 0 && block.token_mask) {
                                        expected = source[snapshots ? at : block.id];
                                        if (expected_k[row].defined() && block.id == current)
                                            expected = {reinterpret_cast<const uint8_t*>(output_k.data_ptr<uint16_t>() +
                                                                                         query * image_elements),
                                                        reinterpret_cast<const uint8_t*>(output_v.data_ptr<uint16_t>() +
                                                                                         query * image_elements),
                                                        0, 0};
                                    }
                                    const auto actual = views[at];
                                    if (actual.key != expected.key || actual.value != expected.value ||
                                        actual.key_bits != expected.key_bits ||
                                        actual.value_bits != expected.value_bits)
                                        throw std::runtime_error(context + " changed canonical/partial view selection");
                                }
                            }
                            exact(source_views, upload(source).to(tyloi::tensor::kCPU),
                                  context + " mutated source views");
                            ++cases;
                        }
                exact(seed_k, seed_k_host, "QSA causal pending mutated seeded K rotations");
                exact(seed_v, seed_v_host, "QSA causal pending mutated seeded V rotations");
            }
    }
    std::cerr << "QSA causal pending M2..8 exact M1 FP16/rotation parity PASS cases=" << cases
              << " partial_prefixes=" << prefixes
              << " phases=4 padded_widths=256,512,1024 history_only=1 last_query_only=1\n";
}

void check_eager_causality(int bits, int heads, int count) {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int width = 256, kv_heads = 2, iw = 16;
    const auto options = tyloi::tensor::TensorOptions{}
                             .device(tyloi::tensor::Device{tyloi::tensor::kCUDA, mfq_current_cuda_device()})
                             .dtype(tyloi::tensor::kFloat32);
    std::vector<float> data(count * kv_heads * width);
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = std::sin(float(i) * .073f) * .37f;
    auto q = gpu::full({1, heads, count, width}, .1875, options.dtype(tyloi::tensor::kFloat16));
    auto iq = gpu::zeros({1, count, 3, iw}, options), raw = gpu::zeros({1, count, iw}, options);
    auto pos = gpu::arange(count, options.dtype(tyloi::tensor::kInt64)).reshape({1, count});
    const auto run = [&](int step) {
        gpu::QsaTqCache cache(64, heads, kv_heads, width, 3, iw, 64, options, false, bits, {}, true);
        auto v = gpu::tensor(data, options).reshape({1, count, kv_heads, width});
        auto out = gpu::empty({1, count, heads * width}, options);
        for (int begin = 0; begin < count; begin += step) {
            const auto n = std::min(step, count - begin);
            auto kv = v.narrow(1, begin, n);
            cache.forward(
                q.narrow(2, begin, n), kv, kv, iq.narrow(1, begin, n), raw.narrow(1, begin, n), pos.narrow(1, begin, n),
                [&](const auto& x, const auto&) { return gpu::zeros({1, x.size(1) / 4, iw}, options); }, false, {},
                out.narrow(1, begin, n));
        }
        return out.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
    };
    const auto baseline = run(count);
    // Do not compare two calls with the same cache history. Only the
    // step-wise execution reads completed blocks back from the archive.
    const auto sequential = run(1);
    for (int64_t i = 0; i < baseline.numel(); ++i) {
        const auto delta = baseline.data_ptr<float>()[i] - sequential.data_ptr<float>()[i];
        if (!std::isfinite(delta) || std::abs(delta) > .002f)
            throw std::runtime_error("QSA precision changed across append boundaries, bits=" + std::to_string(bits));
    }
    for (int i = (count - 1) * kv_heads * width; i < count * kv_heads * width; ++i)
        data[i] += 4.f;
    const auto changed = run(count);
    const auto prefix = (count - 1) * heads * width;
    if (std::memcmp(baseline.data_ptr(), changed.data_ptr(), prefix * sizeof(float)) ||
        !std::memcmp(baseline.data_ptr<float>() + prefix, changed.data_ptr<float>() + prefix,
                     heads * width * sizeof(float)))
        throw std::runtime_error("eager QSA suffix changed the prefix or had no effect on its own row");
}

void check_accepted_prefix_rollback(int bits) {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int maximum = 32, heads = 6, kv_heads = 2, width = 17, index_heads = 3, index_width = 13;
    const auto options = tyloi::tensor::TensorOptions{}
                             .device(tyloi::tensor::Device{tyloi::tensor::kCUDA, mfq_current_cuda_device()})
                             .dtype(tyloi::tensor::kFloat32);
    const auto make_values = [&](std::int64_t count, float frequency, float scale, float shift) {
        std::vector<float> values(static_cast<std::size_t>(count));
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = scale * std::sin(float(i) * frequency + shift) + 0.000123f;
        return gpu::tensor(values, options);
    };
    // Every path slices the same position-indexed inputs. Raw index values
    // deliberately retain FP32 bits that an FP16 archive cannot preserve.
    const auto keys = make_values(maximum * kv_heads * width, .13f, .1f, .07f).reshape({1, maximum, kv_heads, width});
    const auto values = make_values(maximum * kv_heads * width, .17f, .1f, .41f).reshape({1, maximum, kv_heads, width});
    const auto queries = make_values(heads * maximum * width, .023f, .3f, .11f).reshape({1, heads, maximum, width});
    const auto index_queries = make_values(maximum * index_heads * index_width, .093f, .4f, .19f)
                                   .reshape({1, maximum, index_heads, index_width});
    const auto raw_index = make_values(maximum * index_width, .071f, .5f, .29f).reshape({1, maximum, index_width});
    const auto gates = gpu::full({1, maximum, heads, width}, .7, options);
    const auto positions = gpu::arange(maximum, options.dtype(tyloi::tensor::kInt64)).reshape({1, maximum});
    const gpu::QsaTqCache::Pool pool = [&](const auto& raw, const auto& starts) {
        return raw.reshape({1, raw.size(1) / 4, 4, index_width}).mean(2) +
               starts.to(tyloi::tensor::kFloat32).reshape({1, starts.size(-1), 1}) * .0001;
    };
    const auto make_cache = [&] {
        return std::make_unique<gpu::QsaTqCache>(maximum, heads, kv_heads, width, index_heads, index_width, maximum,
                                                 options, false, bits, std::string{}, true);
    };
    const auto graph_append = [&](gpu::QsaTqCache& cache, int start, int count) {
        if (cache.position() != start || !cache.device_graph_kind(count))
            throw std::runtime_error("QSA rollback fixture has an invalid graph boundary");
        const auto q = queries.narrow(2, start, count), k = keys.narrow(1, start, count);
        const auto v = values.narrow(1, start, count), iq = index_queries.narrow(1, start, count);
        const auto raw = raw_index.narrow(1, start, count), pos = positions.narrow(1, start, count);
        const auto gate = gates.narrow(1, start, count);
        auto output = gpu::empty({1, count, heads * width}, options);
        cache.prepare_decode_tokens(count, true);
        gpu::DecodeWindow window(mfq_current_cuda_stream());
        qsa_test::capture(window, [&] { cache.forward_pending_graph(q, k, v, iq, raw, pos, gate, output, pool, pos); });
        window.run();
        cache.advance_graph(count);
        // Retire this graph before another independent cache reuses scratch.
        return output.to(tyloi::tensor::kCPU).contiguous();
    };
    const auto exact_tail = [](const tyloi::tensor::DenseTensor& actual, const tyloi::tensor::DenseTensor& expected,
                               const std::string& context, const char* field) {
        if (actual.defined() != expected.defined())
            throw std::runtime_error(context + " changed " + field + " presence");
        if (!actual.defined())
            return;
        if (actual.scalar_type() != tyloi::tensor::kFloat32 || expected.scalar_type() != tyloi::tensor::kFloat32 ||
            actual.sizes() != expected.sizes() ||
            std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()) != 0)
            throw std::runtime_error(context + " changed exact FP32 " + field);
    };
    int cases = 0, crossing = 0, within_block = 0, double_truncates = 0;
    double worst_error = 0, worst_nmse = 0;
    // Start with a minimal boundary-crossing rejection: phase 2, M2, keep one input.
    for (const int phase : {2, 0, 1, 3}) {
        const int start = 4 + phase;
        auto seed = make_cache();
        seed->forward(queries.narrow(2, 0, start), keys.narrow(1, 0, start), values.narrow(1, 0, start),
                      index_queries.narrow(1, 0, start), raw_index.narrow(1, 0, start), positions.narrow(1, 0, start),
                      pool);
        const auto prefix = seed->capture_session(start);
        for (int count = 2; count <= 8; ++count)
            for (int retained = 1; retained < count; ++retained) {
                const int keep = start + retained;
                const auto context = "QSA accepted-prefix rollback bits=" + std::to_string(bits) +
                                     " phase=" + std::to_string(phase) + " width=" + std::to_string(count) +
                                     " accepted=" + std::to_string(retained - 1);
                auto candidate = make_cache(), reference = make_cache();
                candidate->restore_session(*prefix, false);
                reference->restore_session(*prefix, false);
                // Only candidate sees the rejected suffix. Truncating both caches
                // would let the same lossy reconstruction hide in the reference.
                graph_append(*candidate, start, count);
                auto eager = make_cache();
                eager->restore_session(*prefix, false);
                eager->forward(queries.narrow(2, start, count), keys.narrow(1, start, count),
                               values.narrow(1, start, count), index_queries.narrow(1, start, count),
                               raw_index.narrow(1, start, count), positions.narrow(1, start, count), pool);
                if (count >= 3 && retained < count - 1) {
                    candidate->truncate(start + count - 1);
                    eager->truncate(start + count - 1);
                    ++double_truncates;
                }
                candidate->truncate(keep);
                eager->truncate(keep);
                for (int row = start; row < keep; ++row)
                    graph_append(*reference, row, 1);
                if (candidate->position() != keep || reference->position() != keep)
                    throw std::runtime_error(context + " changed the accepted position");
                const auto actual = candidate->capture_session(keep), expected = reference->capture_session(keep);
                exact_tail(actual->tail_keys, expected->tail_keys, context, "tail keys");
                exact_tail(actual->tail_values, expected->tail_values, context, "tail values");
                exact_tail(actual->tail_index, expected->tail_index, context, "tail index");
                const auto eager_state = eager->capture_session(keep);
                exact_tail(eager_state->tail_keys, expected->tail_keys, context, "eager tail keys");
                exact_tail(eager_state->tail_values, expected->tail_values, context, "eager tail values");
                exact_tail(eager_state->tail_index, expected->tail_index, context, "eager tail index");
                if (keep % 4 && keep / 4 != (start + count) / 4)
                    ++crossing;
                else
                    ++within_block;

                const auto next = graph_append(*candidate, keep, 1), baseline = graph_append(*reference, keep, 1);
                double error = 0, energy = 0, maximum_error = 0;
                for (std::int64_t i = 0; i < next.numel(); ++i) {
                    const double a = next.data_ptr<float>()[i], b = baseline.data_ptr<float>()[i], delta = a - b;
                    error += delta * delta;
                    energy += b * b;
                    maximum_error = std::max(maximum_error, std::abs(delta));
                }
                const double nmse = error / std::max(energy, 1e-30);
                // Completed blocks already use distinct M1/window codec paths.
                // Keep the existing check_batch_graph output bounds; tail state
                // above has the stricter, exact FP32 preservation contract.
                if (!std::isfinite(error) || maximum_error > .002 || nmse > 5e-4)
                    throw std::runtime_error(context + " changed next-token attention: max=" +
                                             std::to_string(maximum_error) + " nmse=" + std::to_string(nmse));
                worst_error = std::max(worst_error, maximum_error);
                worst_nmse = std::max(worst_nmse, nmse);
                ++cases;
            }
    }
    std::cerr << "QSA accepted-prefix rollback PASS bits=" << bits << " cases=" << cases
              << " reconstructed_boundary_cases=" << crossing << " other_cases=" << within_block
              << " double_truncates=" << double_truncates
              << " exact_fp32_tail=1 restored_prefix=1 next_max=" << worst_error << " next_nmse=" << worst_nmse << '\n';
}

void check_async_history(int ram_bits) {
    constexpr int heads = 8, kh = 2, width = 17, iw = 13, length = 260;
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    tyloi::cuda::QsaTqCache cache(512, heads, kh, width, 3, iw, 512, f, false, ram_bits, {}, ram_bits != 0);
    cache.set_budget(16ULL << 20);
    std::vector<float> source(length * kh * width);
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = .04f * std::sin(float(i) * .13f);
    const auto values = ::tyloi::cuda::tensor(source, f).reshape({1, length, kh, width});
    const auto append = [&](int start, int count) {
        auto q = ::tyloi::cuda::zeros({1, heads, count, width}, f);
        auto v = values.narrow(1, start, count);
        return cache.forward(
            q, v, v, ::tyloi::cuda::zeros({1, count, 3, iw}, f), ::tyloi::cuda::zeros({1, count, iw}, f),
            ::tyloi::cuda::arange(start, start + count, f.dtype(tyloi::tensor::kInt64)).reshape({1, count}),
            [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, f); });
    };
    const auto validate = [&](const tyloi::tensor::DenseTensor& output, int end) {
        const auto cpu = output.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
        const auto row = output.numel() / heads / width - 1;
        for (int h = 0; h < heads; ++h)
            for (int d = 0; d < width; ++d) {
                double expected = 0;
                for (int t = 0; t < end; ++t)
                    expected += source[(t * kh + h / (heads / kh)) * width + d] / end;
                const auto actual = cpu.data_ptr<float>()[(row * heads + h) * width + d];
                if (!std::isfinite(actual) || std::abs(actual - expected) > 1.e-3)
                    throw std::runtime_error("Deferred history/reset changed causal attention");
            }
    };
    // Consume an outstanding observation before appending new blocks; no
    // output download or explicit GPU barrier separates these forwards.
    auto first = append(0, 125);
    const auto host_growth = [&](int queries) {
        std::size_t bytes = 0;
        for (const auto& [device, size] : cache.graph_growth(queries))
            if (device.is_cpu())
                bytes += size;
        return bytes;
    };
    // Crossing the observation boundary adds hits only for RAM storage;
    // GPU precision adaptation also needs the attention-mass payload.
    if (host_growth(3) != host_growth(1) + 32 * sizeof(float) * (ram_bits ? 1 : 2))
        throw std::runtime_error("History growth disagrees with its consumed payload");
    auto observed = append(125, 3);
    auto next = append(128, 4);
    validate(next, 132);
    cache.wait();
    const auto updates = cache.stats().updates;
    if (!ram_bits && updates != 1)
        throw std::runtime_error("Deferred history was lost or consumed twice");
    if (cache.stats().blocks != 33)
        throw std::runtime_error("Deferred history changed appended blocks");
    cache.wait();
    if (cache.stats().updates != updates)
        throw std::runtime_error("Repeated wait consumed history twice");
    auto pending = append(132, 128);
    cache.reset();
    if (cache.position() != 0)
        throw std::runtime_error("Reset retained an old observation timeline");
    auto restarted = append(0, 128);
    validate(restarted, 128);
    cache.wait();
    if (!ram_bits && cache.stats().updates != updates + 2)
        throw std::runtime_error("History was lost across reset");
    if (cache.stats().blocks != 32)
        throw std::runtime_error("Reset retained old history blocks");
    // A reset also safely retires queued attention without an observation.
    auto queued = append(128, 4);
    cache.reset();
    auto final = append(0, 4);
    validate(final, 4);
    cache.wait();
    std::cerr << "adaptive QSA deferred history, wait, append growth and queued reset PASS ram_bits=" << ram_bits
              << '\n';
}

} // namespace qsa_tq_cache_runtime
