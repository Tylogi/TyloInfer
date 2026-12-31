#include "qsa_tq_cache_cases.h"
#include "qsa_capture_fixture.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/kernels/hy4_flash/attention.h"
#include "engine/backends/cuda/ops/attention/kv/storage.h"
#include "engine/state/kv/offload.h"
#include "engine/ops/ops.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>

namespace qsa_tq_cache_runtime {

void check_nonzero_attention(int heads, int kh, int width) {
    constexpr int t = 17, iw = 13;
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    std::vector<float> key(t * kh * width), value(key.size()), query(heads * t * width);
    const auto half = [](float x) { return __half2float(__float2half_rn(x)); };
    for (std::size_t i = 0; i < key.size(); ++i) {
        key[i] = half(.05f * std::sin(float(i) * .173f));
        value[i] = half(.1f * std::cos(float(i) * .131f));
    }
    for (std::size_t i = 0; i < query.size(); ++i)
        query[i] = half(4.f * std::sin(float(i) * .283f + .7f));
    auto k = ::tyloi::cuda::tensor(key, f).reshape({1, t, kh, width}).to(tyloi::tensor::kFloat16);
    auto v = ::tyloi::cuda::tensor(value, f).reshape({1, t, kh, width}).to(tyloi::tensor::kFloat16);
    auto q = ::tyloi::cuda::tensor(query, f).reshape({1, heads, t, width}).to(tyloi::tensor::kFloat16);
    tyloi::cuda::QsaTqCache cache(64, heads, kh, width, 3, iw, 32, f);
    // Normalization emits FP32 Q in the real model. The cache explicitly
    // permits tensor-core operands while retaining FP32 accumulation.
    auto output =
        cache
            .forward(q.to(tyloi::tensor::kFloat32), k, v, ::tyloi::cuda::zeros({1, t, 3, iw}, f),
                     ::tyloi::cuda::zeros({1, t, iw}, f),
                     ::tyloi::cuda::arange(0, t, f.dtype(tyloi::tensor::kInt64)).reshape({1, t}),
                     [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, f); })
            .to(tyloi::tensor::kCPU)
            .contiguous();
    tyloi::cuda::QsaTqCache reference_cache(64, heads, kh, width, 3, iw, 32, f);
    auto fp32 = reference_cache
                    .forward(
                        q.to(tyloi::tensor::kFloat32), k, v, ::tyloi::cuda::zeros({1, t, 3, iw}, f),
                        ::tyloi::cuda::zeros({1, t, iw}, f),
                        ::tyloi::cuda::arange(0, t, f.dtype(tyloi::tensor::kInt64)).reshape({1, t}),
                        [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, f); },
                        false, {}, {}, false)
                    .to(tyloi::tensor::kCPU)
                    .contiguous();
    double maximum_error = 0, tensor_core_error = 0;
    for (int row = 0; row < t; ++row)
        for (int h = 0; h < heads; ++h) {
            std::vector<double> scores(row + 1);
            double peak = -1e100, total = 0;
            for (int at = 0; at <= row; ++at) {
                double score = 0;
                for (int d = 0; d < width; ++d)
                    score += query[(h * t + row) * width + d] * key[(at * kh + h / (heads / kh)) * width + d];
                scores[at] = score / std::sqrt(double(width));
                peak = std::max(peak, scores[at]);
            }
            for (auto& score : scores) {
                score = std::exp(score - peak);
                total += score;
            }
            for (int d = 0; d < width; ++d) {
                double expected = 0;
                for (int at = 0; at <= row; ++at)
                    expected += scores[at] * value[(at * kh + h / (heads / kh)) * width + d] / total;
                const auto actual = output.data_ptr<float>()[(row * heads + h) * width + d];
                const auto baseline = fp32.data_ptr<float>()[(row * heads + h) * width + d];
                tensor_core_error = std::max(tensor_core_error, double(std::abs(actual - baseline)));
                if (std::abs(actual - baseline) > 2e-4)
                    throw std::runtime_error("tensor-core QSA differs from FP32 attention on the same quantized KV");
                const double error = std::abs(actual - expected);
                maximum_error = std::max(maximum_error, error);
                // Same relative Affine8 outlier bound as the smaller-amplitude
                // uniform test; the tensor-core-only error is checked separately.
                if (!std::isfinite(actual) || error > 2.5e-3) {
                    std::cerr << "nonzero mismatch token=" << row << " head=" << h << " channel=" << d
                              << " expected=" << expected << " actual=" << actual << " error=" << error << '\n';
                    throw std::runtime_error("nonzero adaptive attention differs from CPU causal reference");
                }
            }
        }
    std::cerr << "adaptive QSA nonzero FP16 attention and padded tensor-core tile PASS heads=" << heads
              << " kv_heads=" << kh << " width=" << width << " max_quantization_error=" << maximum_error
              << " max_tensor_core_error=" << tensor_core_error << '\n';
}
void check_nonzero_attention_geometries() {
    for (int width : {256, 257, 1024})
        check_nonzero_attention(24, 2, width);
    // Exercise a partial second eight-head tile, multiple sixteen-head
    // groups, and padded channels against the independent CPU reference.
    check_nonzero_attention(20, 2, 256);
    check_nonzero_attention(48, 2, 256);
    check_nonzero_attention(36, 2, 257);
    check_nonzero_attention(24, 4, 256);
    check_nonzero_attention(10, 2, 257);
    check_nonzero_attention(12, 2, 1024);
}
void check_packed_decode_windows() {
    namespace tq = tyloinfer::qsa;
    constexpr int heads = 2, width = 256, rows = 4 * heads, images = 8 * 17;
    constexpr int metadata = (2 * rows + (rows + 1) / 2 + 3) & ~3;
    constexpr int stride = (metadata + rows * 256 + 15) & ~15;
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    const auto host = f.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kUInt8);
    std::vector<std::uint8_t> encoded(std::size_t(images) * 2 * stride);
    std::vector<tq::TqBlockView> views(images);
    std::vector<tq::SelectedBlock> selected(images);
    std::uint32_t rng = 0x713b9e21u;
    for (auto& x : encoded) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        x = std::uint8_t(rng);
    }
    for (int image = 0; image < images; ++image)
        for (int kind = 0; kind < 2; ++kind) {
            auto* record = encoded.data() + (image * 2 + kind) * stride;
            std::memset(record + 2 * rows, 0, metadata - 2 * rows);
            for (int row = 0; row < rows; ++row) {
                const auto scale = __float2half_rn(row % 5 == 0 ? 0.f : std::ldexp(1.f, -3 - row % 5));
                std::memcpy(record + 2 * row, &scale, 2);
            }
        }
    auto payload = ::tyloi::cuda::empty({int64_t(encoded.size())}, host);
    std::memcpy(payload.data_ptr(), encoded.data(), encoded.size());
    payload = payload.to(tyloi::tensor::kCUDA);
    const auto upload = [&](const auto& values) {
        auto cpu = ::tyloi::cuda::empty({int64_t(values.size() * sizeof(values[0]))}, host);
        std::memcpy(cpu.data_ptr(), values.data(), size_t(cpu.numel()));
        return cpu.to(tyloi::tensor::kCUDA);
    };
    for (int image = 0; image < images; ++image) {
        const unsigned bits = unsigned(image / 17 + 1), profile = unsigned(image % 17), flags = bits | (profile << 8);
        const auto* start = static_cast<const std::uint8_t*>(payload.data_ptr()) + image * 2 * stride;
        views[image] = {start, start + stride, flags, flags};
        selected[image] = {image, 15};
    }
    auto table = upload(views), selection = upload(selected),
         relative = ::tyloi::cuda::ones({16}, f.dtype(tyloi::tensor::kFloat16));
    auto keys = ::tyloi::cuda::empty({images, heads, 4, width}, f.dtype(tyloi::tensor::kFloat16)),
         values = ::tyloi::cuda::empty_like(keys);
    auto requested = ::tyloi::cuda::empty({images}, f.dtype(tyloi::tensor::kInt32));
    const int status = tq::tq_stage_attention_blocks(
        static_cast<const tq::TqBlockView*>(table.data_ptr()), static_cast<const std::uint16_t*>(relative.data_ptr()),
        static_cast<std::uint16_t*>(keys.data_ptr()), static_cast<std::uint16_t*>(values.data_ptr()), images, heads,
        width, mfq_current_cuda_stream(), static_cast<const tq::SelectedBlock*>(selection.data_ptr()), 1, images,
        requested.data_ptr<std::uint32_t>());
    if (status)
        throw std::runtime_error(cudaGetErrorString(cudaError_t(status)));
    const auto actual_keys = keys.cpu().contiguous(), actual_values = values.cpu().contiguous();
    std::size_t checked = 0;
    for (int image = 0; image < images; ++image)
        for (int kind = 0; kind < 2; ++kind) {
            const int bits = image / 17 + 1, profile = image % 17, state_bits = profile ? profile : 16;
            const auto* record = encoded.data() + (image * 2 + kind) * stride;
            const auto* actual = static_cast<const std::uint16_t*>((kind ? actual_values : actual_keys).data_ptr());
            for (int head = 0; head < heads; ++head)
                for (int token = 0; token < 4; ++token)
                    for (int d = 0; d < width; ++d) {
                        float expected = 0;
                        for (int mode = 0; mode < 4; ++mode) {
                            const int row = head * 4 + mode, total = 256 * bits;
                            std::uint32_t state = 0;
                            const auto* stream = record + metadata + row * 32 * bits;
                            // Read individual circular bits, independently of the GPU's
                            // adjacent-coordinate extraction and word-boundary handling.
                            for (int j = 0; j < state_bits; ++j) {
                                const int bit = ((255 - d) * bits + j) % total;
                                state |= ((stream[bit / 8] >> (bit & 7)) & 1u) << j;
                            }
                            const std::uint32_t product = state * 0x83dcd12du;
                            const unsigned sum =
                                (product & 255) + ((product >> 8) & 255) + ((product >> 16) & 255) + (product >> 24);
                            const auto base =
                                __float2half_rn(std::fma(float(sum + 1024), __half2float(__ushort_as_half(0x1eee)),
                                                         __half2float(__ushort_as_half(0xc931))));
                            __half scale;
                            std::memcpy(&scale, record + 2 * row, 2);
                            const float value = __half2float(__float2half_rn(__half2float(base) * __half2float(scale)));
                            const int parity = ((token & mode) & 1) ^ (((token & mode) >> 1) & 1);
                            expected += (parity ? -.5f : .5f) * value;
                        }
                        const auto offset = ((std::size_t(image) * heads + head) * 4 + token) * width + d;
                        if (actual[offset] != __half_as_ushort(__float2half_rn(expected)))
                            throw std::runtime_error("Packed KV decode differs from circular-bit/H4 CPU reference");
                        ++checked;
                    }
        }
    std::cerr << "packed KV adjacent decode bits1..8/state0..16, wrap/three-word windows, zero scales and H4 exact "
                 "PASS values="
              << checked << '\n';
}
void check_shared_ram_kv_growth() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    memory::KvOffloadConfig policy;
    policy.device = tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    policy.buffer_bytes = policy.gpu_budget_bytes = 8192;
    policy.ram_budget_bytes = 4096;
    policy.preallocate = true;
    policy.ssd_enabled = false;
    policy.grow_ram = true;
    const auto store = std::make_shared<state::KvOffloadStore>(policy);
    state::KvOffloadSequence first(store, 32, 64), second(store, 32, 64);
    std::vector<float> contents(4 * 64 * 32, 3.0f);
    std::fill_n(contents.begin(), 128 * 32, 2.0f);
    const auto rows = ops::reshape(ops::cast(ops::tensor(contents, policy.device), tyloi::tensor::kFloat16), {256, 32});
    first.append(ops::slice(rows, 0, 0, 128));
    second.append(ops::slice(rows, 0, 128, 256));
    const auto allocated = [&] {
        for (const auto& [name, value] : store->metrics())
            if (name == "qsa_kv_ram_bytes")
                return value;
        throw std::logic_error("missing shared RAM KV metric");
    };
    if (allocated() <= policy.ram_budget_bytes)
        throw std::runtime_error("shared RAM KV did not grow");
    const auto restored = second.range_host(31, 66).dense();
    const auto values = ops::cast(restored, tyloi::tensor::kFloat32).dense();
    for (std::int64_t i = 0; i < values.numel(); ++i)
        if (values.data_ptr<float>()[i] != 3.0f)
            throw std::runtime_error("shared RAM KV data changed while growing");
    const std::array<std::int64_t, 2> selected{65, 31};
    const std::array slices{state::KvOffloadSequence::GatherSlice{&first, selected, 0},
                            state::KvOffloadSequence::GatherSlice{&second, selected, 4}};
    auto live = first.gather_workspace(6);
    const auto workspace =
        store->find_graph_gather(state::KvOffloadStore::gather_layout(6, 32, tyloi::tensor::kFloat16));
    if (workspace != live)
        throw std::runtime_error("graph plan did not retain its KV gather workspace");
    live.reset();
    const auto layout = state::KvOffloadStore::gather_layout(12, 32, tyloi::tensor::kFloat16);
    (void)first.gather_workspace(layout.rows);
    const auto bytes = store->graph_workspace_bytes();
    store->reclaim_idle_gathers();
    if (store->graph_workspace_bytes() + layout.gpu_bytes() != bytes || first.gather_workspace(6) != workspace)
        throw std::runtime_error("reclaiming KV gather memory released a live workspace");
    first.gather_into(slices, *workspace);
    const auto gathered =
        ops::cast(workspace->rows.relocated(tyloi::tensor::Device{tyloi::tensor::kCPU}), tyloi::tensor::kFloat32)
            .dense();
    for (auto [offset, expected] : {std::pair{0, 2.0f}, std::pair{4, 3.0f}})
        for (int i = 0; i < 64; ++i)
            if (gathered.data_ptr<float>()[offset * 32 + i] != expected)
                throw std::runtime_error("batched KV gather mixed independent sequences");
    const auto options = tyloi::tensor::TensorOptions{}.device(policy.device);
    const auto tokens = gpu::arange(4, 6, options.dtype(tyloi::tensor::kFloat32))
                            .to(tyloi::tensor::kFloat16)
                            .reshape({2, 1, 1})
                            .expand({2, 1, 32})
                            .contiguous();
    const auto ids =
        gpu::tensor(std::vector<std::int64_t>{65, -1, 128, 31, 128, -1}, options.dtype(tyloi::tensor::kInt64))
            .to(tyloi::tensor::kInt32)
            .reshape({2, 1, 3});
    const auto positions = gpu::full({2, 1}, 128, options.dtype(tyloi::tensor::kInt64));
    const std::array lanes{&first, &second};
    const auto staged = gpu::ops::stage_selected_kv(lanes, tokens, ids, 3, 1, 0, positions);
    const auto remapped = staged.indices.to(tyloi::tensor::Device{tyloi::tensor::kCPU}).contiguous();
    const auto lengths = staged.lengths.to(tyloi::tensor::Device{tyloi::tensor::kCPU});
    const std::array<std::int32_t, 6> expected_ids{0, -1, 1, 0, 1, -1};
    if (first.position() != 129 || second.position() != 129 ||
        !std::equal(expected_ids.begin(), expected_ids.end(), remapped.data_ptr<std::int32_t>()) ||
        lengths.data_ptr<std::int32_t>()[0] != 2 || lengths.data_ptr<std::int32_t>()[1] != 2)
        throw std::runtime_error("batched KV staging remapped selections incorrectly");
    const auto merged =
        staged.rows.to(tyloi::tensor::Device{tyloi::tensor::kCPU}, tyloi::tensor::kFloat32).contiguous();
    const auto* staged_values = merged.data_ptr<float>();
    if (staged_values[0] != 2.0f || staged_values[32] != 4.0f || staged_values[96] != 3.0f ||
        staged_values[128] != 5.0f)
        throw std::runtime_error("batched KV staging returned the wrong values");
    const auto invalid = gpu::full({2, 1, 3}, 129, options.dtype(tyloi::tensor::kInt32));
    invalid.select(0, 1).fill_(130);
    bool rejected = false;
    try {
        (void)gpu::ops::stage_selected_kv(lanes, tokens, invalid, 3, 1, 0,
                                          gpu::full({2, 1}, 129, options.dtype(tyloi::tensor::kInt64)));
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    if (!rejected || first.position() != 129 || second.position() != 129)
        throw std::runtime_error("failed batched KV staging retained partial appends");
    const auto appended = gpu::arange(6, 10, options.dtype(tyloi::tensor::kFloat32))
                              .to(tyloi::tensor::kFloat16)
                              .reshape({2, 2, 1})
                              .expand({2, 2, 32})
                              .contiguous();
    const auto windows =
        gpu::tensor(std::vector<std::int64_t>{65, 129, 65, 130, 31, 129, 31, 130}, options.dtype(tyloi::tensor::kInt64))
            .to(tyloi::tensor::kInt32)
            .reshape({2, 2, 2});
    const auto window_positions =
        gpu::arange(129, 131, options.dtype(tyloi::tensor::kInt64)).reshape({1, 2}).expand({2, 2}).contiguous();
    const auto joint = gpu::ops::stage_selected_kv(lanes, appended, windows, 3, 1, 0, window_positions);
    const auto compact = joint.indices.to(tyloi::tensor::Device{tyloi::tensor::kCPU}).contiguous();
    const auto joint_lengths = joint.lengths.to(tyloi::tensor::Device{tyloi::tensor::kCPU});
    const std::array<std::int32_t, 8> compact_ids{0, 1, 0, 2, 0, 1, 0, 2};
    if (first.position() != 131 || second.position() != 131 ||
        !std::equal(compact_ids.begin(), compact_ids.end(), compact.data_ptr<std::int32_t>()) ||
        joint_lengths.data_ptr<std::int32_t>()[0] != 3 || joint_lengths.data_ptr<std::int32_t>()[1] != 3)
        throw std::runtime_error("batched KV verification did not reuse selected rows");
    const auto joint_rows =
        joint.rows.to(tyloi::tensor::Device{tyloi::tensor::kCPU}, tyloi::tensor::kFloat32).contiguous();
    const std::array<float, 6> expected_rows{2, 6, 7, 3, 8, 9};
    for (std::size_t row = 0; row < expected_rows.size(); ++row)
        if (joint_rows.data_ptr<float>()[row * 32] != expected_rows[row])
            throw std::runtime_error("batched KV verification mixed independent sequences");
    second.reset();
    first.reset();
    if (allocated() != policy.ram_budget_bytes)
        throw std::runtime_error("shared RAM KV retained empty growth slabs");
}

void check_staged_ram_kv_graph() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int batch = 4, tokens = 2, width = 32, capacity = 3;
    for (const auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kInt32}) {
        memory::KvOffloadConfig policy;
        policy.device = tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
        policy.buffer_bytes = policy.gpu_budget_bytes = 8192;
        policy.ram_budget_bytes = 4096;
        policy.preallocate = policy.ram_preallocated = true;
        policy.ssd_enabled = false;
        auto store = std::make_shared<state::KvOffloadStore>(policy);
        std::array owners{
            state::KvOffloadSequence(store, width, 3, dtype), state::KvOffloadSequence(store, width, 3, dtype),
            state::KvOffloadSequence(store, width, 3, dtype), state::KvOffloadSequence(store, width, 3, dtype)};
        const std::array lanes{&owners[0], &owners[1], &owners[2], &owners[3]};
        if (!std::ranges::all_of(lanes, [&](auto* lane) { return lane->supports_staged_host_append(dtype); }))
            throw std::logic_error("segmented KV fixture did not select host staging");
        const auto options = tyloi::tensor::TensorOptions{}.device(policy.device);
        auto encoded = gpu::zeros({batch, tokens, width}, options.dtype(dtype));
        auto selected = gpu::empty({batch, tokens, capacity}, options.dtype(tyloi::tensor::kInt32));
        auto positions = gpu::empty({batch, tokens}, options.dtype(tyloi::tensor::kInt64));
        auto output = gpu::empty({batch, capacity, width}, encoded.options());
        gpu::ops::SelectedKvRows staged;
        const auto set_inputs = [&](int start) {
            const auto previous = std::max(0, start - 1);
            const std::vector<std::int64_t> ids{previous, start, -1, previous, start + 1, start};
            selected.copy_(gpu::tensor(ids, options.dtype(tyloi::tensor::kInt64))
                               .to(tyloi::tensor::kInt32)
                               .reshape({1, tokens, capacity})
                               .expand(selected.sizes()));
            positions.copy_(gpu::arange(start, start + tokens, options.dtype(tyloi::tensor::kInt64))
                                .reshape({1, tokens})
                                .expand(positions.sizes()));
            for (int lane = 0; lane < batch; ++lane)
                for (int token = 0; token < tokens; ++token)
                    encoded.select(0, lane).select(0, token).fill_(lane * 16 + start + token + 1);
        };
        set_inputs(0);
        gpu::DecodeWindow window(mfq_current_cuda_stream());
        qsa_test::capture(window, [&] {
            staged = gpu::ops::stage_selected_kv(lanes, encoded, selected, capacity, 1, 0, positions);
            output.copy_(staged.rows);
        });
        if (gpu::MappedHostExchange::supported(policy.device.index) && window.segments() != 1)
            throw std::runtime_error("mapped RAM KV added a graph segment");
        for (int start = 0; start < 6; start += tokens) {
            set_inputs(start);
            window.run();
            const auto result = output.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
            const auto remapped = staged.indices.to(tyloi::tensor::kCPU);
            const auto lengths = staged.lengths.to(tyloi::tensor::kCPU);
            const std::array<std::int32_t, 6> expected_indices =
                start ? std::array<std::int32_t, 6>{0, 1, -1, 0, 2, 1} : std::array<std::int32_t, 6>{0, 0, -1, 0, 1, 0};
            for (int lane = 0; lane < batch; ++lane) {
                const auto length = lengths.data_ptr<std::int32_t>()[lane];
                if (length != (start ? 3 : 2) ||
                    !std::equal(expected_indices.begin(), expected_indices.end(),
                                remapped.data_ptr<std::int32_t>() + lane * tokens * capacity))
                    throw std::runtime_error("segmented RAM KV changed the selected indices");
                const std::array<int, 3> expected{std::max(0, start - 1), start + (start == 0), start + 1};
                for (int row = 0; row < length; ++row)
                    if (result.data_ptr<float>()[(lane * capacity + row) * width] != lane * 16 + expected[row] + 1)
                        throw std::runtime_error("segmented RAM KV gathered invalid bytes");
                const auto history =
                    ops::cast(owners[lane].range_host(0, start + tokens), tyloi::tensor::kFloat32).dense();
                for (int row = 0; row < start + tokens; ++row)
                    if (history.data_ptr<float>()[row * width] != lane * 16 + row + 1)
                        throw std::runtime_error("reusing a staged KV buffer changed earlier rows");
            }
        }
        const auto metrics = store->metrics();
        const auto d2h =
            std::ranges::find_if(metrics, [](const auto& item) { return item.first == "qsa_kv_d2h_bytes"; });
        if (d2h == metrics.end() || d2h->second != 3 * encoded.nbytes())
            throw std::runtime_error("segmented RAM KV did not account for its D2H bytes");
        set_inputs(6);
        selected.select(0, batch - 1).fill_(8);
        bool rejected = false;
        try {
            window.run();
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        if (!rejected || std::ranges::any_of(owners, [](const auto& lane) { return lane.position() != 6; }))
            throw std::runtime_error("failed segmented RAM KV read retained a partial append");
    }
}

void check_graph_signal_completion() {
    tyloi::cuda::DecodeWindow window(false);
    auto signal = window.signal();
    const auto read = [&] {
        std::uint32_t value = 0;
        const auto result = cudaMemcpy(&value, signal->admission_flag(), sizeof(value), cudaMemcpyDeviceToHost);
        if (result != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(result));
        return value;
    };
    signal->reset();
    signal->publish(true);
    signal->cancel();
    if (read() != 1)
        throw std::runtime_error("graph cancellation changed a published phase");
    signal->reset();
    signal->cancel();
    signal->publish(true);
    if (read() != 2)
        throw std::runtime_error("graph publication changed a cancelled phase");
    if (signal->probe_transfer_signal()) {
        signal->reset();
        signal->publish(false, true);
        signal->cancel();
        {
            const auto scope = window.transfer_scope();
            const auto result = cudaStreamSynchronize(mfq_current_cuda_stream());
            if (result != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(result));
        }
        if (read() != 1)
            throw std::runtime_error("graph cancellation changed a queued publication");
    }
}
void check_latent_query_storage() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int tokens = 32, heads = 16, width = 576, value_width = 512, cache = 128;
    const auto device = tyloi::tensor::Device{tyloi::tensor::kCUDA, mfq_current_cuda_device()};
    const auto options = tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kFloat32);
    auto query = (gpu::remainder(gpu::arange(0, heads * tokens * width, options), 101) * 0.0137 - 0.75)
                     .reshape({1, heads, tokens, width});
    const auto keys = (gpu::remainder(gpu::arange(0, cache * width, options), 73) * 0.03125 - 1.0625)
                          .to(tyloi::tensor::kFloat16)
                          .reshape({1, cache, width});
    const auto selections = gpu::arange(-1, 63, options.dtype(tyloi::tensor::kInt32))
                                .reshape({1, 1, 64})
                                .expand({1, tokens, 64})
                                .contiguous();
    const auto sinks = gpu::full({heads}, -1, options);
    const auto evaluate = [&](const tyloi::tensor::DenseTensor& input) {
        return gpu::hy4_flash::selected_attention(input, keys, selections, sinks, value_width, 0.125)
            .to(tyloi::tensor::Device{tyloi::tensor::kCPU});
    };
    const auto reduced = evaluate(query.to(tyloi::tensor::kFloat16));
    const auto expanded = evaluate(query);
    if (reduced.nbytes() != expanded.nbytes() ||
        std::memcmp(reduced.data_ptr(), expanded.data_ptr(), expanded.nbytes()) != 0)
        throw std::runtime_error("Reduced latent query storage changed MMA output");
}

void check_latent_windows() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int batch = 2, heads = 32, width = 576, value_width = 512, capacity = 197;
    const auto device = tyloi::tensor::Device{tyloi::tensor::kCUDA, mfq_current_cuda_device()};
    const auto options = tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kFloat32);
    const auto keys = (gpu::remainder(gpu::arange(0, batch * capacity * width, options), 79) * 0.0234375 - 0.875)
                          .to(tyloi::tensor::kFloat16)
                          .reshape({batch, capacity, width});
    const auto sinks = gpu::full({heads}, -1, options);
    for (const int tokens : {1, 3, 33}) {
        const auto query =
            (gpu::remainder(gpu::arange(0, batch * heads * tokens * width, options), 101) * 0.0137 - 0.75)
                .to(tyloi::tensor::kFloat16)
                .reshape({batch, heads, tokens, width});
        for (const bool ring : {false, true}) {
            for (const int window : {97, 129}) {
                auto host =
                    gpu::empty({batch, tokens},
                               tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt64));
                for (int i = 0; i < tokens; ++i) {
                    host.data_ptr<std::int64_t>()[i] = i + 3;
                    host.data_ptr<std::int64_t>()[tokens + i] = (ring ? 3 * capacity + 5 : capacity - tokens) + i;
                }
                const auto positions = host.to(device);
                const auto indices =
                    gpu::hy4_flash::latent_indices(query, {}, positions, 1, window, ring ? capacity : 0, false);
                const auto expected =
                    gpu::hy4_flash::selected_attention(query, keys, indices, sinks, value_width, 0.0625)
                        .to(tyloi::tensor::Device{tyloi::tensor::kCPU});
                const auto actual = gpu::hy4_flash::latent_attention(query, keys, {}, positions, sinks, 1, window, ring,
                                                                     false, value_width, 0.0625)
                                        .to(tyloi::tensor::Device{tyloi::tensor::kCPU});
                for (std::int64_t i = 0; i < expected.numel(); ++i) {
                    const auto a = actual.data_ptr<float>()[i], e = expected.data_ptr<float>()[i];
                    if (!std::isfinite(a) || std::abs(a - e) > 0.001f)
                        throw std::runtime_error("Implicit latent window differs from explicit indices");
                }
            }
        }
    }
}

} // namespace qsa_tq_cache_runtime
