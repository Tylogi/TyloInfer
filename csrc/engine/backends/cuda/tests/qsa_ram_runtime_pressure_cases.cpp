#include "qsa_ram_runtime_cases.h"
#include "engine/state/kv/qsa/session.h"
#include "qsa_capture_fixture.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace qsa_ram_runtime {

void pressure(const std::string& directory) {
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    tyloi::memory::KvOptions policy;
    policy.placement = "auto_ssd";
    policy.ram_limit_set = true;
    policy.ram_limit = 8 << 20;
    executor.init_kv(policy, true);
    constexpr int prompt = 8192, heads = 6, kh = 2, width = 63, iw = 4;
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32),
               h = f.dtype(tyloi::tensor::kFloat16);
    tyloi::cuda::QsaTqCache cache(prompt + 128, heads, kh, width, 1, iw, 64, f, true, 16, directory);
    const auto pool = [&](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
    float recall_center = .125f;
    const auto append = [&](int start, int count, bool move_query) {
        auto values = ::tyloi::cuda::full({1, count, kh, width}, .03125, f),
             query = ::tyloi::cuda::zeros({1, heads, count, width}, h);
        std::vector<float> raw_values(count * iw), iq_values(count * iw);
        for (int i = 0; i < count; ++i) {
            const float x = float((start + i) / 4) / float(prompt / 4);
            raw_values[i * iw] = x;
            raw_values[i * iw + 1] = x * x;
            if (move_query) {
                iq_values[i * iw] = 2 * recall_center;
                iq_values[i * iw + 1] = -1.f;
            }
        }
        auto raw = ::tyloi::cuda::tensor(raw_values, f).reshape({1, count, iw}),
             iq = ::tyloi::cuda::tensor(iq_values, f).reshape({1, count, 1, iw});
        auto positions =
            ::tyloi::cuda::arange(start, start + count, f.dtype(tyloi::tensor::kInt64)).reshape({1, count});
        auto gate = ::tyloi::cuda::zeros({1, count, heads, width}, h),
             destination = ::tyloi::cuda::empty({count, heads, width}, h);
        auto result = cache.forward(query, values, values, iq, raw, positions, pool, false, gate, destination)
                          .to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32)
                          .contiguous();
        for (int64_t i = 0; i < result.numel(); ++i)
            if (std::abs(result.data_ptr<float>()[i] - .015625f) > .001f)
                throw std::runtime_error("RAM/SSD selected attention lost constant-value reconstruction");
    };
    append(0, prompt, false);
    append(prompt, 1, false);
    cache.wait();
    const auto cold = cache.stats();
    std::size_t in_ram = 0;
    for (auto n : cold.blocks_per_tier)
        in_ram += n;
    if (!cold.demotions || in_ram >= cold.blocks || cold.resident_bytes > 7 << 20)
        throw std::runtime_error("Runtime RAM pressure did not quantize and evict to session SSD: demotions=" +
                                 std::to_string(cold.demotions) + " in_ram=" + std::to_string(in_ram) + " blocks=" +
                                 std::to_string(cold.blocks) + " bytes=" + std::to_string(cold.resident_bytes));
    if (cold.resident_bytes > (7 << 20) - (7 << 20) / 64)
        throw std::runtime_error("SSD pressure left no batch margin for fresh KV and hot recalls");
    std::vector<bool> on_ssd;
    {
        const auto state = cache.capture_session(prompt + 1);
        for (const auto& block : state->kv->blocks)
            on_ssd.push_back(!block.image && bool(block.backing));
    } // Do not retain resident readers during promotion.
    // The dot product is 2*center*x - x*x. Aim its peak at the actual cold
    // band, even when maintenance completed at a different prefill boundary.
    std::size_t first = 0, longest = 0, current = 0;
    for (std::size_t id = 0; id < on_ssd.size(); ++id) {
        current = on_ssd[id] ? current + 1 : 0;
        if (current > longest) {
            longest = current;
            first = id + 1 - current;
        }
    }
    if (!longest)
        throw std::runtime_error("Runtime RAM pressure left no SSD block to target");
    recall_center = float(first + longest / 2) / float(prompt / 4);
    const auto before_recall = cache.stats();
    append(prompt + 1, 1, true);
    cache.wait();
    const auto hot = cache.stats();
    if (hot.canonical_read_bytes <= before_recall.canonical_read_bytes)
        throw std::runtime_error("Runtime cold-selection query did not read its SSD candidates");
    const auto promoted = [&] {
        const auto state = cache.capture_session(prompt + 2);
        for (std::size_t id = 0; id < on_ssd.size(); ++id)
            if (on_ssd[id] && state->kv->blocks[id].image)
                return true;
        return false;
    };
    if (hot.promotions <= before_recall.promotions || !promoted())
        throw std::runtime_error("Runtime cold SSD selection did not promote hot KV into RAM");
    append(prompt + 2, 1, true);
    cache.wait();
    for (int host_mode : {4, 8}) {
        // Restore the same mixed-precision images for the eager reference.
        // Exercise changing selections and token data, retained graphs,
        // partial/complete blocks and rollback while SSD images remain live.
        const auto reference_stream = mfq_get_stream_from_pool();
        struct Inputs {
            tyloi::tensor::DenseTensor q, k, v, iq, raw, pos, gate, out;
        };
        std::map<int, Inputs> inputs;
        std::map<std::pair<int, int>, std::unique_ptr<tyloi::cuda::DecodeWindow>> windows;
        for (int n = 1; n <= 8; ++n) {
            auto& x = inputs[n];
            x.q = ::tyloi::cuda::zeros({1, heads, n, width}, h);
            x.k = ::tyloi::cuda::zeros({1, n, kh, width}, h);
            x.v = ::tyloi::cuda::zeros_like(x.k);
            x.iq = ::tyloi::cuda::zeros({1, n, 1, iw}, f);
            x.raw = ::tyloi::cuda::zeros({1, n, iw}, f);
            x.pos = ::tyloi::cuda::zeros({1, n}, f.dtype(tyloi::tensor::kInt64));
            x.gate = ::tyloi::cuda::full({1, n, heads, width}, .31, h);
            x.out = ::tyloi::cuda::empty({n, heads, width}, h);
        }
        int iteration = 0;
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 1, 1, 1, 4}) {
            if (iteration == 6)
                cache.truncate(cache.position() - 3);
            const int64_t start = cache.position();
            auto& x = inputs[n];
            std::vector<float> k(n * kh * width), v(k.size()), q(n * heads * width), r(n * iw), iq(n * iw);
            for (std::size_t i = 0; i < k.size(); ++i) {
                k[i] = .08f * std::sin(float(i) * .13f + iteration);
                v[i] = .1f * std::cos(float(i) * .07f + iteration);
            }
            for (std::size_t i = 0; i < q.size(); ++i)
                q[i] = .2f * std::sin(float(i) * .03f + iteration);
            for (int i = 0; i < n; ++i) {
                r[i * iw] = float(start + i) / prompt;
                r[i * iw + 1] = r[i * iw] * r[i * iw];
                iq[i * iw] = iteration % 2 ? .25f : -.25f;
                iq[i * iw + 1] = iteration % 2 ? -1.f : 1.f;
            }
            x.k.copy_(::tyloi::cuda::tensor(k, f).reshape(x.k.sizes()));
            x.v.copy_(::tyloi::cuda::tensor(v, f).reshape(x.v.sizes()));
            x.q.copy_(::tyloi::cuda::tensor(q, f).reshape(x.q.sizes()));
            x.raw.copy_(::tyloi::cuda::tensor(r, f).reshape(x.raw.sizes()));
            x.iq.copy_(::tyloi::cuda::tensor(iq, f).reshape(x.iq.sizes()));
            x.pos.copy_(::tyloi::cuda::arange(start, start + n, x.pos.options()).reshape({1, n}));
            const auto expected = [&] {
                // A separate stream keeps the oracle out of the live cache's RAM pool.
                const auto state = cache.capture_session(start);
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
                const MfqCudaStreamGuard guard(reference_stream);
                tyloi::cuda::QsaTqCache reference(prompt + 128, heads, kh, width, 1, iw, 64, f, true, 16,
                                                  directory + "/reference");
                reference.restore_session(*state, true);
                return reference.forward(x.q, x.k, x.v, x.iq, x.raw, x.pos, pool, false, x.gate)
                    .to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32)
                    .contiguous();
            }();
            const int kind = cache.device_graph_kind(n);
            if (!kind)
                throw std::runtime_error("SSD disabled its prepared device work");
            if (host_mode == 8 && !cache.graph_task_supported())
                throw std::runtime_error("SSD graph task was unavailable for codec-free backing");
            cache.prepare_decode_tokens(n, true, host_mode);
            auto& window = windows[{n, kind & 3}];
            if (!window)
                window = std::make_unique<tyloi::cuda::DecodeWindow>(mfq_current_cuda_stream());
            if (!window->valid())
                qsa_test::capture(*window, [&] {
                    cache.forward_pending_graph(x.q, x.k, x.v, x.iq, x.raw, x.pos, x.gate, x.out, pool);
                });
            if (window->segments() != (host_mode == 8 ? 1 : 2))
                throw std::runtime_error("SSD QSA graph submission count changed");
            window->run();
            cache.advance_graph(n);
            auto actual = x.out.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
            double error = 0, energy = 0, maximum = 0;
            for (int64_t i = 0; i < actual.numel(); ++i) {
                const double a = actual.data_ptr<float>()[i], b = expected.data_ptr<float>()[i], d = a - b;
                error += d * d;
                energy += b * b;
                maximum = std::max(maximum, std::abs(d));
            }
            if (!std::isfinite(error) || maximum > .002 || error > 5e-4 * std::max(energy, 1e-30))
                throw std::runtime_error("SSD graph/eager mismatch M=" + std::to_string(n) +
                                         " max=" + std::to_string(maximum));
            if (cache.position() != start + n)
                throw std::runtime_error("SSD graph replay changed its logical epoch");
            ++iteration;
        }
        cache.wait();
        std::cout << "QSA RAM/SSD M1..8 host_mode=" << host_mode
                  << " nonconstant Graph/eager parity, retained graphs and rollback PASS\n";
    }
    cache.reset();
    append(0, 3, false);
    cache.wait();
    if (cache.stats().blocks || cache.position() != 3)
        throw std::runtime_error("RAM/SSD reset retained an old logical block");
    std::cout << "QSA RAM runtime 8192-token pressure16->8->4, session SSD, changed indexer query, hot promotion and "
                 "reset PASS\n";
}
} // namespace qsa_ram_runtime
