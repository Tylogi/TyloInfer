#include "routed_expert_cases.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "routed_resident_overlap_cases.h"

namespace tyloi::cuda::test {

void verify_routed_transfer_chain(const std::shared_ptr<encoding::TqTable>& table, Executor& executor) {
    using namespace resident_overlap_detail;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
    std::vector<std::array<int, 3>> formats{{0, 0, 0}, {0, 1, 0}, {1, 1, 1}};
    for (const auto& format : formats) {
        std::weak_ptr<weights::RoutedExpertCache> lifetime;
        {
            constexpr int tokens = 2;
            auto cache = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
            lifetime = cache;
            auto tq = std::make_shared<TqCache>(cache, executor.tq());
            const std::array gate_up{bank(cache, tq, table, device, format[0], width, false, "gate"),
                                     bank(cache, tq, table, device, format[1], width, false, "up")};
            const auto down = bank(cache, tq, table, device, format[2], width, false, "down");
            std::size_t budget = 0;
            for (const auto& weight : {gate_up[0], gate_up[1], down})
                budget += weights::routed_upload_stride(weights::expert_images(weight, device)->bytes(0));
            auto input = cuda::full({tokens, width}, .0125, options);
            auto first_ids = cuda::zeros({tokens, 1}, options.dtype(tensor::kInt32));
            auto second_ids = first_ids.clone();
            auto scores = cuda::full({tokens, 1}, .3, options.dtype(tensor::kFloat32));
            auto output = cuda::empty_like(input);
            const auto layer = [&](const tensor::DenseTensor& value, const tensor::DenseTensor& ids, int visit) {
                auto pairs = ::tyloi::ops::routed_activated_pairs(
                    gate_up, down, ids, value,
                    [](const tensor::DenseTensor& gate, const tensor::DenseTensor& up) {
                        return cuda::silu(gate) * up;
                    },
                    0, tokens, visit, 2);
                require(pairs.defined(), "transfer chain did not use public routed projections");
                return moe_weighted_reduce_cuda(pairs, scores);
            };
            const auto run = [&] {
                auto intermediate = layer(input, first_ids, 0);
                // Keep arbitrary fixture scales in the F16 range across both
                // layers while preserving their data and stream dependency.
                intermediate = intermediate / (intermediate.abs() + 1.f) * .0125f;
                return layer(intermediate, second_ids, 1);
            };
            DecodeWindow window(mfq_current_cuda_stream());
            auto capture = window.begin_capture();
            while (capture->next()) {
                bool warm;
                try {
                    output.copy_(run());
                    warm = capture->finish();
                } catch (...) {
                    if (!capture->retry(std::current_exception()))
                        throw;
                    warm = true;
                }
                if (warm) {
                    capture->pause();
                    capture->resume();
                }
            }
            capture->complete();
            capture.reset();
            const auto& stages = RoutedGraphRegistry::of(window);
            require(window.valid() && stages.layers.size() == 2,
                    "repeated expert banks lost an independent visit in the graph");
            cache->resize(budget);
            for (const auto selected : {std::pair{0, 0}, {1, 1}, {1, 1}, {2, 2}, {2, 2}, {0, 3}}) {
                first_ids.fill_(selected.first);
                second_ids.fill_(selected.second);
                input.fill_(.0125 + selected.first * .001);
                const auto expected = run().clone();
                executor.drain();
                cache->resize(0);
                cache->resize(budget);
                window.run();
                executor.drain();
                close(output, expected);
                for (const auto& [key, value] : cache->metrics())
                    if (key == "resident_expert_cache_bytes")
                        require(value <= double(budget), "chained graph exceeded the shared expert budget");
            }
            second_ids.fill_(99);
            bool rejected = false;
            try {
                window.run();
            } catch (const std::out_of_range&) {
                rejected = true;
            }
            require(rejected, "chained graph accepted an invalid second-layer expert");
            executor.drain();
        }
        executor.drain();
        require(lifetime.expired(), "failed chained graph retained expert cache owners");
    }
    std::cout << "public routed transfer chain: shared banks, ordered consumers, changing routes, second-layer failure "
                 "PASS\n";
}

} // namespace tyloi::cuda::test
