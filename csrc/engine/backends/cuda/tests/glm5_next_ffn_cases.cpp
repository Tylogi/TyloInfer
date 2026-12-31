#include "tq_projection_cases.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/ops/ops.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/moe/metrics.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "routed_resident_overlap_cases.h"
#include "engine/models/glm5_next/forward.h"

namespace tyloi::cuda::test {

void verify_glm5_next_routed_ffn(const std::shared_ptr<encoding::TqTable>& table, Executor& executor) {
    using namespace resident_overlap_detail;
    const tensor::Device device(tensor::kCUDA, 0);
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
    struct Case {
        std::vector<int> gate_up;
        int down;
    };
    std::vector<Case> cases{{{0}, 0}, {{1}, 1}, {{0, 1}, 0}, {{1, 1}, 1}};
    for (const auto& item : cases) {
        auto storage = std::make_shared<weights::RoutedExpertCache>(256 << 10, 8 << 20, 0);
        auto tq = std::make_shared<TqCache>(storage, executor.tq());
        models::Ffn ffn_weights(std::in_place_type<models::Moe>);
        auto& moe = std::get<models::Moe>(ffn_weights);
        for (std::size_t role = 0; role < item.gate_up.size(); ++role)
            moe.gate_up.push_back(bank(storage, tq, table, device, item.gate_up[role],
                                       item.gate_up.size() == 1 ? 2 * width : width, false,
                                       item.gate_up.size() == 1 ? "gate_up"
                                       : role == 0              ? "gate"
                                                                : "up"));
        moe.down = bank(storage, tq, table, device, item.down, width, false, "down");
        auto router =
            cuda::empty({experts, width}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32));
        for (int expert = 0; expert < experts; ++expert)
            for (int column = 0; column < width; ++column)
                router.data_ptr<float>()[expert * width + column] = .001f * (expert + 1) * (column % 3 ? 1.f : -1.f);
        moe.router = tensor::Tensor(std::make_shared<tensor::DenseTensor>(router.to(device)));
        moe.top_k = routes;
        moe.shared.gate_up() = {
            tensor::Tensor(std::make_shared<tensor::DenseTensor>(cuda::full({width, width}, -.0125, options))),
            tensor::Tensor(std::make_shared<tensor::DenseTensor>(cuda::full({width, width}, .025, options)))};
        moe.shared.down() =
            tensor::Tensor(std::make_shared<tensor::DenseTensor>(cuda::full({width, width}, .01, options)));

        for (const double limit : {0.0, .03125})
            for (const int tokens : {1, 3, 64}) {
                moe.swiglu_limit = moe.shared.swiglu_limit = limit;
                auto host_input =
                    cuda::empty({tokens, width}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32));
                for (int row = 0; row < tokens; ++row)
                    for (int column = 0; column < width; ++column)
                        host_input.data_ptr<float>()[row * width + column] =
                            .0125f + .003f * ((row * 7 + column * 3) % 19 - 8);
                auto input = host_input.to(device).to(tensor::kFloat16).contiguous();
                auto project = executor.projector(Executor::current_ffn());
                const auto selected =
                    ::tyloi::ops::topk(tensor::Tensor(project.run(moe.router, input.to(tensor::kFloat32))), routes,
                                       moe.routing, moe.router_bias);
                const auto ids = selected.ids.dense(), scores = selected.weights.dense();
                // Preserve the former model expression as an independent numeric
                // reference: F16 activation operations and F32 route-order sums.
                const auto activate = [&](const tensor::DenseTensor& gate, const tensor::DenseTensor& up) {
                    const auto g = cuda::clamp_max(gate, limit), u = cuda::clamp(up, -limit, limit);
                    return (g * cuda::sigmoid(g)) * u;
                };
                auto packed = project.run(moe.gate_up[0], input, ids);
                if (moe.gate_up.size() == 2)
                    packed = cuda::cat({packed, project.run(moe.gate_up[1], input, ids)}, -1);
                if (limit > 0 && item.gate_up.front() == 0) {
                    const auto projected = packed.to(tensor::kFloat32).cpu();
                    require(std::any_of(projected.data_ptr<float>(), projected.data_ptr<float>() + projected.numel(),
                                        [&](float value) { return value > limit; }),
                            "GLM positive-limit fixture never exercises its clamp");
                }
                const auto hidden = activate(packed.narrow(-1, 0, width), packed.narrow(-1, width, width));
                const auto pairs = project.run(moe.down, hidden, ids);
                auto reduced = cuda::zeros({tokens, width}, options.dtype(tensor::kFloat32));
                for (int route = 0; route < routes; ++route)
                    reduced =
                        reduced + pairs.select(1, route).to(tensor::kFloat32) * scores.select(1, route).unsqueeze(-1);
                const auto shared_hidden =
                    activate(project.run(moe.shared.gate_up()[0], input), project.run(moe.shared.gate_up()[1], input));
                const auto shared = project.run(moe.shared.down(), shared_hidden);
                const auto expected = (reduced.to(pairs.scalar_type()) + shared).contiguous();

                const auto observe_once = [&](const char* phase, auto work) {
                    const std::array request_rows{tokens};
                    weights::PrefillRouteJournal journal(request_rows);
                    storage->attach_prefill(journal);
                    tensor::DenseTensor output;
                    try {
                        output = work();
                        executor.drain();
                    } catch (...) {
                        storage->detach_prefill(journal);
                        throw;
                    }
                    storage->detach_prefill(journal);
                    const auto heat = journal.refill_heat(0, false);
                    if (heat.scores.size() != experts)
                        throw std::runtime_error(
                            std::string("GLM activated FFN did not observe one complete route sample: ") + phase +
                            " roles=" + std::to_string(moe.gate_up.size() + 1) + " tokens=" + std::to_string(tokens) +
                            " limit=" + std::to_string(limit));
                    const auto host_ids = ids.cpu();
                    for (int expert = 0; expert < experts; ++expert)
                        require(std::abs(heat.scores[expert] -
                                         weights::expert_prefill_usage(
                                             std::count(host_ids.data_ptr<std::int32_t>(),
                                                        host_ids.data_ptr<std::int32_t>() + host_ids.numel(), expert),
                                             tokens)) < 1e-6f,
                                "GLM activated FFN sampled each projection separately");
                    return output;
                };
                const auto run = [&] { return glm5_next::feed_forward(ffn_weights, input); };
                const auto actual = observe_once("eager", run);
                close(actual, expected);
                if (limit == 0) {
                    const auto values = actual.to(tensor::kFloat32).cpu();
                    for (std::int64_t i = 0; i < values.numel(); ++i)
                        require(values.data_ptr<float>()[i] == 0.f, "GLM zero limit disabled its unconditional clamp");
                }
                if (tokens > 3)
                    continue;
                executor.drain();
                storage->resize(0);
                auto output = cuda::empty_like(input);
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
                require(window.valid() && window.nodes(), "GLM activated FFN Graph capture is missing");
                const auto& stages = RoutedGraphRegistry::of(window).layers;
                require(stages.size() == 1 && stages.begin()->second->count == moe.gate_up.size() + 1,
                        "GLM routed projections did not share one Graph stage");
                // Capture cold addresses, then restore the admission budget before
                // observing routes. A zero-capacity streamed cache has no learner.
                storage->resize(256 << 10);
                const auto replay = observe_once("replay", [&] {
                    window.run();
                    return output;
                });
                close(replay, expected);
                executor.drain();
                storage->resize(256 << 10);
            }
    }
}

} // namespace tyloi::cuda::test
