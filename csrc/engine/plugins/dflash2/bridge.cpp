#include "engine/plugins/dflash2/bridge.h"
#include "engine/plugins/cuda.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/ops/ops.h"
#include "engine/models/common/block_planner.h"
#include <cstddef>
#include <iostream>

namespace tyloi::optimizations::dflash2 {
namespace {
using models::MtpState;
using models::dflash2::Draft;
using models::dflash2::State;

class OptimizedDraft final : public Draft, public models::BlockPlanner {
  public:
    OptimizedDraft(const models::CausalModel& target, const models::dflash2::Config& config, Device device,
                   const TyloInferDFlash2V1& api)
        : Draft(target, config, device), api_(api) {}

    Tensor conditional_scores(MtpState& value, const Tensor& anchor, int depth, bool greedy) const override {
        return select(value, anchor, depth, greedy ? TYLOINFER_DFLASH2_CONFIDENCE : TYLOINFER_DFLASH2_EDGES);
    }

    int initial_width(int maximum, int lanes) const noexcept override {
        return api_.struct_size >= offsetof(TyloInferDFlash2V1, plan_with_history) && api_.initial_width
                   ? api_.initial_width(maximum, lanes)
                   : maximum;
    }

    int verification_width(std::span<const std::int64_t> walk, int remaining, double short_ms, double full_ms,
                           std::uint64_t prefix_hits, std::uint64_t prefix_trials) const noexcept override {
        if (api_.struct_size >= sizeof(api_) && api_.plan_with_history)
            return api_.plan_with_history(walk.data(), int(walk.size()), remaining, short_ms, full_ms, prefix_hits,
                                          prefix_trials);
        if (api_.struct_size < offsetof(TyloInferDFlash2V1, initial_width) || !api_.verification_width)
            return 0;
        return api_.verification_width(walk.data(), int(walk.size()), remaining, short_ms, full_ms);
    }

  private:
    Tensor greedy_window(MtpState& value, const Tensor& anchor, int depth) const override {
        return select(value, anchor, depth, TYLOINFER_DFLASH2_WINDOW);
    }

    Tensor select(MtpState& value, const Tensor& anchor, int depth, uint32_t mode) const {
        auto& s = state<State>(value);
        if (!s.compact.defined() || s.row || depth < 1 || depth != s.compact.size(0) || !anchor.defined() ||
            anchor.numel() != 1 || anchor.scalar_type() != ScalarType::int64 || anchor.device() != device)
            throw std::logic_error("invalid draft candidate block");
        const auto stream = cuda::current_stream(device.index);
        const int count = config.candidates;
        const bool staged = successor.is_cpu();
        const auto& rows = staged ? s.successor_rows : successor;
        auto output = mode == TYLOINFER_DFLASH2_EDGES
                          ? ops::empty({1 + (depth - 1) * count, count}, anchor.options())
                          : ops::empty({1, depth + (mode == TYLOINFER_DFLASH2_WINDOW)}, anchor.options());
        for (const auto& tensor : {s.compact, s.selector, anchor.dense(), predecessor, rows, output.dense()})
            tensor.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        const TyloInferDFlash2BlockV1 block{s.compact.data_ptr<int64_t>(),
                                            anchor.dense().data_ptr<int64_t>(),
                                            predecessor.data_ptr<uint16_t>(),
                                            rows.data_ptr<uint16_t>(),
                                            s.selector.data_ptr<float>(),
                                            output.dense().data_ptr<int64_t>(),
                                            stream.stream(),
                                            depth,
                                            count,
                                            config.rank,
                                            config.vocabulary,
                                            staged,
                                            mode};
        char error[256]{};
        const auto result = api_.select_cuda(&block, error, sizeof(error));
        if (result == 0) {
            if (mode == TYLOINFER_DFLASH2_WINDOW)
                return Draft::greedy_window(value, anchor, depth);
            return Draft::conditional_scores(value, anchor, depth, mode == TYLOINFER_DFLASH2_CONFIDENCE);
        }
        if (result != 1)
            throw std::runtime_error(std::string("DFlash2 selector failed: ") + error);
        s.row = depth;
        return output;
    }

    const TyloInferDFlash2V1& api_;
};
} // namespace

bool selected(const Draft& draft) noexcept { return dynamic_cast<const OptimizedDraft*>(&draft) != nullptr; }

const TyloInferDFlash2V1* resolve() noexcept {
    if (plugins::cuda_selection() == "off")
        return nullptr;
    const auto* api = static_cast<const TyloInferDFlash2V1*>(
        plugins::cuda_interface("dflash2", TYLOINFER_DFLASH2_INTERFACE, TYLOINFER_DFLASH2_INTERFACE_VERSION));
    if (!api || api->struct_size < offsetof(TyloInferDFlash2V1, verification_width) ||
        api->version != TYLOINFER_DFLASH2_INTERFACE_VERSION || !api->select_cuda)
        return nullptr;
    return api;
}

std::unique_ptr<Draft> make_draft(const models::CausalModel& target, const models::dflash2::Config& config,
                                  Device device) {
    const auto* api = device.is_cuda() ? resolve() : nullptr;
    if (api && plugins::cuda_selection() != "auto")
        throw std::invalid_argument("TYLOINFER_MODEL_OPTIMIZATIONS must be auto or off");
    std::cerr << "draft_optimization=" << (api ? "dflash2" : "generic") << '\n';
    if (api)
        return std::make_unique<OptimizedDraft>(target, config, device, *api);
    return std::make_unique<Draft>(target, config, device);
}
} // namespace tyloi::optimizations::dflash2
