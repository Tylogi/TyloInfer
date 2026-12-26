#include "engine/backends/cuda/executor/working_set.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/prefill_allocations.h"
#include "engine/backends/cuda/ops/gguf/rows.h"
#include "engine/generation/sequence.h"

#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>

namespace tyloi::cuda {
namespace {
class WorkingSet;
thread_local WorkingSet* active = nullptr;

class WorkingSet final : public tyloi::Executor::Work {
    class Activation final : public tyloi::Executor::Scope {
      public:
        explicit Activation(WorkingSet& owner) : previous_(active), prefill_(owner.layer_) { active = &owner; }
        ~Activation() override { active = previous_; }

      private:
        WorkingSet* previous_;
        PrefillAllocationScope prefill_;
    };

  public:
    explicit WorkingSet(Executor& executor) : executor_(executor) {}
    std::unique_ptr<tyloi::Executor::Scope> enter() override {
        if (&Executor::current() != &executor_)
            throw std::logic_error("prefill work executor is not active");
        return std::make_unique<Activation>(*this);
    }
    void step(const tyloi::LayerEvent& event) override {
        using Phase = tyloi::LayerEvent::Phase;
        using Mode = tyloi::LayerEvent::Mode;
        switch (event.phase) {
        case Phase::begin: {
            if (layer_)
                throw std::logic_error("prefill layer already started");
            if (event.index >= 0)
                executor_.stage_layer(static_cast<std::size_t>(event.index));
            layer_ = true;
            mode_ = event.mode;
            break;
        }
        case Phase::clear:
            if (!layer_)
                throw std::logic_error("prefill layer is not active");
            break;
        case Phase::end:
            if (!layer_)
                throw std::logic_error("prefill layer is not active");
            layer_ = false;
            enabled_ = false;
            break;
        }
    }
    void finish() override {
        if (layer_)
            throw std::logic_error("prefill ended within a layer");
        row_packet_.reset();
    }
    gguf::EagerRowPacket* row_packet() {
        if (!layer_ || mode_ != tyloi::LayerEvent::Mode::single)
            return nullptr;
        if (!row_packet_)
            row_packet_.emplace();
        return &*row_packet_;
    }
    bool enabled() const noexcept { return layer_ && enabled_; }

  private:
    Executor& executor_;
    bool layer_ = false;
    bool enabled_ = false;
    tyloi::LayerEvent::Mode mode_ = tyloi::LayerEvent::Mode::single;
    std::optional<gguf::EagerRowPacket> row_packet_;
};
} // namespace

std::unique_ptr<tyloi::Executor::Work> make_working_set(Executor& executor) {
    return std::make_unique<WorkingSet>(executor);
}
gguf::EagerRowPacket* eager_gguf_row_packet() { return active ? active->row_packet() : nullptr; }
bool decoded_work_active() noexcept { return active && active->enabled(); }
} // namespace tyloi::cuda
