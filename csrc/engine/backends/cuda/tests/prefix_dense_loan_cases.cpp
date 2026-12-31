#include "gguf_prefill_fusion_cases.h"
#include "execution_fixture.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/models/session/snapshot.h"
#include "engine/models/state.h"
#include "engine/requests/request.h"
#include "engine/state/session/sessions.h"
#include "engine/weights/loader.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace tyloi::cuda::test {
namespace prefix_dense_loan_detail {

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

class Target final : public models::State {
  public:
    Target(tensor::Device device, std::size_t bytes) : device_(device), bytes_(bytes) {}

    void preallocate() override {}
    void reset(std::int64_t) override {
        live_ = {};
        position_ = 0;
    }
    std::int64_t position() const noexcept override { return position_; }
    void advance(std::int64_t n) noexcept override { position_ += n; }
    void set_position_delta(std::int64_t) noexcept override {}
    std::vector<tensor::Tensor> storage() const override {
        return live_ ? std::vector<tensor::Tensor>{live_} : std::vector<tensor::Tensor>{};
    }
    std::vector<tensor::Tensor*> graph_state() override { return {&live_}; }
    bool supports_text_session_state() const override { return true; }
    bool supports_paged_text_session_state() const override { return false; }

    std::unique_ptr<models::Restore> prepare_restore(const TextSessionState& state, const models::Mtp*) override {
        return std::make_unique<Candidate>(*this, state.cache_pos);
    }

    bool fail = false;
    int staged = 0;

  private:
    class Candidate final : public models::Restore {
      public:
        Candidate(Target& target, std::int64_t position) : target_(target), position_(position) {}
        std::vector<std::pair<tensor::Device, std::size_t>> growth() const override {
            return {{target_.device_, target_.bytes_}};
        }
        void stage() override {
            ++target_.staged;
            buffer_ =
                tensor::Tensor(cuda::zeros({static_cast<std::int64_t>(target_.bytes_)},
                                           tensor::TensorOptions{}.device(target_.device_).dtype(tensor::kUInt8)));
            if (target_.fail)
                throw std::runtime_error("prefix staging failure");
        }
        std::vector<tensor::Tensor> storage() const override { return {buffer_}; }
        void publish() noexcept override {
            target_.live_ = std::move(buffer_);
            target_.position_ = position_;
        }

      private:
        Target& target_;
        std::int64_t position_;
        tensor::Tensor buffer_;
    };
    tensor::Device device_;
    std::size_t bytes_;
    std::int64_t position_ = 0;
    tensor::Tensor live_;
};

} // namespace prefix_dense_loan_detail

void verify_prefix_dense_loan() {
    using prefix_dense_loan_detail::require;
    TestExecution test;
    const auto device = test.device;
    auto context = cuda::default_context(device.index);
    const auto original_limit = context->memory_stats().limit;
    const auto size = std::size_t(8) << 20;
    const auto grow = size / 4;
    const auto cap = [&] {
        context->reclaim_idle_memory();
        context->set_memory_limit(std::max(context->resident_memory_usage(), context->memory_stats().allocated) + grow);
    };
    const auto make_projection = [&] {
        auto slot = std::make_shared<weights::DenseProjections>();
        slot->down = tensor::Tensor(cuda::empty({static_cast<std::int64_t>(size)},
                                                tensor::TensorOptions{}.device(device).dtype(tensor::kUInt8)));
        test.weights.register_dense(slot);
        return slot;
    };
    const auto on_host = [](const auto& slot) { return slot->down.buffers().front()->storage()->device.is_cpu(); };
    try {
        const auto earlier = make_projection();
        cap();
        test.weights.borrow_dense(device, context->available_memory() + grow, 0, [](std::size_t) {});
        require(on_host(earlier), "fixture could not retain an earlier loan");
        context->set_memory_limit(original_limit);
        const auto current = make_projection();
        cap();

        prefix_dense_loan_detail::Target target(device, grow);
        TextSessionState snapshot;
        snapshot.cache_pos = 5;
        snapshot.tokens = {2, 3, 5, 7, 11};
        auto restore = [&] {
            (void)state::restore(target, snapshot, test.executor, test.weights, test.budget, nullptr);
        };
        bool retire_allowed = false;
        int retire_attempts = 0;
        test.budget.bind_dense_graph_retirement([&] {
            ++retire_attempts;
            return retire_allowed;
        });
        bool blocked = false;
        try {
            restore();
        } catch (const engine::InferenceInputError& error) {
            blocked = error.code == engine::InferenceInputErrorCode::ContextLength;
        }
        require(blocked && retire_attempts && !target.staged && !on_host(current) && on_host(earlier),
                "restore moved weights before the Graph owner allowed retirement");

        retire_allowed = true;
        target.fail = true;
        bool failed = false;
        try {
            restore();
        } catch (const std::runtime_error& error) {
            failed = std::string_view(error.what()) == "prefix staging failure";
        }
        require(failed && target.staged == 1 && target.position() == 0 && !on_host(current) && on_host(earlier) &&
                    test.weights.borrowed_dense_bytes(device) == size,
                "failed prefix changed published state, hid the error or returned another request's loan");

        target.fail = false;
        restore();
        require(target.staged == 2 && target.position() == snapshot.cache_pos && on_host(current) && on_host(earlier),
                "prefix could not stage under pressure using the same dense loan as prefill");
        target.reset(1);
        context->set_memory_limit(original_limit);
        if (test.budget.retire_borrowed_dense_graphs())
            test.budget.restore_dense(device, 0);
        require(!test.weights.has_borrowed_dense() && !on_host(current) && !on_host(earlier),
                "request cleanup failed to return dense backing after prefix restore");
    } catch (...) {
        context->set_memory_limit(original_limit);
        throw;
    }
}

} // namespace tyloi::cuda::test
