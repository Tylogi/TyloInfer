#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/stream.h"

#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace tyloi::cuda {

inline bool decode_branches(bool enabled, bool serial, int64_t rows) {
    // Graph allocations stay on the capture stream until branch lifetime tracking supports them.
    return rows == 1 && !serial && enabled;
}

class SideBranch {
    std::shared_ptr<Stream> owner_;
    StreamHandle stream_;
    Event ready_, done_;
    std::weak_ptr<void> pool_;

  public:
    explicit SideBranch(int device)
        : owner_(std::make_shared<Stream>(device)), stream_(device, owner_->get(), owner_) {}

    const StreamHandle& stream() const noexcept { return stream_; }
    std::shared_ptr<void> pool() const { return pool_.lock(); }
    void retain_pool(const std::shared_ptr<void>& pool) { pool_ = pool; }

    // Keep the primary work on its existing stream. Join even if submitting
    // either side fails after the independent projection has begun.
    class Scope {
        SideBranch& branch_;
        StreamHandle parent_;
        Scope* previous_ = nullptr;
        bool recorded_ = false, joined_ = false;
        inline static thread_local Scope* active_ = nullptr;

        void wait_for_branch() {
            if (joined_)
                return;
            if (!recorded_)
                throw std::logic_error("cannot join a CUDA branch while work is being submitted");
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(parent_.stream(), branch_.done_.get(), 0));
            joined_ = true;
        }

      public:
        Scope(SideBranch& branch, const StreamHandle& parent) : branch_(branch), parent_(parent) {
            branch_.ready_.record(parent_.stream());
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(branch_.stream_.stream(), branch_.ready_.get(), 0));
            previous_ = active_;
            active_ = this;
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        ~Scope() noexcept {
            active_ = previous_;
            if (joined_)
                return;
            try {
                if (!recorded_)
                    branch_.done_.record(branch_.stream_.stream());
                (void)cudaStreamWaitEvent(parent_.stream(), branch_.done_.get(), 0);
            } catch (...) {
            }
        }

        template <class Fn> tensor::DenseTensor submit(Fn&& fn) {
            const StreamGuard guard(branch_.stream_);
            auto result = fn(branch_.stream_);
            branch_.done_.record(branch_.stream_.stream());
            recorded_ = true;
            return result;
        }

        // Publish a producer prefix without waiting for subsequent work on
        // this branch. Each wait binds to the latest record at submission.
        void publish() {
            branch_.done_.record(branch_.stream_.stream());
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(parent_.stream(), branch_.done_.get(), 0));
        }

        static bool on_side_stream(cudaStream_t stream) noexcept {
            return active_ && active_->branch_.stream().stream() == stream;
        }

        static void join_for_segment(cudaStream_t parent) {
            for (auto* branch = active_; branch; branch = branch->previous_)
                if (branch->parent_.stream() == parent)
                    branch->wait_for_branch();
        }

        void join(const tensor::DenseTensor& result) {
            wait_for_branch();
            result.record_stream(reinterpret_cast<std::uintptr_t>(parent_.stream()), parent_.lifetime());
        }
    };
};

// One serialized execution lane; nested calls borrow different stream sets.
class Branches {
    struct Branch {
        MfqCudaStream stream;
        Event done;
    };
    struct Set {
        std::optional<Event> ready;
        std::vector<Branch> branches;

        bool prepare(std::size_t count, const MfqCudaStream& parent) {
            if (branches.size() >= count)
                return true;
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(parent.stream(), &capture));
            if (capture != cudaStreamCaptureStatusNone)
                return false;
            if (!ready)
                ready.emplace();
            while (branches.size() < count)
                branches.push_back({mfq_get_stream_from_pool(false, parent.device_index()), Event{}});
            return true;
        }
    };
    std::map<int, std::vector<std::unique_ptr<Set>>> devices_;
    std::map<int, std::unique_ptr<SideBranch>> sides_;
    std::size_t depth_ = 0;

  public:
    Branches() = default;
    Branches(const Branches&) = delete;
    Branches& operator=(const Branches&) = delete;

    bool empty() const noexcept { return devices_.empty() && sides_.empty(); }

    SideBranch& side(int device) {
        auto& branch = sides_[device];
        if (!branch) {
            const DeviceGuard guard(device);
            branch = std::make_unique<SideBranch>(device);
        }
        return *branch;
    }

    void drain() {
        std::exception_ptr failure;
        for (const auto& [device, sets] : devices_) {
            for (const auto& set : sets) {
                for (const auto& branch : set->branches) {
                    try {
                        const MfqCudaGuard guard(device);
                        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(branch.stream.stream()));
                    } catch (...) {
                        if (!failure)
                            failure = std::current_exception();
                    }
                }
            }
        }
        for (const auto& [device, branch] : sides_) {
            if (!branch)
                continue;
            try {
                const DeviceGuard guard(device);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(branch->stream().stream()));
            } catch (...) {
                if (!failure)
                    failure = std::current_exception();
            }
        }
        if (failure)
            std::rethrow_exception(failure);
    }

    // The execution owner drains before clearing or destroying these resources.
    void clear() {
        if (depth_ != 0)
            throw std::runtime_error("cannot retire active CUDA branches");
        devices_.clear();
        sides_.clear();
    }

    template <class Fn> bool run(std::size_t count, Fn&& fn, std::vector<tensor::DenseTensor>& outputs) {
        if (count < 2)
            return false;
        const auto parent = mfq_get_current_cuda_stream();
        auto& sets = devices_[parent.device_index()];
        while (sets.size() <= depth_)
            sets.push_back(std::make_unique<Set>());
        auto& set = *sets[depth_];
        if (!set.prepare(count, parent))
            return false;
        struct Scope {
            std::size_t& depth;
            explicit Scope(std::size_t& value) : depth(value) { ++depth; }
            ~Scope() { --depth; }
        } scope(depth_);

        outputs.resize(count);
        set.ready->record(parent.stream());
        std::exception_ptr failure;
        std::size_t started = 0;
        for (std::size_t i = 0; i < count; ++i) {
            auto& branch = set.branches[i];
            try {
                TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(branch.stream.stream(), set.ready->get(), 0));
                ++started;
                const MfqCudaStreamGuard guard(branch.stream);
                outputs[i] = fn(i);
            } catch (...) {
                failure = std::current_exception();
                break;
            }
        }
        // Join even a partially submitted branch before propagating its error.
        for (std::size_t i = 0; i < started; ++i) {
            auto& branch = set.branches[i];
            try {
                branch.done.record(branch.stream.stream());
                TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(parent.stream(), branch.done.get(), 0));
                if (outputs[i].defined())
                    mfq_cuda_record_stream(outputs[i], parent);
            } catch (...) {
                if (!failure)
                    failure = std::current_exception();
            }
        }
        if (failure)
            std::rethrow_exception(failure);
        return true;
    }
};

} // namespace tyloi::cuda
