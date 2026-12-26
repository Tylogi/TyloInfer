#pragma once

#include "engine/backends/cuda/ops/attention/gdn/replay.h"
#include "engine/backends/cuda/executor/recurrent_copy_kernel.h"
#include "engine/ops/gdn.h"

#include <stdexcept>
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace tyloi::cuda {

// Reuse recorded rank-one updates across layers. The accepted prefix is a
// launch argument, so a new acceptance length never needs a new CUDA Graph.
class RecordedGdnReplayBatch {
    using Tensor = ::tyloi::DenseTensor;

  public:
    struct Layer {
        Tensor qkv, updates, initial_convolution, convolution, recurrent;
        int key_heads = 0;
        bool transposed = false, tiled_heads = false;
    };

    class Plan {
        friend class RecordedGdnReplayBatch;
        Plan() = default;
        std::vector<Layer> layers_;
        std::vector<Tensor> scratch_;
        std::vector<std::pair<Device, std::size_t>> growth_;
        std::size_t descriptor_bytes_ = 0;

      public:
        const std::vector<std::pair<Device, std::size_t>>& growth() const noexcept { return growth_; }
    };

  private:
    struct Span {
        const void* pointer;
        std::uint64_t bytes;
    };
    std::vector<Layer> layers_;
    std::vector<Tensor> scratch_;
    Tensor host_, descriptors_;
    int maximum_heads_ = 0, maximum_channels_ = 0, tokens_ = 0;
    cudaStream_t recorded_stream_ = nullptr;
    bool stream_recorded_ = false;
    std::vector<DmaCopy> copies_;

    static bool overlaps(Span a, Span b) {
        const auto x = reinterpret_cast<std::uintptr_t>(a.pointer);
        const auto y = reinterpret_cast<std::uintptr_t>(b.pointer);
        return x <= y ? y - x < a.bytes : x - y < b.bytes;
    }

    static bool compatible(const std::vector<Layer>& layers, std::vector<Span>& protected_storage) {
        if (layers.empty() || layers.size() > std::size_t(std::numeric_limits<int>::max()))
            return false;
        const auto& first = layers.front().qkv;
        if (!first.defined() || !first.is_cuda() || first.dim() != 3)
            return false;
        const auto real = [&](const Tensor& value) {
            return value.defined() && value.is_cuda() && value.device() == first.device() &&
                   value.scalar_type() == ::tyloi::kFloat32 && value.is_contiguous();
        };
        std::vector<Span> writes, reads;
        for (const auto& layer : layers) {
            const auto& qkv = layer.qkv;
            if (!qkv.defined() || !qkv.is_cuda() || qkv.device() != first.device() || qkv.dim() != 3 ||
                qkv.size(0) != 1 || qkv.size(1) < 1 || qkv.size(1) > 8 || qkv.size(1) != first.size(1) ||
                qkv.size(2) < 1 || qkv.size(2) > std::numeric_limits<int>::max() || qkv.stride(2) != 1 ||
                qkv.stride(1) < qkv.size(2) ||
                (qkv.scalar_type() != ::tyloi::kFloat16 && qkv.scalar_type() != ::tyloi::kFloat32) ||
                !real(layer.updates) || !real(layer.initial_convolution) || !real(layer.convolution) ||
                !real(layer.recurrent))
                return false;
            const auto& updates = layer.updates;
            const auto& state = layer.recurrent;
            if (updates.dim() != 3 || updates.size(0) != qkv.size(1) || updates.size(1) < 1 ||
                updates.size(1) > std::numeric_limits<int>::max() || updates.size(2) != 257 || layer.key_heads <= 0 ||
                updates.size(1) % layer.key_heads != 0 ||
                qkv.size(2) != (2 * int64_t(layer.key_heads) + updates.size(1)) * 128 ||
                state.sizes().vec() != std::vector<int64_t>({1, updates.size(1), 128, 128}) ||
                layer.convolution.sizes().vec() != std::vector<int64_t>({1, 3, qkv.size(2)}) ||
                layer.initial_convolution.sizes() != layer.convolution.sizes())
                return false;
            const auto bytes = qkv.scalar_type() == ::tyloi::kFloat32 ? 4u : 2u;
            const auto safe = std::uint64_t(std::numeric_limits<int64_t>::max()) / bytes;
            if (std::uint64_t(qkv.size(2)) > safe ||
                (qkv.size(1) > 1 && std::uint64_t(qkv.stride(1)) > (safe - qkv.size(2)) / (qkv.size(1) - 1)))
                return false;
            reads.push_back({qkv.data_ptr(), std::uint64_t(((qkv.size(1) - 1) * qkv.stride(1) + qkv.size(2)) * bytes)});
            reads.push_back({updates.data_ptr(), std::uint64_t(updates.nbytes())});
            const Span conv{layer.convolution.data_ptr(), std::uint64_t(layer.convolution.nbytes())};
            const Span initial{layer.initial_convolution.data_ptr(), std::uint64_t(layer.initial_convolution.nbytes())};
            writes.push_back(conv);
            writes.push_back({state.data_ptr(), std::uint64_t(state.nbytes())});
            protected_storage.push_back(initial);
            // Exact initial/output convolution aliases are safe. A source
            // must not overlap a different layer's output or any recurrence.
            for (std::size_t i = 0; i < layers.size(); ++i) {
                const auto& other = layers[i];
                if (other.convolution.defined() && other.convolution.is_cuda() &&
                    overlaps(initial, {other.convolution.data_ptr(), std::uint64_t(other.convolution.nbytes())}) &&
                    (&other != &layer || initial.pointer != conv.pointer))
                    return false;
                if (other.recurrent.defined() && other.recurrent.is_cuda() &&
                    overlaps(initial, {other.recurrent.data_ptr(), std::uint64_t(other.recurrent.nbytes())}))
                    return false;
            }
        }
        for (std::size_t i = 0; i < writes.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j)
                if (overlaps(writes[i], writes[j]))
                    return false;
            for (const auto& read : reads)
                if (overlaps(writes[i], read))
                    return false;
        }
        protected_storage.insert(protected_storage.end(), writes.begin(), writes.end());
        protected_storage.insert(protected_storage.end(), reads.begin(), reads.end());
        return true;
    }

  public:
    // The plan keeps the chosen scratch owners alive through admission.
    // Missing slots and the two descriptor buffers are the only new storage.
    static std::optional<Plan> plan(std::vector<Layer> layers, std::span<const Tensor> workspace) {
        std::vector<Span> protected_storage;
        if (!compatible(layers, protected_storage))
            return std::nullopt;
        constexpr auto limit = std::numeric_limits<std::size_t>::max();
        if (layers.size() > limit / sizeof(GdnReplayLayer))
            throw std::overflow_error("recorded GDN descriptor size overflow");
        const auto descriptors = layers.size() * sizeof(GdnReplayLayer);
        auto device_bytes = descriptors;
        Plan result;
        result.descriptor_bytes_ = descriptors;
        result.scratch_.resize(layers.size());
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& convolution = layers[i].convolution;
            if (i < workspace.size()) {
                const auto& scratch = workspace[i];
                if (scratch.defined() && scratch.device() == convolution.device() &&
                    scratch.scalar_type() == convolution.scalar_type() && scratch.sizes() == convolution.sizes() &&
                    scratch.is_contiguous()) {
                    const Span span{scratch.data_ptr(), std::uint64_t(scratch.nbytes())};
                    if (std::none_of(protected_storage.begin(), protected_storage.end(),
                                     [&](Span owner) { return overlaps(span, owner); })) {
                        result.scratch_[i] = scratch;
                        protected_storage.push_back(span);
                        continue;
                    }
                }
            }
            if (convolution.nbytes() > limit - device_bytes)
                throw std::overflow_error("recorded GDN workspace size overflow");
            device_bytes += convolution.nbytes();
        }
        result.growth_ = {{layers.front().qkv.device(), device_bytes}, {Device(kCPU), descriptors}};
        result.layers_ = std::move(layers);
        return result;
    }

    // Workspace may be shared by graph cells on the same ordered stream.
    // Each batch retains its allocations if a later shape replaces a slot.
    static std::unique_ptr<RecordedGdnReplayBatch> materialize(Plan plan, std::vector<Tensor>& workspace) {
        auto batch = std::unique_ptr<RecordedGdnReplayBatch>(new RecordedGdnReplayBatch);
        batch->layers_ = std::move(plan.layers_);
        batch->scratch_ = std::move(plan.scratch_);
        batch->tokens_ = int(batch->layers_.front().qkv.size(1));
        const auto& example = batch->layers_.front().qkv;
        const MfqCudaGuard guard(example.device());
        batch->host_ = ::tyloi::cuda::empty({static_cast<std::int64_t>(plan.descriptor_bytes_)},
                                            example.options().device(kCPU).dtype(kUInt8));
        auto* metadata = batch->host_.data_ptr<std::byte>();
        for (std::size_t i = 0; i < batch->layers_.size(); ++i) {
            const auto& layer = batch->layers_[i];
            auto& scratch = batch->scratch_[i];
            if (!scratch.defined())
                scratch = ::tyloi::cuda::empty_like(layer.convolution);
            GdnReplayLayer descriptor{};
            descriptor.qkv = layer.qkv.data_ptr();
            descriptor.updates = layer.updates.data_ptr<float>();
            descriptor.convolution = layer.convolution.data_ptr<float>();
            descriptor.state = layer.recurrent.data_ptr<float>();
            descriptor.next_convolution = scratch.data_ptr<float>();
            descriptor.qkv_stride = layer.qkv.stride(1);
            descriptor.key_heads = layer.key_heads;
            descriptor.value_heads = int(layer.updates.size(1));
            descriptor.channels = int(layer.qkv.size(2));
            descriptor.tokens = batch->tokens_;
            descriptor.transposed = layer.transposed;
            descriptor.tiled_heads = layer.tiled_heads;
            descriptor.qkv_float = layer.qkv.scalar_type() == ::tyloi::kFloat32;
            batch->maximum_heads_ = std::max(batch->maximum_heads_, descriptor.value_heads);
            batch->maximum_channels_ = std::max(batch->maximum_channels_, descriptor.channels);
            std::memcpy(metadata + i * sizeof(descriptor), &descriptor, sizeof(descriptor));
            if (layer.convolution.data_ptr() != layer.initial_convolution.data_ptr())
                batch->copies_.push_back({layer.convolution.data_ptr(), layer.initial_convolution.data_ptr(),
                                          std::size_t(layer.convolution.nbytes())});
        }
        batch->descriptors_ = batch->host_.to(example.device());
        workspace.resize(std::max(workspace.size(), batch->scratch_.size()));
        std::copy(batch->scratch_.begin(), batch->scratch_.end(), workspace.begin());
        return batch;
    }

    static std::unique_ptr<RecordedGdnReplayBatch> create(std::vector<Layer> layers, std::vector<Tensor>& workspace) {
        auto pending = plan(std::move(layers), workspace);
        return pending ? materialize(std::move(*pending), workspace) : nullptr;
    }

    void run(int64_t retained_tokens) {
        if (!(retained_tokens > 0 && retained_tokens <= tokens_))
            throw std::runtime_error("recorded GDN replay prefix exceeds the verified window");
        const MfqCudaGuard guard(descriptors_.device());
        const auto stream = mfq_get_current_cuda_stream(descriptors_.get_device());
        // These owners live with the batch. Recording a stream once also
        // covers later submissions on it; no tensor allocation changes here.
        if (!stream_recorded_ || recorded_stream_ != stream.stream()) {
            for (const auto& layer : layers_)
                for (const auto* tensor :
                     {&layer.qkv, &layer.updates, &layer.initial_convolution, &layer.convolution, &layer.recurrent})
                    mfq_cuda_record_stream(*tensor, stream);
            for (const auto& tensor : scratch_)
                mfq_cuda_record_stream(tensor, stream);
            mfq_cuda_record_stream(descriptors_, stream);
            recorded_stream_ = stream.stream();
            stream_recorded_ = true;
        }
        const auto* copy_batch = tyloi::cuda::env_lookup("TYLOINFER_RECURRENT_COPY_BATCH");
        if (!copy_batch || copy_batch[0] != '0') {
            if (!copies_.empty())
                copy_recurrent_states(copies_.data(), copies_.size(), stream.stream());
        } else {
            for (auto& layer : layers_)
                if (layer.convolution.data_ptr() != layer.initial_convolution.data_ptr())
                    layer.convolution.copy_(layer.initial_convolution);
        }
        gdn_replay_commit_layers_cuda(descriptors_, int(layers_.size()), maximum_heads_, maximum_channels_,
                                      int(retained_tokens), true);
    }
};

class RecordedGdnCommit final : public ::tyloi::ops::Gdn::VerificationCommit {
    std::shared_ptr<RecordedGdnReplayBatch> batch_;
    std::int64_t resolved_ = 0;

  public:
    explicit RecordedGdnCommit(std::shared_ptr<RecordedGdnReplayBatch> batch) : batch_(std::move(batch)) {
        if (!batch_)
            throw std::invalid_argument("missing recorded GDN replay batch");
    }
    void resolve(std::int64_t tokens) override {
        if (resolved_) {
            if (resolved_ != tokens)
                throw std::logic_error("inconsistent recorded GDN prefix across layers");
            return;
        }
        batch_->run(tokens);
        resolved_ = tokens;
    }
};
} // namespace tyloi::cuda
