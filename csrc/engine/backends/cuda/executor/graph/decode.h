#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/requests/sampling.h"
#include "engine/ops/ops.h"
#include "engine/executor.h"

#include <stdexcept>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace tyloi::cuda {
class Collectives;
}

namespace decode_graph_detail {
struct Layout {
    bool defined = false;
    tyloi::tensor::ScalarType dtype{};
    tyloi::tensor::Device device{};
    std::vector<int64_t> shape;
    std::vector<std::optional<tyloi::tensor::DenseTensor>> buffers;
};
Layout snapshot_layout(const tyloi::tensor::Tensor& tensor);
bool same_layout(const Layout& expected, const tyloi::tensor::Tensor& candidate);
bool same_layout(const Layout& expected, const tyloi::tensor::DenseTensor& candidate);
} // namespace decode_graph_detail

std::vector<MfqCudaStream> make_cuda_graph_compute_streams(const MfqCudaStream& primary_stream,
                                                           const tyloi::cuda::Collectives& collectives);
std::vector<MfqCudaStream> cuda_graph_participant_streams(const std::vector<MfqCudaStream>& compute_streams,
                                                          const tyloi::cuda::Collectives& collectives);
std::vector<std::unique_ptr<MfqCudaStreamGuard>>
activate_cuda_graph_compute_streams(const std::vector<MfqCudaStream>& compute_streams);

struct DecodeGraphBranchScope {
    bool& setting;
    bool previous;

    explicit DecodeGraphBranchScope(bool& value);
    ~DecodeGraphBranchScope();

  private:
    std::unique_ptr<tyloi::Executor::Scope> scope_;
};

struct DecodeGraphCache {
    decltype(mfq_get_stream_from_pool(false)) stream;
    std::vector<MfqCudaStream> compute_streams;
    std::vector<tyloi::tensor::Tensor> storage;
    std::vector<std::optional<decode_graph_detail::Layout>> storage_layout;
    std::unique_ptr<MfqCudaGraph> graph;
    tyloi::tensor::Tensor static_input, static_pos, static_len, static_step;
    tyloi::tensor::Tensor generated, random, counts, static_next;
    int64_t generated_capacity = 0;
    int64_t planned_len = 0;
    bool greedy = false;
    double temperature = 0.0;
    int32_t top_k = 0;
    double top_p = 1.0;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    double repetition_penalty = 1.0;
    uint64_t captures = 0;
    uint64_t reuses = 0;
    bool valid = false;

    explicit DecodeGraphCache(int64_t context_capacity);
    void ensure_compute_streams(const tyloi::cuda::Collectives& collectives);
    std::vector<MfqCudaStream> graph_participant_streams(const tyloi::cuda::Collectives& collectives) const;
    bool matches(int64_t candidate_len, const tyloi::engine::SamplingParams& sampling, bool candidate_greedy,
                 const std::vector<tyloi::tensor::Tensor>& candidate_storage) const;
    void ensure_storage(int64_t vocab_size);
    void initialize_inputs(const tyloi::tensor::Tensor& pending, int64_t position, tyloi::tensor::Tensor& random_host);
    void upload_random(const tyloi::tensor::Tensor& random_host);
    void capture_next(tyloi::tensor::Tensor next);
    void invalidate();
    void set_key(int64_t candidate_len, const tyloi::engine::SamplingParams& sampling, bool candidate_greedy,
                 const std::vector<tyloi::tensor::Tensor>& candidate_storage);
};

template <typename StateTensor, typename PositionState, typename Warmup>
void prepare_decode_graph_memory(const std::vector<StateTensor*>& states, const PositionState& position_state,
                                 bool double_warmup, MfqCudaGraph& graph, Warmup&& warmup,
                                 const std::vector<MfqCudaStream>& participant_streams = {}) {
    struct SavedRecurrentState {
        StateTensor* target;
        tyloi::tensor::Tensor value;
        decode_graph_detail::Layout layout;
    };
    // Snapshot before entering the private graph allocator. These copies are
    // temporary and must not become retained allocations in the captured pool.
    std::vector<SavedRecurrentState> saved;
    saved.reserve(states.size());
    for (auto* state : states) {
        saved.push_back({state, ::tyloi::ops::clone(*state), decode_graph_detail::snapshot_layout(*state)});
    }
    const int64_t saved_position = position_state.position();
    auto restore = [&]() {
        for (const auto& state : saved) {
            if (!decode_graph_detail::same_layout(state.layout, *state.target))
                throw std::runtime_error("decode warmup changed recurrent storage addresses");
            ::tyloi::ops::copy_into(*state.target, state.value);
            if (!decode_graph_detail::same_layout(state.layout, *state.target))
                throw std::runtime_error("decode warmup changed recurrent storage addresses");
        }
        if (!(position_state.position() == saved_position))
            throw std::runtime_error("static decode warmup changed cache position");
        if (participant_streams.empty()) {
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_get_current_cuda_stream().stream()));
            return;
        }
        for (const auto& participant : participant_streams) {
            MfqCudaGuard guard(participant.device_index());
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(participant.stream()));
        }
    };
    mfq_prepare_cuda_graph_memory(graph, participant_streams);
    if (!saved.empty() || double_warmup) {
        // The first pass may initialize persistent CUDA/NCCL workspace state.
        // A second pass then records the complete set of reusable temporaries
        // needed by capture after those persistent allocations exist.
        for (int pass = 0; pass < 2; ++pass) {
            try {
                // Replay overwrites this same, still-unconfirmed KV position.
                warmup();
                restore();
            } catch (...) {
                restore();
                throw;
            }
        }
    }
}

int64_t decode_graph_bucket(int64_t planned_len, int64_t context_capacity);
int64_t decode_graph_attention_parts(int64_t planned_len, int64_t max_parts);
