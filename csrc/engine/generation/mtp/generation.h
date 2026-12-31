#pragma once

#include "engine/generation/step.h"
#include "engine/models/input.h"
#include <memory>
#include <optional>

namespace tyloi {
class Executor;
class ModelSource;
class Residency;
namespace models {
class CausalModel;
struct Info;
struct Mtp;
struct MtpDraft;
struct MtpGreedyRow;
struct MtpTree;
struct MtpTreeInput;
struct MtpRow;
struct MtpBlockRow;
struct MtpStep;
enum class MtpStepMode;
class MtpState;
class State;
} // namespace models
namespace engine {
class Budget;
namespace mtp {
std::vector<tensor::Tensor> run_block_draft_batch(const models::Mtp&, std::span<const models::MtpBlockRow>, bool,
                                                  Executor&, Residency&, Budget&, tensor::Device, bool& initialized);
struct State;
struct DepthCost;
class DepthPolicy;
class PolicyState;
std::unique_ptr<DepthPolicy> make_depth_policy(const models::Mtp&, int maximum, PolicyState&, DepthCost);
DepthCost depth_cost(const models::Info&, const Residency&, bool graph_enabled);
bool rollback_target(models::State&, std::int64_t accepted, bool graph_enabled, Executor&, Residency&, Budget&,
                     tensor::Device);
struct PrimedHistory {
    std::int64_t rows;
    double elapsed_ms;
};
PrimedHistory prime_history(const models::Mtp&, models::MtpState&, Executor& target_execution,
                            Executor& predictor_execution, Residency&, Budget&, tensor::Device, tensor::Tensor hidden,
                            tensor::Tensor ids, tensor::Tensor positions, models::ForwardOptions options,
                            bool measure = false);
tensor::Tensor run_block_draft(const models::Mtp&, models::MtpState&, Executor&, Residency&, Budget&, tensor::Device,
                               const tensor::Tensor& ids, int depth, bool graph, const tensor::Tensor& context,
                               bool& initialized);
models::MtpDraft run_greedy_draft(const models::CausalModel&, const models::Mtp&, models::MtpRow, int depth,
                                  const models::ForwardOptions&, Executor&, Residency&, Budget&, tensor::Device);
std::vector<models::MtpDraft> run_greedy_draft_batch(const models::CausalModel&, const models::Mtp&,
                                                     std::span<const models::MtpGreedyRow>,
                                                     const models::ForwardOptions&, Executor&, Residency&, Budget&,
                                                     tensor::Device);
std::vector<models::MtpTree> run_greedy_tree_batch(const models::CausalModel&, const models::Mtp&,
                                                   std::span<const models::MtpGreedyRow>,
                                                   std::span<const models::MtpTreeInput>, const models::ForwardOptions&,
                                                   Executor&, Residency&, Budget&, tensor::Device);
std::optional<models::MtpStep> run_predictor_graph(const models::CausalModel&, const models::Mtp&, models::MtpRow,
                                                   models::MtpStepMode, const models::ForwardOptions&, Executor&,
                                                   Residency&, Budget&, tensor::Device, bool& initialized);
std::optional<std::vector<models::MtpStep>> run_predictor_batch_graph(const models::CausalModel&, const models::Mtp&,
                                                                      std::span<const models::MtpRow>,
                                                                      const models::ForwardOptions&, Executor&,
                                                                      Residency&, Budget&, tensor::Device,
                                                                      bool& initialized);
} // namespace mtp
Generation generate_mtp(const models::CausalModel& model, models::State& state, ::tyloi::Executor& executor,
                        ::tyloi::Executor& predictor_execution, Residency& weights, Budget& budget,
                        const ModelSource* source, mtp::State& mtp_state, InferenceRequest& request,
                        InferenceOutput& output, std::int64_t prefill_chunk_size, std::int64_t prefill_compute_chunk,
                        double prefill_prepare_ms, const models::Prepared* prepared, std::size_t reused_tokens,
                        tensor::Tensor restored_last_hidden, tensor::Tensor* session_last_hidden,
                        std::size_t stable_prefix_tokens, tensor::Device device, models::ForwardOptions options,
                        bool graph_enabled);
} // namespace engine
} // namespace tyloi
