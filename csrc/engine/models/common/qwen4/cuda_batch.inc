namespace {
using VerificationBatch = models::PlannedVerificationBatch<Batch>;
class CudaBatch final : public VerificationBatch {
    using GraphPlan = models::ReplayPlan<Qwen4BatchDecodeGraph::Plan>;
public:
    CudaBatch(Model& model, const BatchConfig& config)
        : VerificationBatch(model, config, cuda::options::batch_attention_projections()) {
        if (config.graph) graph_ = std::make_unique<Qwen4BatchDecodeGraph>(model);
    }
    void release(BatchState& request) override {
        verification_plan_.reset();
        if (auto* state = dynamic_cast<State*>(request.target()); state && graph_) graph_->release(*state);
    }
    bool pause_decode(BatchState& request) override {
        auto* state = dynamic_cast<State*>(request.target());
        return state && graph_ && graph_->pause(*state);
    }
    Tensor decode(std::span<const BatchRow> rows, Tensor ids, const Tensor& host_ids) override {
        auto policy = cuda::Executor::current_ffn();
        policy.batch_serial = active(rows).size() > 8;
        auto scope = cuda::Executor::current().enter(policy);
        return Batch::decode(rows, std::move(ids), host_ids);
    }
    void prefetch_decode_rows(std::span<const BatchRow> rows) override {
        if (!graph_ || model_.config.ple_layers.empty()) return;
        for (const auto& row : rows) if (row.eligible) {
            auto* state = dynamic_cast<State*>(row.state->target());
            if (!state || !state->belongs_to(model_)) continue;
            const std::array<std::int64_t, 1> token{row.token};
            const auto ids = ::tyloi::ops::reshape(::tyloi::ops::tensor(token, Device(kCPU)), {1, 1});
            const auto count = model_.prefetch_token_rows(*state, ids, true);
            if (count && cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
                static std::atomic<bool> reported{};
                if (!reported.exchange(true))
                    std::fprintf(stderr, "runtime_row_prefetch grouped_reads=%zu before_routed_admission=1\n", count);
            }
        }
    }
    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow> rows, bool greedy) override {
        if (!graph_) co_return;
        const bool retain_raw = std::ranges::any_of(rows,
            [](const auto& row) { return row.eligible && row.raw_output; });
        std::vector<std::int64_t> maximum_verification_widths;
        if (std::ranges::any_of(rows, [](const auto& row) { return row.eligible && row.maximum_verification_width > 1; })) {
            maximum_verification_widths.reserve(rows.size());
            for (const auto& row : rows) if (row.eligible)
                maximum_verification_widths.push_back(row.maximum_verification_width);
        }
        auto job = graph_->plan(active(rows), greedy, {}, retain_raw, maximum_verification_widths);
        std::optional<Qwen4BatchDecodeGraph::Plan> layout;
        while (auto step = job.next()) {
            if (step.graph) co_yield *step.graph;
            else if (step.value) layout = std::move(*step.value);
            else co_yield step.state;
        }
        if (!layout) co_return;
        auto plan = std::make_unique<GraphPlan>();
        plan->growth = layout->growth;
        plan->pinned_growth = layout->pinned_growth;
        plan->rebuild = layout->rebuild;
        plan->restores_routed_on_install = layout->rebuild && !layout->verification;
        plan->layout = std::move(*layout);
        plan->refresh_layout = [this](auto& layout, std::span<const BatchRow> rows, bool greedy) {
            const bool retain_raw = std::ranges::any_of(rows,
                [](const auto& row) { return row.eligible && row.raw_output; });
            return graph_ && graph_->refresh(layout, active(rows), greedy, retain_raw);
        };
        plan->complete_layout = [this](auto& layout) { if (graph_) graph_->completed(layout); };
        co_yield std::unique_ptr<Plan>(std::move(plan));
    }
    StepSequence<std::optional<Tensor>> capture(std::span<const BatchRow> rows,
            const Tensor& host_ids, bool greedy, const Plan& plan) override {
        const auto& layout = static_cast<const GraphPlan&>(plan).layout;
        bool prepared = false;
        if (layout.rebuild) co_yield GraphRequest{GraphPhase::prepare, &prepared};
        auto requests = active(rows);
        std::optional<Tensor> result;
        auto job = graph_->run(requests, host_ids, greedy, layout, prepared);
        for (;;) {
            StepResult<Qwen4BatchDecodeGraph::Output> step;
            {
                auto policy = cuda::Executor::current_ffn();
                policy.batch_serial = requests.size() > 8;
                auto scope = cuda::Executor::current().enter(policy);
                step = job.next();
            }
            if (!step) break;
            if (step.graph) co_yield *step.graph;
            else if (step.value) {
                std::int64_t index = 0;
                for (const auto& row : rows) if (row.eligible) {
                    if (row.raw_output) *row.raw_output = layout.tokens.row(step.value->raw.dense(), index);
                    ++index;
                }
                result = std::move(step.value->logits);
            }
            else co_yield step.state;
        }
        co_yield std::move(result);
    }
    StepSequence<std::vector<Decoded>> verify(std::vector<BatchState*> batch, std::vector<Tensor> ids,
            std::span<const VerificationRow> verification) override {
        std::vector<State*> requests;
        Qwen4BatchDecodeGraph::Plan* layout = nullptr;
        if (graph_ && !ids.empty() && batch.size() == ids.size() && verification.size() == ids.size() &&
                std::ranges::all_of(ids, [](const auto& row) { return row.dim() == 2 && row.size(0) == 1 && row.size(1) > 0; })) {
            for (auto* row : batch) {
                auto* request = dynamic_cast<State*>(row->target());
                if (!request || !request->belongs_to(model_))
                    throw std::logic_error("Qwen4 verification state belongs to a different model");
                requests.push_back(request);
            }
            std::vector<std::int64_t> widths, maximum_verification_widths;
            widths.reserve(ids.size());
            maximum_verification_widths.reserve(ids.size());
            for (const auto& row : ids) widths.push_back(row.size(1));
            for (const auto& row : verification) maximum_verification_widths.push_back(row.maximum_verification_width);
            layout = verification_plan_.reuse(requests, widths, maximum_verification_widths,
                [&](auto& value) { return graph_->refresh(value, requests, false, true); });
            if (layout) ++verification_plan_reuses_;
            else {
                auto planner = graph_->plan(requests, false, widths, false, maximum_verification_widths);
                while (auto step = planner.next()) {
                    if (step.graph) co_yield *step.graph;
                    else if (step.value) layout = verification_plan_.replace(std::move(*step.value),
                        requests, widths, maximum_verification_widths);
                    else co_yield step.state;
                }
            }
        }
        if (!layout) {
            auto growth = graph_exit_growth();
            if (!growth.empty()) co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
            clear();
            auto fallback = verify_fallback(std::move(batch), std::move(ids), verification);
            while (auto step = fallback.next()) co_yield std::move(step);
            co_return;
        }
        bool prepared = false;
        if (layout->rebuild) {
            co_yield GraphRequest{GraphPhase::admit, nullptr, layout->growth, false, layout->pinned_growth};
            co_yield GraphRequest{GraphPhase::prepare, &prepared};
        }
        auto host = ::tyloi::ops::cat(ids, layout->tokens.axis());
        auto job = graph_->run(requests, host, false, *layout, prepared);
        for (;;) {
            StepResult<Qwen4BatchDecodeGraph::Output> step;
            {
                auto policy = cuda::Executor::current_ffn();
                policy.batch_serial = layout->tokens.tokens() > cuda::options::continuous_ffn_tile();
                auto scope = cuda::Executor::current().enter(policy);
                step = job.next();
            }
            if (!step) break;
            if (step.graph) co_yield *step.graph;
            else if (step.value) {
                std::vector<Decoded> outputs(requests.size());
                for (std::size_t i = 0; i < outputs.size(); ++i) {
                    outputs[i].logits = layout->tokens.row(step.value->logits.dense(), i);
                    outputs[i].raw = layout->tokens.row(step.value->raw.dense(), i);
                    outputs[i].initialized = layout->rebuild;
                }
                ++verification_replays_;
                verification_tokens_ += layout->tokens.tokens();
                ragged_verification_replays_ += layout->tokens.packed();
                verification_plan_.completed([&](auto& value) { graph_->completed(value); });
                co_yield std::move(outputs);
            } else co_yield step.state;
        }
    }
    BatchGrowth graph_exit_growth() const override {
        return graph_ ? graph_->exit_growth() : BatchGrowth{};
    }
    bool release_verification_workspace() override {
        return graph_ && graph_->release_verification_workspace();
    }
    bool pause_graphs() override { return graph_ && graph_->pause_all(); }
    bool release_cached_graph() override { return graph_ && graph_->evict_cached(); }
    void clear() override { verification_plan_.reset(); if (graph_) graph_->clear(); }
    engine::Metrics metrics() const override {
        return {{"continuous_batching_cuda_graph_captures", double(graph_ ? graph_->captures() : 0)},
                {"continuous_batching_cuda_graph_capture_ms", graph_ ? graph_->capture_ms() : 0},
                {"continuous_batching_cuda_graph_replays", double(graph_ ? graph_->replays() : 0)},
                {"continuous_batching_mtp_target_graph_replays", double(verification_replays_)},
                {"continuous_batching_mtp_target_graph_plan_reuses", double(verification_plan_reuses_)},
                {"continuous_batching_mtp_target_graph_tokens", double(verification_tokens_)},
                {"continuous_batching_mtp_ragged_target_graph_replays", double(ragged_verification_replays_)}};
    }
private:
    std::unique_ptr<Qwen4BatchDecodeGraph> graph_;
    models::VerificationPlanCache<Qwen4BatchDecodeGraph::Plan, State> verification_plan_;
    std::uint64_t verification_plan_reuses_ = 0;
    std::uint64_t verification_replays_ = 0, verification_tokens_ = 0, ragged_verification_replays_ = 0;
};
} // namespace

std::unique_ptr<tyloi::models::Batch> Model::make_batch(const BatchConfig& config) const {
    return std::make_unique<CudaBatch>(const_cast<Model&>(*this), config);
}

// Keep a layer's weights and attention staging available across compute tiles.
// Attention and PLE still advance in causal token order.
tyloi::models::PrefillPlan family::Model::prefill_plan(
        const tyloi::models::State& value, const tyloi::models::PrefillOptions& policy) const {
    const auto& state = dynamic_cast<const family::State&>(value);
    if (!state.belongs_to(*this)) throw std::invalid_argument("Qwen4 state belongs to a different model");
    const auto enabled=::tyloi::cuda::options::moe_prefill_layer_major();
    const auto whole=::tyloi::cuda::options::moe_prefill_layer();
    if ((enabled && *enabled==0) || (whole && *whole==0) ||
        policy.tokens<=128 || policy.tokens>16384 || state.speculative_start>=0 || policy.transformed ||
        policy.compute<=8 || policy.first!=0 || (policy.last!=0 && policy.last!=policy.tokens)) return {false,8192};
    // Layer-major only amortizes layer staging across multiple compute tiles.
    if (!whole && policy.tokens <= policy.compute) return {false, 8192};
    for (const auto& block:layers)
        if (block->device.is_cpu() || block->device.index!=device.index) return {false,8192};
    return {true,policy.tokens};
}
