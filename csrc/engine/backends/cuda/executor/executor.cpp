#include "executor.h"

#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/working_set.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/collectives.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/native/scope.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/ops/sampling/launch.h"
#include "engine/backends/cuda/kernels/ffn/residual/prefill_blas.h"
#include "engine/backends/cuda/ops/projection/mmq.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/budget.h"
#include "engine/memory/policy.h"
#include "engine/state/kv/offload.h"
#include "engine/residency.h"
#include "engine/weights/loader.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/backends/cuda/executor/route_stats.h"

#include <algorithm>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>

namespace tyloi::cuda {

std::vector<tyloi::Executor::Memory> Executor::memory(std::span<const tyloi::Device> devices) const {
    std::vector<tyloi::Executor::Memory> result;
    result.reserve(devices.size());
    for (const auto device : devices) {
        if (!device.is_cuda() || device.index < 0)
            throw std::invalid_argument("CUDA executor requires CUDA devices with nonnegative indices");
        MfqCudaGuard guard(device.index);
        std::size_t available = 0, total = 0;
        TYLOINFER_CUDA_CHECK(cudaMemGetInfo(&available, &total));
        const auto context = default_context(device.index);
        const auto owned = context->memory_stats();
        const auto resident = context->resident_memory_usage();
        const auto transient = context->transient_workspace_available();
        result.push_back({device, owned.allocated, resident, available, total, owned.limit, resident,
                          context->available_memory(available, resident) + transient,
                          transient ? 0 : context->workspace_available()});
    }
    return result;
}

std::vector<tyloi::Executor::Memory> Executor::resource_memory(std::span<const tyloi::Device> devices) const {
    auto result = memory(devices);
    for (auto& snapshot : result)
        snapshot.owner_resident = default_context(snapshot.device.index)->owned_memory_usage();
    return result;
}

void Executor::reclaim(tyloi::Device device) {
    if (!device.is_cuda() || device.index < 0)
        throw std::invalid_argument("CUDA executor requires CUDA devices with nonnegative indices");
    MfqCudaGuard guard(device.index);
    if (auto offload = kv_offload(); offload && offload->config().device == device)
        offload->reclaim_idle_gathers();
    default_context(device.index)->reclaim_idle_memory();
}

void Executor::set_memory_limit(tyloi::Device device, std::size_t bytes) {
    if (!device.is_cuda() || device.index < 0)
        throw std::invalid_argument("CUDA executor requires CUDA devices with nonnegative indices");
    MfqCudaGuard guard(device.index);
    default_context(device.index)->set_memory_limit(bytes);
}

const MoeRoutePlan& MlaScratch::head_route(int64_t rows, int heads) {
    const int64_t key = rows * 4096 + heads;
    const auto build = [&] {
        auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kInt32);
        auto ids =
            ::tyloi::cuda::remainder(::tyloi::cuda::arange(rows, options), heads).reshape({rows, 1}).contiguous();
        return build_moe_route_plan(ids, heads);
    };
    if (rows != heads) {
        if (transient_head_route_key != key) {
            transient_head_route = build();
            transient_head_route_key = key;
        }
        return transient_head_route;
    }
    auto found = head_routes.find(key);
    if (found != head_routes.end())
        return found->second;
    return head_routes.emplace(key, build()).first->second;
}

void MlaScratch::ensure_meta() {
    constexpr int64_t kMetaFloats = 8 * 1024 * 1024;
    if (!attention_meta.defined() || attention_meta.numel() < kMetaFloats)
        attention_meta = ::tyloi::cuda::empty({kMetaFloats},
                                              ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32));
}

void MlaScratch::ensure_compressed() {
    ensure_meta();
    if (!hadamard_signs.defined())
        hadamard_signs =
            ::tyloi::cuda::ones({128}, ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kInt8));
}

void MlaScratch::ensure_dense_workspace(int64_t B, int64_t M, int64_t logical_len) {
    const int64_t stride = (logical_len + 63) / 64 * 64;
    auto cuda = ::tyloi::TensorOptions().device(::tyloi::kCUDA);
    if (!dense_mask.defined() || dense_mask.size(0) < M || dense_mask.size(1) < stride)
        dense_mask = ::tyloi::cuda::empty({M, stride}, cuda.dtype(::tyloi::kFloat16));
    if (!kv_max.defined() || kv_max.numel() < B * M)
        kv_max = ::tyloi::cuda::empty({B * M}, cuda.dtype(::tyloi::kInt32));
    ensure_meta();
}

void MlaScratch::ensure_decode_workspace(int64_t B, int64_t planned_len) {
    const int64_t stride = (planned_len + 63) / 64 * 64;
    auto cuda = ::tyloi::TensorOptions().device(::tyloi::kCUDA);
    if (!decode_mask.defined() || decode_mask.size(0) != B || decode_mask.size(1) < stride)
        decode_mask = ::tyloi::cuda::empty({B, stride}, cuda.dtype(::tyloi::kFloat16));
    if (!kv_max.defined() || kv_max.numel() < B)
        kv_max = ::tyloi::cuda::empty({B}, cuda.dtype(::tyloi::kInt32));
    ensure_meta();
}

std::vector<::tyloi::Tensor> Executor::storage() const {
    std::vector<::tyloi::Tensor> result;
    visit_storage([&](const DenseTensor& tensor) { result.push_back(std::make_shared<DenseTensor>(tensor)); });
    return result;
}

void Executor::visit_storage(const std::function<void(const DenseTensor&)>& visitor) const {
    const auto append = [&](const DenseTensor& tensor) {
        if (tensor.defined())
            visitor(tensor);
    };
    const auto route = [&](const MoeRoutePlan& value) {
        append(value.ids);
        append(value.ids_dst);
        append(value.expert_bounds);
        append(value.tile_bounds);
        append(value.tile_experts);
        append(value.mma_tile_bounds);
        append(value.mma_tile_experts);
        append(value.wide_tile_bounds);
        append(value.wide_tile_experts);
        append(value.counts);
        append(value.cursors);
    };
    for (const auto& value : scratch_) {
        append(value.partial_o);
        append(value.partial_m);
        append(value.partial_l);
        append(value.mask);
        append(value.kv_max);
        append(value.meta);
    }
    {
        std::lock_guard lock(mfe_scratch_.mutex);
        for (const auto& [pool, streams] : mfe_scratch_.values) {
            (void)pool;
            for (const auto& [stream, buckets] : streams) {
                (void)stream;
                for (const auto& [key, value] : buckets) {
                    (void)key;
                    append(value.qx);
                    append(value.xscale);
                }
            }
        }
    }
    {
        std::lock_guard lock(moe_scratch_.mutex);
        for (const auto& [owner, sources] : moe_scratch_.values) {
            (void)owner;
            for (const auto& [source, streams] : sources) {
                (void)source;
                for (const auto& [stream, scratch] : streams) {
                    (void)stream;
                    append(scratch->nint_expert_pool);
                    append(scratch->nint_expert_local);
                    append(scratch->nvq_expert_pool);
                    append(scratch->nvq_expert_local);
                    for (const auto& [rows, plan] : scratch->nint_input_plans) {
                        (void)rows;
                        append(plan.weight_ptrs);
                        append(plan.quantize_descriptors);
                        append(plan.row_metadata_workspace);
                    }
                    for (const auto& [rows, plan] : scratch->nvq_active_plans) {
                        (void)rows;
                        append(plan);
                    }
                    for (const auto& [key, workspace] : scratch->activation_workspaces) {
                        (void)key;
                        append(workspace.qx);
                        append(workspace.xscale);
                    }
                }
            }
        }
    }
    std::lock_guard lock(attention_scratch_mutex_);
    for (const auto& [key, geometries] : attention_scratch_) {
        (void)key;
        for (const auto& [geometry, value] : geometries) {
            (void)geometry;
            append(value.partial_o);
            append(value.partial_m);
            append(value.partial_l);
            append(value.mask);
            append(value.kv_max);
            append(value.meta);
        }
    }
    for (const auto& [device, value] : mla_scratch_) {
        (void)device;
        append(value.dense_mask);
        append(value.decode_mask);
        append(value.kv_max);
        append(value.attention_meta);
        for (const auto& [key, plan] : value.head_routes) {
            (void)key;
            route(plan);
        }
        route(value.transient_head_route);
        append(value.hadamard_signs);
    }
}

Executor::Executor(Options options, int primary)
    : owned_contexts_(std::make_unique<ContextSet>()), contexts_(*owned_contexts_),
      owned_options_(std::make_unique<Options>(std::move(options))), options_(*owned_options_),
      owned_mode_(std::make_unique<Mode>()), mode_(*owned_mode_), owned_profiler_(std::make_unique<CudaProfiler>()),
      profiler_(*owned_profiler_), owned_mmq_(std::make_unique<KlMmqState>()), mmq_(*owned_mmq_),
      tq_(std::make_shared<TqExec>()), owned_branches_(std::make_unique<Branches>()), branches_(*owned_branches_),
      owned_collectives_(std::make_unique<Collectives>()), collectives_(*owned_collectives_),
      owned_routes_(std::make_unique<RouteStats>(env_value("TYLOINFER_MOE_ROUTE_STATS").value_or(""),
                                                 env_flag("TYLOINFER_MOE_ROUTE_OUTPUT_ENERGY", false))),
      routes_(*owned_routes_), budget_(std::make_shared<BudgetLink>()), primary_(primary) {
    profiler_.filter = options_.profile_filter;
    mode_.linear.shared_input = options_.projection.grouped && options_.tensor_parallel_shared_linear_attention_input;
    mode_.linear.fused_conv = options_.linear_conv_prefill_fused;
    mode_.transposed = options_.gdn_transposed_state;
    mode_.gemma4_fused_norms = options_.gemma4_fused_norms;
    mode_.groupwise_output = options_.dsv4_groupwise_output_a;
}

Executor::Executor(ContextSet& contexts, CudaProfiler& profiler, KlMmqState& mmq, const std::shared_ptr<TqExec>& tq,
                   Branches& branches, Collectives& collectives, RouteStats& routes, const Options& options, Mode& mode,
                   int primary, std::weak_ptr<KvMemoryManager> kv_memory,
                   std::weak_ptr<state::KvOffloadStore> kv_offload, const std::shared_ptr<BudgetLink>& budget)
    : contexts_(contexts), options_(options), mode_(mode), profiler_(profiler), mmq_(mmq), tq_(tq), branches_(branches),
      collectives_(collectives), routes_(routes), kv_memory_(std::move(kv_memory)), kv_offload_(std::move(kv_offload)),
      budget_(budget), primary_(primary) {}

Executor::~Executor() = default;

namespace {
void drain_failed_contexts(ContextSet& contexts) {
    std::exception_ptr failure;
    for (const auto& [device, context] : contexts) {
        if (!context->has_failed_retirements())
            continue;
        try {
            context->drain_graph_retirements();
        } catch (...) {
            // A completed retirement still preserves the original execution
            // error. Cleanup propagates only resources that remain unsettled.
            if (context->has_failed_retirements() && !failure)
                failure = std::current_exception();
        }
    }
    if (failure)
        std::rethrow_exception(failure);
}
} // namespace

Executor::ContextRetirement::~ContextRetirement() noexcept {
    // Declared before execution resources: their owners have retired before
    // this last attempt, while the creating Contexts are still held alive.
    try {
        drain_failed_contexts(contexts);
    } catch (...) {
    }
}

void Executor::reset() {
    branches_.clear();
    profiler_.reset();
    collectives_.reset();
    mode_.ffn.serial = false;
    mode_.ffn.projection_major = false;
    mode_.ffn.batch_serial = false;
    routes_.clear();
    mmq_.reset();
    mode_.ffn.unfused = false;
    mode_.ffn.materialized = false;
    mode_.trace_layer = -1;
    mode_.trace = nullptr;
}

void Executor::drain() {
    std::exception_ptr failure;
    try {
        residency_.drain();
    } catch (...) {
        failure = std::current_exception();
    }
    if (owned_contexts_) {
        try {
            if (auto offload = kv_offload())
                offload->flush();
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    try {
        join();
    } catch (...) {
        if (!failure)
            failure = std::current_exception();
    }
    try {
        wait();
    } catch (...) {
        if (!failure)
            failure = std::current_exception();
    }
    try {
        route_readbacks_.drain();
    } catch (...) {
        if (!failure)
            failure = std::current_exception();
    }
    try {
        drain_failed_contexts(contexts_);
    } catch (...) {
        if (!failure)
            failure = std::current_exception();
    }
    if (failure)
        std::rethrow_exception(failure);
}

void Executor::clear() {
    drain();
    if (env_frozen() && env_flag("TYLOINFER_CUDA_ENV_DUMP", false))
        std::cerr << "cuda knobs in use:\n" << env_dump();
    clear_working_storage();
    configure_kv({}, {});
    drain_failed_contexts(contexts_);
    residency_.reset();
}

void Executor::clear_working_storage() {
    scratch_.clear();
    operator_resources_.clear();
    route_readbacks_.clear();
    {
        std::lock_guard lock(attention_scratch_mutex_);
        attention_scratch_.clear();
    }
    mla_scratch_.clear();
    {
        std::lock_guard lock(mfe_scratch_.mutex);
        mfe_scratch_.values.clear();
    }
    {
        std::lock_guard lock(moe_scratch_.mutex);
        moe_scratch_.values.clear();
    }
    tq_->clear();
    branches_.clear();
}

std::size_t Executor::transient_storage_bytes() const noexcept {
    const auto stream = layer_stream_.lock();
    return stream && stream->transient() ? stream->required_device_bytes() : 0;
}

bool Executor::can_pause() const {
    for (const auto& [device, context] : contexts_)
        if (context->workspace_loan_active())
            return false;
    return true;
}

void Executor::release_transient_storage() {
    const auto stream = layer_stream_.lock();
    if (!stream || !stream->transient())
        return;
    drain();
    clear_working_storage();
    stream->release();
    for (const auto& [device, context] : contexts_)
        context->reclaim_idle_memory();
}

std::unique_ptr<tyloi::Executor::MemoryLoan> Executor::lend(Device device, std::size_t bytes,
                                                            std::size_t contiguous_bytes) {
    if (!device.is_cuda() || !contexts_.contains(device.index))
        return {};
    struct Lending final : tyloi::Executor::MemoryLoan {
        Executor& lender;
        Device device;
        weights::Loan loan;
        bool finished = false;
        Lending(Executor& owner, Device target, Residency& weights)
            : lender(owner), device(target), loan(weights) {}
        ~Lending() {
            if (!finished)
                try {
                    finish();
                } catch (const std::exception& error) {
                    std::cerr << "runtime_shared_workspace cleanup_error=" << error.what() << '\n';
                }
        }
        void use(tyloi::Executor& borrower) override {
            if (!dynamic_cast<Executor*>(&borrower))
                throw std::invalid_argument("workspace backend mismatch");
            auto scope = borrower.enter();
            loan.transfer_to_current(true);
        }
        void finish() override {
            if (finished)
                return;
            auto scope = lender.enter(device.index);
            loan.transfer_to_current();
            loan.finish();
            lender.drain();
            finished = true;
        }
    };
    auto scope = enter(device.index);
    auto lending = std::make_unique<Lending>(*this, device, residency());
    if (!lending->loan.begin(bytes, true, contiguous_bytes))
        return {};
    return lending;
}

void Executor::join() {
    std::exception_ptr failure;
    const auto finish = [&](auto&& work) {
        try {
            work();
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    };
    finish([&] { collectives_.drain(); });
    if (failure)
        std::rethrow_exception(failure);
}

void Executor::wait() {
    std::exception_ptr failure;
    const auto finish = [&](auto&& work) {
        try {
            work();
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    };
    // shortcut: retirement fences the whole device; use events when every consumer has a completion handle.
    for (const auto& [device, context] : contexts_)
        finish([&] {
            MfqCudaGuard guard(device);
            TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        });
    finish([&] { tq_->drain(); });
    finish([&] { branches_.drain(); });
    if (failure)
        std::rethrow_exception(failure);
}

std::unique_ptr<Executor> Executor::fork() const { return fork(primary_); }

std::unique_ptr<Executor> Executor::fork(int primary) const {
    return std::unique_ptr<Executor>(new Executor(contexts_, profiler_, mmq_, tq_, branches_, collectives_, routes_,
                                                  options_, mode_, primary, kv_memory_, kv_offload_, budget_));
}

void Executor::configure_kv(std::shared_ptr<KvMemoryManager> memory, std::shared_ptr<state::KvOffloadStore> offload) {
    if (owned_contexts_) {
        owned_kv_memory_ = memory;
        owned_kv_offload_ = offload;
    }
    kv_memory_ = memory;
    kv_offload_ = offload;
}

void Executor::init_kv(const engine::KvOptions& policy, bool explicit_policy) {
    if (!owned_contexts_)
        throw std::logic_error("KV initialization requires the root CUDA executor");
    const auto options = cuda::options::qsa_kv_offload();
    if (explicit_policy || policy.qsa_ram_bits || !options.gpu_budget_bytes) {
        configure_kv(std::make_shared<KvMemoryManager>(policy), {});
        return;
    }
    state::KvOffloadConfig config;
    config.gpu_budget_bytes = options.gpu_budget_bytes;
    config.ram_budget_bytes = separate_memory(primary_) ? options.ram_budget_bytes : 0;
    config.buffer_bytes = std::min<std::size_t>(config.buffer_bytes, config.gpu_budget_bytes / 4);
    config.directory = options.directory;
    config.device = Device(kCUDA, primary_);
    configure_kv({}, std::make_shared<state::KvOffloadStore>(std::move(config)));
}

void Executor::finalize_kv() {
    auto& weights = residency();
    if (!owned_contexts_)
        throw std::logic_error("KV finalization requires the root CUDA executor");
    if (auto memory = kv_memory()) {
        memory->finalize(weights, weights.minimum());
        weights.commit_kv();
    }
}

void Executor::bind_budget(tyloi::engine::Budget* budget) {
    budget_->value = budget;
    if (auto memory = kv_memory()) {
        memory->bind_budget(budget);
        if (budget)
            budget->bind_indexer_spill(
                [owner = std::weak_ptr<KvMemoryManager>(memory)](Device device, std::size_t bytes) {
                    const auto memory = owner.lock();
                    return memory ? memory->spill_compact_indexes(device, bytes) : 0;
                });
    }
    if (auto offload = kv_offload())
        offload->bind_budget(budget);
}

tyloi::engine::Metrics Executor::metrics() const {
    tyloi::engine::Metrics result;
    if (auto memory = kv_memory())
        result = memory->metrics();
    if (auto offload = kv_offload()) {
        auto values = offload->metrics();
        result.insert(result.end(), values.begin(), values.end());
    }
    tyloi::engine::memory_timing::append_metrics(result);
    return result;
}

std::shared_ptr<state::KvOffloadStore> Executor::kv_offload() const {
    if (auto offload = kv_offload_.lock())
        return offload;
    if (auto memory = kv_memory_.lock())
        return memory->offload();
    return {};
}

Projector Executor::projector(const FfnMode& mode) { return projector(mode, primary_); }

Projector Executor::projector(const FfnMode& mode, int primary) {
    return {profiler_,
            mmq_,
            *tq_,
            branches_,
            collectives_,
            mfe_scratch_,
            moe_scratch_,
            options_.projection,
            primary,
            mode.serial,
            mode.projection_major,
            mode.independent};
}

AttentionScratch& Executor::attention_scratch(std::size_t index) {
    if (scratch_.size() <= index)
        scratch_.resize(index + 1);
    return scratch_[index];
}

AttentionScratch& Executor::attention_scratch(tyloi::Device device, AttentionGeometry geometry) {
    const auto stream = device.is_cuda() ? reinterpret_cast<std::uintptr_t>(current_stream(device.index).stream()) : 0;
    std::lock_guard lock(attention_scratch_mutex_);
    return attention_scratch_[{device.is_cuda() ? device.index : -1, stream}][geometry];
}

namespace {
class ExecutorProfile final : public tyloi::Executor::Profile {
  public:
    ExecutorProfile(CudaProfiler& profiler, const char* name)
        : profiler_(profiler), previous_(profiler.enabled), name_(name) {
        try {
            profiler_.reset();
            profiler_.enabled = true;
            range_.emplace(profiler_, name_);
        } catch (...) {
            profiler_.enabled = previous_;
            throw;
        }
    }

    ~ExecutorProfile() override { profiler_.enabled = previous_; }

    void finish() override {
        range_->finish();
        range_.reset();
        profiler_.report(name_);
        profiler_.enabled = previous_;
    }

  private:
    CudaProfiler& profiler_;
    bool previous_;
    std::string name_;
    std::optional<CudaProfiler::Range> range_;
};

class ExecutorScope;
thread_local ExecutorScope* active_scope = nullptr;

class ExecutorScope final : public tyloi::Executor::Scope {
  public:
    Executor& owner;
    ExecutorScope(Executor& executor, int primary, ContextSet& contexts, const FfnMode& mode)
        : owner(executor), ffn(mode), compute(executor.mode().compute), attention(executor.options().attention),
          native_(std::in_place, primary, contexts), no_grad_(std::in_place), previous_(active_scope) {
        if (previous_ && &previous_->owner == &executor) {
            ffn.serial = ffn.serial || previous_->ffn.serial;
            compute = previous_->compute;
            attention = previous_->attention;
        }
        active_scope = this;
    }
    ExecutorScope(Executor& executor, const FfnMode& mode) : owner(executor), ffn(mode), previous_(active_scope) {
        if (!previous_ || &previous_->owner != &executor)
            throw std::logic_error("CUDA executor is not active");
        // Capture serialization remains in force through nested policy scopes.
        ffn.serial = ffn.serial || previous_->ffn.serial;
        compute = previous_->compute;
        attention = previous_->attention;
        active_scope = this;
    }
    ExecutorScope(Executor& executor, const Executor::Compute* policy, const AttentionKernels* kernels)
        : owner(executor), previous_(active_scope) {
        if (!previous_ || &previous_->owner != &executor)
            throw std::logic_error("CUDA executor is not active");
        ffn = previous_->ffn;
        compute = policy ? *policy : previous_->compute;
        attention = previous_->attention;
        if (kernels)
            attention.kernels = *kernels;
        active_scope = this;
    }
    FfnMode ffn;
    Executor::Compute compute;
    AttentionOptions attention;
    ~ExecutorScope() override { active_scope = previous_; }

  private:
    std::optional<CudaScope> native_;
    std::optional<::tyloi::cuda::NoGradGuard> no_grad_;
    ExecutorScope* previous_;
};
} // namespace

std::unique_ptr<tyloi::Executor::Scope> Executor::enter() { return enter(primary_); }

std::unique_ptr<tyloi::Executor::Scope> Executor::enter(int device) {
    return enter(device, active_scope && &active_scope->owner == this ? active_scope->ffn : mode_.ffn);
}

Executor::Mode Executor::forward_mode(int primary) const {
    auto snapshot = mode_;
    snapshot.compute = compute();
    snapshot.primary = primary;
    return snapshot;
}

const Executor::Compute& Executor::compute() const noexcept {
    return active_scope && &active_scope->owner == this ? active_scope->compute : mode_.compute;
}

const AttentionOptions& Executor::attention_options() const noexcept {
    return active_scope && &active_scope->owner == this ? active_scope->attention : options_.attention;
}

ResidualOptions Executor::residual_options() const noexcept {
    auto result = options_.residual;
    const auto& policy = compute();
    result.two_stage = policy.residual_two_stage.value_or(result.two_stage);
    result.dense_injection = policy.residual_dense_injection.value_or(result.dense_injection);
    return result;
}

std::unique_ptr<tyloi::Executor::Scope> Executor::enter(const Compute& policy) {
    return std::make_unique<ExecutorScope>(*this, &policy, nullptr);
}

std::unique_ptr<tyloi::Executor::Scope> Executor::enter(const AttentionKernels& kernels) {
    return std::make_unique<ExecutorScope>(*this, nullptr, &kernels);
}

std::unique_ptr<tyloi::Executor::Work> Executor::work() { return make_working_set(*this); }

void Executor::bind_layer_stream(const std::shared_ptr<weights::LayerStream>& stream) { layer_stream_ = stream; }

void Executor::stage_layer(std::size_t index) {
    const auto stream = layer_stream_.lock();
    if (!stream)
        throw std::logic_error("streamed layer weights are unavailable");
    stream->stage(index);
}

std::unique_ptr<tyloi::Executor::Timer> Executor::timer() { return std::make_unique<internal::PrefillCudaTimer>(); }

std::unique_ptr<tyloi::Executor::Profile> Executor::profile(const char* name) {
    return std::make_unique<ExecutorProfile>(profiler_, name);
}

std::unique_ptr<tyloi::Executor::Scope> Executor::enter(int device, const FfnMode& mode) {
    return std::make_unique<ExecutorScope>(*this, device, contexts_, mode);
}

std::unique_ptr<tyloi::Executor::Scope> Executor::enter(const FfnMode& mode) {
    return std::make_unique<ExecutorScope>(*this, mode);
}

const FfnMode& Executor::current_ffn() {
    if (!active_scope)
        throw std::runtime_error("no active CUDA executor scope");
    return active_scope->ffn;
}

Executor& Executor::current() {
    if (!active_scope)
        throw std::runtime_error("no active CUDA executor scope");
    return active_scope->owner;
}

Executor* Executor::active() noexcept { return active_scope ? &active_scope->owner : nullptr; }

void Executor::prepare(std::int64_t vocabulary) {
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const auto before = context->local_memory_usage();
    {
        const auto gpu = ::tyloi::TensorOptions().device(::tyloi::kCUDA);
        auto random = ::tyloi::cuda::full({1}, .37, gpu.dtype(::tyloi::kFloat32));
        auto counts = ::tyloi::cuda::zeros({vocabulary}, gpu.dtype(::tyloi::kInt32));
        for (auto dtype : {::tyloi::kFloat16, ::tyloi::kFloat32}) {
            auto logits = ::tyloi::cuda::zeros({1, vocabulary}, gpu.dtype(dtype));
            // Lazy CUDA modules and sampler workspaces must be charged before
            // expert arenas consume the remaining device budget. Exercise both
            // compact and fallback sampling without touching request RNG/state.
            for (int k : {20, 64, 65})
                if (k <= vocabulary)
                    (void)sample_top_k_top_p_cuda(logits, random, .7, k, .8);
            (void)sample_softmax_cuda(logits, random, .7);
            (void)sample_apply_penalties_cuda(logits, counts, .2, .05, 1.0);
            if (vocabulary >= 64)
                (void)sample_top_k_compact_cuda(logits, 64);
        }
    }
    context->reclaim_idle_memory();
    std::cerr << "runtime_sampling_prepare vocab=" << vocabulary << " local_before=" << before
              << " local_after=" << context->local_memory_usage() << "\n";
}

} // namespace tyloi::cuda
