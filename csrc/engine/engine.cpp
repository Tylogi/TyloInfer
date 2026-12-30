#include "engine/engine.h"
#include "engine/plugins/loader.h"
#include "engine/scheduler/scheduler.h"
#include "engine/requests/policy.h"
#include "engine/generation/batch/batch.h"
#include "engine/generation/batch/ops.h"
#include "engine/generation/mtp/metrics.h"
#include "engine/models/common/mtp.h"
#include "engine/error.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <utility>

#include "engine/metrics.h"
#include "engine/executor.h"
#include "engine/budget.h"
#include "engine/state/session/sessions.h"
#include "engine/residency.h"
#include "engine/weights/memory.h"
#include "engine/weights/source/source.h"

#include <cstddef>
#include <optional>
#include <set>
#include <span>
#include <string>
#include "engine/models/prepare.h"
#include "engine/models/source/model.h"
#include "engine/scheduler/request.h"
#include "engine/requests/processor.h"
#include "engine/requests/tokenizer.h"
#include <stdexcept>
#include <type_traits>

namespace tyloi::engine {

std::vector<std::string> optimization_packages() { return plugins::loaded_packages(); }

inline Metrics resource_metrics(const Metrics& component_metrics, const Metrics& profile_metrics, Metrics memory,
                                bool streamed_kv, const Metrics& batch_metrics, const Metrics& execution_metrics,
                                const Metrics& predictor_metrics, const source::Source* source,
                                const weights::Memory& ledger, const Residency& weights, const state::Sessions& cache,
                                const Budget& budget, std::span<const tyloi::Executor::Memory> devices, Device primary,
                                bool online_budget_supported) {
    Metrics metrics;
    metrics.insert(metrics.end(), component_metrics.begin(), component_metrics.end());
    auto experts = weights.metrics();
    metrics.insert(metrics.end(), experts.begin(), experts.end());
    metrics.insert(metrics.end(), profile_metrics.begin(), profile_metrics.end());
    if (source) {
        const auto io = source->file_read_stats();
        metrics.insert(metrics.end(), {{"model_io_direct", io.mode == tyloi::FileReadMode::Direct ? 1.0 : 0.0},
                                       {"model_io_read_calls", double(io.calls)},
                                       {"model_io_logical_bytes", double(io.logical_bytes)},
                                       {"model_io_physical_bytes", double(io.physical_bytes)},
                                       {"model_io_read_ms", double(io.read_nanoseconds) / 1e6},
                                       {"model_io_staging_bytes", double(io.staging_bytes)},
                                       {"model_io_cached_staging_bytes", double(io.staging_cached_bytes)},
                                       {"model_io_staging_allocations", double(io.staging_allocations)}});
    }
    metrics.insert(metrics.end(), execution_metrics.begin(), execution_metrics.end());
    std::size_t resident_weights = 0;
    const auto ple = ledger.ple_bytes();
    metrics.insert(metrics.end(), {{"ssd_ple_enabled", ple > 0 ? 1.0 : 0.0}, {"ssd_ple_payload_bytes", double(ple)}});
    memory = live_memory_metrics(std::move(memory), execution_metrics, batch_metrics, primary.index);
    metrics.insert(metrics.end(), memory.begin(), memory.end());
    const auto metric_bytes = [&](const std::string& key) {
        for (const auto& [name, value] : metrics)
            if (name == key)
                return std::size_t(value);
        return std::size_t(0);
    };
    auto prefix_bytes = cache.device_hot_bytes();
    std::size_t allocated = 0, reserved = 0, free_bytes = 0, total_bytes = 0, buffers = 0;
    std::size_t charged = 0, wired = 0, cached = 0, cuda_allocated = 0, cuda_reserved = 0;
    bool cuda_devices = false;
    std::set<std::pair<DeviceType, int>> pools;
    for (const auto& snapshot : devices) {
        const auto accounting = snapshot.pool.value_or(snapshot.device);
        if (snapshot.pool && !pools.emplace(accounting.type, accounting.index).second)
            continue;
        const auto device = accounting.index;
        const auto external = !snapshot.pool && accounting == primary ? metric_bytes("kv_memory_vmm_bytes") : 0;
        const auto resident =
            snapshot.pool
                ? std::max(snapshot.resident, std::max(snapshot.reserved, snapshot.allocated))
                : snapshot.owner_resident.value_or(std::max(snapshot.reserved, snapshot.allocated)) + external;
        const auto stem = "gpu_" + std::to_string(device) + "_";
        auto device_weights = snapshot.pool ? ledger.resident_bytes() : ledger.resident_bytes(accounting);
        if (accounting == primary)
            device_weights += metric_bytes("resident_expert_cache_bytes");
        resident_weights += device_weights;
        const auto hot = prefix_bytes[device];
        auto live = metric_bytes(stem + "live_kv_bytes");
        metrics.insert(metrics.end(), {{stem + "resident_bytes", double(resident)},
                                       {stem + "resident_weight_bytes", double(device_weights)},
                                       {stem + "prefix_cache_bytes", double(hot)},
                                       {stem + "memory_total_bytes", double(snapshot.total)},
                                       {stem + "memory_available_bytes", double(snapshot.available)}});
        const auto categorized = device_weights + live + hot;
        const auto buffer = resident > categorized ? resident - categorized : 0;
        metrics.emplace_back(stem + "resident_buffer_bytes", double(buffer));
        metrics.emplace_back(stem + "kv_bytes", double(live + hot));
        buffers += buffer;
        allocated += snapshot.allocated + external;
        reserved += snapshot.reserved + external;
        free_bytes += snapshot.available;
        total_bytes += snapshot.total;
        charged += resident;
        wired += snapshot.wired;
        cached += snapshot.reserved > snapshot.allocated ? snapshot.reserved - snapshot.allocated : 0;
        if (accounting.is_cuda()) {
            cuda_devices = true;
            cuda_allocated += snapshot.allocated + external;
            cuda_reserved += snapshot.reserved + external;
        }
    }
    metrics.insert(metrics.end(), {{"resident_weight_bytes", double(resident_weights)},
                                   {"device_free_bytes", double(free_bytes)},
                                   {"device_total_bytes", double(total_bytes)},
                                   {"device_allocated_bytes", double(allocated)},
                                   {"device_reserved_bytes", double(reserved)},
                                   {"device_wired_bytes", double(wired)},
                                   {"device_allocator_cache_bytes", double(cached)}});
    if (cuda_devices)
        metrics.insert(metrics.end(), {{"cuda_allocated_bytes", double(cuda_allocated)},
                                       {"cuda_reserved_bytes", double(cuda_reserved)}});
    metrics.emplace_back("resident_buffer_bytes", double(buffers));
    const auto expert_bytes = metric_bytes("resident_expert_cache_bytes");
    const auto minimum = weights.minimum();
    metrics.insert(metrics.end(), {{"resident_memory_dynamic_budget", online_budget_supported ? 1.0 : 0.0},
                                   {"resident_weight_dynamic_budget", online_budget_supported ? 1.0 : 0.0},
                                   {"resident_memory_budget_bytes", double(budget.resident())},
                                   {"resident_weight_budget_bytes", double(budget.weights())},
                                   {"resident_memory_used_bytes", double(charged)},
                                   {"resident_reclaimable_weight_bytes",
                                    double(expert_bytes > minimum ? expert_bytes - minimum : 0)}});
    metrics.emplace_back("qsa_kv_offload_supported", streamed_kv ? 1.0 : 0.0);
    const bool has_offload = std::any_of(execution_metrics.begin(), execution_metrics.end(),
                                         [](const auto& metric) { return metric.first == "qsa_kv_offload_enabled"; });
    if (!has_offload) {
        metrics.insert(metrics.end(), {{"qsa_kv_offload_enabled", 0.0},
                                       {"qsa_kv_ram_enabled", 0.0},
                                       {"qsa_kv_ram_bytes", 0.0},
                                       {"qsa_kv_ssd_bytes", 0.0}});
    }
    metrics.insert(metrics.end(), predictor_metrics.begin(), predictor_metrics.end());
    metrics.insert(metrics.end(), batch_metrics.begin(), batch_metrics.end());
    return metrics;
}

} // namespace tyloi::engine

namespace tyloi::engine {

Engine::Engine() = default;
Engine::Engine(std::unique_ptr<models::CausalModel> model, std::unique_ptr<tyloi::Executor> executor, Config config,
               std::shared_ptr<const ModelSource> source, std::shared_ptr<weights::Memory> memory,
               std::unique_ptr<models::State> model_state, std::unique_ptr<state::Sessions> sessions,
               std::unique_ptr<TextProcessor> text, models::ForwardOptions forward,
               std::unique_ptr<tyloi::Executor::Graph> graph, std::unique_ptr<Batch> batch,
               std::unique_ptr<tyloi::Executor> predictor_execution) {
    rebind(std::move(model), std::move(executor), std::move(config), std::move(source), std::move(memory),
           std::move(model_state), std::move(sessions), std::move(text), std::move(forward), std::move(graph),
           std::move(batch), std::move(predictor_execution));
    start();
}

// Wiring that needs this Engine: caches, budget, expert space, reservations.
void Engine::install(std::unique_ptr<tyloi::Executor::Graph> graph) {
    // Keep the graph with its Executor even when metadata or scope setup fails.
    graph_.emplace(0, config_.device, std::move(graph));
    try {
        auto* predictor = model_->predictor();
        if (predictor && (!idle_state_ ||
                          (predictor->weights_ready() &&
                           (!idle_state_->predictor || !idle_state_->predictor->belongs_to(*predictor))) ||
                          !predictor_execution_ || !model_->supports_speculation()))
            throw std::invalid_argument("predictor resources are unavailable or incompatible");
        model_info_ = model_->info();
        graph_->generated_capacity = std::max<std::int64_t>(model_info_.max_context, 2048);
        info_ = {};
        auto& info = info_;
        info.max_requests = std::max<std::size_t>(1, config_.continuous_batch.max_sequences);
        info.max_context = model_info_.max_context;
        info.vocab_size = static_cast<std::int32_t>(model_info_.vocab_size);
        info.model_type = model_info_.model_type;
        info.stop_token_ids = config_.stop_token_ids;
        info.capabilities = model_->capabilities();
        const auto& caps = info.capabilities;
        info.duplex = caps.full_duplex;
        info.multimodal =
            caps.image_input || caps.video_input || caps.audio_input || caps.audio_output || caps.full_duplex;
        info.reload = true;
        if (text_)
            info.chat = text_->chat_template_capabilities();
        info.decisions = model_info_.decision_readout && text_ && text_->supports_decisions();
        if (info.decisions && model_->decisions())
            info.decision_capabilities = caps;
        // Ordinary causal models expose a common hidden-state/readout path for
        // scoring. Duplex and decision models use different vocabularies.
        info.probability = text_ && !info.duplex && !info.decisions;
        info.mtp_available = predictor != nullptr;
        auto scope = executor_->enter();
        tyloi::weights::LoadScope memory_load(*ledger_);
        budget_.emplace(*executor_, *ledger_, *cache_, config_.device);
        budget_->bind_idle_graph_release(
            [this](Device device) { return batch_ && batch_->release_idle_graph(device); });
        budget_->bind_dense_graph_retirement([this] {
            if (serial_state_ && serial_state_->speculating())
                return false;
            drain();
            if (graph_)
                graph_->invalidate();
            if (batch_ && !batch_->release_weight_graphs())
                return false;
            if (serial_state_) {
                budget_->reserve(serial_state_->graph_exit_growth());
                serial_state_->release_graphs();
            }
            drain();
            return true;
        });
        executor_->bind_budget(&*budget_);
        if (!batch_ && config_.continuous_batch.max_sequences)
            batch_ = engine::make_batch(*model_, *executor_, executor_->residency(), *budget_, *cache_, config_,
                                        forward_options_, predictor_execution_.get());
        if (!batch_)
            info.max_requests = 1;
        if (batch_)
            batch_->bind(*budget_);
        if (const auto bytes = config_.resident_budget_bytes) {
            engine::SessionCommand command;
            command.kind = engine::SessionCommand::Kind::memory_budget;
            command.bytes = bytes;
            set_budget(command);
        }
        if (config_.preallocate_kv) {
            if (!batch_) {
                budget_->reserve(idle_state_->preallocate_growth());
                idle_state_->preallocate();
            }
            if (predictor && idle_state_->predictor) {
                budget_->reserve(predictor->reset_growth(*idle_state_->predictor, 1));
                predictor->reset(*idle_state_->predictor, 1);
            }
        }
        if (batch_ && config_.preallocate_kv) {
            drain();
            discard_idle_serial_state();
            executor_->reclaim(config_.device);
        }
        auto decode = engine::model_graph_policy(model_->info(), config_.decode_graph.enabled);
        if (decode.enabled && config_.device.is_cuda())
            executor_->residency().prepare(::tyloi::Residency::Stage::graph_warmup, config_.device, source_.get());
        const auto batch_workspace =
            batch_ && (decode.enabled || config_.preallocate_kv) ? batch_->warmup() : std::nullopt;
        if (!batch_workspace && idle_state_)
            engine::warmup(*model_, *idle_state_, *executor_, executor_->residency(), *budget_, config_.device, decode);
        executor_->residency().prepare(::tyloi::Residency::Stage::loaded, config_.device, source_.get(),
                                       batch_workspace);
        drain();
        ready_ = true;
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            unload_model();
        } catch (const std::exception& error) {
            std::cerr << "runtime_load_cleanup error=" << error.what() << std::endl;
            std::terminate();
        } catch (...) {
            std::cerr << "runtime_load_cleanup error=unknown" << std::endl;
            std::terminate();
        }
        std::rethrow_exception(failure);
    }
}

void Engine::rebind(std::unique_ptr<models::CausalModel>&& model, std::unique_ptr<tyloi::Executor>&& executor,
                    Config config, std::shared_ptr<const ModelSource>&& source,
                    std::shared_ptr<weights::Memory>&& memory, std::unique_ptr<models::State>&& model_state,
                    std::unique_ptr<state::Sessions>&& sessions, std::unique_ptr<TextProcessor>&& text,
                    models::ForwardOptions forward, std::unique_ptr<tyloi::Executor::Graph>&& graph,
                    std::unique_ptr<Batch>&& batch, std::unique_ptr<tyloi::Executor>&& predictor_execution) {
    if (executor_)
        unload_model();
    model_ = std::move(model);
    executor_ = std::move(executor);
    predictor_execution_ = std::move(predictor_execution);
    mtp_state_ = {};
    config_ = std::move(config);
    source_ = std::move(source);
    ledger_ = std::move(memory);
    idle_state_ = std::move(model_state);
    serial_state_ = idle_state_.get();
    cache_ = std::move(sessions);
    batch_ = std::move(batch);
    text_ = std::move(text);
    forward_options_ = std::move(forward);
    install(std::move(graph));
}
Engine::~Engine() {
    try {
        shutdown();
    } catch (const std::exception& error) {
        std::cerr << "runtime_unload_cleanup error=" << error.what() << std::endl;
        std::terminate();
    } catch (...) {
        std::cerr << "runtime_unload_cleanup error=unknown" << std::endl;
        std::terminate();
    }
    scheduler_.reset();
    if (executor_) {
        try {
            unload_model();
        } catch (const std::exception& error) {
            std::cerr << "runtime_unload_cleanup error=" << error.what() << std::endl;
            std::terminate();
        } catch (...) {
            std::cerr << "runtime_unload_cleanup error=unknown" << std::endl;
            std::terminate();
        }
    }
}

void Engine::pause_execution() {
    auto scope = enter();
    if (executor_)
        executor_->drain();
}
bool Engine::can_pause_execution() const { return !executor_ || executor_->can_pause(); }

EngineInfo Engine::describe() const { return info_; }

bool Engine::ready() const { return ready_; }

std::unique_ptr<tyloi::Executor::Scope> Engine::enter() { return executor_->enter(); }

void Engine::discard_idle_serial_state() {
    if (graph_)
        graph_->invalidate();
    serial_state_ = nullptr;
    idle_state_.reset();
}

void Engine::prepare_request(Request& request, bool batched) try {
    engine::prepare_request(request, text_.get(), info_, batched, model_->predictor() != nullptr);
    borrow_execution_storage(request);
    if (auto* predictor = model_->predictor();
        predictor && !predictor->weights_ready() && needs_mtp(request.input.sampling)) {
        const bool trace = environment_enabled("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
        auto phase_start = std::chrono::steady_clock::now();
        const auto report_phase = [&](const char* phase) {
            if (!trace)
                return;
            const auto now = std::chrono::steady_clock::now();
            std::cerr << "runtime_predictor_prepare phase=" << phase
                      << " ms=" << std::chrono::duration<double, std::milli>(now - phase_start).count() << '\n';
            phase_start = now;
        };
        try {
            drain();
            report_phase("drain");
            weights::LoadScope memory_load(*ledger_);
            budget_->reserve(predictor->weight_growth());
            report_phase("reserve");
            weights::Resident resident(weights::Resident::Kind::dense_weight);
            auto sources = executor_->residency().begin_source_registration();
            predictor->prepare_weights([&] {
                report_phase("weights");
                sources.commit();
                report_phase("sources");
            });
            executor_->drain();
            report_phase("submit");
            executor_->reclaim(config_.device);
            report_phase("reclaim");
        } catch (const ResourceExhausted& error) {
            request.output.reset();
            request.input = {};
            throw InferenceInputError(InferenceInputErrorCode::ContextLength, error.what());
        } catch (...) {
            request.output.reset();
            request.input = {};
            throw;
        }
    }
    if (batched) {
        if (!batch_)
            throw std::logic_error("continuous batching is unavailable for this model");
        if (idle_state_) {
            drain();
            discard_idle_serial_state();
            executor_->reclaim(config_.device);
        }
        return;
    }
    if (!serial_state_) {
        try {
            if (batch_)
                batch_->release_idle_buffers();
            executor_->reclaim(config_.device);
            auto fresh = model_->make_state();
            if (auto* predictor = model_->predictor(); predictor && predictor->weights_ready() && !fresh->predictor)
                fresh->predictor = fresh->make_predictor(*predictor);
            idle_state_ = std::move(fresh);
            serial_state_ = idle_state_.get();
        } catch (const ResourceExhausted& error) {
            request.output.reset();
            request.input = {};
            throw InferenceInputError(InferenceInputErrorCode::ContextLength, error.what());
        } catch (...) {
            request.output.reset();
            request.input = {};
            throw;
        }
    }
    if (!idle_state_) {
        request.output.reset();
        request.input = {};
        throw std::logic_error("native engine state is already in use");
    }
    if (auto* predictor = model_->predictor();
        predictor && predictor->weights_ready() && needs_mtp(request.input.sampling) && !idle_state_->predictor) {
        try {
            idle_state_->predictor = idle_state_->make_predictor(*predictor);
        } catch (const ResourceExhausted& error) {
            request.output.reset();
            request.input = {};
            throw InferenceInputError(InferenceInputErrorCode::ContextLength, error.what());
        }
    }
    request.state = std::move(idle_state_);
} catch (...) {
    if (execution_loan_ || executor_->transient_storage_bytes())
        retire_request(request);
    throw;
}

void Engine::retire_request(Request& request) noexcept {
    request.generation = {};
    if (!request.state && !execution_loan_ && !executor_->transient_storage_bytes())
        return;
    if (request.state)
        idle_state_ = std::move(request.state);
    try {
        drain();
        executor_->residency().discard_prefill();
        if (executor_->transient_storage_bytes()) {
            auto scope = executor_->enter();
            if (graph_)
                graph_->invalidate();
            serial_state_ = nullptr;
            idle_state_.reset();
            executor_->release_transient_storage();
            if (execution_loan_) {
                execution_loan_->finish();
                execution_loan_.reset();
            }
            idle_state_ = model_->make_state();
            serial_state_ = idle_state_.get();
        }
        if (batch_ && config_.preallocate_kv) {
            auto scope = executor_->enter();
            discard_idle_serial_state();
        }
    } catch (...) {
        ready_ = false;
        if (request.output && !request.output->cleanup_failure)
            request.output->cleanup_failure = std::current_exception();
    }
}

void Engine::borrow_execution_storage(const Request& request) {
    const auto streamed = executor_->transient_storage_bytes();
    if (!streamed || execution_loan_ || !scheduler_->coordination_ || !idle_state_ || !request.decisions)
        return;
    const auto lenders = scheduler_->coordination_->lenders();
    if (lenders.empty())
        return;
    const auto longest =
        std::max_element(request.decisions->reads.begin(), request.decisions->reads.end(),
                         [](const auto& a, const auto& b) { return a.prompt.size() < b.prompt.size(); });
    if (longest == request.decisions->reads.end())
        return;
    const auto rows = longest->prompt.size();
    models::Input input;
    input.ids = ops::reshape(ops::tensor(std::span(longest->prompt), Device(kCPU)), {1, -1});
    input.advance = true;
    input.bidirectional_prefix = longest->bidirectional_prefix;
    const bool caching = !request.submitted.input.media && request.decisions->prefix_cache &&
                         cache_->persistent_prefix_enabled() && idle_state_->supports_text_session_state();
    input.discard_history = !caching || std::size_t(longest->bidirectional_prefix) == rows;
    idle_state_->reset(1);
    const auto compute = std::min<std::int64_t>(rows, config_.generation.prefill_chunk_size);
    models::PrefillOptions policy{static_cast<std::int64_t>(rows), compute};
    policy.discard_history = input.discard_history;
    const auto plan = model_->prefill_plan(*idle_state_, policy);
    const auto workspace_rows = plan.workspace_tokens > 0 ? plan.workspace_tokens : rows;
    auto demand = idle_state_->prefill_workspace_bytes(workspace_rows);
    const auto row_workspace = prefill_budget_mul(workspace_rows, model_info_.prefill_row_bytes);
    auto contiguous = std::max({streamed, plan.retained_bytes, demand.ordinary, demand.loanable, row_workspace});
    auto bytes = prefill_budget_add(
        streamed,
        prefill_budget_add(plan.retained_bytes,
                           prefill_budget_add(prefill_budget_add(demand.ordinary, demand.loanable), row_workspace)));
    for (const auto& [device, growth] : idle_state_->growth(input, forward_options_))
        if (device == config_.device) {
            bytes = prefill_budget_add(bytes, growth);
            contiguous = std::max(contiguous, growth);
        }
    for (const auto& [device, growth] : idle_state_->reset_growth(1))
        if (device == config_.device) {
            bytes = prefill_budget_add(bytes, growth);
            contiguous = std::max(contiguous, growth);
        }
    borrow_execution_storage(config_.device, bytes, contiguous);
}

void Engine::return_execution_storage() {
    if (!execution_loan_)
        return;
    execution_loan_->finish();
    execution_loan_.reset();
}

void Engine::borrow_execution_storage(Device device, std::size_t bytes, std::size_t contiguous_bytes) {
    if (!bytes || execution_loan_ || !scheduler_->coordination_)
        return;
    const auto lenders = scheduler_->coordination_->lenders();
    for (auto* lender : lenders) {
        if (!lender->executor_)
            continue;
        auto loan = lender->executor_->lend(device, bytes, contiguous_bytes);
        if (loan) {
            loan->use(*executor_);
            execution_loan_ = std::move(loan);
            break;
        }
        if (!lender->budget_ || !lender->executor_->residency().has_dense_projections())
            continue;
        auto scope = lender->enter();
        const auto marker = lender->executor_->residency().dense_bytes_borrowed();
        const auto restore = [lender, device, marker] {
            auto scope = lender->enter();
            lender->budget_->restore_dense(device, 0, marker);
            if (lender->executor_->residency().borrowed_dense_bytes(device, marker))
                throw std::runtime_error("shared workspace did not return all borrowed dense weights");
            lender->drain();
        };
        struct DenseLoan final : tyloi::Executor::MemoryLoan {
            std::function<void()> restore;
            explicit DenseLoan(std::function<void()> callback) : restore(std::move(callback)) {}
            ~DenseLoan() {
                if (restore)
                    try {
                        finish();
                    } catch (const std::exception& error) {
                        std::cerr << "runtime_shared_workspace cleanup_error=" << error.what() << '\n';
                    }
            }
            void use(tyloi::Executor&) override {}
            void finish() override {
                if (restore) {
                    restore();
                    restore = {};
                }
            }
        };
        auto dense = std::make_unique<DenseLoan>(restore);
        lender->budget_->borrow_dense_workspace(device, bytes, std::filesystem::temp_directory_path());
        if (lender->executor_->residency().borrowed_dense_bytes(device, marker)) {
            execution_loan_ = std::move(dense);
            break;
        }
    }
    if (!execution_loan_ && !lenders.empty()) {
        auto scope = executor_->enter();
        const auto resources = executor_->memory(std::span(&device, 1)).front();
        if (bytes > resources.allocatable)
            throw InferenceInputError(InferenceInputErrorCode::ContextLength,
                                      "insufficient shared execution workspace: required=" + std::to_string(bytes) +
                                          " available=" + std::to_string(resources.allocatable));
    }
}

SessionResult Engine::session_command(const SessionCommand& command) {
    if (!ready_)
        throw std::runtime_error("CUDA engine is unloaded");
    auto scope = executor_->enter();
    return command.kind == engine::SessionCommand::Kind::memory_budget ? set_budget(command) : cache_->control(command);
}

void Engine::drain() {
    auto scope = executor_->enter();
    std::exception_ptr failure;
    try {
        if (predictor_execution_) {
            auto predictor_scope = predictor_execution_->enter();
            predictor_execution_->drain();
        }
    } catch (...) {
        failure = std::current_exception();
    }
    try {
        executor_->drain();
    } catch (...) {
        if (!failure)
            failure = std::current_exception();
    }
    if (failure)
        std::rethrow_exception(failure);
}

void Engine::unload_model() {
    ready_ = false;
    if (executor_) {
        auto scope = executor_->enter();
        drain();
        if (graph_)
            graph_->invalidate();
        executor_->residency().release_workspace();
        drain();
        // No owner is released until consumers and loan restoration have completed.
        clear_bindings();
        graph_.reset();
        batch_.reset();
        serial_state_ = nullptr;
        idle_state_.reset();
        executor_->release_transient_storage();
        if (execution_loan_) {
            execution_loan_->finish();
            execution_loan_.reset();
        }
        budget_.reset();
        cache_.reset();
        model_.reset();
        text_.reset();
        mtp_state_ = {};
        if (predictor_execution_) {
            auto predictor_scope = predictor_execution_->enter();
            predictor_execution_->clear();
        }
        predictor_execution_.reset();
        // Retire execution-owned KV after state, while its weight cache is alive.
        executor_->clear();
        scope.reset();
        executor_.reset();
    }
    ledger_.reset();
    source_.reset();
}

weights::ExpertActivitySnapshot Engine::expert_activity() const {
    return executor_ ? executor_->residency().expert_activity() : weights::ExpertActivitySnapshot{};
}

ControlResult Engine::control_command(ControlRequest request) {
    if (!ready_)
        throw std::runtime_error("engine is unloaded");
    auto scope = executor_->enter();
    const auto score_tokens = [&](const engine::ScoreTokens& value,
                                  const std::function<bool()>& cancelled) -> engine::LikelihoodResult {
        if (!info_.probability)
            throw std::invalid_argument("probability scoring is unavailable for this model");
        if (!value.prompt_tokens || value.sequences.empty() || value.sequences.size() != value.targets.size())
            throw std::invalid_argument("score requires a nonempty prompt and matching candidates");
        if (value.sequences.size() > 64)
            throw std::invalid_argument("score requires 1 to 64 candidates");

        const auto max_context = static_cast<std::size_t>(info_.max_context);
        const auto vocabulary = static_cast<std::size_t>(info_.vocab_size);
        std::size_t total = 0;
        for (std::size_t i = 0; i < value.sequences.size(); ++i) {
            const auto& sequence = value.sequences[i];
            const auto& targets = value.targets[i];
            if (sequence.empty() || targets.empty() || value.prompt_tokens > sequence.size())
                throw std::invalid_argument("score candidate has an invalid token sequence");
            const auto expected = value.next_token ? 1U : sequence.size() - value.prompt_tokens;
            if (targets.size() != expected)
                throw std::invalid_argument("score candidate targets do not match the prompt boundary");
            if (sequence.size() > 8192 || sequence.size() > max_context)
                throw std::invalid_argument("score exceeds the loaded context or 8192-token scoring limit");
            for (const auto token : sequence)
                if (token < 0 || static_cast<std::size_t>(token) >= vocabulary)
                    throw std::invalid_argument("score sequence contains a token outside the vocabulary");
            for (const auto token : targets)
                if (token < 0 || static_cast<std::size_t>(token) >= vocabulary)
                    throw std::invalid_argument("score target contains a token outside the vocabulary");
            if (total > 131072 - sequence.size())
                throw std::invalid_argument("score exceeds the aggregate token limit");
            total += sequence.size();
        }

        // Scoring is serialized by Scheduler. Reuse the idle state when one is
        // available, otherwise use a temporary state (batch runtimes discard
        // their serial state after the first request).
        auto owned_state = idle_state_ ? std::unique_ptr<models::State>{} : model_->make_state();
        auto* state = idle_state_ ? idle_state_.get() : owned_state.get();
        if (!state)
            throw std::logic_error("probability scoring has no model state");

        const auto reset = [&] {
            budget_->reserve(state->graph_exit_growth());
            state->release_graphs();
            budget_->reserve(state->reset_growth(1));
            state->reset(1);
        };
        const auto finish = [&] {
            if (executor_->requires_state_on_submit())
                executor_->submit(state->storage());
            executor_->drain();
            budget_->reserve(state->graph_exit_growth());
            state->release_graphs();
        };

        engine::LikelihoodResult result;
        result.prompt_tokens = value.prompt_tokens;
        try {
            for (std::size_t candidate = 0; candidate < value.sequences.size(); ++candidate) {
                if (cancelled && cancelled())
                    throw std::runtime_error("Scoring cancelled");
                reset();
                const auto& sequence = value.sequences[candidate];
                const auto& targets = value.targets[candidate];
                const auto input_tokens = value.next_token ? sequence.size() : sequence.size() - 1;
                if (!input_tokens)
                    throw std::invalid_argument("score requires at least one input token");
                models::Input input;
                input.ids = ops::reshape(
                    ops::tensor(std::span<const std::int64_t>(sequence.data(), input_tokens), config_.device), {1, -1});
                input.advance = true;
                budget_->reserve(state->growth(input, forward_options_));
                auto hidden = model_->forward(std::move(input), *state, forward_options_);
                const auto first_row = value.next_token ? input_tokens - 1 : value.prompt_tokens - 1;
                if (hidden.dim() != 3 || hidden.size(0) != 1 || first_row + targets.size() > input_tokens)
                    throw std::runtime_error("model returned insufficient hidden rows for score candidate");
                if (executor_->requires_state_on_submit())
                    executor_->submit(state->storage());
                engine::TokenLikelihood scored;
                scored.token_ids = targets;
                scored.token_logprobs.reserve(targets.size());
                // Bound each vocabulary readback to 16 MiB, including long continuations.
                const auto batch_rows = std::max<std::size_t>(1, (16u << 20) / sizeof(float) / vocabulary);
                for (std::size_t start = 0; start < targets.size(); start += batch_rows) {
                    const auto count = std::min(batch_rows, targets.size() - start);
                    if (cancelled && cancelled())
                        throw std::runtime_error("Scoring cancelled");
                    const auto begin = first_row + start;
                    auto slice = ops::contiguous(ops::slice(hidden, 1, begin, begin + count));
                    auto logits = ops::contiguous(model_->logits(slice, true, models::LogitPrecision::input));
                    const auto numbers = ops::read_floats(logits);
                    if (numbers.size() != count * vocabulary)
                        throw std::runtime_error("Model returned insufficient logits for score candidate");
                    for (std::size_t offset = start; offset < start + count; ++offset) {
                        if (cancelled && cancelled())
                            throw std::runtime_error("Scoring cancelled");
                        const auto* row = numbers.data() + (offset - start) * vocabulary;
                        float maximum = -std::numeric_limits<float>::infinity();
                        for (std::size_t token = 0; token < vocabulary; ++token) {
                            if (!std::isfinite(row[token]))
                                throw std::runtime_error("model produced a non-finite score logit");
                            maximum = std::max(maximum, row[token]);
                        }
                        double normalizer = 0.0;
                        for (std::size_t token = 0; token < vocabulary; ++token)
                            normalizer += std::exp(static_cast<double>(row[token] - maximum));
                        const auto logprob = static_cast<double>(row[static_cast<std::size_t>(targets[offset])]) -
                                             static_cast<double>(maximum) - std::log(normalizer);
                        if (!std::isfinite(logprob) || logprob > 1e-5)
                            throw std::runtime_error("model produced an invalid token log probability");
                        scored.token_logprobs.push_back(logprob);
                        scored.log_likelihood += logprob;
                    }
                }
                result.scores.push_back(std::move(scored));
            }
            finish();
        } catch (...) {
            try {
                finish();
                if (idle_state_)
                    reset();
            } catch (...) {
            }
            throw;
        }
        if (idle_state_)
            reset();
        return result;
    };
    return std::visit(
        [&](auto&& value) -> engine::ControlResult {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, engine::DecodeTokens> || std::is_same_v<T, engine::CountTokens> ||
                          std::is_same_v<T, engine::PrepareDuplex> || std::is_same_v<T, engine::PrepareDuplexStep>) {
                if (!text_)
                    throw std::invalid_argument("text control requires a tokenizer");
                if constexpr (std::is_same_v<T, engine::DecodeTokens>)
                    return text_->decode_tokens(value.tokens, value.excluded);
                else if constexpr (std::is_same_v<T, engine::CountTokens>) {
                    if (!value.chat)
                        return engine::TokenCount{text_->count_tokens(value.prompt), info_.max_context};
                    InferenceInput input;
                    input.chat_input = std::move(value.chat);
                    input.sampling.max_tokens = 0;
                    input.prefix_cache_enabled = false;
                    return engine::TokenCount{text_->prepare(std::move(input), 0).prompt.size(), info_.max_context};
                } else if constexpr (std::is_same_v<T, engine::PrepareDuplex>) {
                    text_->prepare_duplex_session(value.prompt, value.parameters);
                    return std::move(value.parameters);
                } else {
                    text_->prepare_duplex_step(value.text, value.input);
                    return std::move(value.input);
                }
            } else if constexpr (std::is_same_v<T, engine::GetMetrics>) {
                Metrics predictor_metrics;
                if (model_->predictor())
                    mtp::append_generation_metrics(predictor_metrics, mtp_state_.stats);
                return resource_metrics(
                    model_->metrics(), {}, serial_state_ ? serial_state_->metrics() : Metrics{},
                    model_info_.streamed_kv, batch_ ? batch_->metrics() : Metrics{}, executor_->metrics(),
                    predictor_metrics, source_.get(), *ledger_, executor_->residency(), *cache_, *budget_,
                    executor_->resource_memory(config_.devices), config_.device, config_.online_budget);
            } else if constexpr (std::is_same_v<T, engine::ScoreText>) {
                if (!text_)
                    throw std::invalid_argument("text control requires a tokenizer");
                if (value.prompt.empty() || value.prompt.size() > 262144 || value.continuations.empty() ||
                    value.continuations.size() > 64)
                    throw std::invalid_argument("score requires a bounded prompt and 1 to 64 continuations");
                const auto& tokenizer = text_->tokenizer();
                const auto prompt = tokenizer.tokenize(value.prompt, false, false);
                if (prompt.empty())
                    throw std::invalid_argument("score prompt tokenized to an empty sequence");
                engine::ScoreTokens prepared;
                prepared.prompt_tokens = prompt.size();
                prepared.next_token = value.next_token;
                std::size_t total = 0;
                for (const auto& continuation : value.continuations) {
                    if (value.cancelled && value.cancelled())
                        throw std::runtime_error("Scoring cancelled");
                    if (continuation.empty() || continuation.size() > 65536)
                        throw std::invalid_argument("score continuations must be nonempty and bounded");
                    auto sequence =
                        value.next_token ? prompt : tokenizer.tokenize(value.prompt + continuation, false, false);
                    std::vector<std::int64_t> targets;
                    if (value.next_token) {
                        targets = tokenizer.tokenize(continuation, false, false);
                        if (targets.size() != 1)
                            throw std::invalid_argument("next_token candidates must encode to exactly one token");
                    } else {
                        if (sequence.size() <= prompt.size() ||
                            !std::equal(prompt.begin(), prompt.end(), sequence.begin()))
                            throw std::invalid_argument(
                                "continuation changes the prompt token boundary; move the trailing whitespace into the "
                                "continuation");
                        targets.assign(sequence.begin() + prompt.size(), sequence.end());
                    }
                    total += sequence.size();
                    if (total > 131072)
                        throw std::invalid_argument("score exceeds the aggregate token limit");
                    prepared.sequences.push_back(std::move(sequence));
                    prepared.targets.push_back(std::move(targets));
                }
                return score_tokens(prepared, value.cancelled);
            } else if constexpr (std::is_same_v<T, engine::ScoreTokens>) {
                return score_tokens(value, {});
            } else
                throw std::invalid_argument("model has no duplex component");
        },
        std::move(request));
}

bool Engine::can_batch(const EngineRequest& request) const { return batch_ && batch_->accepts(request); }

void Engine::execute(const std::vector<RequestId>& eligible) {
    if (batch_)
        batch_->step(eligible);
}

void Engine::clear_bindings() noexcept {
    if (executor_)
        executor_->bind_budget(nullptr);
    if (budget_)
        budget_->unbind();
}

SessionResult Engine::set_budget(const SessionCommand& command) {
    if (!config_.online_budget)
        throw std::invalid_argument("online memory budgeting requires a single-device CUDA worker");
    auto change = budget_->change(command);
    try {
        executor_->residency().settle();
        graph_->invalidate();
        if (batch_)
            batch_->release_idle_buffers();
    } catch (...) {
        ready_ = false;
        throw;
    }
    if (ready_)
        reset_states(1);
    if (idle_state_) {
        budget_->reserve(idle_state_->graph_exit_growth());
        idle_state_->release_graphs();
        budget_->reserve(idle_state_->reset_growth(1));
        idle_state_->reset(1);
        if (auto* predictor = model_->predictor(); predictor && idle_state_->predictor) {
            budget_->reserve(predictor->reset_growth(*idle_state_->predictor, 1));
            predictor->reset(*idle_state_->predictor, 1);
        }
    }
    return change.apply();
}

void Engine::reset_states(std::int64_t batch) {
    for (auto& [id, request] : scheduler_->requests_) {
        if (!request.state)
            continue;
        auto& state = *request.state;
        budget_->reserve(state.graph_exit_growth());
        state.release_graphs();
        budget_->reserve(state.reset_growth(batch));
        state.reset(batch);
        if (auto* predictor = model_->predictor(); predictor && state.predictor) {
            budget_->reserve(predictor->reset_growth(*state.predictor, batch));
            predictor->reset(*state.predictor, batch);
        }
    }
}

} // namespace tyloi::engine
