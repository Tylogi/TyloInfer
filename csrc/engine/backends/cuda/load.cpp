#include "engine/backends/cuda/load.h"
#include "engine/engine.h"
#include "engine/config.h"
#include "engine/io/path.h"
#include "engine/models/common/load.h"
#include "engine/models/prepare.h"
#include "engine/ops/ops.h"
#include "engine/models/load.h"
#include "engine/models/source/model_graph.h"
#include "engine/models/causal_model.h"
#include "engine/models/common/mtp.h"
#include "engine/models/lfm3/serving.h"
#include "engine/models/minicpmo45/engine.h"
#include "engine/models/minicpmo45/text/model.h"
#include "engine/models/source/model_config.h"
#include "engine/models/source/decision.h"
#include "engine/models/session/cache.h"
#include "engine/models/input.h"
#include "engine/requests/processor.h"
#include "engine/state/session/sessions.h"

#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/config.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/residency.h"
#include "engine/weights/memory.h"
#include "engine/weights/source/formats.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/weights/source/meta.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>

namespace tyloi::cuda {

namespace {

std::unique_ptr<engine::Engine> load_native_engine(tyloi::engine::EngineOptions options, engine::Engine* target);

} // namespace

std::unique_ptr<engine::Engine> load(tyloi::engine::EngineOptions options) {
    const auto path = native_path(path_from_utf8(options.model_path));
    if (models::lfm3::d1::has_model_config(path))
        return models::lfm3::d1::load_decision_engine(path, options.context_size,
                                                      !options.jev_full_vram.value_or(false), options.device.index);
    return load_native_engine(std::move(options), nullptr);
}

void reload(engine::Engine& engine, tyloi::engine::EngineOptions options) {
    if (typeid(engine) == typeid(tyloi::engine::Engine) || typeid(engine) == typeid(minicpmo45::Engine)) {
        load_native_engine(std::move(options), &engine);
        return;
    }
    throw std::invalid_argument("unsupported CUDA engine for reload");
}

namespace {
std::unique_ptr<engine::Engine> load_native_engine(tyloi::engine::EngineOptions options, engine::Engine* target) {
    std::shared_ptr<const ModelSource> source;
    std::shared_ptr<tyloi::weights::Memory> ledger;
    CudaLoadConfig load;
    tyloi::engine::Config config;
    std::unique_ptr<Executor> root;
    std::unique_ptr<tyloi::Executor> execution;
    std::unique_ptr<tyloi::Executor> predictor_execution;
    std::unique_ptr<models::CausalModel> model;
    std::unique_ptr<models::State> state;
    std::unique_ptr<tyloi::state::Sessions> sessions;
    std::unique_ptr<tyloi::Executor::Graph> graph;
    try {
        const bool dump_env = env_flag("TYLOINFER_CUDA_ENV_DUMP", false);
        env_freeze();
        if (dump_env)
            std::cerr << "cuda knobs at load:\n" << env_dump();
        auto [execution_config, numeric_options] = load_cuda_execution_config();
        load = std::move(execution_config);
        configure_load(load, options);
        config = engine::resolve_config(options);
        config.preallocate_kv = options.kv.vram_preallocated.value_or(cuda::options::kv_vram_preallocated());
        if (options.kv.allocation)
            config.preallocate_kv = *options.kv.allocation == engine::KvAllocationMode::safe;
        if (options.cpu_threads > 0)
            mfq_set_num_threads(options.cpu_threads);
        root = std::make_unique<Executor>(std::move(numeric_options), options.device.index);
        {
            auto scope = root->enter(options.device.index);
            configure_placement(load, root->collectives(), options.device.index);
            root->set_primary(load.layer_placement.primary_device());
        }
        root->profiler().enabled = false;
        {
            auto outer_scope = root->enter(load.layer_placement.primary_device());
            root->residency().begin_load(load.cache.adapt);
            root->residency().configure(load.cache_bytes, load.cache, load.weights.preload, load.cache_profile);
            if (!load.cache_profile.empty())
                std::cerr << "moe_cache_profile source="
                          << (options.moe_cache_profile_path.empty() ? "sidecar" : "explicit")
                          << " path=" << load.cache_profile << '\n';
            ledger = std::make_shared<tyloi::weights::Memory>();
            tyloi::weights::LoadScope memory_load(*ledger);
            const auto kv_precision =
                engine::kv_precision_policy(options.kv.turboquant_k_bits, options.kv.turboquant_v_bits);
            const state::KvQuantization quantization{kv_precision.turboquant_bits.value_or(0)};
            auto kv_policy = kv_memory_options(&kv_precision);
            {
                auto scope = root->enter(load.layer_placement.primary_device());
                const auto block_draft = options.dflash2_draft_path.empty() ? env_text("TYLOINFER_DFLASH2_DRAFT", {})
                                                                            : options.dflash2_draft_path;
                const auto native_draft = env_value("TYLOINFER_MTP_NATIVE_GGUF");
                const bool native_predictor = block_draft.empty() &&
                    (options.native_mtp ? *options.native_mtp : env_int("TYLOINFER_LOAD_NATIVE_MTP", 1, 0, 1));
                const auto model_path = path_from_utf8(options.model_path);
                auto companions = options.gguf_companions;
                if (native_draft) {
                    if (!block_draft.empty())
                        throw std::invalid_argument("native MTP and DFlash2 drafts cannot both be selected");
                    if (!native_predictor)
                        throw std::invalid_argument(
                            "an external native MTP draft requires TYLOINFER_LOAD_NATIVE_MTP=1");
                    if (!tyloi::is_gguf_file(model_path))
                        throw std::invalid_argument("an external MTP GGUF requires a GGUF target");
                    companions.push_back(path_from_utf8(*native_draft));
                }
                source = tyloi::open_model_source(model_path, companions);
                if (native_draft && !source->find_tensor("predictor.embedding_norm.weight"))
                    throw std::invalid_argument("the MTP GGUF companion has no canonical predictor tensors");
                auto definition = models::config_json(*source, options.config_path);
                if (!options.context_size)
                    options.context_size = models::context_defaults(definition).context_size;
                definition = models::configure_yarn(load.yarn, load.yarn_context_extension, std::move(definition),
                                                    models::graph(*source).backbone, options.context_size);
                const auto& kv = options.kv;
                if (kv.placement)
                    kv_policy.placement = *kv.placement;
                if (kv.dynamic)
                    kv_policy.dynamic = *kv.dynamic;
                if (kv.ram_preallocated) {
                    kv_policy.ram_preallocated = *kv.ram_preallocated;
                    kv_policy.budget_policy = true;
                }
                if (kv.gpu_budget_bytes) {
                    kv_policy.gpu_budget = *kv.gpu_budget_bytes;
                    kv_policy.budget_policy = true;
                }
                if (kv.ram_budget_bytes) {
                    kv_policy.ram_limit = *kv.ram_budget_bytes;
                    kv_policy.ram_limit_set = true;
                }
                if (!kv.ssd_directory.empty())
                    kv_policy.directory = kv_policy.qsa_directory = kv.ssd_directory;
                if (kv_policy.qsa_directory.empty() && !kv_policy.directory.empty())
                    kv_policy.qsa_directory = (std::filesystem::path(kv_policy.directory) / "qsa-kv").string();
                const auto backbone = models::graph(*source).backbone;
                const auto model_config = tyloi::Metadata::parse(definition);
                const auto& text_config =
                    model_config.contains("text_config") ? model_config.at("text_config") : model_config;
                const auto width = text_config.value("head_dim", 0);
                const bool qsa = (backbone == "qwen4_exp" || backbone == "qwen4" || backbone == "qwen4_moe") &&
                                 text_config.value("indexer_compress_ratio", 0) == 4 && width > 0 && width <= 1024;
                configure_qsa_kv_memory(kv_policy, kv, qsa, quantization.enabled());
                load.weights.mirror_attention_kv = env_flag("TYLOINFER_TP_MIRROR_QWEN35_ATTENTION_KV", true);
                auto loader =
                    tyloi::weights::Loader(*source, root->residency(), load.weights,
                                           {Device(kCUDA, load.layer_placement.primary_device()), load.drop_file_cache,
                                            load.tensor_parallel, moe_parallel_config(load)});
                loader.progress = options.load_progress;
                auto policy = model_options(load, options.context_size, true, root->mode().transposed);
                policy.kv_quantization = quantization;
                policy.kv_precision = kv_precision;
                const auto decision = models::decision_spec(*source);
                if (decision && policy.kv_precision.raw == state::RawKvPrecision::unspecified)
                    policy.kv_precision.raw = state::RawKvPrecision::int8;
                policy.preallocate = config.preallocate_kv;
                if (options.jev_full_vram) {
                    if (!decision)
                        throw std::invalid_argument("--jev-weights requires a Jev decision model");
                    policy.stream_layer_weights = !*options.jev_full_vram;
                } else if (options.stream_layer_weights) {
                    policy.stream_layer_weights = *options.stream_layer_weights;
                } else if (env_value("TYLOINFER_LAYER_WEIGHT_STREAMING")) {
                    policy.stream_layer_weights = env_int("TYLOINFER_LAYER_WEIGHT_STREAMING", 0, 0, 1) != 0;
                }
                policy.prefetch_layer_weights = env_int("TYLOINFER_LAYER_WEIGHT_PREFETCH", 1, 0, 1) != 0;
                policy.transient_layer_weights = bool(decision) && policy.stream_layer_weights.value_or(true);
                if (policy.transient_layer_weights) {
                    policy.preallocate = false;
                    config.preallocate_kv = false;
                    kv_policy.dynamic = true;
                }
                root->init_kv(kv_policy, kv.allocation || kv.placement || kv.dynamic || kv.qsa_mode ||
                                             kv.ram_preallocated || kv.gpu_budget_bytes || kv.ram_budget_bytes ||
                                             !kv.ssd_directory.empty());
                policy.dflash2_draft_path = block_draft;
                policy.native_predictor = native_predictor;
                policy.defer_predictor_weights = true;
                models::load(model, source, definition, loader, load.layer_placement, policy);
                if (model->info().streamed_weights)
                    config.continuous_batch.max_sequences = 0;
                load.dense_cpu_layer_count =
                    load.n_gpu_layers >= 0 ? static_cast<int>(std::max<std::int64_t>(
                                                 models::graph(*source).topology.text_layers - load.n_gpu_layers, 0))
                                           : 0;
                if (root->kv_offload() && !model->info().streamed_kv)
                    throw std::invalid_argument("CUDA streamed KV requires a QSA model");
                if (model->predictor())
                    predictor_execution = root->fork(load.layer_placement.primary_device());
                state = model->make_state();
                if (auto* predictor = model->predictor(); predictor && predictor->weights_ready() && !state->predictor)
                    state->predictor = state->make_predictor(*predictor);
                root->finalize_kv();
                std::size_t pending_kv = 0;
                if (config.preallocate_kv) {
                    const Device primary(kCUDA, load.layer_placement.primary_device());
                    for (const auto& [device, bytes] : state->preallocate_growth()) {
                        if (device != primary)
                            continue;
                        if (pending_kv > std::numeric_limits<std::size_t>::max() - bytes)
                            throw std::overflow_error("pending KV reserve overflow");
                        pending_kv += bytes;
                    }
                }
                const auto memory = root->kv_memory();
                const auto reserve = memory ? memory->growth_reserve() : 0;
                if (reserve > std::numeric_limits<std::size_t>::max() - pending_kv)
                    throw std::overflow_error("KV reserve overflow");
                root->residency().finalize(reserve + pending_kv, memory ? memory->expert_budget_charge() : 0);
                root->drain();
                report_cuda_memory(load.report_cuda_memory, "loaded");
                if (root->kv_offload() && !model->info().streamed_kv)
                    throw std::invalid_argument("CUDA streamed KV requires a QSA model");
            }
            graph = root->graph();
            const auto state_key = state->session_cache_key();
            auto kv_key = state::kv_quantization_key(quantization);
            // Keep the existing explicit-precision namespace when the store
            // resolved an implicit dtype to the same physical packing.
            if (kv_key.empty() && !state_key.empty() &&
                state_key == state::kv_quantization_key(kv_precision.resolve(state::KvPrecisionCapability::packed)))
                kv_key = state_key;
            kv_key += qsa_session_key(kv_policy);
            if (const auto* draft = model->predictor())
                kv_key += draft->session_cache_key();
            kv_key += state_key;
            kv_key += session_layout_key(load, root->mode().transposed);
            const bool separate = separate_memory(load.layer_placement.primary_device());
            if (separate && !options.prefix_cache.hot_bytes)
                config.prefix_cache.hot_bytes =
                    engine::environment_uint64("TYLOINFER_RUNTIME_PREFIX_CACHE_HOT_BYTES", 0);
            sessions =
                models::make_sessions(*source, config.session_cache, config.prefix_cache, model->info().max_context,
                                      state->supports_text_session_state(), state->supports_paged_text_session_state(),
                                      Device(kCUDA, load.layer_placement.primary_device()), separate, kv_key,
                                      state->supports_host_text_session_state());
        }
        root->mode().ffn.independent |= model->info().separate_projections;
        const auto mode = root->forward_mode(load.layer_placement.primary_device());
        config.device = Device(kCUDA, load.layer_placement.primary_device());
        configure_generation(config, load, *root, root->residency(), model->info());
        config.continuous_batch.preallocate = config.preallocate_kv;
        const auto model_info = model->info();
        const auto vocab_size = static_cast<std::int32_t>(model_info.vocab_size);
        auto text = engine::TextProcessor::load(*source, options.tokenizer_model, vocab_size, model_info.model_type,
                                                model->decisions());
        config.stop_token_ids = models::stop_token_ids(models::config_json(*source, options.config_path), vocab_size);
        if (!options.resident_budget_bytes)
            config.resident_budget_bytes = ::tyloi::cuda::options::resident_budget_bytes();
        models::ForwardOptions forward{mode.kv_capacity, mode.trace, mode.trace_layer, mode.primary,
                                       mode.ffn.batch_serial};
        const bool mini = dynamic_cast<minicpmo45::text::Model*>(model.get()) != nullptr;
        if (target && (dynamic_cast<minicpmo45::Engine*>(target) != nullptr) != mini)
            throw std::invalid_argument("CUDA reload cannot change the engine model family");
        execution = std::move(root);
        if (target) {
            target->rebind(std::move(model), std::move(execution), std::move(config), std::move(source),
                           std::move(ledger), std::move(state), std::move(sessions), std::move(text), forward,
                           std::move(graph), {}, std::move(predictor_execution));
            return {};
        }
        if (mini)
            return std::make_unique<minicpmo45::Engine>(
                std::move(model), std::move(execution), std::move(config), std::move(source), std::move(ledger),
                std::move(state), std::move(sessions), std::move(text), forward, std::move(graph),
                std::unique_ptr<engine::Batch>{}, std::move(predictor_execution));
        return std::make_unique<engine::Engine>(std::move(model), std::move(execution), std::move(config),
                                                std::move(source), std::move(ledger), std::move(state),
                                                std::move(sessions), std::move(text), forward, std::move(graph),
                                                std::unique_ptr<engine::Batch>{}, std::move(predictor_execution));
    } catch (...) {
        const auto failure = std::current_exception();
        auto* owner = execution ? execution.get() : root.get();
        if (owner) {
            try {
                auto scope = owner->enter();
                std::exception_ptr cleanup;
                const auto finish = [&](auto&& work) {
                    try {
                        work();
                    } catch (...) {
                        if (!cleanup)
                            cleanup = std::current_exception();
                    }
                };
                finish([&] {
                    if (predictor_execution) {
                        auto predictor_scope = predictor_execution->enter();
                        predictor_execution->drain();
                    }
                });
                finish([&] { owner->drain(); });
                if (cleanup)
                    std::rethrow_exception(cleanup);
                if (graph)
                    graph->invalidate();
                owner->residency().release_workspace();
                owner->drain();
                graph.reset();
                state.reset();
                sessions.reset();
                model.reset();
                if (predictor_execution) {
                    auto predictor_scope = predictor_execution->enter();
                    predictor_execution->clear();
                }
                predictor_execution.reset();
                owner->clear();
            } catch (const std::exception& error) {
                std::cerr << "runtime_load_cleanup error=" << error.what() << std::endl;
                std::terminate();
            } catch (...) {
                std::cerr << "runtime_load_cleanup error=unknown" << std::endl;
                std::terminate();
            }
            execution.reset();
            root.reset();
        }
        std::rethrow_exception(failure);
    }
}
} // namespace

} // namespace tyloi::cuda
