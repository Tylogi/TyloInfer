#include "engine/backends/cuda/load.h"
#include "engine/engine.h"
#include "engine/config.h"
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
#include "engine/weights/cache/cache.h"
#include "engine/weights/memory.h"
#include "engine/weights/source/gguf.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "nlohmann/json.hpp"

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
    const auto path = std::filesystem::u8path(options.model_path);
    if (models::lfm3::d1::has_model_config(path))
        return models::lfm3::d1::load_decision_engine(path, options.context_size,
            !options.jev_full_vram.value_or(false), options.device.index);
    return load_native_engine(std::move(options), nullptr);
}

void reload(engine::Engine& engine, tyloi::engine::EngineOptions options) {
    if (typeid(engine) == typeid(tyloi::engine::Engine) ||
        typeid(engine) == typeid(minicpmo45::Engine)) {
        load_native_engine(std::move(options), &engine);
        return;
    }
    throw std::invalid_argument("unsupported CUDA engine for reload");
}

namespace {
std::unique_ptr<engine::Engine> load_native_engine(tyloi::engine::EngineOptions options, engine::Engine* target) {
    std::shared_ptr<const ModelSource> source;
    std::shared_ptr<tyloi::weights::Memory> ledger;
    auto weights = std::make_unique<tyloi::weights::Cache>();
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
        if (dump_env) std::cerr << "cuda knobs at load:\n" << env_dump();
        if (!options.context_size) options.context_size = 32768;
        auto [execution_config, numeric_options] = load_cuda_execution_config();
        load = std::move(execution_config);
        configure_load(load, options);
        config = engine::resolve_config(options.prefill_chunk_size, options.continuous_batching);
        config.preallocate_kv = options.kv.vram_preallocated.value_or(cuda::options::kv_vram_preallocated());
        if (options.cpu_threads > 0) mfq_set_num_threads(options.cpu_threads);
        root = std::make_unique<Executor>(std::move(numeric_options), options.device.index);
        {
            auto scope = root->enter(options.device.index);
            configure_placement(load, root->collectives(), options.device.index);
            root->set_primary(load.layer_placement.primary_device());
        }
        root->profiler().enabled = false;
        {
            auto outer_scope = root->enter(load.layer_placement.primary_device());
            weights->begin_load(load.cache.adapt);
            if (load.cache_bytes) {
                weights->configure(load.cache_bytes, load.cache, load.weights.preload, load.cache_profile);
                if (!load.cache_profile.empty() && !weights->empty())
                    std::cerr << "moe_cache_profile source=" << (options.moe_cache_profile_path.empty() ? "sidecar" : "explicit")
                        << " path=" << load.cache_profile << '\n';
            }
            ledger = std::make_shared<tyloi::weights::Memory>();
            tyloi::weights::LoadScope memory_load(*ledger);
            auto quantization = cuda_kv_quantization();
            if (options.kv.turboquant_k_bits || options.kv.turboquant_v_bits) {
                const auto k = options.kv.turboquant_k_bits ? *options.kv.turboquant_k_bits : *options.kv.turboquant_v_bits;
                const auto v = options.kv.turboquant_v_bits.value_or(k);
                quantization.bits = (double(k) + double(v)) / 2.0;
                if (!state::kv_bits_valid(quantization.bits) ||
                        quantization.key_bits() != k || quantization.value_bits() != v)
                    throw std::invalid_argument("unsupported TurboQuant K/V precision");
            }
            auto kv_policy = kv_memory_options();
            {
                auto scope = root->enter(load.layer_placement.primary_device());
                const auto block_draft = options.dflash2_draft_path.empty()
                    ? env_text("TYLOINFER_DFLASH2_DRAFT", {}) : options.dflash2_draft_path;
                const auto native_draft = env_value("TYLOINFER_MTP_NATIVE_GGUF");
                const bool native_predictor = block_draft.empty() && env_int("TYLOINFER_LOAD_NATIVE_MTP", 1, 0, 1);
                auto companions = options.gguf_companions;
                if (native_draft) {
                    if (!block_draft.empty())
                        throw std::invalid_argument("native MTP and DFlash2 drafts cannot both be selected");
                    if (!native_predictor)
                        throw std::invalid_argument("an external native MTP draft requires TYLOINFER_LOAD_NATIVE_MTP=1");
                    if (!tyloi::is_gguf_file(std::filesystem::u8path(options.model_path)))
                        throw std::invalid_argument("an external MTP GGUF requires a GGUF target");
                    companions.push_back(std::filesystem::u8path(*native_draft));
                }
                source = tyloi::open_model_source(options.model_path, companions);
                if (native_draft && !source->find_tensor("predictor.embedding_norm.weight"))
                    throw std::invalid_argument("the MTP GGUF companion has no canonical predictor tensors");
                auto definition = models::configure_yarn(load.yarn, load.yarn_context_extension,
                    models::config_json(*source, options.config_path), models::graph(*source).backbone,
                    options.context_size);
                const auto& kv = options.kv;
                if (kv.placement) kv_policy.placement = *kv.placement;
                if (kv.dynamic) kv_policy.dynamic = *kv.dynamic;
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
                if (!kv.ssd_directory.empty()) kv_policy.directory = kv_policy.qsa_directory = kv.ssd_directory;
                if (kv_policy.qsa_directory.empty() && !kv_policy.directory.empty())
                    kv_policy.qsa_directory = (std::filesystem::path(kv_policy.directory)/"qsa-kv").string();
                const auto backbone = models::graph(*source).backbone;
                const auto model_config = nlohmann::json::parse(definition);
                const auto& text_config = model_config.contains("text_config") ? model_config.at("text_config") : model_config;
                const auto width = text_config.value("head_dim", 0);
                const bool qsa = (backbone=="qwen4_exp" || backbone=="qwen4") &&
                    text_config.value("indexer_compress_ratio",0)==4 && width>0 && width<=1024;
                const bool compact = qsa && !quantization.enabled() && !kv_policy.dynamic &&
                    (kv_policy.placement=="ram" || kv_policy.placement=="auto" || kv_policy.placement=="auto_ssd");
                const bool legacy_qsa_override = env_lookup("TYLOINFER_QSA_CACHE_MODE") ||
                    env_lookup("TYLOINFER_QSA_RAM_KV_BITS") || kv_policy.qsa_ram_bits.has_value();
                if (kv.qsa_mode || (compact && !legacy_qsa_override)) {
                    switch (kv.qsa_mode.value_or(engine::QsaCacheMode::automatic)) {
                    case engine::QsaCacheMode::legacy: kv_policy.qsa_ram_bits.reset(); break;
                    case engine::QsaCacheMode::automatic:
                        if (!compact) kv_policy.qsa_ram_bits.reset();
                        else if (!kv_policy.qsa_ram_bits) {
                            kv_policy.qsa_ram_bits = 8;
                            kv_policy.qsa_fixed_precision = true;
                            if (kv.qsa_mode && !kv.placement && !env_lookup("TYLOINFER_KV_PLACEMENT") &&
                                !kv_policy.qsa_directory.empty())
                                kv_policy.placement = "auto_ssd";
                        }
                        break;
                    case engine::QsaCacheMode::fp16: kv_policy.qsa_ram_bits = 16; kv_policy.qsa_fixed_precision = true; break;
                    case engine::QsaCacheMode::affine8: kv_policy.qsa_ram_bits = 8; kv_policy.qsa_fixed_precision = true; break;
                    case engine::QsaCacheMode::tq4: kv_policy.qsa_ram_bits = 4; kv_policy.qsa_fixed_precision = true; break;
                    case engine::QsaCacheMode::adaptive: kv_policy.qsa_ram_bits = 0; kv_policy.qsa_fixed_precision = false; break;
                    }
                    if (kv_policy.qsa_ram_bits && !compact)
                        throw std::invalid_argument("compressed QSA KV requires four-token blocks and RAM or automatic KV placement");
                } else if (!qsa) kv_policy.qsa_ram_bits.reset();
                root->init_kv(kv_policy, kv.placement || kv.dynamic || kv.qsa_mode ||
                    kv.ram_preallocated || kv.gpu_budget_bytes || kv.ram_budget_bytes || !kv.ssd_directory.empty());
                const auto loader = weights->loader(*source, load.weights,
                    {Device(kCUDA, load.layer_placement.primary_device()), load.drop_file_cache,
                        load.tensor_parallel, moe_parallel_config(load)});
                auto policy = model_options(load, options.context_size, true, root->mode().transposed);
                policy.kv_quantization = quantization;
                policy.preallocate = config.preallocate_kv;
                if (options.jev_full_vram) {
                    if (!models::decision_spec(*source))
                        throw std::invalid_argument("--jev-weights requires a Jev decision model");
                    policy.stream_layer_weights = !*options.jev_full_vram;
                } else if (env_value("TYLOINFER_LAYER_WEIGHT_STREAMING")) {
                    policy.stream_layer_weights = env_int("TYLOINFER_LAYER_WEIGHT_STREAMING", 0, 0, 1) != 0;
                }
                policy.prefetch_layer_weights = env_int("TYLOINFER_LAYER_WEIGHT_PREFETCH", 1, 0, 1) != 0;
                policy.dflash2_draft_path = block_draft;
                policy.native_predictor = native_predictor;
                models::load(model, source, definition, loader, load.layer_placement, policy);
                if (model->info().streamed_weights && config.continuous_batch.max_sequences)
                    throw std::invalid_argument("layer weight streaming requires serial inference");
                load.dense_cpu_layer_count = load.n_gpu_layers >= 0
                    ? static_cast<int>(std::max<std::int64_t>(models::graph(*source).topology.text_layers - load.n_gpu_layers, 0)) : 0;
                if (root->kv_offload() && !model->info().streamed_kv)
                    throw std::invalid_argument("CUDA streamed KV requires a QSA model");
                if (model->predictor())
                    predictor_execution = root->fork(load.layer_placement.primary_device());
                state = model->make_state();
                if (auto* predictor = model->predictor(); predictor && !state->predictor)
                    state->predictor = predictor->make_state();
                root->finalize_kv(*weights);
                std::size_t pending_kv = 0;
                if (config.preallocate_kv) {
                    const Device primary(kCUDA, load.layer_placement.primary_device());
                    for (const auto& [device, bytes] : state->preallocate_growth()) {
                        if (device != primary) continue;
                        if (pending_kv > std::numeric_limits<std::size_t>::max() - bytes)
                            throw std::overflow_error("pending KV reserve overflow");
                        pending_kv += bytes;
                    }
                }
                const auto memory = root->kv_memory();
                const auto reserve = memory ? memory->growth_reserve() : 0;
                if (reserve > std::numeric_limits<std::size_t>::max() - pending_kv)
                    throw std::overflow_error("KV reserve overflow");
                weights->finalize(reserve + pending_kv, memory ? memory->expert_budget_charge() : 0);
                weights->drain();
                root->drain();
                report_cuda_memory(load.report_cuda_memory, "loaded");
                if (root->kv_offload() && !model->info().streamed_kv)
                    throw std::invalid_argument("CUDA streamed KV requires a QSA model");
            }
            graph = root->graph();
            auto kv_key = quantization.enabled() ? "-tq-v1-k" + std::to_string(quantization.key_bits()) +
                "v" + std::to_string(quantization.value_bits()) : std::string{};
            if (kv_policy.qsa_ram_bits)
                kv_key += ";qsa-ram-session-v3=" + std::to_string(*kv_policy.qsa_ram_bits) +
                    (kv_policy.qsa_fixed_precision ? "-fixed" : "");
            if (const auto* draft = model->predictor()) kv_key += draft->session_cache_key();
            kv_key += state->session_cache_key();
            const bool separate = separate_memory(load.layer_placement.primary_device());
            if (separate)
                config.prefix_cache.hot_bytes = engine::environment_uint64(
                    "TYLOINFER_RUNTIME_PREFIX_CACHE_HOT_BYTES", 0);
            sessions = models::make_sessions(*source, config.session_cache, config.prefix_cache,
                model->info().max_context, state->supports_text_session_state(),
                state->supports_paged_text_session_state(),
                Device(kCUDA, load.layer_placement.primary_device()),
                separate, kv_key, state->supports_host_text_session_state());
        }
        root->mode().ffn.independent |= model->info().separate_projections;
        const auto mode = root->forward_mode(load.layer_placement.primary_device());
        config.device = Device(kCUDA, load.layer_placement.primary_device());
        configure_generation(config, load, *root, *weights, model->info());
        config.continuous_batch.preallocate = config.preallocate_kv;
        const auto model_info = model->info();
        const auto vocab_size = static_cast<std::int32_t>(model_info.vocab_size);
        auto text = engine::TextProcessor::load(*source, options.tokenizer_model,
            vocab_size, model_info.model_type, model->decisions());
        config.stop_token_ids = models::stop_token_ids(models::config_json(*source, options.config_path), vocab_size);
        config.resident_budget_bytes = ::tyloi::cuda::options::resident_budget_bytes();
        models::ForwardOptions forward{mode.kv_capacity, mode.trace, mode.trace_layer, mode.primary, mode.ffn.batch_serial};
        const bool mini = dynamic_cast<minicpmo45::text::Model*>(model.get()) != nullptr;
        if (target && (dynamic_cast<minicpmo45::Engine*>(target) != nullptr) != mini)
            throw std::invalid_argument("CUDA reload cannot change the engine model family");
        execution = std::move(root);
        if (target) {
            target->rebind(std::move(model), std::move(execution), std::move(config), std::move(source),
                std::move(ledger), std::move(weights), std::move(state), std::move(sessions),
                std::move(text), forward, std::move(graph), {}, std::move(predictor_execution));
            return {};
        }
        if (mini)
            return std::make_unique<minicpmo45::Engine>(std::move(model), std::move(execution), std::move(config),
                std::move(source), std::move(ledger), std::move(weights), std::move(state),
                std::move(sessions), std::move(text), forward, std::move(graph),
                std::unique_ptr<engine::Batch>{}, std::move(predictor_execution));
        return std::make_unique<engine::Engine>(std::move(model), std::move(execution), std::move(config),
            std::move(source), std::move(ledger), std::move(weights), std::move(state),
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
                    try { work(); } catch (...) { if (!cleanup) cleanup = std::current_exception(); }
                };
                if (graph) graph->invalidate();
                finish([&] { if (weights) weights->drain(); });
                finish([&] {
                    if (predictor_execution) {
                        auto predictor_scope = predictor_execution->enter();
                        predictor_execution->drain();
                    }
                });
                finish([&] { owner->drain(); });
                if (cleanup) std::rethrow_exception(cleanup);
                if (weights) weights->release_workspace();
                owner->drain();
                graph.reset();
                state.reset(); sessions.reset();
                if (weights) weights->clear_workspace();
                model.reset();
                if (predictor_execution) {
                    auto predictor_scope = predictor_execution->enter();
                    predictor_execution->clear();
                }
                predictor_execution.reset();
                owner->clear();
                weights.reset();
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
