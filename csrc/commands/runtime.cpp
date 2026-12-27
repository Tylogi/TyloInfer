#include "host/host.h"
#include "cli.h"
#include "run.h"
#include "engine/config.h"
#include "engine/engine.h"
#include "engine/generation/mtp/limits.h"
#include "engine/io/path.h"
#include "engine/load.h"
#include "engine/weights/expert_load_progress.h"
#if TYLOINFER_CLI_METAL
#include "engine/backends/metal/native/device.h"
#endif
#if TYLOINFER_CLI_CUDA
#include "cuda_startup.h"
#include "engine/backends/cuda/native/determinism.h"
#include <cuda_runtime_api.h>
#include "plugins/abi.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/models/lfm3/serving.h"
#endif
#include "engine/models/source/decision.h"
#include "engine/models/source/model.h"
#include "engine/models/source/model_config.h"
#include "transport/include/transport.h"
#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tyloi::host {
std::string inspect_config(const ModelSource& source, const std::string& config_path) {
    const auto config_json = models::config_json(source, config_path);
    nlohmann::json result{{"architecture", source.architecture()},
                          {"config", nlohmann::json::parse(config_json)},
                          {"paths", nlohmann::json::array()},
                          {"tensors", nlohmann::json::object()}};
    const auto defaults = models::context_defaults(config_json);
    result["default_context_size"] = defaults.context_size;
    result["sparse_attention"] = defaults.sparse_attention;
    const auto decision = models::decision_spec(source);
    result["structured_decisions"] = decision.has_value();
    if (decision)
        result["decision_vocabulary_readout"] = decision->vocabulary_readout;
#if TYLOINFER_CLI_CUDA
    if (decision)
        result["vision_resident"] = cuda::options::vision_resident();
    const auto& config = result.at("config");
    if (models::lfm3::d1::matches_model_config(config_json)) {
        result["structured_decisions"] = true;
        result["decision_vocabulary_readout"] = true;
        result["vision_resident"] = true;
    }
    const auto& text = config.contains("text_config") ? config.at("text_config") : config;
    const auto type = text.find("model_type");
    const auto kind = type != text.end() && type->is_string() ? type->get<std::string>() : std::string{};
    if (kind == "qwen4" || kind == "qwen4_text" || kind == "qwen4_moe" || kind == "qwen4_moe_text" ||
        kind.starts_with("qwen4_exp")) {
        const auto layout = cuda::qsa_cache_layout();
        result["qsa_cache_layout"] = {{"tokens_per_block", layout.tokens_per_block},
                                       {"quantize_tokens", layout.quantize_tokens},
                                       {"gpu_view_bytes", layout.gpu_view_bytes},
                                       {"host_block_metadata_bytes", layout.host_block_metadata_bytes},
                                       {"shared_vram_cache_bytes", layout.shared_vram_cache_bytes},
                                       {"dense_shared_vram_cache_bytes", layout.dense_shared_vram_cache_bytes},
                                       {"private_vram_cache_bytes_per_layer", layout.private_vram_cache_bytes_per_layer},
                                       {"graph_query_capacity", layout.graph_query_capacity}};
    }
#endif
    for (const auto& path : source.source_paths()) {
        const auto value = path.generic_u8string();
        result["paths"].push_back(std::string(value.begin(), value.end()));
    }
    return result.dump();
}
} // namespace tyloi::host

namespace tyloi::commands {
namespace {

void print_help() {
    std::cout << "TyloInfer runtime\n\n"
              << "Usage:\n"
              << "  tyloi-host --model MODEL --transport stdio|http [OPTIONS]\n"
              << '\n'
              << "  tyloi-host --hardware-json\n"
              << "  tyloi-host --model MODEL --inspect-model-json\n"
              << "Runtime options:\n"
              << "  --model PATH                    model or split-model shard\n"
              << "  --gguf-companion PATH           additional GGUF tensors (repeatable)\n"
              << "  --inspect-model-json            inspect metadata without loading GPU weights\n"
              << "  --config PATH                   external model config\n"
              << "  --transport TYPE                stdio or http\n"
              << "  --host HOST                     HTTP bind host (default 127.0.0.1)\n"
              << "  --port N                        HTTP port (default 8080)\n"
              << "  --model-name NAME               API model name\n"
              << "  --api-key KEY                   API key\n"
              << "  --sampling-profile PATH         sampling profile override\n"
#if TYLOINFER_CLI_CUDA
              << "  --jev-model PATH                co-host a streamed Jev decision model (stdio)\n"
              << "  --jev-ctx-size N                context size for the paired Jev model\n"
              << "  --jev-yarn-context-extension    enable YaRN for the paired Jev model\n"
              << "  --jev-priority primary|jev      select who runs first when both have work\n"
#endif
              << "  --max-concurrent-requests N     concurrent request limit (CUDA default 4)\n"
#if TYLOINFER_CLI_CUDA
              << "  --deterministic                 use GPU expert math and fixed CUDA/MTP schedules\n"
              << "  --kv-allocation safe|streaming  reserve KV at load or grow as needed\n"
#endif
              << "  --prefill-chunk-size auto|N     compute chunk limit (default auto, max 8192)\n"
              << "  --tokenizer PATH                external tokenizer GGUF\n"
              << "  --ctx-size N                    context size; 0 selects a default\n"
              << "  --moe-gpu-cache-gb N            bounded MoE GPU cache\n"
#if TYLOINFER_CLI_CUDA
              << "  -t, --threads N                 positive CPU thread count\n"
              << "  -ngl, --n-gpu-layers N          non-negative GPU layer count\n"
              << "  --cpu-offload-layers RANGES     explicit CPU-offloaded layers\n"
              << "  --moe-cache-profile PATH        MoE cache profile\n"
              << "  --dflash2-draft PATH             DFlash2 (Qwen) or DFly2 (Hy4) checkpoint for CUDA/Metal\n"
              << "  --jev-weights stream|vram       Jev weight placement (default stream)\n"
              << "  --tensor-parallel DEVICES       device count or comma-separated IDs\n"
              << "  --tensor-split WEIGHTS          tensor-parallel weights\n"
              << "  --expert-parallel DEVICES       expert-parallel devices\n"
              << "  --expert-split WEIGHTS          expert-parallel weights\n"
              << "  --layer-parallel DEVICES        layer-placement devices\n"
              << "  --layer-split WEIGHTS           layer-placement weights\n"
#endif
#if TYLOINFER_CLI_METAL
              << "  --self-test-metal               verify the installed MLX Metal runtime\n"
#endif
              << "  -h, --help                      show this help\n";
}

struct RuntimeOptions : tyloi::engine::EngineOptions {
    std::string transport_host = "127.0.0.1";
    std::string runtime_model_name = "mfq-model", transport_api_key;
    std::string runtime_sampling_profile;
    int transport_port = 8080;
    bool transport_mode = false;
    bool stdio_mode = false;
    bool deterministic = false;
    bool inspect_model_json = false;
    std::string jev_model;
    std::int64_t jev_context_size = 0;
    bool jev_yarn_context_extension = false;
    bool jev_priority = false;
};

RuntimeOptions parse_runtime(ArgCursor& args, bool managed) {
    RuntimeOptions result;
    result.transport_mode = result.stdio_mode = managed;
#if TYLOINFER_CLI_CUDA
    result.device = tyloi::Device(tyloi::DeviceType::cuda);
#elif TYLOINFER_CLI_METAL
    result.device = tyloi::Device(tyloi::DeviceType::metal);
#else
#error "tyloi-engine requires a selected runtime backend"
#endif
    bool transport_option = false;
    while (!args.empty()) {
        const std::string_view option = args.next();
        if (option == "--help" || option == "-h") {
            print_help();
            throw HelpRequested{};
        }
        if (parse_load_option(option, args, result))
            continue;
        if (option == "--inspect-model-json") {
            result.inspect_model_json = true;
        } else if (option == "--transport") {
            if (result.transport_mode) {
                usage_error("runtime transport was specified more than once");
            }
            const std::string transport = args.value(option);
            if (transport != "stdio" && transport != "http") {
                usage_error("--transport must be stdio or http");
            }
            result.transport_mode = true;
            result.stdio_mode = transport == "stdio";
        } else if (option == "--host") {
            result.transport_host = args.value(option);
            transport_option = true;
        } else if (option == "--port") {
            result.transport_port = integer<int>(args.value(option), option);
            if (result.transport_port < 1 || result.transport_port > 65535) {
                usage_error("--port must be in [1, 65535]");
            }
            transport_option = true;
        }
#if TYLOINFER_CLI_CUDA
        else if (option == "--jev-model")
            result.jev_model = args.value(option);
        else if (option == "--jev-ctx-size") {
            result.jev_context_size = integer<std::int64_t>(args.value(option), option);
            if (result.jev_context_size <= 0)
                usage_error("--jev-ctx-size must be positive");
        } else if (option == "--jev-yarn-context-extension")
            result.jev_yarn_context_extension = true;
        else if (option == "--jev-priority") {
            const auto priority = args.value(option);
            if (priority != "primary" && priority != "jev")
                usage_error("invalid Jev priority");
            result.jev_priority = priority == "jev";
        } else if (option == "--deterministic") {
            result.deterministic = true;
            transport_option = true;
        } else if (option == "--kv-allocation") {
            const auto mode = args.value(option);
            if (mode == "safe")
                result.kv.allocation = tyloi::engine::KvAllocationMode::safe;
            else if (mode == "streaming")
                result.kv.allocation = tyloi::engine::KvAllocationMode::streaming;
            else
                usage_error("--kv-allocation must be safe or streaming");
        }
#endif
        else if (option == "--continuous-batching" || option == "--max-concurrent-requests") {
            result.continuous_batching = integer<int>(args.value(option), option);
            if (result.continuous_batching < (option == "--continuous-batching" ? 0 : 1) ||
                result.continuous_batching > 32) {
                usage_error(
                    "concurrent request limit must be in [1, 32] (legacy --continuous-batching also accepts 0)");
            }
            transport_option = true;
        } else if (option == "--prefill-chunk-size") {
            const auto value = args.value(option);
            result.prefill_chunk_size = value == "auto" ? 0 : integer<int64_t>(value, option);
            if (value != "auto" && (result.prefill_chunk_size <= 0 || result.prefill_chunk_size > 8192)) {
                usage_error("--prefill-chunk-size must be auto or an integer in [1, 8192]");
            }
            transport_option = true;
        } else if (option == "--model-name") {
            result.runtime_model_name = args.value(option);
            transport_option = true;
        } else if (option == "--api-key") {
            result.transport_api_key = args.value(option);
            transport_option = true;
        } else if (option == "--sampling-profile") {
            result.runtime_sampling_profile = args.value(option);
            transport_option = true;
        } else
            usage_error("unknown option: " + std::string(option));
    }

    const bool jev_options = result.jev_priority || result.jev_context_size || result.jev_yarn_context_extension;
    if ((!result.jev_model.empty() && !result.stdio_mode) || (jev_options && result.jev_model.empty()))
        usage_error("Jev pairing requires --jev-model and --transport stdio");
    if (result.model_path.empty())
        usage_error("--model is required");
    const int modes = static_cast<int>(result.transport_mode) + static_cast<int>(result.inspect_model_json);
    if (modes != 1) {
        usage_error("select exactly one execution mode: --inspect-model-json or --transport");
    }
    if (transport_option && !result.transport_mode) {
        usage_error("transport options require --transport");
    }
    if (result.transport_mode && !result.config_path.empty()) {
        usage_error("--config cannot be used with --transport");
    }
    return result;
}

std::string read_runtime_asset_text(const tyloi::ModelSource& source, std::string_view name) {
    const auto bytes = source.read_asset(name);
    if (bytes.empty())
        return {};
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

int run_transport_runtime(RuntimeOptions& options) {
    if (!options.config_path.empty()) {
        throw std::runtime_error("model runtime does not accept an external model config");
    }
    const auto model_path = native_path(path_from_utf8(options.model_path));
    bool d1 = false;
#if TYLOINFER_CLI_CUDA
    if (options.device.is_cuda())
        d1 = models::lfm3::d1::has_model_config(model_path);
#endif
    std::shared_ptr<const ModelSource> source;
    if (!d1) {
        source = tyloi::open_model_source(model_path, options.gguf_companions);
        if (!source->has_asset(tyloi::kModelConfigAsset) ||
            (!source->has_asset(tyloi::kTokenizerGgufAsset) && options.tokenizer_model.empty() &&
             !tyloi::models::has_embedded_hf_tokenizer(*source))) {
            throw std::runtime_error("model runtime requires model config and a supported tokenizer");
        }
    }

    if (options.stdio_mode && tyloi::engine::environment_value("TYLOINFER_REPORT_LOAD_PROGRESS"))
        options.load_progress = report_stdio_load_progress;
    auto engine = [&] {
        const tyloi::weights::ExpertLoadProgressScope progress(options.load_progress ? report_stdio_expert_progress
                                                                                     : nullptr);
        return tyloi::engine::load(options);
    }();
    std::unique_ptr<tyloi::engine::Engine> jev;
#if TYLOINFER_CLI_CUDA
    if (!options.jev_model.empty()) {
        if (d1 || (source && models::decision_spec(*source)))
            throw std::invalid_argument("Jev requires a primary generation model");
        tyloi::engine::EngineOptions auxiliary;
        auxiliary.device = options.device;
        auxiliary.model_path = options.jev_model;
        auxiliary.context_size = options.jev_context_size;
        auxiliary.yarn_context_extension = options.jev_yarn_context_extension;
        auxiliary.jev_full_vram = false;
        // The paired worker owns its KV policy independently of the primary model.
        auxiliary.kv.placement = "vram";
        auxiliary.kv.qsa_mode = tyloi::engine::QsaCacheMode::legacy;
        auxiliary.kv.gpu_budget_bytes = 0;
        auxiliary.kv.ram_budget_bytes = 0;
        auxiliary.kv.ram_preallocated = true;
        auxiliary.kv.turboquant_k_bits = 8;
        auxiliary.kv.turboquant_v_bits = 8;
        jev = tyloi::engine::load(std::move(auxiliary));
        if (!jev->info().decisions)
            throw std::invalid_argument("Expected a Jev decision model");
        using Group = tyloi::engine::ExecutionGroup;
        auto group = std::make_shared<Group>();
        engine->coordinate(group, Group::Role::primary);
        jev->coordinate(group, Group::Role::auxiliary,
                        options.jev_priority ? Group::Priority::auxiliary : Group::Priority::primary);
    }
#endif
    const auto info = engine->info();
    if (options.transport_api_key.empty()) {
        const char* env_key = tyloi::engine::environment_value("TYLOINFER_API_KEY");
        if (env_key != nullptr)
            options.transport_api_key = env_key;
    }

    MfqHttpRuntimeTransportConfig transport_config;
    transport_config.host = options.transport_host;
    transport_config.port = options.transport_port;
    transport_config.model_name = options.runtime_model_name;
    transport_config.model_type = info.model_type;
    transport_config.backend = options.device.is_cuda() ? "cuda" : options.device.is_metal() ? "metal" : "cpu";
    transport_config.api_key = options.transport_api_key;
    transport_config.max_context = info.max_context;
    transport_config.vocab_size = info.vocab_size;
    transport_config.model_capabilities = info.capabilities;
    std::string embedded_profile;
    if (source) {
        if (const auto found = source->metadata().find("runtime.sampling.v1"); found != source->metadata().end())
            embedded_profile = found->second;
    }
    transport_config.runtime_profile = resolve_mfq_runtime_profile(
        options.model_path, info.capabilities.family, transport_config.model_type, transport_config.model_name,
        embedded_profile, source ? read_runtime_asset_text(*source, tyloi::kModelConfigAsset) : std::string{},
        options.runtime_sampling_profile);
    const auto* draft = tyloi::engine::environment_value("TYLOINFER_DFLASH2_DRAFT");
    if ((options.device.is_cuda() || options.device.is_metal()) &&
        (!options.dflash2_draft_path.empty() || (draft && *draft)))
        transport_config.runtime_profile.chat.mtp_max_draft_tokens = tyloi::engine::mtp::kMaximumBlockwiseDraftDepth;

    auto transport = options.stdio_mode ? make_mfq_stdio_transport(transport_config, jev.get())
                                        : make_mfq_http_transport(transport_config);
    return transport->run(*engine);
}

int execute_runtime(RuntimeOptions options, bool managed) {
    return with_command_errors([&]() -> int {
        if (options.inspect_model_json) {
            const auto source = open_model_source(path_from_utf8(options.model_path), options.gguf_companions);
            std::cout << host::inspect(*source, options.config_path) << '\n';
            return 0;
        }
#if TYLOINFER_CLI_CUDA
        cuda::deterministic_requested.store(options.deterministic, std::memory_order_relaxed);
#elif TYLOINFER_CLI_METAL
        if (managed)
            metal::initialize();
#endif
        std::optional<MfqIpcSession> ipc;
        if (managed)
            ipc.emplace();
        else if (options.stdio_mode)
            prepare_mfq_stdio_transport();
        return run_transport_runtime(options);
    });
}

} // namespace

int run_runtime(int argc, char** argv, bool managed) {
    try {
#if TYLOINFER_CLI_CUDA
        if (argc == 2 && std::string_view(argv[1]) == "--runtime-info-json") {
            std::cout << nlohmann::json{{"backend", "cuda"},
                                        {"abi", TYLOINFER_PLUGIN_ABI},
                                        {"cuda_runtime_major", CUDART_VERSION / 1000}}
                             .dump()
                      << '\n';
            return 0;
        }
        cuda::configure_cuda_startup();
#endif
#if TYLOINFER_CLI_METAL
        if (argc == 2 && std::string_view(argv[1]) == "--runtime-info-json") {
            std::cout << R"({"backend":"metal"})" << '\n';
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--self-test-metal") {
            return with_command_errors([] {
                tyloi::metal::self_test();
                return 0;
            });
        }
#endif
        ArgCursor args(argc, argv);
        return execute_runtime(parse_runtime(args, managed), managed);
    } catch (const HelpRequested&) {
        return 0;
    } catch (const UsageError& error) {
        return print_usage_error(error);
    }
}

} // namespace tyloi::commands
