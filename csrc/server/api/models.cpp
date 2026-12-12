#include "handlers.h"
#include "http.h"
#include "instance_json.h"
#include "models/instances.h"
#include "models/analysis.h"
#include "models/deletion.h"
#include "models/errors.h"
#include "models/policies.h"
#include "jobs/jobs.h"
#include "instance.h"
#include "engine/config.h"

#include <charconv>
#include <cmath>
#include <limits>

namespace tyloi::server {
namespace {
using json = nlohmann::json;

json directory_json(const ModelCatalog::DirectoryListing& listing) {
    auto data = json::array(), files = json::array();
    for (const auto& child : listing.children)
        data.push_back({{"id", child.id}, {"name", child.name}, {"model_file_count", child.model_file_count}});
    for (const auto& file : listing.files) files.push_back({{"name", file.name}, {"byte_size", file.bytes}});
    return {{"current_id", listing.current ? json(listing.current->id) : json(nullptr)},
        {"current_name", listing.current ? json(listing.current->name) : json(nullptr)},
        {"current_path", listing.current ? json(path_utf8(listing.path)) : json(nullptr)},
        {"parent_id", listing.parent_id ? json(*listing.parent_id) : json(nullptr)},
        {"model_file_count", listing.current ? listing.current->model_file_count : 0},
        {"can_open_directory", false}, {"can_open_in_finder", false}, {"files", std::move(files)}, {"data", std::move(data)}};
}

json artifacts(const std::vector<ModelCatalog::Artifact>& entries, const EngineInstances& instances) {
    auto data = json::array();
    for (const auto& item : entries) {
        const auto support = instances.support(item);
        data.push_back({{"id", item.id}, {"name", item.name}, {"architecture", item.architecture}, {"format", item.format},
            {"shard_count", item.shard_count}, {"missing_shards", item.missing_shards}, {"total_bytes", item.total_bytes},
            {"tensor_count", item.tensor_count}, {"record_count", item.record_count}, {"dtypes", item.dtypes},
            {"estimated_resident_weight_bytes", item.weight_memory ? json(item.weight_memory->resident()) : json(nullptr)},
            {"estimated_weight_bytes_by_role", item.weight_memory ? json{{"dense", item.weight_memory->dense},
                {"experts", item.weight_memory->experts}, {"embedding", item.weight_memory->embedding}} : json(nullptr)},
            {"context_capacity", item.context_capacity ? json(*item.context_capacity) : json(nullptr)},
            {"default_context_size", item.default_context_size},
            {"yarn_context_capacity", item.yarn_context_capacity ? json(*item.yarn_context_capacity) : json(nullptr)},
            {"sparse_attention", item.sparse_attention}, {"structured_decisions", item.structured_decisions},
            {"asset_kind", item.asset_kind}, {"gguf_companion_required", item.gguf_companion_required},
            {"dflash2_target", item.dflash2_target ? json(*item.dflash2_target) : json(nullptr)},
            {"manual_kv_settings", instances.backend() == "cuda" && support.supported && !item.structured_decisions},
            {"jev_weight_policy", instances.backend() == "cuda" && support.supported && item.structured_decisions},
            {"complete", item.complete}, {"error", item.error.empty() ? json(nullptr) : json(item.error)},
            {"loadable", support.supported}, {"support_error", support.reason.empty() ? json(nullptr) : json(support.reason)},
            {"modified_at", item.modified_at}});
    }
    return {{"data", std::move(data)}};
}

void fields(const json& request, std::initializer_list<const char*> allowed) {
    if (!request.is_object()) throw ApiError(400, "invalid_request", "request must be a JSON object");
    for (const auto& item : request.items())
        if (std::find(allowed.begin(), allowed.end(), item.key()) == allowed.end())
            throw ApiError(400, "invalid_request", "unknown model operation parameter: " + item.key());
}

std::string selector(const json& request, const char* key) {
    if (!request.contains(key) || !request[key].is_string())
        throw ApiError(400, "invalid_request", std::string(key) + " must be a string");
    return request[key].get<std::string>();
}

std::int64_t integer(const json& request, const char* field, std::int64_t fallback, std::int64_t minimum, std::int64_t maximum) {
    if (!request.contains(field)) return fallback;
    const auto& value = request[field];
    if (!value.is_number_integer() || value < minimum || value > maximum)
        throw ApiError(400, "invalid_request", std::string(field) + " is outside its supported range");
    return value.get<std::int64_t>();
}

bool boolean_query(const httplib::Request& request, const char* name) {
    const auto value = request.get_param_value(name);
    if (request.has_param(name) && value != "true" && value != "false" && value != "1" && value != "0")
        throw ApiError(400, "invalid_request", std::string(name) + " must be a boolean");
    return value == "true" || value == "1";
}

void valid_token(const std::string& token) {
    if (token.size() != 64 || !std::all_of(token.begin(), token.end(),
            [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }))
        throw ApiError(400, "invalid_request", "token must be a SHA-256 hexadecimal digest");
}

std::int64_t policy_context_size(const ModelCatalog::Artifact& artifact, const json& policy, bool yarn) {
    const auto& overrides = policy.at("model_overrides");
    const auto override = overrides.find(artifact.name);
    const auto capacity = artifact.context_capacity.value_or(2147483647);
    if (override != overrides.end()) return yarn ? override->get<std::int64_t>() : std::min(override->get<std::int64_t>(), capacity);
    if (artifact.context_capacity) {
        const auto& cap = policy.at("max_context_size");
        if (!cap.is_null()) {
            const std::int64_t limited = std::min(cap.get<std::int64_t>(), *artifact.context_capacity);
            if (limited < *artifact.context_capacity) return limited;
        }
        return 0;
    }
    return artifact.sparse_attention ? artifact.default_context_size : policy.at("fallback_context_size").get<std::int64_t>();
}

std::optional<bool> optional_bool(const json& body, const char* field) {
    if (!body.contains(field)) return {};
    if (!body[field].is_boolean()) throw ApiError(400, "invalid_request", std::string(field) + " must be a boolean");
    return body[field].get<bool>();
}

engine::QsaCacheMode qsa_mode(const json& input, bool allow_legacy = false) {
    using Mode = engine::QsaCacheMode;
    if (input == "automatic") return Mode::automatic;
    if (allow_legacy && input == "legacy") return Mode::legacy;
    if (allow_legacy && input == "fp16") return Mode::fp16;
    if (input == "affine8") return Mode::affine8;
    if (input == "tq4") return Mode::tq4;
    if (input == "adaptive") return Mode::adaptive;
    throw ApiError(400, "invalid_request", "unsupported qsa_mode");
}

void apply_quantization(engine::KvLoadOptions& kv, const json& quantization) {
    const double bits = quantization.value("enabled", false) ? quantization.at("bits").get<double>() : 0;
    kv.turboquant_k_bits = std::floor(bits);
    kv.turboquant_v_bits = std::ceil(bits);
}

void apply_memory(engine::KvLoadOptions& kv, const json& memory) {
    kv.placement = memory.at("placement").get<std::string>();
    kv.dynamic = memory.at("allocation") == "dynamic";
    kv.ram_preallocated = memory.at("ram_preallocated").get<bool>();
    const auto budget = [&memory](const char* name) -> std::optional<std::size_t> {
        const auto& bytes = memory.at(name);
        if (bytes.is_null()) return {};
        if (bytes.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max())
            throw ApiError(400, "invalid_request", std::string(name) + " exceeds address space");
        return bytes.get<std::size_t>();
    };
    kv.gpu_budget_bytes = budget("gpu_budget_bytes");
    kv.ram_budget_bytes = budget("ram_budget_bytes");
    if (memory.contains("qsa_mode")) kv.qsa_mode = qsa_mode(memory.at("qsa_mode"), true);
}
} // namespace

LoadOptions model_load_options(const ModelCatalog::Artifact& artifact, const RuntimePolicies& policies,
        const json& requirements, const std::string& backend, const std::filesystem::path& ssd_kv_directory) {
    const auto policy = policies.context_policy();
    const auto value = [&](const char* request, const char* stored) {
        if (requirements.contains(request) && !requirements.at(request).is_null()) return requirements.at(request);
        return policy.at(stored).value(artifact.name, json{});
    };
    LoadOptions options;
    const auto yarn = value("yarn_enabled", "model_yarn_enabled");
    if (!yarn.is_null()) options.yarn_context_extension = optional_bool(json{{"yarn_enabled", yarn}}, "yarn_enabled").value();
    options.context_size = requirements.value("context_size", json{}).is_null()
        ? policy_context_size(artifact, policy, options.yarn_context_extension)
        : integer(requirements, "context_size", 0, 1, 2147483647);
    if (const auto chunk = requirements.value("prefill_chunk_size", json{}); !chunk.is_null() && chunk != "auto")
        options.prefill_chunk_size = integer(requirements, "prefill_chunk_size", 0, 0, 8192);
    if (!requirements.value("continuous_batching", json{}).is_null())
        options.continuous_batching = static_cast<int>(integer(requirements, "continuous_batching", 0, 0, engine::max_continuous_batch_sequences));
    if (const auto devices = requirements.value("device_ids", json{}); !devices.is_null()) {
        if (!devices.is_array() || devices.size() != 1 || !devices.front().is_string() || backend != "cuda")
            throw ApiError(400, "invalid_request", "device_ids requires a single CUDA device index");
        std::string_view id = devices.front().get_ref<const std::string&>();
        if (id.rfind("cuda:", 0) == 0) id.remove_prefix(5);
        const auto [end, status] = std::from_chars(id.data(), id.data() + id.size(), options.device_index);
        if (status != std::errc{} || end != id.data() + id.size() || options.device_index < 0)
            throw ApiError(400, "invalid_request", "device_ids requires a non-negative CUDA device index");
    }
    if (const auto companions = requirements.value("gguf_companions", json{}); !companions.is_null()) {
        if (!companions.is_array() || (artifact.format != "gguf" && !companions.empty()))
            throw ApiError(400, "invalid_request", "gguf_companions requires an array of files for a GGUF model");
        for (const auto& entry : companions) {
            if (!entry.is_string()) throw ApiError(400, "invalid_request", "GGUF companion files must be specified as paths");
            const auto& name = entry.get_ref<const std::string&>();
            if (name.find('\0') != std::string::npos) throw ApiError(400, "invalid_request", "invalid GGUF companion path");
            const auto path = std::filesystem::u8path(name);
            if (!path.is_absolute()) throw ApiError(400, "invalid_request", "GGUF companion paths must be absolute");
            options.gguf_companions.push_back(path);
        }
    }
    if (const auto jev = requirements.value("jev_weights", json{}); !jev.is_null()) {
        if (jev != "stream" && jev != "vram") throw ApiError(400, "invalid_request", "jev_weights must be stream or vram");
        if (!artifact.structured_decisions) throw ApiError(400, "invalid_request", "jev_weights requires a decision model");
        options.jev_full_vram = jev == "vram";
    }
    if (artifact.structured_decisions && !options.jev_full_vram) options.jev_full_vram = false;
    if (const auto priority = requirements.value("jev_priority", json{}); !priority.is_null()) {
        if (!artifact.structured_decisions || (priority != "primary" && priority != "jev"))
            throw ApiError(400, "invalid_request", "jev_priority requires primary or jev for a decision model");
        options.jev_priority = priority == "jev";
    }

    auto& kv = options.kv;
    if(const auto mode=requirements.value("kv_allocation",json{});!mode.is_null()) {
        if(backend!="cuda")throw ApiError(400,"kv_allocation_unsupported","KV allocation modes require CUDA");
        if(mode=="safe")kv.allocation=engine::KvAllocationMode::safe;
        else if(mode=="streaming")kv.allocation=engine::KvAllocationMode::streaming;
        else throw ApiError(400,"invalid_request","kv_allocation must be safe or streaming");
    }
    if (backend == "cuda" && artifact.sparse_attention) {
        kv.qsa_mode = engine::QsaCacheMode::automatic;
        kv.ssd_directory = path_utf8(ssd_kv_directory);
    }
    const auto offload = value("qsa_kv_offload", "model_qsa_kv_offload");
    if (!offload.is_null()) {
        const auto settings = checked_qsa_kv(offload);
        const bool enabled = settings.at("enabled").get<bool>();
        if (enabled && !artifact.sparse_attention) throw ApiError(400, "qsa_kv_offload_unsupported", "SSD KV requires sparse attention");
        if (artifact.sparse_attention) kv.placement = enabled ? "auto_ssd" : "auto";
        if (enabled) {
            kv.gpu_budget_bytes = settings.at("budget_bytes").get<std::size_t>();
            if (!settings.at("ram_budget_bytes").is_null()) kv.ram_budget_bytes = settings.at("ram_budget_bytes").get<std::size_t>();
        }
    }
    const auto memory = value("kv_memory", "model_kv_memory");
    if (!memory.is_null()) apply_memory(kv, checked_kv_memory(memory));
    const auto quantization = value("kv_quantization", "model_kv_quantization");
    if (!quantization.is_null()) apply_quantization(kv, checked_kv_quantization(quantization));

    if (const auto manual = requirements.value("context_management", json{}); !manual.is_null()) {
        fields(manual, {"automatic", "ssd_kv", "ram_preallocated", "vram_preallocated", "kv_quantization", "qsa_mode"});
        const auto ssd = optional_bool(manual, "ssd_kv");
        const auto ram = optional_bool(manual, "ram_preallocated");
        const auto vram = optional_bool(manual, "vram_preallocated");
        if (!optional_bool(manual, "automatic").value_or(true)) {
            if (backend != "cuda") throw ApiError(501, "kv_memory_unsupported", "manual KV settings require the CUDA backend");
            if (artifact.sparse_attention) {
                if (ssd) kv.placement = *ssd ? "auto_ssd" : "auto";
                if (ram) kv.ram_preallocated = ram;
                if (manual.contains("qsa_mode")) kv.qsa_mode = qsa_mode(manual.at("qsa_mode"));
            } else if (vram) kv.vram_preallocated = vram;
            if (manual.contains("kv_quantization")) apply_quantization(kv, checked_kv_quantization(manual.at("kv_quantization")));
        }
    }
    if (kv.allocation == engine::KvAllocationMode::safe) {
        kv.placement = artifact.sparse_attention ? "ram" : "vram";
        kv.ram_preallocated = true;
        kv.vram_preallocated = !artifact.sparse_attention;
    } else if (kv.allocation == engine::KvAllocationMode::streaming) {
        kv.vram_preallocated = false;
    }
    if (kv.placement == "auto_ssd" && (backend != "cuda" || !artifact.sparse_attention))
        throw ApiError(400, "qsa_kv_offload_unsupported", "SSD KV requires CUDA sparse attention");
    if (kv.ram_preallocated == false && kv.placement != "auto_ssd")
        throw ApiError(400, "kv_ssd_required", "disabling RAM preallocation requires SSD KV");
    if (kv.qsa_mode && !artifact.sparse_attention)
        throw ApiError(400, "qsa_kv_offload_unsupported", "QSA precision requires sparse attention");
    return options;
}

// POST /api/models/load and POST /api/runtime/profiles/{id}/load end in this same job; each route
// resolves its own body into the load arguments.
std::string submit_model_load(Jobs& jobs, EngineInstances& instances, const std::string& artifact_id,
    const LoadOptions& options, const LoadPolicy& policy, const json& payload) {
    return jobs.submit("model.load", payload, [&jobs, &instances, artifact_id, options, policy](const Jobs::Control& control) {
        const auto progress = [&](LoadControl::Phase phase) {
            control.progress(phase == LoadControl::Phase::resolving ? "resolving" :
                phase == LoadControl::Phase::loading ? "loading" : "initializing");
        };
        try {
            const auto layers = [&](std::size_t completed, std::size_t total) {
                control.progress(total && completed == total ? "initializing" : "loading", total ? double(completed) / double(total) : 0,
                    {{"completed_layers", completed}, {"total_layers", total}});
            };
            const auto loaded = instances.load(artifact_id, options, {&control.cancelled, progress, layers}, policy);
            return instance_json(loaded);
        } catch (const ModelError& error) {
            if (error.kind == ModelError::Kind::cancelled) throw Jobs::Cancelled{};
            throw;
        }
    });
}

void models_list(const Services& services, const httplib::Request& request, httplib::Response& response) {
    auto& catalog = services.catalog;
    auto& instances = services.instances;
    const auto refresh = request.get_param_value("refresh");
    if (request.has_param("refresh") && refresh != "true" && refresh != "false" && refresh != "1" && refresh != "0")
        throw ApiError(400, "invalid_request", "refresh must be a boolean");
    auto entries = catalog.list(refresh == "true" || refresh == "1");
    if (!boolean_query(request, "include_components"))
        entries.erase(std::remove_if(entries.begin(), entries.end(), [](const auto& item) { return item.asset_kind != "model"; }), entries.end());
    set_json(response, artifacts(entries, instances));
}

void models_browse(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto id = request.get_param_value("directory_id"), path = request.get_param_value("path");
    if ((request.has_param("directory_id") && id.empty()) || (request.has_param("path") && path.empty()))
        throw ApiError(400, "invalid_model_directory_source", "directory source cannot be empty");
    set_json(response, directory_json(services.catalog.browse({id, std::filesystem::u8path(path)})));
}

void models_open(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto body = parse_json(request);
    fields(body, {"directory_id"});
    if (!body.contains("directory_id") || !body["directory_id"].is_string())
        throw ApiError(400, "invalid_request", "directory_id is required");
    const auto listing = services.catalog.browse(ModelCatalog::DirectorySource{body["directory_id"].get<std::string>(), {}});
#if defined(_WIN32)
    const std::string command = "explorer \"" + listing.path.string() + "\"";
#elif defined(__APPLE__)
    const std::string command = "open \"" + listing.path.string() + "\" >/dev/null 2>&1 &";
#else
    const std::string command = "xdg-open \"" + listing.path.string() + "\" >/dev/null 2>&1 &";
#endif
    if (std::system(command.c_str()) != 0)
        throw ApiError(500, "file_manager_unavailable", "could not open the model directory");
    set_json(response, {{"opened", true}});
}

void models_register(const Services& services, const httplib::Request& request, httplib::Response& response) {
    auto& catalog = services.catalog;
    auto& instances = services.instances;
    const auto body = parse_json(request);
    fields(body, {"path", "directory_id"});
    for (const auto& item : body.items())
        if (!item.value().is_null() && (!item.value().is_string() || item.value().get_ref<const std::string&>().empty()))
            throw ApiError(400, "invalid_request", "invalid model directory source");
    const auto id = body.contains("directory_id") && !body["directory_id"].is_null() ? body["directory_id"].get<std::string>() : "";
    const auto path = body.contains("path") && !body["path"].is_null() ? body["path"].get<std::string>() : "";
    set_json(response, artifacts(catalog.register_directory({id, std::filesystem::u8path(path)}), instances));
}

void model_directory(const Services& services, const httplib::Request& request, httplib::Response& response) {
    set_json(response, directory_json(services.catalog.model_directory(request.matches[1])));
}


void models_load(const Services& services, const httplib::Request& request, httplib::Response& response) {
    auto& catalog = services.catalog;
    auto& instances = services.instances;
    auto& jobs = services.jobs;
    auto& policies = services.policies;
    const auto body = parse_json(request);
    fields(body, {"artifact_id", "dflash2_artifact_id", "requirements", "policy"});
    const auto artifact_id = selector(body, "artifact_id");
    const auto artifact = catalog.resolve(artifact_id);
    if (artifact.id != artifact_id) throw ApiError(400, "invalid_request", "loading requires an artifact ID");
    const auto requirements = body.value("requirements", json::object());
    fields(requirements, {"context_size", "prefill_chunk_size", "continuous_batching", "kv_allocation", "yarn_enabled", "jev_weights", "jev_priority",
        "context_management", "qsa_kv_offload", "kv_quantization", "kv_memory", "device_ids", "gguf_companions"});
    if (requirements.contains("context_size") && requirements.at("context_size").is_null())
        throw ApiError(400, "invalid_request", "omit context_size to use the model default");
    auto options = model_load_options(artifact, policies, requirements, services.backend, services.ssd_kv_directory);
    if (body.contains("dflash2_artifact_id")) {
        const auto id = selector(body, "dflash2_artifact_id");
        if (services.backend != "cuda" || artifact.asset_kind != "model" || artifact.structured_decisions)
            throw ApiError(400, "invalid_request", "block drafts require a compatible CUDA text model");
        const auto draft = catalog.resolve(id);
        if (draft.id != id || draft.asset_kind != "dflash2" || !draft.complete)
            throw ApiError(400, "invalid_request", "a registered block draft artifact ID is required");
        options.dflash2_draft = draft.path;
        options.dflash2_name = draft.name;
    }
    const auto policy_body = body.value("policy", json::object());
    fields(policy_body, {"pin", "idle_ttl_seconds"});
    LoadPolicy policy;
    if (policy_body.contains("pin")) {
        if (!policy_body["pin"].is_boolean()) throw ApiError(400, "invalid_request", "pin must be a boolean");
        policy.pin = policy_body["pin"].get<bool>();
    }
    if (policy_body.contains("idle_ttl_seconds"))
        policy.idle_ttl = std::chrono::seconds(integer(policy_body, "idle_ttl_seconds", 0, 1, 2147483647));
    if (policy.pin && policy.idle_ttl) throw ApiError(400, "invalid_request", "pinned instances cannot have an idle timeout");
    const auto operation = submit_model_load(jobs, instances, artifact_id, options, policy, body);
    accept(response, operation);
}

void models_unload(const Services& services, const httplib::Request& request, httplib::Response& response) {
    auto& instances = services.instances;
    auto& jobs = services.jobs;
    const auto body = parse_json(request);
    fields(body, {"instance_id", "force"});
    const auto id = normalize_uuid(selector(body, "instance_id"));
    if (body.contains("force") && !body["force"].is_boolean())
        throw ApiError(400, "invalid_request", "force must be a boolean");
    const bool force = body.value("force", false);
    const auto operation = jobs.submit("model.unload", body, [&instances, id, force](const Jobs::Control& control) {
        control.checkpoint();
        instances.unload(id, force);
        return json{{"instance_id", id}, {"state", "unloaded"}};
    });
    accept(response, operation);
}

void model_analysis(const Services& services, const httplib::Request& request, httplib::Response& response) {
    set_json(response, checkpoint_analysis_json(services.catalog.resolve(request.matches[1]), services.backend == "cuda"));
}

void model_cache_profile(const Services& services, const httplib::Request& request, httplib::Response& response) {
    set_json(response, model_cache_profile_json(services.catalog.resolve(request.matches[1]),
        boolean_query(request, "include_recurrent"), services.backend == "cuda"));
}

void model_companion_reference(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto selector = request.matches[1].str();
    const auto artifact = services.catalog.resolve(selector);
    if (artifact.id != selector || !artifact.complete || artifact.format != "gguf" || artifact.asset_kind == "model")
        throw ApiError(400, "invalid_request", "a registered GGUF companion artifact is required");
    set_json(response, {{"model_id", artifact.id}, {"format", artifact.format}, {"path", path_utf8(artifact.path)}});
}

void model_deletion(const Services& services, const httplib::Request& request, httplib::Response& response) {
    set_json(response, deletion_plan_json(model_deletion_plan(services.catalog.resolve(request.matches[1]))));
}

void model_delete(const Services& services, const httplib::Request& request, httplib::Response& response) {
    auto& catalog = services.catalog;
    auto& instances = services.instances;
    const auto body = parse_json(request);
    fields(body, {"token"});
    const auto token = selector(body, "token");
    valid_token(token);
    const auto artifact = catalog.resolve(request.matches[1]);
    if (instances.busy_for(artifact.id, artifact.name))
        throw ModelError(ModelError::Kind::conflict, "model_delete_busy",
            "Unload the model and wait for loading to finish before deleting it");
    const auto result = delete_model_files(artifact, token);
    catalog.list(true);
    set_json(response, result);
}

}
