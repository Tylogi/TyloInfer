#include "engine/models/source/model_config.h"
#include "instances.h"
#include "errors.h"
#include "runtime_profile.h"
#include "instance.h"
#include "policies.h"
#include "engine/models/source/model.h"
#include "engine/requests/hf_tokenizer.h"

#include <algorithm>
#include <system_error>

namespace tyloi::server {
namespace {
struct RequestLifetime {
    std::shared_ptr<EngineInstance> instance;
    std::string id;
    std::shared_ptr<engine::Output> outbox;
    ~RequestLifetime() {
        if (outbox && !outbox->done()) try { instance->cancel(id); } catch (...) {}
    }
};
}

EngineInstance::EngineInstance(const ModelCatalog::Artifact& artifact, std::string selected_backend,
        std::unique_ptr<engine::Engine> loaded)
    : id(normalize_uuid({})), model(artifact.name), artifact_id(artifact.id),
      backend(std::move(selected_backend)), format(artifact.format), engine_(std::move(loaded)) {
    const auto& info = engine_->info();
    if (info.decisions && !info.capabilities.text) return;
    auto source = tyloi::open_model_source(artifact.path);
    const auto embedded = source->metadata().find("runtime.sampling.v1");
    const auto profile = resolve_mfq_runtime_profile(path_utf8(artifact.path), info.capabilities.family,
        info.model_type, model,
        embedded == source->metadata().end() ? std::string() : embedded->second, tyloi::models::config_json(*source));
    sampling_ = default_sampling_params(profile);
}

InstanceInfo EngineInstance::snapshot() const {
    const auto execution = engine_->snapshot();
    const auto state = close_failed_ || !execution.status.healthy ? InstanceInfo::State::failed :
        stopping_ ? InstanceInfo::State::unloading : InstanceInfo::State::loaded;
    return {state, id, model, artifact_id, backend, engine_->info(), execution, policy_, sampling_.max_tokens, dflash2_draft_, format};
}

std::shared_ptr<engine::Output> EngineInstance::submit(engine::EngineRequest request) {
    std::lock_guard guard(admission_);
    if (!accepting_ || stopping_) throw ModelError(ModelError::Kind::stopping, "model_stopping", "engine instance is stopping");
    if (mtp_enabled_ && !mtp_enabled_->load(std::memory_order_relaxed)) request.input.sampling.enable_mtp = false;
    if (!dflash2_draft_.empty() && !policy_.dflash2_enabled) request.input.sampling.enable_mtp = false;
    last_activity_ = engine::Clock::now();
    auto lifetime = std::make_shared<RequestLifetime>();
    lifetime->instance = shared_from_this();
    lifetime->id = request.id;
    lifetime->outbox = engine_->submit(std::move(request));
    return {lifetime, lifetime->outbox.get()};
}

bool EngineInstance::cancel(const engine::RequestId& id) {
    std::lock_guard guard(admission_);
    return !stopping_ && engine_->cancel(id);
}

void EngineInstance::close(bool force) {
    {
        std::lock_guard admission(admission_);
        if (!stopping_) {
            // Serialize admission and use a scheduler barrier before observing pending requests.
            (void)engine_->status();
            if (!force && engine_->snapshot().requests)
                throw ModelError(ModelError::Kind::conflict, "model_busy", "engine instance has active requests; cancel them or use force");
            stopping_ = true;
        }
    }
    try { engine_->shutdown(); }
    catch (...) { close_failed_ = true; throw; }
}

void LoadControl::checkpoint(Phase phase) const {
    const auto check = [&] {
        if (cancelled && cancelled->load())
            throw ModelError(ModelError::Kind::cancelled, "model_load_cancelled", "model loading was cancelled");
    };
    check();
    if (progress) progress(phase);
    check();
}

EngineInstances::EngineInstances(ModelCatalog& catalog, Storage& storage, EngineFactory factory, LoadDefaults defaults,
        std::shared_ptr<const std::atomic_bool> mtp_enabled)
    : catalog_(catalog), storage_(storage), factory_(std::move(factory)), load_defaults_(std::move(defaults)),
      mtp_enabled_(std::move(mtp_enabled)), aliases_(read_aliases()) {}
EngineInstances::~EngineInstances() { try { shutdown(); } catch (...) {} }

EngineInstances::Support EngineInstances::support(const ModelCatalog::Artifact& artifact) const {
    if (!artifact.complete) return {false, artifact.error};
    if (artifact.asset_kind != "model") return {false, "companion tables do not run as standalone models"};
    if (!factory_.load) return {false, "this server has no model execution backend"};
    if (artifact.architecture == "lfm3_d1") {
        if (!factory_.d1_decisions) return {false, "D1 is unavailable on this backend"};
        return {true, {}};
    }
    try {
        auto source = tyloi::open_model_source(artifact.path);
        if (!factory_.unavailable_reason) return {false, "execution backend does not provide a support query"};
        auto reason = factory_.unavailable_reason(*source);
        if (!reason.empty()) return {false, std::move(reason)};
        if (!source->has_asset(tyloi::kTokenizerGgufAsset) && !engine::has_embedded_hf_tokenizer(*source))
            return {false, "model has no native tokenizer assets"};
        return {true, {}};
    } catch (const std::exception&) { return {false, "execution support could not be determined"}; }
}

InstanceInfo EngineInstances::load(const std::string& model, LoadOptions options, const LoadControl& control, LoadPolicy policy) {
    control.checkpoint(LoadControl::Phase::resolving);
    return open(catalog_.resolve(model), options, control, policy, false, {})->snapshot();
}

std::shared_ptr<EngineInstance> EngineInstances::acquire(const std::string& model, const std::function<bool()>& cancelled) {
    if (stopping_) throw ModelError(ModelError::Kind::stopping, "server_stopping", "server is stopping");
    if (cancelled && cancelled()) throw ModelError(ModelError::Kind::cancelled, "request_cancelled", "model acquisition was cancelled");
    try { return get(model); }
    catch (const ModelError& error) { if (error.kind != ModelError::Kind::not_found) throw; }
    auto source = model;
    {
        std::lock_guard guard(mutex_);
        for (const auto& [name, alias] : aliases_) if (alias == model) { source = name; break; }
    }
    const auto artifact = catalog_.resolve(source);
    const auto [options, policy] = load_defaults_ ? load_defaults_(artifact) : std::pair{LoadOptions{}, LoadPolicy{}};
    return open(artifact, options, {}, policy, true, cancelled);
}

std::shared_ptr<EngineInstance> EngineInstances::open(const ModelCatalog::Artifact& artifact, LoadOptions options,
        const LoadControl& control, LoadPolicy policy, bool reuse, const std::function<bool()>& cancelled) {
    if (cancelled && cancelled()) throw ModelError(ModelError::Kind::cancelled, "request_cancelled", "model acquisition was cancelled");
    std::shared_future<std::shared_ptr<EngineInstance>> pending;
    std::optional<std::promise<std::shared_ptr<EngineInstance>>> promise;
    std::unique_lock operation(operations_, std::defer_lock);
    {
        std::lock_guard guard(mutex_);
        if (stopping_) throw ModelError(ModelError::Kind::stopping, "server_stopping", "server is stopping");
        if (reuse) {
            for (const auto& [id, instance] : instances_) if (instance->artifact_id == artifact.id) {
                if (instance->stopping_) throw ModelError(ModelError::Kind::stopping, "model_stopping", "engine instance is stopping");
                return instance;
            }
            if (loading_ && loading_->id == artifact.id) pending = loading_->result;
        }
        if (!pending.valid()) {
            if (!operation.try_lock()) throw ModelError(ModelError::Kind::conflict, "model_operation_busy", "another model operation is in progress");
            promise.emplace(); pending = promise->get_future().share();
            loading_ = Load{artifact.id, pending};
        }
    }
    if (promise) {
        try { promise->set_value(create(artifact, options, control, policy)); }
        catch (...) { promise->set_exception(std::current_exception()); }
        { std::lock_guard guard(mutex_); loading_.reset(); }
        operation.unlock();
    }
    do {
        if (stopping_) throw ModelError(ModelError::Kind::stopping, "server_stopping", "server is stopping");
        if (cancelled && cancelled()) throw ModelError(ModelError::Kind::cancelled, "request_cancelled", "model acquisition was cancelled");
    } while (pending.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready);
    if (stopping_) throw ModelError(ModelError::Kind::stopping, "server_stopping", "server is stopping");
    if (cancelled && cancelled()) throw ModelError(ModelError::Kind::cancelled, "request_cancelled", "model acquisition was cancelled");
    return pending.get();
}

std::shared_ptr<EngineInstance> EngineInstances::create(const ModelCatalog::Artifact& artifact, LoadOptions options,
        const LoadControl& control, LoadPolicy policy) {
    if (!factory_.load) throw ModelError(ModelError::Kind::unavailable, "backend_unavailable", "this server has no model execution backend");
    const auto supported = support(artifact);
    if (!supported.supported) throw ModelError(ModelError::Kind::invalid, "model_not_loadable", supported.reason);
    if (artifact.gguf_companion_required && options.gguf_companions.empty())
        throw ModelError(ModelError::Kind::invalid, "gguf_companion_required", "select the GGUF companion table for this checkpoint");
    const auto capacity = artifact.context_capacity.value_or(2147483647);
    if (options.context_size < 0 || (!options.yarn_context_extension && options.context_size > capacity))
        throw ModelError(ModelError::Kind::invalid, "invalid_request", "model loading options are outside their supported ranges");
    if (policy.idle_ttl && (policy.pin || policy.idle_ttl->count() < 1))
        throw ModelError(ModelError::Kind::invalid, "invalid_request", "idle timeout requires an unpinned model and a positive duration");
    {
        std::lock_guard guard(mutex_);
        for (const auto& [id, instance] : instances_)
            if (instance->artifact_id == artifact.id)
                throw ModelError(ModelError::Kind::conflict, "model_already_loaded", "model already has a loaded instance");
        for (const auto& [name, alias] : aliases_) {
            if (alias == artifact.name || alias == artifact.id)
                throw ModelError(ModelError::Kind::conflict, "model_alias_conflict", "model identity conflicts with a saved alias");
            if (name == artifact.name)
                for (const auto& [id, instance] : instances_) if (instance->model == name)
                    throw ModelError(ModelError::Kind::conflict, "model_alias_conflict", "model name with a saved alias must identify one artifact");
        }
    }
    control.checkpoint(LoadControl::Phase::loading);
    options.prefix_cache = RuntimePolicies(storage_).prefix_options();
    auto reporter = std::make_shared<weights::LoadProgress>(control.layers);
    options.load_progress = [weak = std::weak_ptr(reporter)](std::size_t completed, std::size_t total) {
        if (const auto callback = weak.lock(); callback && *callback) (*callback)(completed, total);
    };
    auto engine = factory_.load(artifact.path, options);
    if (!engine) throw std::runtime_error("engine factory returned no engine");
    if (factory_.backend == "cuda") {
        using Group = engine::ExecutionGroup;
        engine->coordinate(execution_group_, artifact.structured_decisions ? Group::Role::auxiliary : Group::Role::primary,
            options.jev_priority ? Group::Priority::auxiliary : Group::Priority::primary);
    }
    auto instance = std::make_shared<EngineInstance>(artifact, factory_.backend, std::move(engine));
    instance->policy_ = policy;
    instance->dflash2_draft_ = options.dflash2_name.empty() ? path_utf8(options.dflash2_draft.filename()) : options.dflash2_name;
    instance->mtp_enabled_ = mtp_enabled_;
    try {
        control.checkpoint(LoadControl::Phase::initializing);
        if (stopping_) throw ModelError(ModelError::Kind::stopping, "server_stopping", "server is stopping");
        auto result = instance->snapshot();
        if (options.context_size && result.capabilities.max_context != options.context_size)
            throw ModelError(ModelError::Kind::invalid, "unsupported_requirement", "native factory did not satisfy the requested context size");
        {
            std::lock_guard guard(mutex_);
            if (stopping_) throw ModelError(ModelError::Kind::stopping, "server_stopping", "server is stopping");
            for (const auto& [name, alias] : aliases_) if (alias == instance->id)
                throw ModelError(ModelError::Kind::conflict, "model_alias_conflict", "instance identity conflicts with a saved alias");
            instances_.emplace(instance->id, instance);
        }
        return instance;
    } catch (...) {
        try { instance->close(true); }
        catch (...) {
            std::lock_guard guard(mutex_); instances_.emplace(instance->id, instance);
            throw;
        }
        throw;
    }
}

std::shared_ptr<EngineInstance> EngineInstances::get(const std::string& model) const {
    std::lock_guard guard(mutex_);
    const auto require_loaded = [&](const std::shared_ptr<EngineInstance>& instance) {
        if (instance->stopping_)
            throw ModelError(ModelError::Kind::stopping, "model_stopping", "engine instance is stopping");
        return instance;
    };
    if (const auto found = instances_.find(model); found != instances_.end()) return require_loaded(found->second);
    for (const auto& [id, instance] : instances_)
        if (instance->artifact_id == model) return require_loaded(instance);
    std::shared_ptr<EngineInstance> named;
    for (const auto& [id, instance] : instances_) {
        const auto alias = aliases_.find(instance->model);
        if (instance->model != model && (alias == aliases_.end() || alias->second != model)) continue;
        if (named) throw ModelError(ModelError::Kind::conflict, "ambiguous_model", "model name selects more than one instance; use an instance ID");
        named = instance;
    }
    if (named) return require_loaded(named);
    throw ModelError(ModelError::Kind::not_found, "model_not_loaded", "model has no loaded instance");
}

void EngineInstances::unload(const std::string& instance_id, bool force) {
    std::unique_lock operation(operations_, std::try_to_lock);
    if (!operation.owns_lock()) throw ModelError(ModelError::Kind::conflict, "model_operation_busy", "another model operation is in progress");
    std::shared_ptr<EngineInstance> instance;
    {
        std::lock_guard guard(mutex_);
        const auto found = instances_.find(instance_id);
        if (found != instances_.end()) instance = found->second;
    }
    if (!instance)
        throw ModelError(ModelError::Kind::not_found, "model_not_loaded", "model has no loaded instance");
    instance->close(force);
    { std::lock_guard guard(mutex_); instances_.erase(instance_id); }
}

InstanceInfo EngineInstance::apply_policy(std::optional<bool> pin,
        std::optional<std::optional<std::chrono::seconds>> idle_ttl, std::optional<bool> dflash2_enabled) {
    std::lock_guard guard(admission_);
    const bool pinned = pin.value_or(policy_.pin);
    const auto ttl = idle_ttl ? *idle_ttl : policy_.idle_ttl;
    if (pinned && ttl)
        throw ModelError(ModelError::Kind::invalid, "invalid_request", "pinned instances cannot have an idle timeout");
    if (dflash2_enabled && dflash2_draft_.empty())
        throw ModelError(ModelError::Kind::invalid, "invalid_request", "this instance has no block draft model");
    if (dflash2_enabled) policy_.dflash2_enabled = *dflash2_enabled;
    policy_.pin = pinned;
    policy_.idle_ttl = ttl;
    return snapshot();
}

InstanceInfo EngineInstances::update_policy(const std::string& instance_id, std::optional<bool> pin,
        std::optional<std::optional<std::chrono::seconds>> idle_ttl, std::optional<bool> dflash2_enabled) {
    std::shared_ptr<EngineInstance> instance;
    {
        std::lock_guard guard(mutex_);
        const auto found = instances_.find(instance_id);
        if (found != instances_.end()) instance = found->second;
    }
    if (!instance) throw ModelError(ModelError::Kind::not_found, "runtime_instance_not_found",
        "runtime instance was not found: " + instance_id);
    return instance->apply_policy(pin, idle_ttl, dflash2_enabled);
}

std::vector<std::shared_ptr<EngineInstance>> EngineInstances::targets(const std::optional<std::string>& instance_id) {
    std::vector<std::shared_ptr<EngineInstance>> selected;
    std::lock_guard guard(mutex_);
    if (stopping_) throw ModelError(ModelError::Kind::stopping, "server_stopping", "server is stopping");
    if (instance_id) {
        const auto found = instances_.find(*instance_id);
        if (found == instances_.end()) throw ModelError(ModelError::Kind::not_found, "runtime_instance_not_found",
            "runtime instance was not found: " + *instance_id);
        selected.push_back(found->second);
    } else {
        for (const auto& [id, instance] : instances_) selected.push_back(instance);
    }
    return selected;
}

void EngineInstances::apply_prefix_policy(const std::shared_ptr<EngineInstance>& instance) {
    const auto policy = RuntimePolicies(storage_).prefix_options();
    const auto metrics = instance->engine_->snapshot().session;
    const auto metric = [&](const char* name) {
        for (const auto& [key, value] : metrics) if (key == name) return value;
        return 0.0;
    };
    if (!metric("prefix_cache_supported")) return;
    engine::SessionCommand command{};
    command.kind = engine::SessionCommand::Kind::budget;
    command.bytes = static_cast<std::uint64_t>(metric("prefix_cache_max_bytes"));
    // A paged cache without device snapshots keeps its hot blocks in host memory.
    const bool paged_host = std::any_of(metrics.begin(), metrics.end(), [](const auto& item) {
        return item.first == "prefix_cache_native_hot" && item.second == 0;
    });
    if (paged_host) command.bytes = *policy.ram_bytes;
    command.disk_bytes = policy.disk_bytes;
    command.ram_bytes = policy.ram_bytes;
    instance->engine_->session(command);
}

nlohmann::json EngineInstances::configure_memory(const nlohmann::json& body) {
    std::unique_lock operation(operations_, std::try_to_lock);
    if (!operation.owns_lock()) throw ModelError(ModelError::Kind::conflict, "model_operation_busy", "another model operation is in progress");
    const auto selected = targets({});
    std::vector<std::unique_lock<std::mutex>> admissions;
    for (const auto& instance : selected) admissions.emplace_back(instance->admission_);
    RuntimePolicies policies(storage_);
    const auto previous = policies.memory_policy();
    const auto next = policies.check_memory(body);
    if (!selected.empty() && next.at("prefix_directory") != previous.at("prefix_directory"))
        throw ModelError(ModelError::Kind::conflict, "cache_directory_in_use", "unload models before changing the prefix cache directory");
    for (const auto& instance : selected) {
        (void)instance->engine_->status();
        if (instance->engine_->snapshot().requests)
            throw ModelError(ModelError::Kind::conflict, "runtime_busy", "wait for active requests to finish before changing cache settings");
    }
    const auto saved = policies.put_memory_policy(body);
    try {
        for (const auto& instance : selected) apply_prefix_policy(instance);
    } catch (...) {
        policies.put_memory_policy(previous);
        for (const auto& instance : selected) {
            try { apply_prefix_policy(instance); } catch (...) {}
        }
        throw;
    }
    return saved;
}

std::size_t EngineInstances::cache_control(const std::optional<std::string>& instance_id, const engine::SessionCommand& command) {
    std::unique_lock operation(operations_, std::try_to_lock);
    if (!operation.owns_lock()) throw ModelError(ModelError::Kind::conflict, "model_operation_busy", "another model operation is in progress");
    std::size_t released = 0;
    try {
        for (const auto& instance : targets(instance_id)) released += instance->engine_->session(command).count;
    } catch (const std::system_error& error) {
        if (error.code() == std::make_error_code(std::errc::device_or_resource_busy))
            throw ModelError(ModelError::Kind::conflict, "runtime_busy",
                "wait for inference and cache writes to finish before clearing cache");
        throw;
    }
    return released;
}

cache::PrefixReclaim EngineInstances::reclaim_prefix_cache(const std::filesystem::path& directory,
        const std::optional<std::string>& space) {
    std::unique_lock operation(operations_, std::try_to_lock);
    if (!operation.owns_lock()) throw ModelError(ModelError::Kind::conflict, "model_operation_busy", "another model operation is in progress");
    const auto selected = targets({});
    std::vector<std::unique_lock<std::mutex>> admissions;
    admissions.reserve(selected.size());
    for (const auto& instance : selected) admissions.emplace_back(instance->admission_);
    for (const auto& instance : selected) {
        (void)instance->engine_->status();
        if (instance->engine_->snapshot().requests)
            throw ModelError(ModelError::Kind::conflict, "runtime_busy",
                "wait for inference and cache writes to finish before clearing cache");
    }
    try {
        return cache::PrefixBlockStore::reclaim_directory(directory, space);
    } catch (const std::system_error& error) {
        if (error.code() == std::make_error_code(std::errc::device_or_resource_busy))
            throw ModelError(ModelError::Kind::conflict, "runtime_busy",
                "wait for inference and cache writes to finish before clearing cache");
        throw;
    }
}

std::vector<InstanceInfo> EngineInstances::reload(const std::optional<std::string>& instance_id, std::int64_t context) {
    std::unique_lock operation(operations_, std::try_to_lock);
    if (!operation.owns_lock()) throw ModelError(ModelError::Kind::conflict, "model_operation_busy", "another model operation is in progress");
    std::vector<InstanceInfo> reloaded;
    for (const auto& instance : targets(instance_id)) {
        instance->engine_->reload(context);
        apply_prefix_policy(instance);
        reloaded.push_back(instance->snapshot());
    }
    return reloaded;
}

bool EngineInstances::busy_for(const std::string& artifact_id, const std::string& name) const {
    std::lock_guard guard(mutex_);
    if (loading_ && loading_->id == artifact_id) return true;
    for (const auto& [id, instance] : instances_) {
        if (instance->close_failed_) continue;
        if (instance->artifact_id == artifact_id || instance->model == name) return true;
    }
    return false;
}

std::vector<InstanceInfo> EngineInstances::list() const {
    std::vector<std::shared_ptr<EngineInstance>> instances;
    { std::lock_guard guard(mutex_); for (const auto& [id, instance] : instances_) instances.push_back(instance); }
    std::vector<InstanceInfo> result;
    for (const auto& instance : instances) result.push_back(instance->snapshot());
    return result;
}

void EngineInstances::request_stop() {
    stopping_ = true;
    std::vector<std::shared_ptr<EngineInstance>> instances;
    { std::lock_guard guard(mutex_); for (const auto& [id, instance] : instances_) instances.push_back(instance); }
    std::exception_ptr failure;
    for (const auto& instance : instances) {
        std::lock_guard guard(instance->admission_);
        instance->accepting_ = false;
        if (!instance->stopping_) try { instance->engine_->cancel_all(); }
        catch (...) { if (!failure) failure = std::current_exception(); }
    }
    if (failure) std::rethrow_exception(failure);
}

void EngineInstances::shutdown() {
    std::exception_ptr failure;
    try { request_stop(); } catch (...) { failure = std::current_exception(); }
    std::lock_guard operation(operations_);
    std::vector<std::shared_ptr<EngineInstance>> instances;
    { std::lock_guard guard(mutex_); for (const auto& [id, instance] : instances_) instances.push_back(instance); }
    for (const auto& instance : instances) {
        try {
            instance->close(true);
            std::lock_guard guard(mutex_); instances_.erase(instance->id);
        } catch (...) { if (!failure) failure = std::current_exception(); }
    }
    if (failure) std::rethrow_exception(failure);
}

bool EngineInstance::idle_expired(engine::Clock::time_point now) {
    std::lock_guard guard(admission_);
    if (stopping_ || policy_.pin || !policy_.idle_ttl) return false;
    if (engine_->snapshot().requests) { last_activity_ = now; return false; }
    return now - last_activity_ >= *policy_.idle_ttl;
}
void EngineInstances::reap_idle() {
    if (stopping_) return;
    std::vector<std::shared_ptr<EngineInstance>> instances;
    { std::lock_guard guard(mutex_); for (const auto& [id, instance] : instances_) instances.push_back(instance); }
    for (const auto& instance : instances) if (instance->idle_expired(engine::Clock::now())) {
        // Only an actual eviction competes with explicit model operations.
        std::unique_lock operation(operations_, std::try_to_lock);
        if (!operation.owns_lock() || stopping_) return;
        if (!instance->idle_expired(engine::Clock::now())) continue;
        try { instance->close(false); }
        catch (const ModelError& error) { if (error.kind == ModelError::Kind::conflict) continue; throw; }
        { std::lock_guard guard(mutex_); instances_.erase(instance->id); }
    }
}
}
