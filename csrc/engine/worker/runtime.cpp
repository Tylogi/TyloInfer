#include "runtime.h"

#include "engine/io/path.h"
#include "engine/load.h"
#include "engine/scheduler/execution_group.h"
#include "spec.pb.h"

#if TYLOINFER_WORKER_CUDA
#include "engine/backends/cuda/native/determinism.h"
#elif TYLOINFER_WORKER_METAL
#include "engine/backends/metal/native/device.h"
#endif

#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tyloi::worker {
namespace {

using engine::Engine;
using engine::EngineOptions;
using engine::KvAllocationMode;
using engine::QsaCacheMode;

std::int64_t unix_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

[[noreturn]] void invalid(std::string_view message) { throw std::invalid_argument(std::string(message)); }

void require_no_nul(std::string_view value, std::string_view field) {
    if (value.find('\0') != std::string_view::npos)
        throw std::invalid_argument(std::string(field) + " contains NUL");
}

std::filesystem::path path_value(std::string_view value, std::string_view field) {
    if (value.empty())
        throw std::invalid_argument(std::string(field) + " must not be empty");
    require_no_nul(value, field);
    return path_from_utf8(value);
}

std::string model_path(const ModelSourceSpec& source, std::string_view field = "source.model_path") {
    if (!source.has_model_path() || source.model_path().empty())
        throw std::invalid_argument(std::string(field) + " is required");
    require_no_nul(source.model_path(), field);
    return source.model_path();
}

std::optional<std::int64_t> positive_context(const ContextSpec& context, std::string_view field) {
    if (!context.has_max_tokens())
        return {};
    if (context.max_tokens() < 0)
        throw std::invalid_argument(std::string(field) + ".max_tokens must be non-negative");
    return context.max_tokens();
}

void parse_range(std::string_view value, std::unordered_set<int>& output) {
    if (value.empty())
        invalid("cpu_offload_layers contains an empty item");
    const auto dash = value.find('-');
    const auto parse = [](std::string_view text) {
        int result = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result);
        if (error != std::errc{} || end != text.data() + text.size() || result < 0)
            invalid("cpu_offload_layers contains an invalid layer");
        return result;
    };
    const int first = parse(dash == std::string_view::npos ? value : value.substr(0, dash));
    const int last = dash == std::string_view::npos ? first : parse(value.substr(dash + 1));
    if (dash != std::string_view::npos &&
        (dash == 0 || dash + 1 == value.size() || value.find('-', dash + 1) != value.npos || last < first))
        invalid("cpu_offload_layers contains an invalid range");
    if (last > 1'000'000)
        invalid("cpu_offload_layers exceeds the model layer limit");
    for (int layer = first;; ++layer) {
        output.insert(layer);
        if (layer == last)
            break;
    }
}

std::vector<int> placement_devices(const PlacementSpec& placement, DeviceType backend) {
    std::vector<int> result;
    result.reserve(static_cast<std::size_t>(placement.devices_size()));
    for (const auto& id : placement.devices()) {
        if (id.has_uuid() && !id.uuid().empty())
            invalid("placement device UUIDs are not supported by this worker");
        if (id.has_backend()) {
            const auto expected = backend == DeviceType::cuda ? BACKEND_KIND_CUDA : BACKEND_KIND_METAL;
            if (id.backend() != expected)
                throw std::invalid_argument("placement device backend does not match this worker");
        }
        const int index = id.has_index() ? id.index() : 0;
        if (index < 0)
            invalid("placement device index must be non-negative");
        if (std::find(result.begin(), result.end(), index) != result.end())
            invalid("placement contains duplicate devices");
        result.push_back(index);
    }
    // CUDA numbers the Host-selected devices in CUDA_VISIBLE_DEVICES order.
    if (backend == DeviceType::cuda)
        for (std::size_t i = 0; i < result.size(); ++i)
            result[i] = static_cast<int>(i);
    if (!placement.split_ratios().empty() && placement.split_ratios_size() != placement.devices_size())
        invalid("split_ratios must match placement devices");
    for (const double ratio : placement.split_ratios())
        if (!std::isfinite(ratio) || ratio <= 0)
            invalid("split_ratios must contain finite positive values");
    return result;
}

#if TYLOINFER_WORKER_CUDA
constexpr DeviceType worker_backend = DeviceType::cuda;
#elif TYLOINFER_WORKER_METAL
constexpr DeviceType worker_backend = DeviceType::metal;
#else
constexpr DeviceType worker_backend = DeviceType::cpu;
#endif

EngineOptions options_for(const LoadSpec& spec, const ModelSourceSpec& source, bool paired = false) {
    EngineOptions options;
    options.model_path = model_path(source, paired ? "paired_decision.source.model_path" : "source.model_path");
    for (const auto& companion : source.companion_paths())
        options.gguf_companions.emplace_back(path_value(companion, "source.companion_paths"));
    if (source.has_tokenizer_path()) {
        (void)path_value(source.tokenizer_path(), "source.tokenizer_path");
        options.tokenizer_model = source.tokenizer_path();
    }
    if (source.has_config_path()) {
        (void)path_value(source.config_path(), "source.config_path");
        options.config_path = source.config_path();
    }
    // Plugin paths are a host-side deployment concern.  Loading arbitrary code
    // from a worker spec would violate the worker's trust seam.
    if (source.plugin_paths_size())
        invalid("source.plugin_paths are not supported by the worker loader");

    options.device = Device(worker_backend);
    if (spec.has_placement() && !paired) {
        const auto& placement = spec.placement();
        auto devices = placement_devices(placement, worker_backend);
        if (!devices.empty())
            options.device.index = devices.front();
        options.layer_placement.split.assign(placement.split_ratios().begin(), placement.split_ratios().end());
        const bool tensor = placement.has_tensor_parallel() && placement.tensor_parallel();
        const bool expert = placement.has_expert_parallel() && placement.expert_parallel();
        if (tensor)
            options.tensor_parallel = {devices, options.layer_placement.split};
        if (expert)
            options.expert_parallel = {devices, options.layer_placement.split};
        if (!tensor && !expert && devices.size() > 1)
            options.layer_placement.devices = std::move(devices);
        if (placement.has_stream_layer_weights())
            options.stream_layer_weights = placement.stream_layer_weights();
        if (placement.has_n_gpu_layers()) {
            if (placement.n_gpu_layers() < 0)
                invalid("placement.n_gpu_layers must be non-negative");
            options.n_gpu_layers = placement.n_gpu_layers();
            options.n_gpu_layers_set = true;
        }
        if (placement.has_cpu_threads()) {
            if (placement.cpu_threads() <= 0)
                invalid("placement.cpu_threads must be positive");
            options.cpu_threads = placement.cpu_threads();
            options.cpu_threads_set = true;
        }
        for (const auto& range : placement.cpu_offload_layers())
            parse_range(range, options.cpu_offload_layers);
        if (placement.has_moe_gpu_cache_bytes())
            options.moe_gpu_cache_gb = static_cast<double>(placement.moe_gpu_cache_bytes()) / (1ull << 30);
        if (placement.has_moe_host_cache_bytes()) {
            if (placement.moe_host_cache_bytes() > std::numeric_limits<std::size_t>::max())
                invalid("placement.moe_host_cache_bytes exceeds the worker address space");
            options.moe_host_cache_bytes = static_cast<std::size_t>(placement.moe_host_cache_bytes());
        }
        if (placement.has_ssd_streaming())
            options.ssd_streaming = placement.ssd_streaming();
        if (placement.has_moe_cache_profile()) {
            (void)path_value(placement.moe_cache_profile(), "placement.moe_cache_profile");
            options.moe_cache_profile_path = placement.moe_cache_profile();
        }
    }

    const auto& context = paired ? spec.paired_decision().context() : spec.context();
    if ((paired ? spec.paired_decision().has_context() : spec.has_context()))
        options.context_size = positive_context(context, paired ? "paired_decision.context" : "context").value_or(0);
    if (paired ? (spec.paired_decision().has_context() && context.has_enable_yarn())
               : (spec.has_context() && spec.context().has_enable_yarn()))
        options.yarn_context_extension = context.enable_yarn();

    if (!paired && spec.has_batching()) {
        const auto& batch = spec.batching();
        if (batch.has_workspace_bytes()) {
            if (batch.workspace_bytes() > std::numeric_limits<std::size_t>::max())
                invalid("batching.workspace_bytes exceeds the worker address space");
            options.workspace_bytes = static_cast<std::size_t>(batch.workspace_bytes());
        }
        if (batch.has_cuda_graph())
            options.cuda_graph = batch.cuda_graph();
        if (batch.has_packed_prefill())
            options.packed_prefill = batch.packed_prefill();
        if (batch.has_resident_budget_bytes())
            options.resident_budget_bytes = batch.resident_budget_bytes();
        if (batch.has_online_budget())
            options.online_budget = batch.online_budget();
        if (batch.has_max_concurrent_requests()) {
            if (batch.max_concurrent_requests() < 0)
                invalid("batching.max_concurrent_requests must be non-negative");
            options.continuous_batching = batch.max_concurrent_requests();
        }
        if (batch.has_prefill_chunk_tokens()) {
            if (batch.prefill_chunk_tokens() < 0 || batch.prefill_chunk_tokens() > 8192)
                invalid("batching.prefill_chunk_tokens must be in [0, 8192]");
            options.prefill_chunk_size = batch.prefill_chunk_tokens();
        }
    }

    const KvCacheSpec* kv = nullptr;
    if (!paired && spec.has_kv())
        kv = &spec.kv();
    if (kv) {
        auto& target = options.kv;
        if (kv->has_placement()) {
            switch (kv->placement()) {
            case KV_PLACEMENT_MODE_AUTO:
                target.placement = "auto";
                break;
            case KV_PLACEMENT_MODE_VRAM:
                target.placement = "vram";
                break;
            case KV_PLACEMENT_MODE_RAM:
                target.placement = "ram";
                break;
            case KV_PLACEMENT_MODE_AUTO_SSD:
                target.placement = "auto_ssd";
                break;
            default:
                invalid("unknown kv placement");
            }
        }
        if (kv->has_qsa_ssd_directory()) {
            (void)path_value(kv->qsa_ssd_directory(), "kv.qsa_ssd_directory");
            target.ssd_directory = kv->qsa_ssd_directory();
        }
        if (kv->has_gpu_budget_bytes()) {
            if (kv->gpu_budget_bytes() > std::numeric_limits<std::size_t>::max())
                invalid("kv.gpu_budget_bytes exceeds the worker address space");
            target.gpu_budget_bytes = static_cast<std::size_t>(kv->gpu_budget_bytes());
        }
        if (kv->has_ram_budget_bytes()) {
            if (kv->ram_budget_bytes() > std::numeric_limits<std::size_t>::max())
                invalid("kv.ram_budget_bytes exceeds the worker address space");
            target.ram_budget_bytes = static_cast<std::size_t>(kv->ram_budget_bytes());
        }
        if (kv->has_qsa_gpu_budget_bytes()) {
            if (kv->qsa_gpu_budget_bytes() > std::numeric_limits<std::size_t>::max())
                invalid("kv.qsa_gpu_budget_bytes exceeds the worker address space");
            target.qsa_gpu_budget_bytes = static_cast<std::size_t>(kv->qsa_gpu_budget_bytes());
        }
        if (kv->has_qsa_ram_budget_bytes()) {
            if (kv->qsa_ram_budget_bytes() > std::numeric_limits<std::size_t>::max())
                invalid("kv.qsa_ram_budget_bytes exceeds the worker address space");
            target.qsa_ram_budget_bytes = static_cast<std::size_t>(kv->qsa_ram_budget_bytes());
        }
        auto raw = state::RawKvPrecision::unspecified;
        switch (kv->precision()) {
        case KV_PRECISION_MODE_FP16:
            raw = state::RawKvPrecision::fp16;
            break;
        case KV_PRECISION_MODE_INT8:
            raw = state::RawKvPrecision::int8;
            break;
        case KV_PRECISION_MODE_TURBOQUANT:
            if (!kv->has_key_bits() && !kv->has_value_bits())
                invalid("kv TURBOQUANT requires key_bits/value_bits");
            break;
        case KV_PRECISION_MODE_AUTO:
        case KV_PRECISION_MODE_UNSPECIFIED:
            break;
        default:
            invalid("unknown kv precision");
        }
        std::optional<double> key, value;
        if (kv->has_key_bits())
            key = kv->key_bits();
        if (kv->has_value_bits())
            value = kv->value_bits();
        target.precision = state::kv_precision(raw, key, value);
        if (kv->has_qsa_mode()) {
            switch (kv->qsa_mode()) {
            case QSA_MODE_ADAPTIVE:
                target.qsa_mode = QsaCacheMode::adaptive;
                break;
            case QSA_MODE_AUTOMATIC:
                target.qsa_mode = QsaCacheMode::automatic;
                break;
            case QSA_MODE_LEGACY:
                target.qsa_mode = QsaCacheMode::legacy;
                break;
            case QSA_MODE_FP16:
                target.qsa_mode = QsaCacheMode::fp16;
                break;
            case QSA_MODE_AFFINE8:
                target.qsa_mode = QsaCacheMode::affine8;
                break;
            case QSA_MODE_TQ4:
                target.qsa_mode = QsaCacheMode::tq4;
                break;
            default:
                invalid("unknown qsa mode");
            }
        }
        if (kv->has_allocation()) {
            switch (kv->allocation()) {
            case KV_ALLOCATION_MODE_SAFE:
                target.allocation = KvAllocationMode::safe;
                break;
            case KV_ALLOCATION_MODE_STREAMING:
                target.allocation = KvAllocationMode::streaming;
                break;
            case KV_ALLOCATION_MODE_DYNAMIC:
                target.dynamic = true;
                break;
            case KV_ALLOCATION_MODE_PREALLOCATED:
                target.vram_preallocated = true;
                break;
            default:
                invalid("unknown kv allocation");
            }
        }
        if (kv->has_preallocate()) {
            target.ram_preallocated = kv->preallocate();
            target.vram_preallocated = kv->preallocate();
        }
        if (kv->has_vram_preallocated())
            target.vram_preallocated = kv->vram_preallocated();
    }
    if (!paired && spec.has_prefix_cache()) {
        const auto& prefix = spec.prefix_cache();
        if (prefix.has_enabled())
            options.prefix_cache.enabled = prefix.enabled();
        if (prefix.has_block_tokens())
            options.prefix_cache.block_tokens = prefix.block_tokens();
        if (prefix.has_hot_bytes())
            options.prefix_cache.hot_bytes = prefix.hot_bytes();
        if (prefix.has_directory())
            options.prefix_cache.directory = path_value(prefix.directory(), "prefix_cache.directory");
        if (prefix.has_ram_bytes())
            options.prefix_cache.ram_bytes = prefix.ram_bytes();
        if (prefix.has_disk_bytes())
            options.prefix_cache.disk_bytes = prefix.disk_bytes();
    }
    return options;
}

void configure_startup(const LoadSpec& spec) {
#if TYLOINFER_WORKER_CUDA
    cuda::deterministic_requested.store(spec.has_deterministic() && spec.deterministic(), std::memory_order_relaxed);
#elif TYLOINFER_WORKER_METAL
    (void)spec;
    metal::initialize();
#else
    (void)spec;
#endif
}

} // namespace

struct Runtime::Impl {
    LoadSpec spec;
    InstanceSnapshot initial;
    std::function<bool(const LoadEvent&)> emit;
    std::unique_ptr<Engine> primary;
    std::unique_ptr<Engine> paired;
    std::shared_ptr<engine::ExecutionGroup> group;
    bool stopped = false;
    bool emission_failed = false;

    Impl(const LoadSpec& requested, std::function<bool(const LoadEvent&)> callback)
        : spec(requested), emit(std::move(callback)) {
        try {
            load();
            emit = {};
        } catch (...) {
            emit_error(std::current_exception());
            stop_noexcept();
            throw;
        }
    }

    ~Impl() { stop_noexcept(); }

    bool publish(const LoadEvent& event) {
        if (!emit || emission_failed)
            return !emission_failed;
        try {
            if (emit(event))
                return true;
            emission_failed = true;
            return false;
        } catch (...) {
            emission_failed = true;
            return false;
        }
    }

    void progress(std::string_view stage, std::size_t completed, std::size_t total) {
        if (emission_failed)
            return;
        LoadEvent event;
        auto* value = event.mutable_progress();
        value->set_completed(completed > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())
                                 ? std::numeric_limits<std::int32_t>::max()
                                 : static_cast<std::int32_t>(completed));
        value->set_total(total > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())
                             ? std::numeric_limits<std::int32_t>::max()
                             : static_cast<std::int32_t>(total));
        value->set_stage(std::string(stage));
        if (!publish(event))
            throw std::runtime_error("Model loading cancelled");
    }

    EngineOptions load_options(const ModelSourceSpec& source, bool paired_load) {
        LoadEvent event;
        auto* line = event.mutable_log();
        line->set_level("info");
        line->set_message(paired_load ? "Loading paired decision model" : "Loading primary model");
        line->set_emitted_at_unix_ms(unix_ms());
        if (!publish(event))
            throw std::runtime_error("Model loading cancelled");
        auto options = options_for(spec, source, paired_load);
        options.load_progress = [this, paired_load](std::size_t completed, std::size_t total) {
            progress(paired_load ? "paired_decision" : "weights", completed, total);
        };
        return options;
    }

    void load() {
#if !TYLOINFER_WORKER_CUDA && !TYLOINFER_WORKER_METAL
        invalid("worker has no CUDA or Metal backend");
#else
        if (!spec.has_source())
            invalid("source is required");
        configure_startup(spec);
        const auto& source = spec.source();
        auto primary_options = load_options(source, false);
        if (spec.has_speculative()) {
            const auto& speculative = spec.speculative();
            if (speculative.has_enable_mtp())
                primary_options.native_mtp = speculative.enable_mtp();
            if (speculative.has_mtp_max_draft_tokens() &&
                (speculative.mtp_max_draft_tokens() < 1 || speculative.mtp_max_draft_tokens() > 7))
                invalid("speculative.mtp_max_draft_tokens must be in [1, 7]");
            if (speculative.has_draft_model()) {
                primary_options.dflash2_draft_path =
                    model_path(speculative.draft_model(), "speculative.draft_model.model_path");
            }
        }
        const int primary_device = primary_options.device.index;
        primary = engine::load(std::move(primary_options));

        if (spec.has_paired_decision()) {
            const auto& pair = spec.paired_decision();
            if (!pair.has_source())
                invalid("paired_decision.source is required");
            if (primary->info().decisions)
                invalid("a decision model cannot host a paired decision model");
            auto pair_options = load_options(pair.source(), true);
            pair_options.device.index = primary_device;
            pair_options.jev_full_vram = pair.has_full_vram() ? pair.full_vram() : false;
            pair_options.kv.placement = "vram";
            pair_options.kv.qsa_mode = QsaCacheMode::legacy;
            pair_options.kv.gpu_budget_bytes = 0;
            pair_options.kv.ram_budget_bytes = 0;
            pair_options.kv.ram_preallocated = true;
            pair_options.kv.precision = state::kv_precision(state::RawKvPrecision::int8, 8, 8);
            paired = engine::load(std::move(pair_options));
            if (!paired->info().decisions)
                invalid("paired_decision source is not a decision model");
            group = std::make_shared<engine::ExecutionGroup>();
            primary->coordinate(group, engine::ExecutionGroup::Role::primary);
            const bool auxiliary_priority = pair.has_priority() && pair.priority() != 0;
            if (pair.has_priority() && pair.priority() != 0 && pair.priority() != 1)
                invalid("paired_decision.priority must be 0 (primary) or 1 (decision)");
            paired->coordinate(group, engine::ExecutionGroup::Role::auxiliary,
                               auxiliary_priority ? engine::ExecutionGroup::Priority::auxiliary
                                                  : engine::ExecutionGroup::Priority::primary);
        }

        LoadEvent event;
        auto* ready = event.mutable_ready();
        ready->set_instance_id(spec.has_instance_id() ? spec.instance_id() : source.model_path());
        ready->set_state("ACTIVE");
        ready->set_model_path(source.model_path());
        ready->set_loaded_at_unix_ms(unix_ms());
        auto* effective = ready->mutable_effective_load_spec();
        *effective->mutable_requested() = spec;
        *effective->mutable_effective() = spec;
        initial = *ready;
        publish(event);
#endif
    }

    void emit_error(std::exception_ptr failure) noexcept {
        if (!emit)
            return;
        try {
            std::rethrow_exception(failure);
        } catch (const std::invalid_argument& error) {
            LoadEvent event;
            auto* detail = event.mutable_error();
            detail->set_code(ERROR_CODE_INVALID_SPEC);
            detail->set_message(error.what());
            (void)publish(event);
        } catch (const std::exception& error) {
            LoadEvent event;
            auto* detail = event.mutable_error();
            detail->set_code(ERROR_CODE_MODEL_UNSUPPORTED);
            detail->set_message(error.what());
            (void)publish(event);
        } catch (...) {
            LoadEvent event;
            auto* detail = event.mutable_error();
            detail->set_code(ERROR_CODE_MODEL_UNSUPPORTED);
            detail->set_message("unknown worker load failure");
            (void)publish(event);
        }
    }

    void stop_noexcept() noexcept {
        try {
            stop();
        } catch (...) {
        }
    }

    void stop() {
        if (stopped)
            return;
        stopped = true;
        std::exception_ptr failure;
        const auto shutdown_one = [&failure](std::unique_ptr<Engine>& value) {
            if (!value)
                return;
            try {
                value->cancel_all();
            } catch (...) {
                if (!failure)
                    failure = std::current_exception();
            }
            try {
                value->shutdown();
            } catch (...) {
                if (!failure)
                    failure = std::current_exception();
            }
        };
        shutdown_one(paired);
        shutdown_one(primary);
        paired.reset();
        primary.reset();
        group.reset();
        if (failure)
            std::rethrow_exception(failure);
    }
};

Runtime::Runtime(const LoadSpec& spec, std::function<bool(const LoadEvent&)> emit)
    : impl_(std::make_unique<Impl>(spec, std::move(emit))) {}

Runtime::~Runtime() = default;

const engine::ScheduledEngine& Runtime::engine() const {
    if (!impl_->primary)
        throw std::logic_error("runtime is stopped");
    return *impl_->primary;
}

const engine::ScheduledEngine& Runtime::decisions() const {
    if (!impl_->primary)
        throw std::logic_error("runtime is stopped");
    return *(impl_->paired ? impl_->paired : impl_->primary);
}

const LoadSpec& Runtime::spec() const { return impl_->spec; }

const InstanceSnapshot& Runtime::ready() const { return impl_->initial; }

void Runtime::stop() { impl_->stop(); }

} // namespace tyloi::worker
