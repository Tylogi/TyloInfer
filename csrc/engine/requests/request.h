#pragma once

#include "chat.h"
#include "media.h"
#include "sampling.h"
#include "constraint.h"
#include "decision.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

// Describes the portion of a rendered prompt whose KV state is stable across
// requests. A runtime may retain this exact token prefix after generation and
// reuse it only when the next request starts with the same token sequence.
struct MfqPromptCachePlan {
    std::string session_id;
    size_t stable_prefix_tokens = 0;
    bool cache_output_tokens = false;
    size_t system_prefix_tokens = 0;
    size_t minimum_cached_tokens = 0;
};

namespace tyloi::engine {

enum class InferenceInputErrorCode {
    Invalid,
    Unsupported,
    ContextLength,
    PrefixCacheMiss,
};

class InferenceInputError final : public std::runtime_error {
  public:
    InferenceInputError(InferenceInputErrorCode code, std::string message, std::string field = {});

    InferenceInputErrorCode code;
    std::string field;
};

struct InferenceInput {
    bool chat = true;
    bool stream = false;
    bool include_usage = false;
    std::string prompt;
    std::optional<ChatInput> chat_input;
    std::vector<std::string> stops;
    MfqSamplingParams sampling;
    MfqPromptCachePlan cache_plan;
    std::optional<MfqMultimodalInput> media;
    bool prefix_cache_enabled = true;
    std::optional<std::size_t> benchmark_prompt_tokens;
    bool default_output_limit = false;
    std::unordered_set<std::int64_t> stop_token_ids;
};

struct InferenceRequest {
    bool chat = true;
    bool stream = false;
    bool include_usage = false;
    std::shared_ptr<const ParserPlan> chat_parser;
    std::unordered_set<std::int64_t> preserved_tokens;
    std::vector<std::int64_t> prompt;
    std::vector<std::string> stops;
    std::unordered_set<std::int64_t> stop_token_ids;
    MfqSamplingParams sampling;
    MfqPromptCachePlan cache_plan;
    MfqTokenConstraintPtr token_constraint;
    std::optional<MfqMultimodalInput> vision;
};

using RequestId = std::string;
using Clock = std::chrono::steady_clock;

struct EngineRequest {
    RequestId id;
    InferenceInput input;
    std::optional<Clock::time_point> deadline;
    int priority = 0;
    // Pretokenized prompts bypass templating but still use the admitted model for streamed output.
    std::vector<std::int64_t> token_ids;
    std::optional<DecisionText> decision;
};

struct SessionCommand {
    enum class Kind { fork, close, clear, trim, budget, refresh, memory_budget, metrics } kind;
    std::string source, target;
    std::uint64_t bytes = 0;
    std::optional<std::uint64_t> disk_bytes;
    std::optional<std::uint64_t> weight_bytes;
    std::optional<std::uint64_t> ram_bytes;
};
struct DecodeTokens {
    std::vector<std::int64_t> tokens;
    std::unordered_set<std::int64_t> excluded;
};
struct PrepareDuplex {
    std::string prompt;
    MfqDuplexSessionParams parameters;
};
struct PrepareDuplexStep {
    std::string text;
    MfqDuplexStepInput input;
};
struct StopDuplex {};
struct GetMetrics {};
struct CountTokens {
    std::string prompt;
    std::optional<ChatInput> chat;
};
struct ScoreText {
    std::string prompt;
    std::vector<std::string> continuations;
    bool next_token = false;
    std::function<bool()> cancelled;
};
struct ScoreTokens {
    std::vector<std::vector<std::int64_t>> sequences;
    std::vector<std::vector<std::int64_t>> targets;
    std::size_t prompt_tokens = 0;
    bool next_token = false;
};
using ControlRequest = std::variant<DecodeTokens, PrepareDuplex, PrepareDuplexStep, MfqDuplexSessionParams,
                                    MfqDuplexStepInput, StopDuplex, GetMetrics, CountTokens, ScoreText, ScoreTokens>;

} // namespace tyloi::engine

namespace tyloi::planning {
using Bytes = std::uint64_t;

struct Error : std::runtime_error {
    std::string code;
    Error(std::string code, const std::string& message) : std::runtime_error(message), code(std::move(code)) {}
};

struct FixedComponent {
    std::string group, name;
    Bytes layers = 0, bytes = 0;
    std::optional<Bytes> int8_bytes, max_rows;
};

struct CacheComponent {
    std::string group, name;
    Bytes layers = 0, bytes_per_row = 0, tokens_per_row = 1;
    std::string allocation = "exact";
    Bytes minimum_rows = 0;
    std::string row_rounding = "ceil";
    Bytes active_after = 0;
    std::string subgroup;
    std::optional<Bytes> head_dimension, kv_heads, max_read_rows_per_token, int8_bytes_per_row;
};

struct WeightMemory {
    Bytes stream_vram_bytes = 0, stream_ram_bytes = 0, resident_vram_bytes = 0;
};
struct TransientAttention {
    Bytes projection = 0, score = 0, tile = 0, ffn = 0, output = 0;
};
struct CacheProfile {
    int max_context = 0;
    Bytes fixed_bytes = 0;
    std::vector<FixedComponent> fixed_components;
    std::vector<CacheComponent> components;
    std::optional<Bytes> packed_kv_group;
    std::optional<TransientAttention> transient_attention;
    std::optional<WeightMemory> weight_memory;
};
struct Tensor {
    std::string name;
    Bytes nbytes = 0;
    std::string dtype;
    std::vector<std::int64_t> shape;
};
struct Model {
    std::string architecture, config_json = "{}";
    std::vector<std::string> paths;
    std::vector<Tensor> tensors;
    int default_context_size = 0;
    bool sparse_attention = false, structured_decisions = false;
    bool decision_vocabulary_readout = false, vision_resident = false;
    std::map<std::string, Bytes> qsa_cache_layout;
    std::optional<CacheProfile> profile;
};
struct Settings {
    std::optional<int> context_size, max_context_size;
    bool automatic_context = false, yarn = false;
    std::optional<double> yarn_factor;
    std::optional<int> yarn_original_max_tokens;
    std::vector<std::string> device_ids;
    std::vector<double> split_ratios;
    int reserve_percent = 10, max_concurrent_requests = 4;
    std::optional<Bytes> resident_memory_bytes;
    Bytes moe_gpu_cache_bytes = 0, prefix_cache_ram_bytes = 0;
    std::optional<double> kv_quantization_bits;
    std::string kv_placement = "auto", kv_allocation;
    std::optional<std::string> qsa_mode;
    std::optional<bool> kv_ram_preallocated;
    std::optional<Bytes> kv_gpu_budget_bytes, kv_ram_budget_bytes;
    std::optional<Bytes> workspace_bytes, expert_host_limit;
    bool stream_experts = true, stream_layers = true, raw_int8 = false;
};
struct Device {
    std::string id;
    std::optional<Bytes> available_bytes;
    Bytes reserved_bytes = 0;
    bool unified = false;
};
struct Hardware {
    std::string backend;
    bool unified = false;
    std::optional<Bytes> available_ram_bytes, commit_available_bytes, ssd_available_bytes;
    Bytes reserved_ram_bytes = 0, reserved_ssd_bytes = 0;
    std::optional<Bytes> managed_kv_bytes, staging_bytes;
    std::vector<Device> devices;
};
struct Request {
    Model model;
    std::optional<Model> draft, paired;
    Settings settings, paired_settings;
    Hardware hardware;
};
} // namespace tyloi::planning
