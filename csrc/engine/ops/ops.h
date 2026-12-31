#pragma once
#include "engine/tensor/tensor.h"
#include "engine/executor.h"
#include "engine/requests/sampling.h"
#include "engine/state/kv/view.h"
#include "engine/ops/kv_storage.h"
#include <cstdint>
#include <array>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace tyloi::weights {
class ExpertBatch;
struct ExpertRows;
} // namespace tyloi::weights
namespace tyloi::state {
struct RecurrentView;
}

namespace tyloi::ops {
enum class MlpActivation { silu_gated, gelu_gated, relu_squared };

// Storage and views select the compiled CPU, CUDA or Metal implementation.
// Basic math, reductions, normalization and activations also accept Metal.
// Other computation requires CUDA unless stated below.
// CUDA execution and prepared-weight operations require an execution scope.
// qkv_norm and append_kv also require a scope for their CPU passthrough cases.
using Trace = std::vector<std::pair<std::string, tensor::Tensor>>;

// Neutral dense projection/FFN policy; null borrows the active executor, otherwise binds its device.
// The scope does not wait and must end before suspending generation.
std::unique_ptr<::tyloi::Executor::Scope> dense_scope(::tyloi::Executor* executor, tensor::Device device);

// Lazy backends may submit a completed layer while the caller builds the next one.
void schedule_layer(const tensor::Tensor& hidden, std::size_t index);
void schedule(const tensor::Tensor& value);

// Owned by one immutable, complete attention window; release after its last query tile.
struct AttentionWindow {
    tensor::Tensor key, value;
};

// Query, key and value are [B,H,T,D]; KV may use fewer heads.
struct AttentionInput {
    const tensor::Tensor &query, &key, &value, &positions, &write_positions;
    // Empty handles mean the input is absent.
    tensor::Tensor sequence_lengths, attention_mask;
    std::int64_t cache_position = 0, planned_kv_length = 0, decode_attention_parts = 0;
    // Positions are the contiguous tail ending at each length, which must be in [tokens, capacity].
    bool contiguous_tail = false;
    std::int64_t bidirectional_prefix = 0;
    // The caller generated write positions [cache_position, cache_position + tokens).
    bool sequential_kv = false;
    std::int64_t complete_kv_length = 0;
    AttentionWindow* window = nullptr;
};
struct AttentionConfig {
    bool bf16 = false, sliding = false;
    std::int64_t window = 0;
    double scale = 0.0;
};
// token_major selects [B,T,H,D]; otherwise value is [B,H,T,D].
struct AttentionResult {
    tensor::Tensor value;
    bool token_major = false;
};
AttentionResult attention(const AttentionInput& input, const state::KvView& kv, const AttentionConfig& config);
std::int64_t attention_parts(std::int64_t planned_len, tensor::Device device);
tensor::Tensor attention(const tensor::Tensor& query, const tensor::Tensor& key, const tensor::Tensor& value,
                         const tensor::Tensor& additive_mask, double scale);
// Query [B,H,T,D], shared KV [B,S,D], indices and mask [B,T,K], sinks [H].
// The backend owns execution scratch.
tensor::Tensor sparse_attention(const tensor::Tensor& query, const tensor::Tensor& cache, const tensor::Tensor& indices,
                                const tensor::Tensor& mask, const tensor::Tensor& sinks, double scale);
// GLM MLA query [B,H,T,576], KV [B,1,C,576]; optional lengths [B] and indices [B,T,K].
// Empty indices select dense prefill or decode; the backend retains masks and metadata.
tensor::Tensor mla_attention(const tensor::Tensor& query, const tensor::Tensor& cache, const tensor::Tensor& lengths,
                             const tensor::Tensor& indices, std::int64_t length, std::int64_t planned, double scale);
// Writes the supplied backing and returns visible KV; paged prefixes may be gathered.
// An unpaged, unquantized zero-batch write can use CPU tensors.
std::pair<tensor::Tensor, tensor::Tensor> append_kv(state::KvView kv, const tensor::Tensor& key,
                                                    const tensor::Tensor& value, const tensor::Tensor& positions,
                                                    std::int64_t start, bool contiguous_prefill_prefix = false);

struct YarnScaling {
    double factor = 1, beta_fast = 32, beta_slow = 1;
    std::int64_t original_context = 0;
    bool enabled() const { return factor > 1; }
};

struct RopeTable {
    tensor::Tensor cos, sin, sections, empty_sections, interleaved_order, interleaved_inverse;
    std::int64_t rotary_dim = 0;
};
struct TailRopeTable {
    tensor::Tensor cos, sin, negative_sin;
};
TailRopeTable tail_rope_table(std::int64_t max_positions, double base, std::int64_t compress_ratio,
                              tensor::Device device, double compress_base = 0.0, std::int64_t original_positions = 0,
                              double factor = 1.0, double beta_fast = 32.0, double beta_slow = 1.0);
tensor::Tensor tail_rope(const tensor::Tensor& input, const tensor::Tensor& positions, const TailRopeTable& table,
                         bool inverse = false);
// Device table with [positions, dimension / 2] FP32 cosine and sine tensors.
// Nonpositive frequency_dim uses dimension; negative active_pairs uses all pairs.
RopeTable rope_table(std::int64_t positions, std::int64_t dimension, double base, tensor::Device device,
                     std::int64_t frequency_dim = 0, std::int64_t active_pairs = -1);
RopeTable make_rope(std::int64_t positions, std::int64_t dimension, double base, tensor::Device device,
                    std::span<const std::int64_t> sections, bool interleaved, bool official_reciprocal_frequencies,
                    YarnScaling yarn = {});
tensor::Tensor log_negative(const tensor::Tensor& input);
tensor::Tensor rope(const tensor::Tensor& input, const tensor::Tensor& positions, const RopeTable& table,
                    bool bf16 = false, bool grid_mrope_positions = false);
// Unsupported fusions return nullptr without writing; success writes the original KV and returns query.
// Consumed data must share query's device; input.positions is converted to that device.
tensor::Tensor norm_rope_kv(const AttentionInput&, const state::KvView&, const RopeTable&, const tensor::Tensor& q_norm,
                            const tensor::Tensor& k_norm, double eps, double offset);
tensor::Tensor rope_kv(const AttentionInput&, const state::KvView&, const RopeTable&);
// Normalize over the last dimension, preserving shape; F32 output is the default.
tensor::Tensor rms_norm(const tensor::Tensor& input, const tensor::Tensor& weight, double eps, double offset,
                        tensor::ScalarType output_type = tensor::ScalarType::float32);
tensor::Tensor layer_norm(const tensor::Tensor& input, const tensor::Tensor& weight, const tensor::Tensor& bias,
                          double epsilon);
tensor::Tensor gelu(const tensor::Tensor& input, bool approximate = false);
tensor::Tensor silu(const tensor::Tensor& input);
tensor::Tensor relu_squared(const tensor::Tensor& input);
// Stride one, same padding. One odd [H,W] filter per channel of the NCHW input.
tensor::Tensor depthwise_conv2d(const tensor::Tensor& input, const tensor::Tensor& weight);
tensor::Tensor axial_rope(const tensor::Tensor& input, const std::vector<std::int32_t>& positions, double theta);
tensor::Tensor segmented_attention(const tensor::Tensor& query, const tensor::Tensor& key, const tensor::Tensor& value,
                                   const std::vector<std::int32_t>& lengths);
// Null or undefined weights pass their value through, including CPU values; other outputs use F32 or BF16.
std::array<tensor::Tensor, 3> qkv_norm(std::array<tensor::Tensor, 3> values, std::array<tensor::Tensor, 3> weights,
                                       double eps, double offset, tensor::ScalarType output_type);
tensor::Tensor add(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor multiply(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor matmul(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor transpose(const tensor::Tensor& input, std::int64_t first, std::int64_t second);
enum class ResidualMode { preserve, configured };
// configured applies the execution residual policy; preserve skips input conversion.
tensor::Tensor add_residual(const tensor::Tensor& residual, const tensor::Tensor& value,
                            ResidualMode mode = ResidualMode::preserve);
// Residual and value are [batch,tokens,width]. Both results preserve that shape.
// Recurrent normalization retains its existing precision and accumulation policy.
std::array<tensor::Tensor, 2> residual_norm(const tensor::Tensor& residual, const tensor::Tensor& value,
                                            const tensor::Tensor& weight, double eps, double offset, bool bf16);
std::array<tensor::Tensor, 2> recurrent_norm(const tensor::Tensor& residual, const tensor::Tensor& value,
                                             const tensor::Tensor& weight, double eps, double offset);
tensor::Tensor residual_add(const tensor::Tensor& residual, const tensor::Tensor& value);
tensor::Tensor recurrent_add(const tensor::Tensor& residual, const tensor::Tensor& value);
struct ResidualNorms {
    tensor::Tensor residual, dense, router, experts;
};
// A declined fusion returns nullopt without computing or writing.
// Inputs are flattened to two dimensions, preserving the last; results have the flattened shape.
std::optional<ResidualNorms> residual_norms(const tensor::Tensor& residual, const tensor::Tensor& attention,
                                            const tensor::Tensor& attention_weight, const tensor::Tensor& dense_weight,
                                            const tensor::Tensor& router_weight, const tensor::Tensor& expert_weight,
                                            double eps);
tensor::Tensor merge_norms(const tensor::Tensor& dense, const tensor::Tensor& experts, const tensor::Tensor& residual,
                           const tensor::Tensor& dense_weight, const tensor::Tensor& expert_weight,
                           const tensor::Tensor& output_weight, const tensor::Tensor& scale, double eps);
// Select a numerical device within the caller's execution resources; restore it without waiting.
class DeviceScope {
  public:
    explicit DeviceScope(tensor::Device device);
    ~DeviceScope();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// A CUDA target selects the measurement device; by default the current execution scope is used.
class ProfileRange {
  public:
    explicit ProfileRange(const char* name, std::optional<tensor::Device> device = {});
    ~ProfileRange();
    void finish();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
class ProfileCapture {
  public:
    explicit ProfileCapture(bool selected);
    // Select the configured prefill request and report its timings at scope exit.
    static ProfileCapture prefill_once(std::int64_t tokens);
    // Report on normal exit; unselected scopes still restore external profiling state.
    ProfileCapture(bool selected, const std::string& report_name);
    ~ProfileCapture();
    void report(const std::string& name);
    void resume();
    void suspend();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
template <class Fn>
auto measure(const char* name, std::optional<tensor::Device> device, Fn&& operation) -> decltype(operation()) {
    ProfileRange range(name, device);
    auto result = operation();
    range.finish();
    return result;
}
template <class Fn> auto measure(const char* name, Fn&& operation) -> decltype(operation()) {
    return measure(name, std::nullopt, std::forward<Fn>(operation));
}
// Preserve dtype; a cap that is not positive returns the input handle.
tensor::Tensor softcap(const tensor::Tensor& input, double cap);
tensor::Tensor scale(const tensor::Tensor& input, double factor);
// Scalar division preserves shape and dtype.
tensor::Tensor divide(const tensor::Tensor& input, double divisor);
// Prepared weights determine supported host, CUDA and sharded projection/embedding paths.
tensor::Tensor embedding(const tensor::Tensor& ids, const tensor::Tensor& weight,
                         std::optional<tensor::ScalarType> dtype = {});
tensor::Tensor project(const tensor::Tensor& input, const tensor::Tensor& weight);
// Select one weight bank per route; keep the route axis in the result.
tensor::Tensor project(const tensor::Tensor& input, const tensor::Tensor& weight, const tensor::Tensor& ids);
// Input [B,T,H,D], weight [H,O,D], result [B,T,H,O]; backend caches head routes.
tensor::Tensor head_project(const tensor::Tensor& input, const tensor::Tensor& weight);
// Input starts with [batch,tokens]; each group has output_a.size(1) values.
// Two projections preserve those axes and return output_b.size(0) channels.
tensor::Tensor low_rank(const tensor::Tensor& input, const tensor::Tensor& output_a, const tensor::Tensor& output_b,
                        std::int64_t groups, bool groupwise, bool profile);
// linear uses dense weight dtype for dense projection and bias; otherwise it adds
// bias in the projection result dtype. It restores input dtype and makes contiguous.
// affine adds bias in the projection result dtype without restoring input dtype.
tensor::Tensor linear(const tensor::Tensor& input, const tensor::Tensor& weight, const tensor::Tensor& bias = {});
tensor::Tensor affine(const tensor::Tensor& input, const tensor::Tensor& weight, const tensor::Tensor& bias = {});
std::vector<tensor::Tensor> project_group(const tensor::Tensor& input, std::span<const tensor::Tensor> group);
struct ScaledProjection {
    tensor::Tensor values, row_exponents, column_exponents;
    explicit operator bool() const noexcept { return values.defined(); }
};
// Empty when the backend cannot share RMS-normalized projection input.
// A scaled prefix has flat FP16 values and exponents. Its plain slots are empty.
std::vector<tensor::Tensor> project_group_rms(const tensor::Tensor& input, const tensor::Tensor& norm,
                                              std::span<const tensor::Tensor> group, double eps, double offset,
                                              tensor::Tensor& normalized, std::span<ScaledProjection> scaled = {});
tensor::Tensor materialize(const ScaledProjection& product);
// Capability depends on prepared weights and the current execution policy.
bool grouped(std::span<const tensor::Tensor> weights);
// Ordered projections; combine the first prefix outputs into one. The backend
// may group compatible weights while retaining separate unsupported projections.
std::vector<tensor::Tensor> project_group(const tensor::Tensor& input, std::span<const tensor::Tensor> weights,
                                          std::size_t prefix);
// Gates are [B,T,valueHeads]; results are [B,valueHeads,T].
std::array<tensor::Tensor, 2> linear_gates(const tensor::Tensor& alpha, const tensor::Tensor& beta,
                                           const tensor::Tensor& dt_bias, const tensor::Tensor& a_log);
// Empty value selects combined QKV; empty bias selects no bias. Updates convolution backing.
std::array<tensor::Tensor, 3> linear_conv(tensor::Tensor& convolution, const tensor::Tensor& qkv_or_qk,
                                          const tensor::Tensor& value, const tensor::Tensor& weight,
                                          const tensor::Tensor& bias, std::int64_t nk, std::int64_t nv, std::int64_t dk,
                                          std::int64_t dv, double eps, bool replay = false);
tensor::Tensor linear_recur(const tensor::Tensor& q, const tensor::Tensor& k, const tensor::Tensor& v,
                            const tensor::Tensor& gate, const tensor::Tensor& beta, tensor::Tensor& recurrent,
                            bool transposed, bool tiled);
struct LinearPrefill {
    std::array<tensor::Tensor, 3> qkv;
    std::array<tensor::Tensor, 2> gates;
};
std::optional<LinearPrefill> linear_prefill(tensor::Tensor& convolution, const tensor::Tensor& qkv,
                                            const ScaledProjection& scaled, const tensor::Tensor& alpha,
                                            const tensor::Tensor& beta, const tensor::Tensor& conv_weight,
                                            const tensor::Tensor& dt_bias, const tensor::Tensor& a_log,
                                            std::int64_t key_heads, std::int64_t value_heads, std::int64_t width,
                                            double eps);
std::optional<std::array<tensor::Tensor, 2>>
linear_readout(const tensor::Tensor& attended, const tensor::Tensor& gate, const ScaledProjection& scaled_gate,
               const tensor::Tensor& linear_norm, const tensor::Tensor& out_weight, const tensor::Tensor& residual,
               const tensor::Tensor& ffn_norm, double eps, double offset);
struct LinearDecode {
    tensor::Tensor output, updates, next_recurrent;
    // Backends may retain prepared gates instead of a recorded matrix update.
    tensor::Tensor gate, beta;
};
tensor::Tensor prepare_linear_decode_rows(std::span<const state::RecurrentView> rows, std::int64_t key_heads,
                                          std::int64_t value_heads, std::int64_t width, std::int64_t taps);
void prepare_linear_kernels(const tensor::Tensor& conv_weight, const tensor::Tensor& dt_bias,
                            const tensor::Tensor& a_log, const tensor::Tensor& norm, const tensor::Tensor& output,
                            std::int64_t keys, std::int64_t values, std::int64_t width, double eps, bool tiled);
// With projection deferred, output holds the normalized and gated [B,T,value_heads*width] rows.
std::optional<LinearDecode>
linear_decode(const tensor::Tensor& qkv, const tensor::Tensor& gate, const tensor::Tensor& alpha,
              const tensor::Tensor& beta, tensor::Tensor& convolution, tensor::Tensor& recurrent,
              tensor::Tensor& decode_workspace, const tensor::Tensor& conv_weight, const tensor::Tensor& dt_bias,
              const tensor::Tensor& a_log, const tensor::Tensor& norm, const tensor::Tensor& out_weight,
              std::int64_t key_heads, std::int64_t value_heads, std::int64_t width, double eps, bool transposed,
              bool tiled, bool verify, const tensor::Tensor& addresses = {}, bool project_output = true);
void linear_replay(tensor::Tensor& convolution, tensor::Tensor& recurrent, const tensor::Tensor& qkv,
                   const tensor::Tensor& updates, std::int64_t retained_tokens, bool transposed);
bool linear_replay_prefix(tensor::Tensor& convolution, tensor::Tensor& recurrent, const tensor::Tensor& qk,
                          const tensor::Tensor& value, const tensor::Tensor& gate, const tensor::Tensor& beta,
                          const tensor::Tensor& weight, const tensor::Tensor& bias, std::int64_t keys,
                          std::int64_t values, std::int64_t key_width, std::int64_t value_width, double eps,
                          std::int64_t retained, bool transposed, bool tiled);
tensor::Tensor silu_project(const tensor::Tensor& input, const tensor::Tensor& gate, const tensor::Tensor& weight);
std::optional<std::vector<tensor::Tensor>> linear_shared(const tensor::Tensor& input,
                                                         std::span<const tensor::Tensor> qkv, const tensor::Tensor& z,
                                                         std::span<const tensor::Tensor> ab);
// Computes project(input * sigmoid(gate)).
tensor::Tensor sigmoid_project(const tensor::Tensor& input, const tensor::Tensor& gate, const tensor::Tensor& weight);
// Copy, cast, views and allocation support CPU as well as CUDA, subject to dtype support.
// Numeric reductions, elementwise ops and in-place writers require CUDA unless stated.
tensor::Tensor mean(const tensor::Tensor& input, std::int64_t dim, bool keepdim = false);
// [B,T,G*H] -> [B,T,H], accumulating independent groups in float32.
tensor::Tensor mean_groups(const tensor::Tensor& input, std::int64_t groups,
                           tensor::ScalarType output_type = tensor::kFloat32);
tensor::Tensor amax(const tensor::Tensor& input, std::int64_t dim, bool keepdim = false);
tensor::Tensor argmax(const tensor::Tensor& input, std::int64_t dim, bool keepdim = false);
tensor::Tensor all(const tensor::Tensor& input, std::int64_t dim, bool keepdim = false);
tensor::Tensor any(const tensor::Tensor& input, std::int64_t dim, bool keepdim = false);
tensor::Tensor abs(const tensor::Tensor& input);
tensor::Tensor square(const tensor::Tensor& input);
tensor::Tensor exp(const tensor::Tensor& input);
tensor::Tensor sqrt(const tensor::Tensor& input);
tensor::Tensor logical_not(const tensor::Tensor& input);
tensor::Tensor clamp(const tensor::Tensor& input, double minimum, double maximum);
tensor::Tensor clamp_min(const tensor::Tensor& input, double minimum);
tensor::Tensor clamp_max(const tensor::Tensor& input, double maximum);
tensor::Tensor remainder(const tensor::Tensor& input, double divisor);
tensor::Tensor eq(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor eq(const tensor::Tensor& input, double other);
tensor::Tensor ne(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor ne(const tensor::Tensor& input, double other);
bool equal(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor masked_select(const tensor::Tensor& input, const tensor::Tensor& mask);
tensor::Tensor gather(const tensor::Tensor& input, std::int64_t dim, const tensor::Tensor& indices);
tensor::Tensor repeat(const tensor::Tensor& input, std::span<const std::int64_t> repeats);
inline tensor::Tensor repeat(const tensor::Tensor& input, std::initializer_list<std::int64_t> repeats) {
    return repeat(input, std::span<const std::int64_t>(repeats.begin(), repeats.size()));
}
tensor::Tensor repeat_interleave(const tensor::Tensor& input, std::int64_t repeats, std::int64_t dim);
tensor::Tensor tril(const tensor::Tensor& input, std::int64_t diagonal = 0);
tensor::Tensor masked_fill(const tensor::Tensor& input, const tensor::Tensor& mask, double value);
// Fill supports CPU and CUDA; CUDA requires an execution scope.
// Memory initialization uses current device resources without executor scratch.
// Metal currently supports zero fill on contiguous storage.
void fill(tensor::Tensor& input, double value);
void masked_fill_inplace(tensor::Tensor& input, const tensor::Tensor& mask, double value);
void scatter_add(tensor::Tensor& input, std::int64_t dim, const tensor::Tensor& indices, const tensor::Tensor& source);
void scatter(tensor::Tensor& input, std::int64_t dim, const tensor::Tensor& indices, const tensor::Tensor& source);
void index_fill(tensor::Tensor& input, std::int64_t dim, const tensor::Tensor& indices, double value);
// Copies typed values into owned storage on target.
tensor::Tensor tensor(std::span<const float> values, tensor::Device target);
tensor::Tensor tensor(std::span<const std::int32_t> values, tensor::Device target);
tensor::Tensor tensor(std::span<const std::int64_t> values, tensor::Device target);
tensor::Tensor tensor(std::span<const std::uint8_t> values, tensor::Device target);
// The caller keeps external data alive until its last consumer completes.
tensor::Tensor from_blob(void* data, std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
inline tensor::Tensor from_blob(void* data, std::initializer_list<std::int64_t> shape,
                                const tensor::TensorOptions& options) {
    return from_blob(data, std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}
tensor::Tensor copy(const tensor::Tensor& input, tensor::Device target);
// Writes destination's existing backing; source and destination may use different devices.
// Metal accepts matching contiguous Metal tensors or a CPU source copied into owned staging.
// Partial overlap and Metal-to-CPU writes are rejected; use copy for a completed host result.
void copy_into(tensor::Tensor destination, const tensor::Tensor& source);
tensor::Tensor cast(const tensor::Tensor& input, tensor::ScalarType type);
// Targeted cast uses native tensor conversion; CUDA copy uses execution collectives.
tensor::Tensor cast(const tensor::Tensor& input, tensor::ScalarType type, tensor::Device target);
tensor::Tensor contiguous(const tensor::Tensor& input);
tensor::Tensor clone(const tensor::Tensor& input);
tensor::Tensor reshape(const tensor::Tensor& input, std::span<const std::int64_t> shape);
inline tensor::Tensor reshape(const tensor::Tensor& input, std::initializer_list<std::int64_t> shape) {
    return ops::reshape(input, std::span<const std::int64_t>(shape.begin(), shape.size()));
}
tensor::Tensor expand(const tensor::Tensor& input, std::span<const std::int64_t> shape);
inline tensor::Tensor expand(const tensor::Tensor& input, std::initializer_list<std::int64_t> shape) {
    return ops::expand(input, std::span<const std::int64_t>(shape.begin(), shape.size()));
}
// Concatenation converts inputs to the first tensor's scalar type.
tensor::Tensor cat(std::span<const tensor::Tensor> inputs, std::int64_t dim);
// Allocation uses current device resources; it does not require executor scratch or wait.
tensor::Tensor zeros(std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
inline tensor::Tensor zeros(std::initializer_list<std::int64_t> shape, const tensor::TensorOptions& options) {
    return zeros(std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}
tensor::Tensor empty(std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
inline tensor::Tensor empty(std::initializer_list<std::int64_t> shape, const tensor::TensorOptions& options) {
    return empty(std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}
tensor::Tensor sample_greedy(const tensor::Tensor& logits);
std::size_t sample_workspace_bytes(tensor::Device device, std::int64_t vocabulary, std::int64_t top_k, bool greedy,
                                   bool constrained);
// Synchronous owned host reads.
std::vector<float> read_floats(const tensor::Tensor& input);
std::vector<std::int64_t> read_integers(const tensor::Tensor& input);
std::int64_t compact_topk_limit(tensor::Device device) noexcept;
// [rows,vocab]; returns flattened [rows,count] values and IDs.
std::pair<std::vector<float>, std::vector<std::int64_t>> read_topk(const tensor::Tensor& logits, std::int64_t count);
// I64 [rows,stride>=count] packets: F32 bits in the high 32 bits, token ID in the low 32.
std::pair<std::vector<float>, std::vector<std::int64_t>> unpack_topk(const tensor::Tensor& packets, std::int64_t count);
void decode_commit(const tensor::Tensor& next, tensor::Tensor& generated, tensor::Tensor& step, tensor::Tensor& input,
                   tensor::Tensor& position, tensor::Tensor& length);
tensor::Tensor sample_stochastic(const tensor::Tensor& logits, const tensor::Tensor& random, double temperature,
                                 std::int64_t top_k, double top_p);
void add_token_counts(tensor::Tensor& counts, const tensor::Tensor& ids);
void apply_penalties(tensor::Tensor& logits, const tensor::Tensor& counts, double presence, double frequency,
                     double repetition);
tensor::Tensor constrain(const tensor::Tensor& logits, const engine::TokenConstraintPtr& constraint);
std::int64_t item(const tensor::Tensor& value);
tensor::Tensor select(const tensor::Tensor& input, std::int64_t dim, std::int64_t index);
tensor::Tensor unsqueeze(const tensor::Tensor& input, std::int64_t dim);
tensor::Tensor slice(const tensor::Tensor& input, std::int64_t dim, std::int64_t start, std::int64_t end,
                     std::int64_t step = 1);
// Updates the selected region; the backend may reuse or replace destination backing.
tensor::Tensor update_slice(const tensor::Tensor& destination, const tensor::Tensor& source, std::int64_t dim,
                            std::int64_t start);
// Index selection and updates dispatch to CUDA or Metal; indices share the input device.
tensor::Tensor index_select(const tensor::Tensor& input, std::int64_t dim, const tensor::Tensor& indices);
tensor::Tensor sum(const tensor::Tensor& input, std::int64_t dim, bool keepdim = false);
// Modifies backing storage; Metal requires a contiguous destination.
void index_copy(tensor::Tensor& input, std::int64_t dim, const tensor::Tensor& indices, const tensor::Tensor& source);
std::vector<tensor::Tensor> chunk(const tensor::Tensor& input, std::int64_t count, std::int64_t dim);
// Position tensors are I64.
tensor::Tensor arange(std::int64_t first, std::int64_t last, tensor::Device device);
tensor::Tensor full(std::span<const std::int64_t> shape, std::int64_t value, tensor::Device device);
tensor::Tensor add(const tensor::Tensor& input, std::int64_t offset);
// MLP activation selected by the model config. relu_squared consumes a single
// Up projection, so it has no gate branch and no SwiGLU clamp.
enum class RouterActivation { softmax, sigmoid, sqrt_softplus };
struct MoeRouting {
    RouterActivation activation = RouterActivation::softmax;
    bool normalize = false;
    bool delayed_softmax = false;
    double scale = 1.0;
};
// Optional numerical override for prepared indexed projections. The result uses
// Down's prepared activation encoding; an empty result selects the original kernel.
// Operands are borrowed. Cache placement, transfers and route scheduling remain shared.
using ExpertGateUp = tensor::DenseTensor (*)(const tensor::Tensor& gate, const tensor::Tensor& up,
                                             const tensor::Tensor& down, const tensor::DenseTensor& gate_addresses,
                                             const tensor::DenseTensor& up_addresses, const weights::ExpertRows&,
                                             const tensor::DenseTensor& gate_input,
                                             const tensor::DenseTensor& up_input);
using ExpertDown = bool (*)(const tensor::Tensor& weight, const tensor::DenseTensor& addresses,
                            const weights::ExpertRows& rows, const tensor::DenseTensor& input,
                            tensor::DenseTensor& output, bool preserve_missing);
// Optional numeric override for immutable, backend-prepared expert view tables.
// It borrows Core-owned buffers; false retains the ordinary kernels.
using ExpertFixed = bool (*)(const tensor::DenseTensor& gate, const tensor::DenseTensor& up,
                             const tensor::DenseTensor& down, const tensor::DenseTensor& ids, const void* input,
                             const float* weights, tensor::DenseTensor& hidden, tensor::DenseTensor& output,
                             int input_width, int hidden_width, int output_width, int experts, float limit,
                             std::uintptr_t stream);
// Optional arithmetic for an immutable CPU/device pair of indexed job arrays.
// Core owns job construction, residency, input/output buffers and stream life.
using ExpertIndexedDown = bool (*)(const void* host_jobs, const void* device_jobs, std::size_t job_size,
                                   const tensor::DenseTensor& input, tensor::DenseTensor& output, std::size_t count,
                                   std::int64_t rows, std::uintptr_t stream);
using ExpertIndexedShort = bool (*)(const void* host_jobs, const void* device_jobs, std::size_t job_size,
                                    const tensor::DenseTensor& input, tensor::DenseTensor& output, std::size_t count,
                                    std::int64_t rows, int tile, bool pair, float limit, std::uintptr_t stream);
using SharedExpertScale = tensor::DenseTensor (*)(const tensor::DenseTensor& input, const tensor::DenseTensor& weight,
                                                  const tensor::DenseTensor& output);
struct ExpertSpec {
    MlpActivation activation = MlpActivation::silu_gated;
    double swiglu_limit = 0;
    int layer = -1;
    ExpertGateUp gate_up = nullptr;
    ExpertDown down = nullptr;
    bool unique_per_token = false;
    ExpertFixed fixed = nullptr;
    SharedExpertScale shared_scale = nullptr;
    ExpertIndexedDown indexed_down = nullptr;
    ExpertIndexedShort indexed_short = nullptr;
    bool stage_indexed_jobs = false;
};
struct RoutedExperts {
    tensor::Tensor values;
    bool reduced = false;
};
struct SelectedExperts {
    tensor::Tensor ids, weights;
};
SelectedExperts topk(const tensor::Tensor& logits, std::int64_t count, const MoeRouting& routing,
                     const tensor::Tensor& bias = {});
// Select the table's expert IDs for each token and compute sqrt-softplus route weights.
SelectedExperts hash_route(const tensor::Tensor& logits, const tensor::Tensor& table, const tensor::Tensor& token_ids,
                           double scale);
// Scale the selected weights in place.
void expert_scale(tensor::Tensor& weights, const tensor::Tensor& ids, const tensor::Tensor& scales);
tensor::Tensor weighted_reduce(const tensor::Tensor& pairs, const tensor::Tensor& weights);
// Input is CUDA F16 [rows,in], ids are CUDA I32 [rows,routes], and banks are
// [experts,2*hidden,in] and [experts,out,hidden]. Pairs are [rows,routes,out].
// Traced intermediates are F32 snapshots taken before subsequent projections.
struct RoutedGeglu {
    tensor::Tensor pairs, gate_up, hidden;
};
RoutedGeglu routed_geglu(const tensor::Tensor& input, const tensor::Tensor& ids, const tensor::Tensor& gate_up,
                         const tensor::Tensor& down, bool trace);
} // namespace tyloi::ops
