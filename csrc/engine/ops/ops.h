#pragma once

#include "engine/tensor/tensor.h"
#include "engine/executor.h"
#include "engine/requests/constraint.h"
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
using Trace = std::vector<std::pair<std::string, Tensor>>;

// Neutral dense projection/FFN policy; null borrows the active executor, otherwise binds its device.
// The scope does not wait and must end before suspending generation.
std::unique_ptr<::tyloi::Executor::Scope> dense_scope(::tyloi::Executor* executor, Device device);

// Lazy backends may submit a completed layer while the caller builds the next one.
void schedule_layer(const Tensor& hidden, std::size_t index);
void schedule(const Tensor& value);

// Owned by one immutable, complete attention window; release after its last query tile.
struct AttentionWindow {
    Tensor key, value;
};

// Query, key and value are [B,H,T,D]; KV may use fewer heads.
struct AttentionInput {
    const Tensor &query, &key, &value, &positions, &write_positions;
    // Empty handles mean the input is absent.
    Tensor sequence_lengths, attention_mask;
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
    Tensor value;
    bool token_major = false;
};
AttentionResult attention(const AttentionInput& input, const state::KvView& kv, const AttentionConfig& config);
std::int64_t attention_parts(std::int64_t planned_len, Device device);
Tensor attention(const Tensor& query, const Tensor& key, const Tensor& value, const Tensor& additive_mask,
                 double scale);
// Query [B,H,T,D], shared KV [B,S,D], indices and mask [B,T,K], sinks [H].
// The backend owns execution scratch.
Tensor sparse_attention(const Tensor& query, const Tensor& cache, const Tensor& indices, const Tensor& mask,
                        const Tensor& sinks, double scale);
// GLM MLA query [B,H,T,576], KV [B,1,C,576]; optional lengths [B] and indices [B,T,K].
// Empty indices select dense prefill or decode; the backend retains masks and metadata.
Tensor mla_attention(const Tensor& query, const Tensor& cache, const Tensor& lengths, const Tensor& indices,
                     std::int64_t length, std::int64_t planned, double scale);
// Writes the supplied backing and returns visible KV; paged prefixes may be gathered.
// An unpaged, unquantized zero-batch write can use CPU tensors.
std::pair<Tensor, Tensor> append_kv(state::KvView kv, const Tensor& key, const Tensor& value, const Tensor& positions,
                                    std::int64_t start, bool contiguous_prefill_prefix = false);

struct YarnScaling {
    double factor = 1, beta_fast = 32, beta_slow = 1;
    std::int64_t original_context = 0;
    bool enabled() const { return factor > 1; }
};

struct RopeTable {
    Tensor cos, sin, sections, empty_sections, interleaved_order, interleaved_inverse;
    std::int64_t rotary_dim = 0;
};

struct TailRopeTable {
    Tensor cos, sin, negative_sin;
};

TailRopeTable tail_rope_table(std::int64_t max_positions, double base, std::int64_t compress_ratio, Device device,
                              double compress_base = 0.0, std::int64_t original_positions = 0, double factor = 1.0,
                              double beta_fast = 32.0, double beta_slow = 1.0);
Tensor tail_rope(const Tensor& input, const Tensor& positions, const TailRopeTable& table, bool inverse = false);

// Device table with [positions, dimension / 2] FP32 cosine and sine tensors.
// Nonpositive frequency_dim uses dimension; negative active_pairs uses all pairs.
RopeTable rope_table(std::int64_t positions, std::int64_t dimension, double base, Device device,
                     std::int64_t frequency_dim = 0, std::int64_t active_pairs = -1);
RopeTable make_rope(std::int64_t positions, std::int64_t dimension, double base, Device device,
                    std::span<const std::int64_t> sections, bool interleaved, bool official_reciprocal_frequencies,
                    YarnScaling yarn = {});
Tensor log_negative(const Tensor& input);
Tensor rope(const Tensor& input, const Tensor& positions, const RopeTable& table, bool bf16 = false,
            bool grid_mrope_positions = false);
// Unsupported fusions return nullptr without writing; success writes the original KV and returns query.
// Consumed data must share query's device; input.positions is converted to that device.
Tensor norm_rope_kv(const AttentionInput&, const state::KvView&, const RopeTable&, const Tensor& q_norm,
                    const Tensor& k_norm, double eps, double offset);
Tensor rope_kv(const AttentionInput&, const state::KvView&, const RopeTable&);

// Normalize over the last dimension, preserving shape; F32 output is the default.
Tensor rms_norm(const Tensor& input, const Tensor& weight, double eps, double offset,
                ScalarType output_type = ScalarType::float32);
Tensor layer_norm(const Tensor& input, const Tensor& weight, const Tensor& bias, double epsilon);
Tensor gelu(const Tensor& input, bool approximate = false);
Tensor silu(const Tensor& input);
Tensor relu_squared(const Tensor& input);
// Stride one, same padding. One odd [H,W] filter per channel of the NCHW input.
Tensor depthwise_conv2d(const Tensor& input, const Tensor& weight);
Tensor axial_rope(const Tensor& input, const std::vector<std::int32_t>& positions, double theta);
Tensor segmented_attention(const Tensor& query, const Tensor& key, const Tensor& value,
                           const std::vector<std::int32_t>& lengths);
// Null or undefined weights pass their value through, including CPU values; other outputs use F32 or BF16.
std::array<Tensor, 3> qkv_norm(std::array<Tensor, 3> values, std::array<Tensor, 3> weights, double eps, double offset,
                               ScalarType output_type);
Tensor add(const Tensor& left, const Tensor& right);
Tensor multiply(const Tensor& left, const Tensor& right);
Tensor matmul(const Tensor& left, const Tensor& right);
Tensor transpose(const Tensor& input, std::int64_t first, std::int64_t second);
enum class ResidualMode { preserve, configured };
// configured applies the execution residual policy; preserve skips input conversion.
Tensor add_residual(const Tensor& residual, const Tensor& value, ResidualMode mode = ResidualMode::preserve);

// Residual and value are [batch,tokens,width]. Both results preserve that shape.
// Recurrent normalization retains its existing precision and accumulation policy.
std::array<Tensor, 2> residual_norm(const Tensor& residual, const Tensor& value, const Tensor& weight, double eps,
                                    double offset, bool bf16);
std::array<Tensor, 2> recurrent_norm(const Tensor& residual, const Tensor& value, const Tensor& weight, double eps,
                                     double offset);
Tensor residual_add(const Tensor& residual, const Tensor& value);
Tensor recurrent_add(const Tensor& residual, const Tensor& value);

struct ResidualNorms {
    Tensor residual, dense, router, experts;
};
// A declined fusion returns nullopt without computing or writing.
// Inputs are flattened to two dimensions, preserving the last; results have the flattened shape.
std::optional<ResidualNorms> residual_norms(const Tensor& residual, const Tensor& attention,
                                            const Tensor& attention_weight, const Tensor& dense_weight,
                                            const Tensor& router_weight, const Tensor& expert_weight, double eps);
Tensor merge_norms(const Tensor& dense, const Tensor& experts, const Tensor& residual, const Tensor& dense_weight,
                   const Tensor& expert_weight, const Tensor& output_weight, const Tensor& scale, double eps);

// Select a numerical device within the caller's execution resources; restore it without waiting.
class DeviceScope {
  public:
    explicit DeviceScope(Device device);
    ~DeviceScope();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// A CUDA target selects the measurement device; by default the current execution scope is used.
class ProfileRange {
  public:
    explicit ProfileRange(const char* name, std::optional<Device> device = {});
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
auto measure(const char* name, std::optional<Device> device, Fn&& operation) -> decltype(operation()) {
    ProfileRange range(name, device);
    auto result = operation();
    range.finish();
    return result;
}
template <class Fn> auto measure(const char* name, Fn&& operation) -> decltype(operation()) {
    return measure(name, std::nullopt, std::forward<Fn>(operation));
}
// Preserve dtype; a cap that is not positive returns the input handle.
Tensor softcap(const Tensor& input, double cap);
Tensor scale(const Tensor& input, double factor);
// Scalar division preserves shape and dtype.
Tensor divide(const Tensor& input, double divisor);
// Prepared weights determine supported host, CUDA and sharded projection/embedding paths.
Tensor embedding(const Tensor& ids, const ::tyloi::Tensor& weight, std::optional<ScalarType> dtype = {});
Tensor project(const Tensor& input, const ::tyloi::Tensor& weight);
// Select one weight bank per route; keep the route axis in the result.
Tensor project(const Tensor& input, const Tensor& weight, const Tensor& ids);
// Input [B,T,H,D], weight [H,O,D], result [B,T,H,O]; backend caches head routes.
Tensor head_project(const Tensor& input, const Tensor& weight);
// Input starts with [batch,tokens]; each group has output_a.size(1) values.
// Two projections preserve those axes and return output_b.size(0) channels.
Tensor low_rank(const Tensor& input, const Tensor& output_a, const Tensor& output_b, std::int64_t groups,
                bool groupwise, bool profile);
// linear uses dense weight dtype for dense projection and bias; otherwise it adds
// bias in the projection result dtype. It restores input dtype and makes contiguous.
// affine adds bias in the projection result dtype without restoring input dtype.
Tensor linear(const Tensor& input, const ::tyloi::Tensor& weight, const Tensor& bias = {});
Tensor affine(const Tensor& input, const ::tyloi::Tensor& weight, const Tensor& bias = {});
std::vector<Tensor> project_group(const Tensor& input, std::span<const Tensor> group);
struct ScaledProjection {
    Tensor values, row_exponents, column_exponents;
    explicit operator bool() const noexcept { return values.defined(); }
};
// Empty when the backend cannot share RMS-normalized projection input.
// A scaled prefix has flat FP16 values and exponents. Its plain slots are empty.
std::vector<Tensor> project_group_rms(const Tensor& input, const Tensor& norm, std::span<const Tensor> group,
                                      double eps, double offset, Tensor& normalized,
                                      std::span<ScaledProjection> scaled = {});
Tensor materialize(const ScaledProjection& product);
// Capability depends on prepared weights and the current execution policy.
bool grouped(std::span<const Tensor> weights);
// Ordered projections; combine the first prefix outputs into one. The backend
// may group compatible weights while retaining separate unsupported projections.
std::vector<Tensor> project_group(const Tensor& input, std::span<const Tensor> weights, std::size_t prefix);
// Gates are [B,T,valueHeads]; results are [B,valueHeads,T].
std::array<Tensor, 2> linear_gates(const Tensor& alpha, const Tensor& beta, const Tensor& dt_bias, const Tensor& a_log);
// Empty value selects combined QKV; empty bias selects no bias. Updates convolution backing.
std::array<Tensor, 3> linear_conv(Tensor& convolution, const Tensor& qkv_or_qk, const Tensor& value,
                                  const Tensor& weight, const Tensor& bias, std::int64_t nk, std::int64_t nv,
                                  std::int64_t dk, std::int64_t dv, double eps, bool replay = false);
Tensor linear_recur(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate, const Tensor& beta,
                    Tensor& recurrent, bool transposed, bool tiled);
struct LinearPrefill {
    std::array<Tensor, 3> qkv;
    std::array<Tensor, 2> gates;
};
std::optional<LinearPrefill> linear_prefill(Tensor& convolution, const Tensor& qkv, const ScaledProjection& scaled,
                                            const Tensor& alpha, const Tensor& beta, const Tensor& conv_weight,
                                            const Tensor& dt_bias, const Tensor& a_log, std::int64_t key_heads,
                                            std::int64_t value_heads, std::int64_t width, double eps);
std::optional<std::array<Tensor, 2>> linear_readout(const Tensor& attended, const Tensor& gate,
                                                    const ScaledProjection& scaled_gate, const Tensor& linear_norm,
                                                    const Tensor& out_weight, const Tensor& residual,
                                                    const Tensor& ffn_norm, double eps, double offset);
struct LinearDecode {
    Tensor output, updates, next_recurrent;
    // Backends may retain prepared gates instead of a recorded matrix update.
    Tensor gate, beta;
};
Tensor prepare_linear_decode_rows(std::span<const state::RecurrentView> rows, std::int64_t key_heads,
                                  std::int64_t value_heads, std::int64_t width, std::int64_t taps);
void prepare_linear_kernels(const Tensor& conv_weight, const Tensor& dt_bias, const Tensor& a_log, const Tensor& norm,
                            const Tensor& output, std::int64_t keys, std::int64_t values, std::int64_t width,
                            double eps, bool tiled);
// With projection deferred, output holds the normalized and gated [B,T,value_heads*width] rows.
std::optional<LinearDecode> linear_decode(const Tensor& qkv, const Tensor& gate, const Tensor& alpha,
                                          const Tensor& beta, Tensor& convolution, Tensor& recurrent,
                                          Tensor& decode_workspace, const Tensor& conv_weight, const Tensor& dt_bias,
                                          const Tensor& a_log, const Tensor& norm, const Tensor& out_weight,
                                          std::int64_t key_heads, std::int64_t value_heads, std::int64_t width,
                                          double eps, bool transposed, bool tiled, bool verify,
                                          const Tensor& addresses = {}, bool project_output = true);
void linear_replay(Tensor& convolution, Tensor& recurrent, const Tensor& qkv, const Tensor& updates,
                   std::int64_t retained_tokens, bool transposed);
bool linear_replay_prefix(Tensor& convolution, Tensor& recurrent, const Tensor& qk, const Tensor& value,
                          const Tensor& gate, const Tensor& beta, const Tensor& weight, const Tensor& bias,
                          std::int64_t keys, std::int64_t values, std::int64_t key_width, std::int64_t value_width,
                          double eps, std::int64_t retained, bool transposed, bool tiled);
Tensor silu_project(const Tensor& input, const Tensor& gate, const Tensor& weight);
std::optional<std::vector<Tensor>> linear_shared(const Tensor& input, std::span<const Tensor> qkv, const Tensor& z,
                                                 std::span<const Tensor> ab);
// Computes project(input * sigmoid(gate)).
Tensor sigmoid_project(const Tensor& input, const Tensor& gate, const ::tyloi::Tensor& weight);
// Copy, cast, views and allocation support CPU as well as CUDA, subject to dtype support.
// Numeric reductions, elementwise ops and in-place writers require CUDA unless stated.
Tensor mean(const Tensor& input, std::int64_t dim, bool keepdim = false);
// [B,T,G*H] -> [B,T,H], accumulating independent groups in float32.
Tensor mean_groups(const Tensor& input, std::int64_t groups, ScalarType output_type = kFloat32);
Tensor amax(const Tensor& input, std::int64_t dim, bool keepdim = false);
Tensor argmax(const Tensor& input, std::int64_t dim, bool keepdim = false);
Tensor all(const Tensor& input, std::int64_t dim, bool keepdim = false);
Tensor any(const Tensor& input, std::int64_t dim, bool keepdim = false);
Tensor abs(const Tensor& input);
Tensor square(const Tensor& input);
Tensor exp(const Tensor& input);
Tensor sqrt(const Tensor& input);
Tensor logical_not(const Tensor& input);
Tensor clamp(const Tensor& input, double minimum, double maximum);
Tensor clamp_min(const Tensor& input, double minimum);
Tensor clamp_max(const Tensor& input, double maximum);
Tensor remainder(const Tensor& input, double divisor);
Tensor eq(const Tensor& left, const Tensor& right);
Tensor eq(const Tensor& input, double other);
Tensor ne(const Tensor& left, const Tensor& right);
Tensor ne(const Tensor& input, double other);
bool equal(const Tensor& left, const Tensor& right);
Tensor masked_select(const Tensor& input, const Tensor& mask);
Tensor gather(const Tensor& input, std::int64_t dim, const Tensor& indices);
Tensor repeat(const Tensor& input, std::span<const std::int64_t> repeats);
inline Tensor repeat(const Tensor& input, std::initializer_list<std::int64_t> repeats) {
    return repeat(input, std::span<const std::int64_t>(repeats.begin(), repeats.size()));
}
Tensor repeat_interleave(const Tensor& input, std::int64_t repeats, std::int64_t dim);
Tensor tril(const Tensor& input, std::int64_t diagonal = 0);
Tensor masked_fill(const Tensor& input, const Tensor& mask, double value);
// Fill supports CPU and CUDA; CUDA requires an execution scope.
// Memory initialization uses current device resources without executor scratch.
// Metal currently supports zero fill on contiguous storage.
void fill(Tensor& input, double value);
void masked_fill_inplace(Tensor& input, const Tensor& mask, double value);
void scatter_add(Tensor& input, std::int64_t dim, const Tensor& indices, const Tensor& source);
void scatter(Tensor& input, std::int64_t dim, const Tensor& indices, const Tensor& source);
void index_fill(Tensor& input, std::int64_t dim, const Tensor& indices, double value);
// Copies typed values into owned storage on target.
Tensor tensor(std::span<const float> values, Device target);
Tensor tensor(std::span<const std::int32_t> values, Device target);
Tensor tensor(std::span<const std::int64_t> values, Device target);
Tensor tensor(std::span<const std::uint8_t> values, Device target);
// The caller keeps external data alive until its last consumer completes.
Tensor from_blob(void* data, std::span<const std::int64_t> shape, const TensorOptions& options);
inline Tensor from_blob(void* data, std::initializer_list<std::int64_t> shape, const TensorOptions& options) {
    return from_blob(data, std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}
Tensor copy(const Tensor& input, Device target);
// Writes destination's existing backing; source and destination may use different devices.
// Metal accepts matching contiguous Metal tensors or a CPU source copied into owned staging.
// Partial overlap and Metal-to-CPU writes are rejected; use copy for a completed host result.
void copy_into(Tensor destination, const Tensor& source);
Tensor cast(const Tensor& input, ScalarType type);
// Targeted cast uses native tensor conversion; CUDA copy uses execution collectives.
Tensor cast(const Tensor& input, ScalarType type, Device target);
Tensor contiguous(const Tensor& input);
Tensor clone(const Tensor& input);
Tensor reshape(const Tensor& input, std::span<const std::int64_t> shape);
inline Tensor reshape(const Tensor& input, std::initializer_list<std::int64_t> shape) {
    return ops::reshape(input, std::span<const std::int64_t>(shape.begin(), shape.size()));
}
Tensor expand(const Tensor& input, std::span<const std::int64_t> shape);
inline Tensor expand(const Tensor& input, std::initializer_list<std::int64_t> shape) {
    return ops::expand(input, std::span<const std::int64_t>(shape.begin(), shape.size()));
}
// Concatenation converts inputs to the first tensor's scalar type.
Tensor cat(std::span<const Tensor> inputs, std::int64_t dim);
// Allocation uses current device resources; it does not require executor scratch or wait.
Tensor zeros(std::span<const std::int64_t> shape, const TensorOptions& options);
inline Tensor zeros(std::initializer_list<std::int64_t> shape, const TensorOptions& options) {
    return zeros(std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}
Tensor empty(std::span<const std::int64_t> shape, const TensorOptions& options);
inline Tensor empty(std::initializer_list<std::int64_t> shape, const TensorOptions& options) {
    return empty(std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}
Tensor sample_greedy(const Tensor& logits);
std::size_t sample_workspace_bytes(Device device, std::int64_t vocabulary, std::int64_t top_k, bool greedy,
                                   bool constrained);
// Synchronous owned host reads.
std::vector<float> read_floats(const Tensor& input);
std::vector<std::int64_t> read_integers(const Tensor& input);
std::int64_t compact_topk_limit(Device device) noexcept;
// [rows,vocab]; returns flattened [rows,count] values and IDs.
// force_compact selects the CUDA compact kernel for verification regardless of the environment.
std::pair<std::vector<float>, std::vector<std::int64_t>> read_topk(const Tensor& logits, std::int64_t count,
                                                                   bool force_compact = false);
// I64 [rows,stride>=count] packets: F32 bits in the high 32 bits, token ID in the low 32.
std::pair<std::vector<float>, std::vector<std::int64_t>> unpack_topk(const Tensor& packets, std::int64_t count);
void decode_commit(const Tensor& next, Tensor& generated, Tensor& step, Tensor& input, Tensor& position,
                   Tensor& length);
Tensor sample_stochastic(const Tensor& logits, const Tensor& random, double temperature, std::int64_t top_k,
                         double top_p);
void add_token_counts(Tensor& counts, const Tensor& ids);
void apply_penalties(Tensor& logits, const Tensor& counts, double presence, double frequency, double repetition);
Tensor constrain(const Tensor& logits, const MfqTokenConstraintPtr& constraint);
std::int64_t item(const Tensor& value);
Tensor select(const Tensor& input, std::int64_t dim, std::int64_t index);
Tensor unsqueeze(const Tensor& input, std::int64_t dim);
Tensor slice(const Tensor& input, std::int64_t dim, std::int64_t start, std::int64_t end, std::int64_t step = 1);
// Updates the selected region; the backend may reuse or replace destination backing.
Tensor update_slice(const Tensor& destination, const Tensor& source, std::int64_t dim, std::int64_t start);
// Index selection and updates dispatch to CUDA or Metal; indices share the input device.
Tensor index_select(const Tensor& input, std::int64_t dim, const Tensor& indices);
Tensor sum(const Tensor& input, std::int64_t dim, bool keepdim = false);
// Modifies backing storage; Metal requires a contiguous destination.
void index_copy(Tensor& input, std::int64_t dim, const Tensor& indices, const Tensor& source);
std::vector<Tensor> chunk(const Tensor& input, std::int64_t count, std::int64_t dim);
// Position tensors are I64.
Tensor arange(std::int64_t first, std::int64_t last, Device device);
Tensor full(std::span<const std::int64_t> shape, std::int64_t value, Device device);
Tensor add(const Tensor& input, std::int64_t offset);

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
using ExpertGateUp = DenseTensor (*)(const Tensor& gate, const Tensor& up, const Tensor& down,
                                     const DenseTensor& gate_addresses, const DenseTensor& up_addresses,
                                     const weights::ExpertRows&, const DenseTensor& gate_input,
                                     const DenseTensor& up_input);

using ExpertDown = bool (*)(const Tensor& weight, const DenseTensor& addresses, const weights::ExpertRows& rows,
                            const DenseTensor& input, DenseTensor& output, bool preserve_missing);

// Optional numeric override for immutable, backend-prepared expert view tables.
// It borrows Core-owned buffers; false retains the ordinary kernels.
using ExpertFixed = bool (*)(const DenseTensor& gate, const DenseTensor& up, const DenseTensor& down,
                             const DenseTensor& ids, const void* input, const float* weights, DenseTensor& hidden,
                             DenseTensor& output, int input_width, int hidden_width, int output_width, int experts,
                             float limit, std::uintptr_t stream);

// Optional arithmetic for an immutable CPU/device pair of indexed job arrays.
// Core owns job construction, residency, input/output buffers and stream life.
using ExpertIndexedDown = bool (*)(const void* host_jobs, const void* device_jobs, std::size_t job_size,
                                   const DenseTensor& input, DenseTensor& output, std::size_t count, std::int64_t rows,
                                   std::uintptr_t stream);

using ExpertIndexedShort = bool (*)(const void* host_jobs, const void* device_jobs, std::size_t job_size,
                                    const DenseTensor& input, DenseTensor& output, std::size_t count, std::int64_t rows,
                                    int tile, bool pair, float limit, std::uintptr_t stream);

using SharedExpertScale = DenseTensor (*)(const DenseTensor& input, const DenseTensor& weight,
                                          const DenseTensor& output);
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
    Tensor values;
    bool reduced = false;
};
struct SelectedExperts {
    Tensor ids, weights;
};
SelectedExperts topk(const Tensor& logits, std::int64_t count, const MoeRouting& routing, const Tensor& bias = {});
// Select the table's expert IDs for each token and compute sqrt-softplus route weights.
SelectedExperts hash_route(const Tensor& logits, const Tensor& table, const Tensor& token_ids, double scale);
// Scale the selected weights in place.
void expert_scale(Tensor& weights, const Tensor& ids, const Tensor& scales);
Tensor weighted_reduce(const Tensor& pairs, const Tensor& weights);
// Input is CUDA F16 [rows,in], ids are CUDA I32 [rows,routes], and banks are
// [experts,2*hidden,in] and [experts,out,hidden]. Pairs are [rows,routes,out].
// Traced intermediates are F32 snapshots taken before subsequent projections.
struct RoutedGeglu {
    Tensor pairs, gate_up, hidden;
};
RoutedGeglu routed_geglu(const Tensor& input, const Tensor& ids, const Tensor& gate_up, const Tensor& down, bool trace);

} // namespace tyloi::ops
