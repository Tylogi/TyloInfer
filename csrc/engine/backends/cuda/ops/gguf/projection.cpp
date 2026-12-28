#include "../../kernels/projection/gguf/window.h"
#include "projection.h"
#include "prefill_fusion.h"
#include "rotation.h"
#include "row_correction.h"
#include "engine/error.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/route_plan_staging.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/ops/projection/prefill.h"
#include "engine/backends/cuda/ops/projection/input_scope.h"
#include "engine/backends/cuda/ops/projection/quant_linear.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/generation/prefill/budget.h"
#include "../../kernels/projection/gguf/linear.h"
#include "../../kernels/projection/gguf/head_gate.h"
#include "../../kernels/projection/gguf/input.h"
#include "../../kernels/projection/gguf/residual/m1_residual.h"
#include "../../kernels/projection/gguf/compact/compact.h"
#include "../../kernels/projection/gguf/mmq/mmq.h"
#include "../../kernels/projection/gguf/quad/storage.h"
#include "../../kernels/projection/gguf/quad/matvec.h"
#include "../../kernels/projection/gguf/quad/small_m.h"
#include "../../kernels/projection/gguf/quad/decode.h"
#include "dense_schedule.h"
#include "engine/tensor/encoding/ggml/decode.h"
#include "engine/tensor/encoding/ggml/quant.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/backends/cuda/executor/routed_prefill.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/routed_groups.h"

#include <stdexcept>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <cstdlib>
#include <atomic>
#include <cstdio>

#include <mutex>
#include <numeric>

namespace tyloi::cuda::gguf {

static bool floating_codebook(const GgmlQuantizedTensor& w) {
    return w.type >= GGML_TYPE_TQ2_T && w.type <= GGML_TYPE_TQK4;
}

bool original_input(const GgmlQuantizedTensor& w) {
    return bool(w.correction) || bool(w.rotation) || floating_codebook(w);
}

static bool quad_ready(const GgmlQuantizedTensor& w) {
    return w.quad_storage_rows && w.quad_row_begin % 4 == 0 && w.out % 4 == 0 &&
           w.quad_row_begin + w.out <= w.quad_storage_rows / 4 * 4;
}

static bool tiled_quad_window(const GgmlQuantizedTensor& weight, std::int64_t tokens) {
    return tokens > quad_small_m_limit && tokens <= 32 && quad_ready(weight) &&
           supports_quad_small_m(weight.type, quad_small_m_limit);
}

static DenseTensor dequantize_stored(const GgmlQuantizedTensor&);
static DenseTensor embedding_base(const GgmlQuantizedTensor&, DenseTensor);
static DenseTensor project_m1(const GgmlQuantizedTensor&, const DenseTensor&, ScalarType);
static DenseTensor project_base(const GgmlQuantizedTensor&, DenseTensor, bool);
static DenseTensor project_base(const GgmlQuantizedTensor&, DenseTensor, bool, const DenseTensor&);
static DenseTensor project_prepared(const ProjectionInput&, const GgmlQuantizedTensor&);

namespace {
// Only row exponents are retained. Weak ownership prevents either model
// retention or reuse after an allocator gives another weight the same address.
struct PrefillRowScale {
    std::weak_ptr<void> owner;
    const void* data;
    ggml_type type;
    int device;
    std::int64_t rows, columns, quad_rows, quad_begin;
    ::tyloi::DenseTensor exponents;
    tyloi::cuda::Event ready;
};
::tyloi::DenseTensor prefill_cached_exponents(const GgmlQuantizedTensor& w) {
    static std::mutex mutex;
    static std::vector<std::unique_ptr<PrefillRowScale>> cache;
    const auto owner = w.packed.weak_storage_owner();
    const auto stream = mfq_get_current_cuda_stream(w.packed.get_device());
    std::lock_guard lock(mutex);
    for (auto i = cache.begin(); i != cache.end();) {
        if ((*i)->owner.expired()) {
            i = cache.erase(i);
            continue;
        }
        auto& entry = **i;
        ++i;
        if (!entry.owner.owner_before(owner) && !owner.owner_before(entry.owner) && entry.data == w.packed.data_ptr() &&
            entry.type == w.type && entry.rows == w.out && entry.columns == w.neuron_len &&
            entry.quad_rows == w.quad_storage_rows && entry.quad_begin == w.quad_row_begin) {
            TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), entry.ready.get(), 0));
            mfq_cuda_record_stream(entry.exponents, stream);
            return entry.exponents;
        }
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        return {};
    auto entry = std::make_unique<PrefillRowScale>();
    entry->owner = owner;
    entry->data = w.packed.data_ptr();
    entry->type = w.type;
    entry->device = w.packed.get_device();
    entry->rows = w.out;
    entry->columns = w.neuron_len;
    entry->quad_rows = w.quad_storage_rows;
    entry->quad_begin = w.quad_row_begin;
    {
        const ResidentAllocationScope resident;
        entry->exponents = ::tyloi::cuda::empty({w.out}, w.packed.options().dtype(::tyloi::kInt32));
    }
    mfq_cuda_record_stream(entry->exponents, stream);
    if (w.quad_storage_rows) {
        const auto rows = tyloi::cuda::prefill_weight_rows(w.out, w.row_bytes, 128, w.packed.get_device(), false);
        auto image = ::tyloi::cuda::empty({std::int64_t(rows * w.row_bytes)}, w.packed.options());
        mfq_cuda_record_stream(image, stream);
        mfq_cuda_record_stream(w.packed, stream);
        for (std::int64_t begin = 0; begin < w.out; begin += rows) {
            const auto count = std::min(rows, w.out - begin);
            tyloi::cuda::gguf::unpack_quad_storage(w.type, w.packed.data_ptr(), w.quad_storage_rows, w.neuron_len,
                                                   w.quad_row_begin + begin, count, nullptr, count, image.data_ptr(),
                                                   w.row_bytes, stream.stream());
            tyloi::cuda::gguf::prefill_row_exponents(w.type, image.data_ptr(), w.row_bytes, count, w.neuron_len,
                                                     entry->exponents.data_ptr<std::int32_t>() + begin,
                                                     stream.stream());
        }
    } else {
        mfq_cuda_record_stream(w.packed, stream);
        tyloi::cuda::gguf::prefill_row_exponents(w.type, w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                                 entry->exponents.data_ptr<std::int32_t>(), stream.stream());
    }
    entry->ready.record(stream.stream());
    auto result = entry->exponents;
    cache.push_back(std::move(entry));
    return result;
}
} // namespace

namespace {
const char scaled_input_layout{}, mmq_input_layout{}, indexed_input_layout{}, indexed_float_layout{};
thread_local GgufMmqPreparationScope::Function customized_mmq_preparation = nullptr;
thread_local bool customized_mmq_direct_weights = false;
bool compatible_mmq_input(std::int64_t first, std::int64_t second) {
    return mmq::same_activation_layout(static_cast<int>(first), static_cast<int>(second));
}
} // namespace
GgufMmqPreparationScope::GgufMmqPreparationScope(Function function, bool direct_weights)
    : previous_(customized_mmq_preparation), previous_direct_(customized_mmq_direct_weights) {
    customized_mmq_preparation = function;
    customized_mmq_direct_weights = direct_weights;
}
GgufMmqPreparationScope::~GgufMmqPreparationScope() {
    customized_mmq_preparation = previous_;
    customized_mmq_direct_weights = previous_direct_;
}
GgufPrefillInputScope::GgufPrefillInputScope() = default;
std::unique_ptr<GgufPrefillInputScope> GgufPrefillInputScope::prepare_gdn(const DenseTensor& attended,
                                                                          const DenseTensor& gate,
                                                                          const DenseTensor& weight, double eps,
                                                                          bool silu, DenseTensor& normalized) {
    normalized = {};
    const auto* setting = tyloi::cuda::prefill_tensorcore_setting();
    if (!attended.defined() || !attended.is_cuda() || !attended.is_contiguous() || attended.scalar_type() != kFloat32 ||
        attended.dim() != 4 || attended.size(0) != 1 || attended.size(1) != 32 || attended.size(3) != 128 ||
        !std::isfinite(eps) || eps <= 0 || (setting && setting[0] != '1' && setting[0] != 'a'))
        return {};
    const auto tokens = attended.size(2);
    if (tokens < 512 || tokens > 8192 || !gate.defined() || gate.device() != attended.device() ||
        gate.scalar_type() != kFloat32 || gate.dim() != 3 || gate.size(0) != 1 || gate.size(1) != tokens ||
        gate.size(2) != 4096 || gate.stride(2) != 1 || gate.stride(1) < 4096 || !weight.defined() ||
        weight.device() != attended.device() || weight.scalar_type() != kFloat32 || weight.dim() != 1 ||
        weight.numel() != 128 || !weight.is_contiguous())
        return {};
    const MfqCudaGuard guard(attended.get_device());
    if (!grouped_f16_available(attended.get_device()))
        return {};
    try {
        auto result = std::unique_ptr<GgufPrefillInputScope>(new GgufPrefillInputScope);
        auto out = cuda::empty({1, tokens, 4096}, attended.options());
        auto half = cuda::empty({tokens, 4096}, attended.options().dtype(kFloat16));
        auto exponents = cuda::empty({tokens}, attended.options().dtype(kInt32));
        result->scope_ = std::make_unique<ProjectionInputScope>(out, true);
        const auto stream = mfq_get_current_cuda_stream(attended.get_device());
        for (const auto& tensor : {attended, gate, weight, out, half, exponents})
            mfq_cuda_record_stream(tensor, stream);
        pack_gdn_prefill(attended.data_ptr<float>(), gate.data_ptr<float>(), weight.data_ptr<float>(), tokens,
                         gate.stride(1), eps, silu, out.data_ptr<float>(), half.data_ptr(),
                         exponents.data_ptr<int32_t>(), stream.stream());
        ProjectionInputScope::publish(out, {&scaled_input_layout}, {std::move(half), std::move(exponents)});
        normalized = std::move(out);
        return result;
    } catch (const ResourceExhausted&) {
        return {};
    }
}
std::unique_ptr<GgufPrefillInputScope> GgufPrefillInputScope::prepare_hc(const DenseTensor& input,
                                                                         const DenseTensor& weight, double eps,
                                                                         DenseTensor& normalized, DenseTensor& updated,
                                                                         const DenseTensor& branch,
                                                                         const DenseTensor& injection) {
    normalized = {};
    updated = {};
    const auto* setting = tyloi::cuda::prefill_tensorcore_setting();
    if (!input.is_cuda() || !input.is_contiguous() || input.dim() < 1 || input.size(-1) != 8192 ||
        input.scalar_type() != kFloat32 || !std::isfinite(eps) || eps <= 0 ||
        (setting && setting[0] != '1' && setting[0] != 'a'))
        return {};
    const auto rows = input.numel() / 8192;
    if (rows < 512 || rows > 8192 || !weight.defined() || weight.dim() != 1 || !weight.is_contiguous() ||
        weight.numel() != 8192 || weight.device() != input.device() || weight.scalar_type() != kFloat32)
        return {};
    if (branch.defined() != injection.defined())
        return {};
    if (branch.defined()) {
        auto shape = input.sizes().vec();
        shape.back() = 2048;
        if (branch.sizes().vec() != shape)
            return {};
        shape.back() = 4;
        if (injection.sizes().vec() != shape)
            return {};
    }
    if (branch.defined())
        for (const auto* tensor : {&branch, &injection})
            if (tensor->device() != input.device() || tensor->scalar_type() != kFloat32 || !tensor->is_contiguous() ||
                tensor->numel() != rows * (tensor == &branch ? 2048 : 4))
                return {};
    const MfqCudaGuard guard(input.get_device());
    if (!grouped_f16_available(input.get_device()))
        return {};
    try {
        auto result = std::unique_ptr<GgufPrefillInputScope>(new GgufPrefillInputScope);
        auto out = cuda::empty_like(input);
        auto sum = branch.defined() ? cuda::empty_like(input) : input;
        auto half = cuda::empty(input.sizes(), input.options().dtype(kFloat16));
        auto exponents = cuda::empty({rows}, input.options().dtype(kInt32));
        result->scope_ = std::make_unique<ProjectionInputScope>(out, true);
        const auto stream = mfq_get_current_cuda_stream(input.get_device());
        for (const auto& tensor : {input, branch, injection, weight, out, sum, half, exponents})
            if (tensor.defined())
                mfq_cuda_record_stream(tensor, stream);
        pack_hc_prefill(input.data_ptr<float>(), branch.defined() ? branch.data_ptr<float>() : nullptr,
                        injection.defined() ? injection.data_ptr<float>() : nullptr, weight.data_ptr<float>(), rows,
                        float(eps), branch.defined() ? sum.data_ptr<float>() : nullptr, out.data_ptr<float>(),
                        half.data_ptr(), exponents.data_ptr<int32_t>(), stream.stream());
        ProjectionInputScope::publish(out, {&scaled_input_layout}, {std::move(half), std::move(exponents)});
        normalized = std::move(out);
        updated = std::move(sum);
        return result;
    } catch (const ResourceExhausted&) {
        return {};
    }
}
std::unique_ptr<GgufPrefillInputScope> GgufPrefillInputScope::prepare_rms(const ::tyloi::DenseTensor& input,
                                                                          const ::tyloi::DenseTensor& weight,
                                                                          double eps, double offset,
                                                                          ::tyloi::DenseTensor& normalized) {
    normalized = {};
    const auto* setting = tyloi::cuda::prefill_tensorcore_setting();
    if (!input.is_cuda() || !input.is_contiguous() || input.dim() < 1 || input.size(-1) < 1 ||
        input.numel() / input.size(-1) < 512 ||
        (input.scalar_type() != ::tyloi::kFloat32 && input.scalar_type() != ::tyloi::kFloat16 &&
         input.scalar_type() != ::tyloi::kBFloat16) ||
        weight.device() != input.device() || weight.scalar_type() != ::tyloi::kFloat32 || !weight.is_contiguous() ||
        weight.numel() != input.size(-1) || !std::isfinite(eps) || eps <= 0 || !std::isfinite(offset) ||
        (setting && setting[0] != '1' && setting[0] != 'a'))
        return {};
    const MfqCudaGuard guard(input.get_device());
    const auto rows = input.numel() / input.size(-1), width = input.size(-1);
    if (!tyloi::cuda::gguf::grouped_f16_available(input.get_device()) ||
        !tyloi::cuda::gguf::rms_prefill_available(rows, width, input.get_device()))
        return {};
    auto scope = std::unique_ptr<GgufPrefillInputScope>(new GgufPrefillInputScope);
    normalized = ::tyloi::cuda::empty(input.sizes(), input.options().dtype(::tyloi::kFloat32));
    scope->scope_ = std::make_unique<ProjectionInputScope>(normalized, true);
    auto half = ::tyloi::cuda::empty(input.sizes(), input.options().dtype(::tyloi::kFloat16));
    auto exponents = ::tyloi::cuda::empty({rows}, input.options().dtype(::tyloi::kInt32));
    const auto stream = mfq_get_current_cuda_stream(input.get_device());
    for (const auto& tensor : {input, weight, normalized, half, exponents})
        mfq_cuda_record_stream(tensor, stream);
    const auto type = input.scalar_type() == ::tyloi::kFloat32   ? GGML_TYPE_F32
                      : input.scalar_type() == ::tyloi::kFloat16 ? GGML_TYPE_F16
                                                                 : GGML_TYPE_BF16;
    tyloi::cuda::gguf::pack_rms_prefill(input.data_ptr(), type, weight.data_ptr<float>(), rows, width, float(eps),
                                        float(offset), normalized.data_ptr<float>(), half.data_ptr(),
                                        exponents.data_ptr<int32_t>(), stream.stream());
    ProjectionInputScope::publish(normalized, {&scaled_input_layout}, {std::move(half), std::move(exponents)});
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
        static std::atomic<bool> reported{};
        if (!reported.exchange(true))
            std::fprintf(
                stderr,
                "native_gguf_prefill_rms_input actual_match=1 M=%lld K=%lld normalized_fp32=1 reuse_scaled_fp16=1\n",
                static_cast<long long>(rows), static_cast<long long>(width));
    }
    return scope;
}
GgufPrefillInputScope::GgufPrefillInputScope(const ::tyloi::DenseTensor& input) {
    if (!input.is_cuda() || !input.is_contiguous() || input.dim() < 1 || input.size(-1) < 1 ||
        (input.scalar_type() != kFloat32 && input.scalar_type() != kFloat16))
        return;
    const auto rows = input.numel() / input.size(-1);
    if (rows > 32)
        scope_ = std::make_unique<ProjectionInputScope>(input, true);
}
GgufPrefillInputScope::~GgufPrefillInputScope() = default;
bool GgufPrefillInputScope::lookup(const ::tyloi::DenseTensor& input, ::tyloi::DenseTensor& half,
                                   ::tyloi::DenseTensor& exponents) {
    if (!ProjectionInputScope::accepts(input))
        return false;
    const MfqCudaGuard guard(input.get_device());
    auto packet = ProjectionInputScope::find(input, {&scaled_input_layout});
    if (packet.empty()) {
        const auto rows = input.numel() / input.size(-1);
        const auto* setting = tyloi::cuda::prefill_tensorcore_setting();
        if (input.scalar_type() != kFloat32 || rows < 512 || (setting && setting[0] != '1' && setting[0] != 'a') ||
            !grouped_f16_available(input.get_device()))
            return false;
        try {
            half = cuda::empty(input.sizes(), input.options().dtype(kFloat16));
            exponents = cuda::empty({rows}, input.options().dtype(kInt32));
        } catch (const ResourceExhausted&) {
            half = {};
            exponents = {};
            return false;
        }
        const auto stream = current_stream(input.get_device());
        pack_scaled_f16_unit(input.data_ptr<float>(), half.data_ptr(), exponents.data_ptr<std::int32_t>(), rows,
                             input.size(-1), stream.stream());
        packet = ProjectionInputScope::publish(input, {&scaled_input_layout}, {half, exponents});
    }
    half = packet[0];
    exponents = packet[1];
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
        static std::atomic<bool> reported{};
        if (!reported.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "native_gguf_prefill_shared_input actual_match=1 M=%lld K=%lld reuse_scaled_fp16=1\n",
                         static_cast<long long>(input.numel() / input.size(-1)),
                         static_cast<long long>(input.size(-1)));
    }
    return true;
}

GgufPrefillInputScope::MmqInput GgufPrefillInputScope::prepare_mmq(const DenseTensor& input, int type) {
    const MfqCudaGuard guard(input.get_device());
    const auto stream = mfq_get_current_cuda_stream(input.get_device());
    const auto width = input.size(-1);
    const auto rows = input.numel() / width;
    const ProjectionInputScope::Key key{&mmq_input_layout, type, {}, nullptr, compatible_mmq_input};
    if (auto packet = ProjectionInputScope::find(input, key); !packet.empty()) {
        if (tyloi::cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
            static std::array<std::atomic<bool>, 2> reported{};
            if (!reported[rows >= 512].exchange(true))
                std::fprintf(stderr, "native_gguf_mmq_shared_input actual_match=1 rows=%lld columns=%lld\n",
                             static_cast<long long>(rows), static_cast<long long>(width));
        }
        return {packet[0], packet[1]};
    }
    MmqInput result;
    result.activation = cuda::empty({std::int64_t(mmq::activation_bytes(rows, width))}, input.options().dtype(kUInt8));
    mfq_cuda_record_stream(input, stream);
    mfq_cuda_record_stream(result.activation, stream);
    if (input.scalar_type() == kFloat16 && input.is_contiguous() && width % 4 == 0 &&
        reinterpret_cast<std::uintptr_t>(input.data_ptr()) % 8 == 0) {
        mmq::quantize_f16(input.data_ptr(), result.activation.data_ptr(), type, width, rows, stream.stream());
        if (tyloi::cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
            static std::array<std::atomic<bool>, 2> reported{};
            if (!reported[rows >= 512].exchange(true))
                std::fprintf(stderr, "native_gguf_mmq_f16_input actual_match=1 rows=%lld columns=%lld\n",
                             static_cast<long long>(rows), static_cast<long long>(width));
        }
    } else {
        auto fp32 = input.to(kFloat32).contiguous();
        mfq_cuda_record_stream(fp32, stream);
        bool prepared = false;
        if (input.scalar_type() == kFloat32) {
            if (customized_mmq_preparation) {
                result.exponents = cuda::empty({rows}, input.options().dtype(kInt32));
                mfq_cuda_record_stream(result.exponents, stream);
                prepared = customized_mmq_preparation(fp32.data_ptr<float>(), result.activation.data_ptr(),
                                                      result.exponents.data_ptr<std::int32_t>(),
                                                      mmq::activation_layout(type), rows, width, stream.stream());
            }
            if (!prepared) {
                auto scaled = cuda::empty_like(fp32);
                if (!result.exponents.defined()) {
                    result.exponents = cuda::empty({rows}, input.options().dtype(kInt32));
                    mfq_cuda_record_stream(result.exponents, stream);
                }
                pack_scaled_f32(fp32.data_ptr<float>(), scaled.data_ptr<float>(),
                                result.exponents.data_ptr<std::int32_t>(), rows, width, stream.stream());
                fp32 = std::move(scaled);
            }
        }
        if (!prepared)
            mmq::quantize(fp32.data_ptr<float>(), nullptr, result.activation.data_ptr(), type, width, rows,
                          stream.stream());
    }
    ProjectionInputScope::publish(input, key, {result.activation, result.exponents});
    return result;
}
GgufPrefillProduct gguf_prefill_product(const GgmlQuantizedTensor& w, const DenseTensor& input,
                                        const DenseTensor& input_exponents) {
    const auto* setting = prefill_tensorcore_setting();
    const bool prepared = input_exponents.defined();
    if ((setting && setting[0] != '1' && setting[0] != 'a') || original_input(w) || !w.packed.is_cuda() ||
        !input.is_cuda() || input.device() != w.packed.device() ||
        input.scalar_type() != (prepared ? kFloat16 : kFloat32) || !input.is_contiguous() || input.dim() < 1 ||
        w.neuron_len <= 0 || input.size(-1) != w.neuron_len || input.numel() / w.neuron_len < 512)
        return {};
    const auto tokens = input.numel() / w.neuron_len;
    if (prepared && (input_exponents.device() != input.device() || input_exponents.scalar_type() != kInt32 ||
                     !input_exponents.is_contiguous() || input_exponents.numel() != tokens))
        return {};
    const MfqCudaGuard guard(w.packed.get_device());
    if (!grouped_f16_available(w.packed.get_device()) ||
        prefill_weight_rows(w.out, uint64_t(w.neuron_len) * 2 + uint64_t(tokens) * 2, 32, w.packed.get_device()) <
            w.out)
        return {};
    auto columns = prefill_cached_exponents(w);
    if (!columns.defined())
        return {};
    DenseTensor packed, rows;
    const auto stream = mfq_get_current_cuda_stream(w.packed.get_device());
    if (prepared) {
        packed = input;
        rows = input_exponents;
    } else if (!GgufPrefillInputScope::lookup(input, packed, rows)) {
        packed = cuda::empty({tokens, w.neuron_len}, input.options().dtype(kFloat16));
        rows = cuda::empty({tokens}, input.options().dtype(kInt32));
        mfq_cuda_record_stream(input, stream);
        pack_scaled_f16_unit(input.data_ptr<float>(), packed.data_ptr(), rows.data_ptr<int32_t>(), tokens, w.neuron_len,
                             stream.stream());
    }
    auto image = ::tyloi::cuda::empty({w.out, w.neuron_len}, input.options().dtype(::tyloi::kFloat16));
    auto product = ::tyloi::cuda::empty({tokens, w.out}, input.options().dtype(::tyloi::kFloat16));
    for (const auto& tensor : {w.packed, packed, rows, columns, image, product})
        mfq_cuda_record_stream(tensor, stream);
    if (w.quad_storage_rows)
        tyloi::cuda::gguf::decode_quad_rows_scaled(w.type, w.packed.data_ptr(), w.quad_storage_rows, w.neuron_len,
                                                   w.quad_row_begin, w.out, columns.data_ptr<int32_t>(),
                                                   image.data_ptr(), stream.stream());
    else
        tyloi::cuda::gguf::dequantize_rows_scaled(w.type, w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                                  columns.data_ptr<int32_t>(), image.data_ptr(), stream.stream());
    auto& blas = tyloi::cuda::default_context(w.packed.get_device())->blas(stream.stream());
    tyloi::cuda::gguf::prefill_gemm_f16_accum(packed.data_ptr(), image.data_ptr(), nullptr, product.data_ptr(), true,
                                              nullptr, nullptr, tokens, w.out, w.neuron_len, w.out, blas.get(),
                                              stream.stream());
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
        static std::atomic<bool> reported{};
        if (!reported.exchange(true))
            std::fprintf(
                stderr,
                "native_gguf_prefill_scaled_product actual_match=1 M=%lld N=%lld K=%lld restore_at_consumer=1\n",
                static_cast<long long>(tokens), static_cast<long long>(w.out), static_cast<long long>(w.neuron_len));
    }
    return {product, rows, columns};
}

std::array<DenseTensor, 2> pack_rms_gated_input(const DenseTensor& attended, const DenseTensor& gate,
                                                const DenseTensor& norm, double eps, bool silu,
                                                const GgufPrefillProduct& scaled_gate) {
    const auto* setting = prefill_tensorcore_setting();
    if ((setting && setting[0] != '1' && setting[0] != 'a') || !attended.is_cuda() || !attended.is_contiguous() ||
        attended.scalar_type() != kFloat32 || attended.dim() != 4 || !norm.defined() ||
        norm.device() != attended.device() || norm.scalar_type() != kFloat32 || !norm.is_contiguous() ||
        !std::isfinite(eps) || eps <= 0)
        return {};
    const auto batch = attended.size(0), heads = attended.size(1);
    const auto tokens = attended.size(2), width = attended.size(3);
    if (heads <= 0 || width <= 0)
        return {};
    const auto rows = batch * tokens, columns = heads * width;
    if (rows < 512 || norm.numel() != width)
        return {};
    const auto device = attended.get_device();
    const MfqCudaGuard guard(device);
    if (!grouped_f16_available(device) || !rms_gated_prefill_available(columns, device))
        return {};

    auto values = gate;
    if (scaled_gate.defined()) {
        if (scaled_gate.values.dim() != 2 || !scaled_gate.values.is_contiguous() ||
            scaled_gate.values.size(0) != rows || scaled_gate.values.size(1) != columns)
            return {};
        for (const auto* e : {&scaled_gate.row_exponents, &scaled_gate.column_exponents})
            if (!e->defined() || !e->is_contiguous() || e->device() != attended.device() || e->scalar_type() != kInt32)
                return {};
        if (scaled_gate.row_exponents.numel() != rows || scaled_gate.column_exponents.numel() != columns)
            return {};
        values = scaled_gate.values.reshape({batch, tokens, columns});
    }
    if (!values.defined() || values.device() != attended.device() ||
        values.scalar_type() != (scaled_gate.defined() ? kFloat16 : kFloat32) || values.dim() != 3 ||
        values.size(0) != batch || values.size(1) != tokens || values.size(2) != columns || values.stride(2) != 1 ||
        values.stride(1) < columns || values.stride(0) < tokens * values.stride(1))
        return {};

    auto packed = cuda::empty({rows, columns}, attended.options().dtype(kFloat16));
    auto exponents = cuda::empty({rows}, attended.options().dtype(kInt32));
    const auto stream = mfq_get_current_cuda_stream(device);
    for (const auto& tensor : {attended, values, norm, packed, exponents})
        mfq_cuda_record_stream(tensor, stream);
    if (scaled_gate.defined()) {
        mfq_cuda_record_stream(scaled_gate.row_exponents, stream);
        mfq_cuda_record_stream(scaled_gate.column_exponents, stream);
        pack_rms_scaled_gate_prefill(attended.data_ptr<float>(), values.data_ptr(), norm.data_ptr<float>(),
                                     scaled_gate.row_exponents.data_ptr<int32_t>(),
                                     scaled_gate.column_exponents.data_ptr<int32_t>(), batch, heads, tokens, width,
                                     values.stride(0), values.stride(1), float(eps), silu, packed.data_ptr(),
                                     exponents.data_ptr<int32_t>(), stream.stream());
    } else {
        pack_rms_gated_prefill(attended.data_ptr<float>(), values.data_ptr<float>(), norm.data_ptr<float>(), batch,
                               heads, tokens, width, values.stride(0), values.stride(1), float(eps), silu,
                               packed.data_ptr(), exponents.data_ptr<int32_t>(), stream.stream());
    }
    return {std::move(packed), std::move(exponents)};
}

GgufPrefillProduct gguf_rms_gated_product(const GgmlQuantizedTensor& weight, const DenseTensor& attended,
                                          const DenseTensor& gate, const DenseTensor& norm, double eps, bool silu) {
    auto [packed, exponents] = pack_rms_gated_input(attended, gate, norm, eps, silu);
    return packed.defined() ? gguf_prefill_product(weight, packed, exponents) : GgufPrefillProduct{};
}

GgufPrefillProduct gguf_rms_gated_product(const GgmlQuantizedTensor& weight, const DenseTensor& attended,
                                          const GgufPrefillProduct& gate, const DenseTensor& norm, double eps,
                                          bool silu) {
    auto [packed, exponents] = pack_rms_gated_input(attended, {}, norm, eps, silu, gate);
    return packed.defined() ? gguf_prefill_product(weight, packed, exponents) : GgufPrefillProduct{};
}

::tyloi::DenseTensor gguf_prefill_materialize(const GgufPrefillProduct& product) {
    if (!(product.defined() && product.values.is_cuda() && product.values.is_contiguous() &&
          product.values.dim() == 2 && product.values.scalar_type() == ::tyloi::kFloat16))
        throw std::runtime_error("scaled prefill materialization requires a contiguous FP16 product");
    const auto rows = product.values.size(0), columns = product.values.size(1);
    for (const auto* e : {&product.row_exponents, &product.column_exponents}) {
        if (!(e->defined() && e->is_contiguous() && e->device() == product.values.device() &&
              e->scalar_type() == ::tyloi::kInt32))
            throw std::runtime_error("scaled prefill materialization exponents disagree");
    }
    if (!(product.row_exponents.numel() == rows && product.column_exponents.numel() == columns))
        throw std::runtime_error("scaled prefill materialization exponent sizes disagree");
    const MfqCudaGuard guard(product.values.get_device());
    auto output = ::tyloi::cuda::empty({rows, columns}, product.values.options().dtype(::tyloi::kFloat32));
    const auto stream = mfq_get_current_cuda_stream(output.get_device());
    for (const auto& t : {product.values, product.row_exponents, product.column_exponents, output})
        mfq_cuda_record_stream(t, stream);
    tyloi::cuda::gguf::restore_scaled_f16(
        product.values.data_ptr(), output.data_ptr(), false, product.row_exponents.data_ptr<int32_t>(),
        product.column_exponents.data_ptr<int32_t>(), rows, columns, columns, stream.stream());
    return output;
}

std::vector<::tyloi::DenseTensor> gguf_prefill_acc_rms(const GgufPrefillProduct& product,
                                                       const ::tyloi::DenseTensor& residual,
                                                       const ::tyloi::DenseTensor& norm, double eps, double offset) {
    if (!(product.defined() && residual.is_cuda() && residual.is_contiguous() &&
          residual.scalar_type() == ::tyloi::kFloat16 && residual.dim() == 2 && product.values.is_contiguous() &&
          product.values.device() == residual.device() && product.values.sizes() == residual.sizes() &&
          product.values.scalar_type() == ::tyloi::kFloat16 && norm.is_contiguous() &&
          norm.device() == residual.device() && norm.scalar_type() == ::tyloi::kFloat32 &&
          norm.numel() == residual.size(1)))
        throw std::runtime_error("scaled prefill residual/RMS operands disagree");
    for (const auto* exponents : {&product.row_exponents, &product.column_exponents}) {
        if (!(exponents->defined() && exponents->is_cuda() && exponents->is_contiguous() &&
              exponents->device() == residual.device() && exponents->scalar_type() == ::tyloi::kInt32))
            throw std::runtime_error("scaled prefill residual/RMS exponents disagree");
    }
    if (!(product.row_exponents.numel() == residual.size(0) && product.column_exponents.numel() == residual.size(1) &&
          std::isfinite(eps) && eps > 0))
        throw std::runtime_error("scaled prefill residual/RMS exponent geometry or epsilon disagrees");
    const MfqCudaGuard guard(residual.get_device());
    auto sum = ::tyloi::cuda::empty_like(residual), normalized = ::tyloi::cuda::empty_like(residual);
    const auto stream = mfq_get_current_cuda_stream(residual.get_device());
    for (const auto& tensor :
         {residual, norm, product.values, product.row_exponents, product.column_exponents, sum, normalized})
        mfq_cuda_record_stream(tensor, stream);
    tyloi::cuda::gguf::acc_rms_scaled_f16(
        product.values.data_ptr(), residual.data_ptr(), norm.data_ptr<float>(),
        product.row_exponents.data_ptr<int32_t>(), product.column_exponents.data_ptr<int32_t>(), residual.size(0),
        residual.size(1), float(eps), float(offset), sum.data_ptr(), normalized.data_ptr(), stream.stream());
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
        static std::atomic<bool> reported{};
        if (!reported.exchange(true))
            std::fprintf(stderr,
                         "native_gguf_prefill_acc_rms actual_match=1 fused_restore=1 fused_residual=1 fused_rms=1\n");
    }
    return {sum, normalized};
}

::tyloi::DenseTensor canonical_packed(const GgmlQuantizedTensor& w) {
    if (!w.quad_storage_rows)
        return w.packed;
    const MfqCudaGuard guard(w.packed.get_device());
    const auto stream = mfq_get_current_cuda_stream(w.packed.get_device());
    auto result = ::tyloi::cuda::empty({std::int64_t(std::uint64_t(w.out) * w.row_bytes)}, w.packed.options());
    mfq_cuda_record_stream(w.packed, stream);
    mfq_cuda_record_stream(result, stream);
    tyloi::cuda::gguf::unpack_quad_storage(w.type, w.packed.data_ptr(), w.quad_storage_rows, w.neuron_len,
                                           w.quad_row_begin, w.out, nullptr, w.out, result.data_ptr(), w.row_bytes,
                                           stream.stream());
    return result;
}

namespace {
tyloi::cuda::gguf::QuadProjection quad_projection(const GgmlQuantizedTensor& w, void* output) {
    return {{w.packed.data_ptr(), w.row_bytes, w.out, output, w.type},
            w.quad_storage_rows,
            w.quad_row_begin,
            bool(w.quad_storage_rows)};
}
} // namespace

bool supports_gated_residual(const GgmlQuantizedTensor& w) {
    return !original_input(w) && supports_m1_residual(w.type);
}

::tyloi::DenseTensor gated_residual(const GgmlQuantizedTensor& w, const ::tyloi::DenseTensor& gate,
                                    const ::tyloi::DenseTensor& up, const ::tyloi::DenseTensor& residual) {
    if (!(supports_gated_residual(w) && gate.is_cuda() && gate.device() == w.packed.device() &&
          up.device() == gate.device() && residual.device() == gate.device() &&
          gate.scalar_type() == ::tyloi::kFloat16 && up.scalar_type() == ::tyloi::kFloat16 &&
          residual.scalar_type() == ::tyloi::kFloat16 && gate.is_contiguous() && up.is_contiguous() &&
          residual.is_contiguous() && gate.sizes() == up.sizes() && up.numel() == w.neuron_len &&
          residual.numel() == w.out))
        throw std::runtime_error("fused GGUF SwiGLU/residual requires one contiguous FP16 row");
    const MfqCudaGuard guard(gate.get_device());
    const auto stream = mfq_get_current_cuda_stream(gate.get_device());
    auto activation = ::tyloi::cuda::empty({int64_t(tyloi::cuda::gguf::q8_row_bytes(w.neuron_len))},
                                           gate.options().dtype(::tyloi::kUInt8));
    auto output = ::tyloi::cuda::empty_like(residual);
    for (const auto& tensor : {gate, up, residual, w.packed, activation, output})
        mfq_cuda_record_stream(tensor, stream);
    const bool aligned = tyloi::cuda::gguf::prefers_m1_aligned(w.type);
    const auto quantize =
        aligned ? tyloi::cuda::gguf::quantize_gated_input_m1_aligned : tyloi::cuda::gguf::quantize_gated_input;
    quantize(up.data_ptr(), gate.data_ptr(), true, 1, w.neuron_len, true, activation.data_ptr(), stream.stream());
    if (quad_ready(w))
        tyloi::cuda::gguf::matvec_quad_m1(quad_projection(w, output.data_ptr()), w.neuron_len, activation.data_ptr(),
                                          aligned, true, residual.data_ptr(), stream.stream());
    else {
        const auto image = canonical_packed(w);
        mfq_cuda_record_stream(image, stream);
        tyloi::cuda::gguf::matvec_m1_residual(w.type, image.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                              activation.data_ptr(), aligned, residual.data_ptr(), output.data_ptr(),
                                              stream.stream());
    }
    return output;
}

bool same_input_basis(const GgmlQuantizedTensor& a, const GgmlQuantizedTensor& b) {
    return (!a.rotation && !b.rotation) ||
           (a.rotation && b.rotation &&
            (a.rotation->block == b.rotation->block && a.rotation->signs_cpu == b.rotation->signs_cpu));
}

::tyloi::DenseTensor dequantize_stored(const GgmlQuantizedTensor& w) {
    auto output = ::tyloi::cuda::empty({w.out, w.neuron_len}, w.packed.options().dtype(::tyloi::kFloat32));
    if (w.packed.is_cuda()) {
        MfqCudaGuard guard(w.packed.get_device());
        const auto stream = mfq_get_current_cuda_stream(w.packed.get_device());
        mfq_cuda_record_stream(w.packed, stream);
        mfq_cuda_record_stream(output, stream);
        if (w.quad_storage_rows)
            tyloi::cuda::gguf::decode_quad_rows(w.type, w.packed.data_ptr(), w.quad_storage_rows, w.neuron_len,
                                                w.quad_row_begin, w.out, nullptr, w.out, output.data_ptr(), false,
                                                stream.stream());
        else
            tyloi::cuda::gguf::dequantize_rows(w.type, w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                               output.data_ptr(), false, stream.stream());
    } else {
        for (std::int64_t row = 0; row < w.out; ++row)
            tyloi::gguf::decode_row(w.type, w.packed.data_ptr<std::uint8_t>() + row * w.row_bytes,
                                    output.data_ptr<float>() + row * w.neuron_len, w.neuron_len);
    }
    return output;
}

::tyloi::DenseTensor dequantize(const GgmlQuantizedTensor& w) {
    auto output = dequantize_stored(w);
    if (w.rotation)
        apply_rotation_inplace(*w.rotation, output, true);
    if (w.correction) {
        auto delta = dequantize_correction(*w.correction, w.packed.is_cuda() ? w.packed.get_device() : -1);
        if (output.is_cuda())
            output = output + delta;
        else
            for (std::int64_t i = 0; i < output.numel(); ++i)
                output.data_ptr<float>()[i] += delta.data_ptr<float>()[i];
    }
    return output;
}

::tyloi::DenseTensor embedding(const GgmlQuantizedTensor& w, ::tyloi::DenseTensor ids) {
    auto output = embedding_base(w, ids);
    return w.correction ? add_correction_embedding(*w.correction, ids.to(output.device()), std::move(output)) : output;
}

::tyloi::DenseTensor embedding_base(const GgmlQuantizedTensor& w, ::tyloi::DenseTensor ids) {
    auto shape = ids.sizes().vec();
    shape.push_back(w.neuron_len);
    ids = ids.to(w.packed.device()).to(::tyloi::kInt64).contiguous().reshape({-1});
    if (!w.packed.is_cuda()) {
        auto output = ::tyloi::cuda::zeros({ids.numel(), w.neuron_len}, w.packed.options().dtype(::tyloi::kFloat32));
        for (std::int64_t row = 0; row < ids.numel(); ++row) {
            const auto id = ids.data_ptr<std::int64_t>()[row];
            if (id < 0 || id >= w.out)
                continue;
            tyloi::gguf::decode_row(w.type, w.packed.data_ptr<std::uint8_t>() + id * w.row_bytes,
                                    output.data_ptr<float>() + row * w.neuron_len, w.neuron_len);
        }
        return output.reshape(shape);
    }
    MfqCudaGuard guard(w.packed.get_device());
    auto output = ::tyloi::cuda::empty({ids.numel(), w.neuron_len}, w.packed.options().dtype(::tyloi::kFloat32));
    const auto stream = mfq_get_current_cuda_stream(w.packed.get_device());
    mfq_cuda_record_stream(w.packed, stream);
    mfq_cuda_record_stream(ids, stream);
    mfq_cuda_record_stream(output, stream);
    if (w.quad_storage_rows) {
        tyloi::cuda::gguf::decode_quad_rows(w.type, w.packed.data_ptr(), w.quad_storage_rows, w.neuron_len,
                                            w.quad_row_begin, w.out, ids.data_ptr<std::int64_t>(), ids.numel(),
                                            output.data_ptr<float>(), false, stream.stream());
    } else
        tyloi::cuda::gguf::embedding_rows(w.type, w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                          ids.data_ptr<std::int64_t>(), ids.numel(), output.data_ptr<float>(),
                                          mfq_current_cuda_stream());
    if (w.rotation)
        apply_rotation_inplace(*w.rotation, output, true);
    return output.reshape(shape);
}

bool m1_aligned(const std::vector<GgmlQuantizedTensor>& weights, int64_t tokens) {
    return tokens == 1 && !weights.empty() &&
           std::any_of(weights.begin(), weights.end(),
                       [](const auto& w) { return tyloi::cuda::gguf::prefers_m1_aligned(w.type); }) &&
           std::all_of(weights.begin(), weights.end(), [](const auto& w) {
               return !original_input(w) && tyloi::cuda::gguf::supports_m1_aligned(w.type);
           });
}

ProjectionInput prepare_input(const std::vector<GgmlQuantizedTensor>& weights, ::tyloi::DenseTensor input) {
    if (weights.empty())
        return {};
    const auto columns = weights.front().neuron_len;
    if (!(input.dim() >= 1 && columns > 0 && input.size(-1) == columns && input.is_cuda()))
        throw std::runtime_error("GGUF projection group input width/device mismatch");
    const auto tokens = input.numel() / columns;
    if (!(tokens <= 32))
        throw std::runtime_error("GGUF shared quantization requires a small token window");
    for (const auto& weight : weights) {
        if (!(weight.neuron_len == columns && weight.packed.is_cuda() && weight.packed.device() == input.device()))
            throw std::runtime_error("GGUF projection group contains incompatible input dimensions/devices");
    }
    const auto dtype = input.scalar_type() == ::tyloi::kBFloat16 ? ::tyloi::kFloat16 : input.scalar_type();
    const MfqCudaGuard guard(input.get_device());
    const auto stream_handle = mfq_get_current_cuda_stream(input.get_device());
    const auto stream = stream_handle.stream();
    auto source = input.reshape({tokens, columns});
    auto original = source;
    if (source.scalar_type() != ::tyloi::kFloat16)
        source = source.to(::tyloi::kFloat32);
    source = source.contiguous();
    const auto supported = [&](const auto& weight) {
        return !original_input(weight) && position_major_q8(weight, tokens);
    };
    const auto floating_codebook = [](const auto& weight) { return original_input(weight); };
    const bool keep_original =
        std::any_of(weights.begin(), weights.end(), [](const auto& weight) { return original_input(weight); });
    const bool interleaved = std::any_of(weights.begin(), weights.end(), supported);
    const bool native = std::any_of(weights.begin(), weights.end(), [&](const auto& weight) {
        return !supported(weight) && !floating_codebook(weight);
    });
    const bool aligned_m1 = m1_aligned(weights, tokens);
    auto activation = native ? ::tyloi::cuda::empty({std::int64_t(tokens * tyloi::cuda::gguf::q8_row_bytes(columns))},
                                                    input.options().dtype(::tyloi::kUInt8))
                             : ::tyloi::DenseTensor{};
    auto position_major =
        interleaved
            ? ::tyloi::cuda::empty({std::int64_t(tyloi::cuda::gguf::interleaved_activation_bytes(tokens, columns))},
                                   input.options().dtype(::tyloi::kUInt8))
            : ::tyloi::DenseTensor{};
    for (const auto& tensor : {source, activation, position_major})
        if (tensor.defined())
            mfq_cuda_record_stream(tensor, stream_handle);
    if (aligned_m1)
        tyloi::cuda::gguf::quantize_input_m1_aligned(source.data_ptr(), source.scalar_type() == ::tyloi::kFloat16,
                                                     columns, activation.data_ptr(), stream);
    else if (interleaved)
        tyloi::cuda::gguf::quantize_input_interleaved(source.data_ptr(), source.scalar_type() == ::tyloi::kFloat16,
                                                      tokens, columns, position_major.data_ptr(),
                                                      activation.defined() ? activation.data_ptr() : nullptr, stream);
    else if (native && source.scalar_type() == ::tyloi::kFloat16)
        tyloi::cuda::gguf::quantize_input_f16(source.data_ptr(), tokens, columns, activation.data_ptr(), stream);
    else if (native)
        tyloi::cuda::gguf::quantize_input(source.data_ptr<float>(), tokens, columns, activation.data_ptr(), stream);
    return {std::move(activation),
            std::move(position_major),
            keep_original ? std::move(original) : ::tyloi::DenseTensor{},
            input.sizes().vec(),
            tokens,
            dtype,
            aligned_m1};
}

ProjectionInput prepare_rms_input(const std::vector<GgmlQuantizedTensor>& weights, const DenseTensor& input,
                                  const DenseTensor& norm, double eps, double offset, DenseTensor& normalized) {
    normalized = {};
    if (weights.empty() || !input.defined() || !input.is_cuda() || !input.is_contiguous() || input.dim() < 1 ||
        (input.scalar_type() != kFloat16 && input.scalar_type() != kFloat32) || !norm.defined() || !norm.is_cuda() ||
        norm.device() != input.device() || !norm.is_contiguous() || norm.scalar_type() != kFloat32 || norm.dim() < 1 ||
        !std::isfinite(eps) || eps <= 0 || !std::isfinite(float(eps)) || float(eps) <= 0 ||
        !std::isfinite(float(offset)))
        return {};
    const auto width = input.size(-1);
    if (width < 1 || width > INT_MAX || width % 32 || norm.numel() != width || norm.size(-1) != width)
        return {};
    const auto rows = input.numel() / width;
    if (rows < 1 || rows > 32)
        return {};
    for (const auto& weight : weights)
        if (original_input(weight) || weight.neuron_len != width || !weight.packed.is_cuda() ||
            weight.packed.device() != input.device())
            return {};
    const bool aligned = m1_aligned(weights, rows);
    const bool interleaved =
        std::any_of(weights.begin(), weights.end(), [&](const auto& w) { return position_major_q8(w, rows); });
    const bool native =
        std::any_of(weights.begin(), weights.end(), [&](const auto& w) { return !position_major_q8(w, rows); });
    const MfqCudaGuard guard(input.get_device());
    const auto handle = mfq_get_current_cuda_stream(input.get_device());
    auto value = ::tyloi::cuda::empty(input.sizes(), input.options().dtype(kFloat32));
    auto packet = native
                      ? ::tyloi::cuda::empty({std::int64_t(rows * q8_row_bytes(width))}, input.options().dtype(kUInt8))
                      : DenseTensor{};
    auto position = interleaved ? ::tyloi::cuda::empty({std::int64_t(interleaved_activation_bytes(rows, width))},
                                                       input.options().dtype(kUInt8))
                                : DenseTensor{};
    for (const auto& tensor : {input, norm, value, packet, position})
        if (tensor.defined())
            mfq_cuda_record_stream(tensor, handle);
    if (interleaved)
        quantize_rms_input_interleaved(input.data_ptr(), input.scalar_type() == kFloat16, norm.data_ptr<float>(), rows,
                                       width, float(eps), float(offset), value.data_ptr<float>(), position.data_ptr(),
                                       packet.defined() ? packet.data_ptr() : nullptr, handle.stream());
    else {
        const auto quantize = aligned ? quantize_rms_input_m1_aligned : quantize_rms_input;
        quantize(input.data_ptr(), input.scalar_type() == kFloat16, norm.data_ptr<float>(), rows, width, float(eps),
                 float(offset), value.data_ptr<float>(), packet.data_ptr(), handle.stream());
    }
    normalized = std::move(value);
    return {std::move(packet), std::move(position), {}, input.sizes().vec(), rows, kFloat32, aligned};
}

ProjectionInput prepare_acc_rms_input(const std::vector<GgmlQuantizedTensor>& weights, const DenseTensor& residual,
                                      const DenseTensor& value, const DenseTensor& norm, double eps, double offset,
                                      DenseTensor& sum) {
    sum = {};
    if (weights.empty() || !residual.is_cuda() || !residual.is_contiguous() || residual.dim() < 1 ||
        residual.scalar_type() != kFloat16 || !value.defined() || value.device() != residual.device() ||
        !value.is_contiguous() || value.sizes() != residual.sizes() ||
        (value.scalar_type() != kFloat16 && value.scalar_type() != kFloat32) || !norm.defined() ||
        norm.device() != residual.device() || !norm.is_contiguous() || norm.scalar_type() != kFloat32 ||
        !std::isfinite(float(eps)) || float(eps) <= 0 || !std::isfinite(float(offset)))
        return {};
    const auto width = residual.size(-1);
    if (width < 1 || width > INT_MAX || width % 32 || norm.numel() != width)
        return {};
    const auto rows = residual.numel() / width;
    if (rows < 1 || rows > 32)
        return {};
    const bool projection_float = value.scalar_type() == kFloat32;
    if ((reinterpret_cast<std::uintptr_t>(residual.data_ptr()) & 3) ||
        (reinterpret_cast<std::uintptr_t>(value.data_ptr()) & (projection_float ? 7 : 3)))
        return {};
    for (const auto& weight : weights)
        if (original_input(weight) || weight.neuron_len != width || !weight.packed.is_cuda() ||
            weight.packed.device() != residual.device())
            return {};

    const MfqCudaGuard guard(residual.get_device());
    const auto stream = mfq_get_current_cuda_stream(residual.get_device());
    const auto interleaved_layout = [&](const auto& weight) { return position_major_q8(weight, rows); };
    const bool interleaved = std::any_of(weights.begin(), weights.end(), interleaved_layout);
    const bool native = !std::all_of(weights.begin(), weights.end(), interleaved_layout);
    const bool aligned = m1_aligned(weights, rows);
    auto accumulator = cuda::empty_like(residual);
    auto normalized = cuda::empty_like(residual);
    const auto packet_options = residual.options().dtype(kUInt8);
    auto packet = native ? cuda::empty({std::int64_t(rows * q8_row_bytes(width))}, packet_options) : DenseTensor{};
    auto position = interleaved ? cuda::empty({std::int64_t(interleaved_activation_bytes(rows, width))}, packet_options)
                                : DenseTensor{};
    for (const auto& tensor : {residual, value, norm, accumulator, normalized, packet, position})
        if (tensor.defined())
            mfq_cuda_record_stream(tensor, stream);
    if (interleaved) {
        quantize_acc_rms_input_interleaved(residual.data_ptr(), value.data_ptr(), projection_float,
                                           norm.data_ptr<float>(), rows, width, float(eps), float(offset),
                                           accumulator.data_ptr(), normalized.data_ptr(), position.data_ptr(),
                                           native ? packet.data_ptr() : nullptr, stream.stream());
    } else {
        const auto quantize = aligned ? quantize_acc_rms_input_m1_aligned : quantize_acc_rms_input;
        quantize(residual.data_ptr(), value.data_ptr(), projection_float, norm.data_ptr<float>(), rows, width,
                 float(eps), float(offset), accumulator.data_ptr(), normalized.data_ptr(), packet.data_ptr(),
                 stream.stream());
    }
    sum = std::move(accumulator);
    return {std::move(packet), std::move(position), {}, residual.sizes().vec(), rows, kFloat16, aligned};
}

::tyloi::DenseTensor project_prepared(const ProjectionInput& prepared, const GgmlQuantizedTensor& weight) {
    if (prepared.shape.empty())
        throw std::runtime_error("GGUF projection input was not prepared");
    if (!(!prepared.aligned_m1 || prepared.tokens == 1))
        throw std::runtime_error("Aligned GGUF projection requires one token");
    const bool use_interleaved = position_major_q8(weight, prepared.tokens);
    auto output_shape = prepared.shape;
    output_shape.back() = weight.out;
    if (!prepared.tokens)
        return ::tyloi::cuda::empty(output_shape, weight.packed.options().dtype(prepared.dtype));
    if (original_input(weight)) {
        if (!prepared.original.defined())
            throw std::runtime_error("GGUF floating codebook projection requires the original activation");
        return project(weight, prepared.original).to(prepared.dtype).reshape(output_shape);
    }
    auto result =
        (prepared.aligned_m1
             ? project_m1(weight, prepared.native,
                          prepared.dtype == ::tyloi::kFloat16 ? ::tyloi::kFloat16 : ::tyloi::kFloat32)
             : project_q8(weight, use_interleaved ? prepared.interleaved : prepared.native, prepared.tokens,
                          prepared.dtype == ::tyloi::kFloat16 ? ::tyloi::kFloat16 : ::tyloi::kFloat32, use_interleaved))
            .to(prepared.dtype)
            .reshape(output_shape);

    return result;
}

std::vector<::tyloi::DenseTensor> project_group(const std::vector<GgmlQuantizedTensor>& weights,
                                                ::tyloi::DenseTensor input, DenseTensor* joined) {
    if (weights.empty())
        return {};
    if (!(input.dim() >= 1 && weights.front().neuron_len > 0 && input.size(-1) == weights.front().neuron_len))
        throw std::runtime_error("GGUF projection group input width mismatch");
    if (!input.is_cuda() || input.numel() / input.size(-1) > 32) {
        GgufPrefillInputScope scope(input.reshape({-1, weights.front().neuron_len}));
        std::vector<DenseTensor> result;
        result.reserve(weights.size());
        for (const auto& weight : weights)
            result.push_back(project(weight, input));
        return result;
    }
    const auto prepared = prepare_input(weights, std::move(input));
    return project_input(prepared, weights, joined);
}

// Even windows split into complete two-, three- or four-token tiles.
// A one-token tail would require the single-row reduction order.
bool tiled_native_q8_group(const std::vector<GgmlQuantizedTensor>& weights, std::int64_t tokens) {
    if (tokens <= 4 || tokens > 32 || tokens % 2 || weights.size() < 2)
        return false;
    const auto columns = weights.front().neuron_len;
    if (columns < 512 || columns > INT_MAX || columns % 32)
        return false;
    return std::all_of(weights.begin(), weights.end(), [&](const auto& w) {
        return w.type == GGML_TYPE_Q8_0 && !w.quad_storage_rows && !original_input(w) && w.neuron_len == columns &&
               w.out > 0 && w.out <= INT_MAX / tokens && w.row_bytes <= INT_MAX;
    });
}

std::vector<::tyloi::DenseTensor> project_input(const ProjectionInput& prepared,
                                                const std::vector<GgmlQuantizedTensor>& weights, DenseTensor* joined) {
    std::vector<::tyloi::DenseTensor> output;
    output.reserve(weights.size());

    const bool grouped_small_m = weights.size() > 1 && prepared.tokens >= 2 && prepared.tokens <= 8 &&
                                 std::all_of(weights.begin(), weights.end(), [&](const auto& weight) {
                                     return quad_ready(weight) && !original_input(weight) &&
                                            tyloi::cuda::gguf::supports_quad_small_m(weight.type, prepared.tokens);
                                 });
    if (grouped_small_m) {
        const MfqCudaGuard guard(weights.front().packed.get_device());
        const auto handle = mfq_get_current_cuda_stream(weights.front().packed.get_device());
        const auto stream = handle.stream();
        for (const auto& packet : {prepared.native, prepared.interleaved, prepared.original})
            if (packet.defined())
                mfq_cuda_record_stream(packet, handle);
        const auto result_type = prepared.dtype == ::tyloi::kFloat16 ? ::tyloi::kFloat16 : ::tyloi::kFloat32;
        std::vector<tyloi::cuda::gguf::QuadProjection> quad;
        std::vector<tyloi::cuda::gguf::DenseProjection> descriptors;
        std::vector<std::uint8_t> layouts;
        quad.reserve(weights.size());
        descriptors.reserve(weights.size());
        layouts.reserve(weights.size());
        for (const auto& weight : weights) {
            auto result =
                ::tyloi::cuda::empty({prepared.tokens, weight.out}, weight.packed.options().dtype(result_type));
            mfq_cuda_record_stream(weight.packed, handle);
            mfq_cuda_record_stream(result, handle);
            quad.push_back(quad_projection(weight, result.data_ptr()));
            descriptors.push_back(quad.back().projection);
            layouts.push_back(position_major_q8(weight, prepared.tokens));
            output.push_back(std::move(result));
        }
        const auto separate = [&] {
            for (std::size_t i = 0; i < quad.size(); ++i)
                tyloi::cuda::gguf::matvec_quad_small_m(quad[i], weights.front().neuron_len,
                                                       (layouts[i] ? prepared.interleaved : prepared.native).data_ptr(),
                                                       prepared.tokens, layouts[i] != 0,
                                                       result_type == ::tyloi::kFloat16, stream);
        };
        const auto batch = [&] {
            tyloi::cuda::gguf::matvec_quad_group_small_m(
                quad.data(), quad.size(), weights.front().neuron_len,
                prepared.native.defined() ? prepared.native.data_ptr() : nullptr,
                prepared.interleaved.defined() ? prepared.interleaved.data_ptr() : nullptr, layouts.data(),
                prepared.tokens, result_type == ::tyloi::kFloat16, stream);
        };
        const auto pair = [&] {
            tyloi::cuda::gguf::matvec_quad_pair_small_m(
                quad.data(), quad.size(), weights.front().neuron_len,
                prepared.native.defined() ? prepared.native.data_ptr() : nullptr,
                prepared.interleaved.defined() ? prepared.interleaved.data_ptr() : nullptr, layouts.data(),
                prepared.tokens, result_type == ::tyloi::kFloat16, stream);
        };
        std::size_t selected = 0;
        if (prepared.tokens >= 3 && quad.size() == 2)
            selected = mfq_gguf_dense_schedule::choose_group(
                descriptors, weights.front().packed.get_device(), weights.front().neuron_len, prepared.tokens,
                result_type == ::tyloi::kFloat16, stream, separate, batch, pair);
        else
            selected = mfq_gguf_dense_schedule::choose_batch(descriptors, weights.front().packed.get_device(),
                                                             weights.front().neuron_len, prepared.tokens,
                                                             result_type == ::tyloi::kFloat16, stream, separate, batch)
                           ? 1
                           : 0;
        if (selected == 2)
            pair();
        else if (selected)
            batch();
        else
            separate();
        if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
            if (capture == cudaStreamCaptureStatusActive)
                std::fprintf(stderr,
                             "native_gguf_quad_group_use actual_match=1 M=%lld matrices=%zu selected=%s captured=1\n",
                             static_cast<long long>(prepared.tokens), weights.size(),
                             selected == 2 ? "pair"
                             : selected    ? "batch"
                                           : "separate");
        }
        for (std::size_t i = 0; i < weights.size(); ++i) {
            auto output_shape = prepared.shape;
            output_shape.back() = weights[i].out;
            output[i] = output[i].to(prepared.dtype).reshape(output_shape);
        }
        return output;
    }
    const bool direct_small_m = std::any_of(weights.begin(), weights.end(), [&](const auto& weight) {
        return quad_ready(weight) && tyloi::cuda::gguf::supports_quad_small_m(weight.type, prepared.tokens);
    });
    const bool tiled = prepared.native.defined() && tiled_native_q8_group(weights, prepared.tokens);
    const bool split_group = prepared.interleaved.defined() && prepared.tokens > 4 && prepared.tokens <= 8 &&
                             weights.size() > 1 && std::all_of(weights.begin(), weights.end(), [&](const auto& w) {
                                 return w.type == GGML_TYPE_Q8_0 && !w.quad_storage_rows && !w.correction &&
                                        !w.rotation && w.neuron_len == weights.front().neuron_len &&
                                        !original_input(w) &&
                                        supports_dense_split_window_q8(w.type, w.packed.data_ptr(), w.row_bytes, w.out,
                                                                       w.neuron_len, prepared.tokens);
                             });
    if (weights.size() < 2 || !prepared.tokens || (prepared.tokens > 4 && !tiled && !split_group) || direct_small_m) {
        for (const auto& weight : weights)
            output.push_back(project_prepared(prepared, weight));
        return output;
    }
    if (!(!prepared.aligned_m1 ||
          (prepared.tokens == 1 && prepared.native.defined() && prepared.native.is_cuda() &&
           prepared.native.device() == weights.front().packed.device() && prepared.native.is_contiguous() &&
           prepared.native.scalar_type() == ::tyloi::kUInt8 &&
           prepared.native.nbytes() == tyloi::cuda::gguf::q8_row_bytes(weights.front().neuron_len))))
        throw std::runtime_error("Aligned GGUF group activation geometry/device/type differs");
    const MfqCudaGuard guard(weights.front().packed.get_device());
    const auto stream = mfq_get_current_cuda_stream(weights.front().packed.get_device());
    for (const auto& packet : {prepared.native, prepared.interleaved, prepared.original})
        if (packet.defined())
            mfq_cuda_record_stream(packet, stream);
    std::vector<tyloi::cuda::gguf::DenseProjection> projections;
    projections.reserve(weights.size());
    std::vector<tyloi::cuda::gguf::QuadProjection> quad_projections;
    quad_projections.reserve(weights.size());
    std::vector<::tyloi::DenseTensor> canonical_images;
    canonical_images.reserve(weights.size());
    bool has_quad = false;
    std::vector<std::size_t> projection_indices;
    projection_indices.reserve(weights.size());
    const auto result_type = prepared.dtype == ::tyloi::kFloat16 ? ::tyloi::kFloat16 : ::tyloi::kFloat32;
    const auto individual = [](const auto& weight) {
        return weight.correction || weight.rotation ||
               (weight.type >= GGML_TYPE_PTQ1_0 && weight.type <= GGML_TYPE_TQK4);
    };
    DenseTensor packed_output;
    std::int64_t output_offset = 0;
    if (joined && prepared.tokens == 1 && result_type == prepared.dtype &&
        std::ranges::all_of(weights, [&](const auto& weight) {
            const auto alignment = result_type == kFloat16 ? 8 : 4;
            return !original_input(weight) && !individual(weight) && weight.out > 0 && weight.out % alignment == 0;
        })) {
        auto shape = prepared.shape;
        shape.back() = 0;
        for (const auto& weight : weights) {
            if (weight.out > INT64_MAX - shape.back())
                throw std::overflow_error("joined projection width overflow");
            shape.back() += weight.out;
        }
        packed_output = cuda::empty(shape, weights.front().packed.options().dtype(result_type));
        *joined = packed_output;
        if (const auto* trace = cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &status));
            if (status == cudaStreamCaptureStatusActive)
                std::fprintf(stderr, "native_gguf_joined_projection matrices=%zu captured=1\n", weights.size());
        }
    }
    for (const auto& weight : weights) {
        if (individual(weight)) {
            output.push_back(project_prepared(prepared, weight));
            continue;
        }
        auto result = packed_output.defined()
                          ? packed_output.narrow(-1, output_offset, weight.out).reshape({1, weight.out})
                          : cuda::empty({prepared.tokens, weight.out}, weight.packed.options().dtype(result_type));
        if (packed_output.defined())
            output_offset += weight.out;
        mfq_cuda_record_stream(weight.packed, stream);
        mfq_cuda_record_stream(result, stream);
        auto p = quad_projection(weight, result.data_ptr());
        if (weight.quad_storage_rows && (prepared.tokens != 1 || !quad_ready(weight))) {
            const auto image = canonical_packed(weight);
            mfq_cuda_record_stream(image, stream);
            p.projection.packed = image.data_ptr();
            p.quad = false;
            canonical_images.push_back(image);
        }
        projections.push_back(p.projection);
        quad_projections.push_back(p);
        has_quad |= p.quad;
        projection_indices.push_back(output.size());
        output.push_back(std::move(result));
    }
    if (projections.empty())
        return output;
    if (has_quad) {
        // The mixed kernel consumes 256-weight/eight-fragment formats, the
        // same set supported by aligned M=1. Legacy block sizes still use
        // their normal projection alongside direct interleaved projections.
        const bool compatible = std::all_of(projections.begin(), projections.end(), [](const auto& p) {
            return tyloi::cuda::gguf::supports_m1_aligned(p.type);
        });
        if (compatible)
            tyloi::cuda::gguf::matvec_quad_group_m1(
                quad_projections.data(), quad_projections.size(), weights.front().neuron_len,
                prepared.native.data_ptr(), prepared.aligned_m1, result_type == ::tyloi::kFloat16, stream.stream());
        else
            for (const auto& p : quad_projections)
                tyloi::cuda::gguf::matvec_quad_m1(p, weights.front().neuron_len, prepared.native.data_ptr(),
                                                  prepared.aligned_m1, result_type == ::tyloi::kFloat16, nullptr,
                                                  stream.stream());
        for (const auto i : projection_indices) {
            auto output_shape = prepared.shape;
            output_shape.back() = weights[i].out;
            output[i] = output[i].to(prepared.dtype).reshape(output_shape);
        }
        return output;
    }
    const auto separate = [&] {
        for (const auto& p : projections) {
            if (prepared.aligned_m1)
                tyloi::cuda::gguf::matvec_m1_aligned(p.type, p.packed, p.stride, p.rows, weights.front().neuron_len,
                                                     prepared.native.data_ptr(), p.output,
                                                     result_type == ::tyloi::kFloat16, stream.stream());
            else if (tyloi::cuda::gguf::supports_interleaved_activation(p.type, prepared.tokens))
                tyloi::cuda::gguf::matvec_interleaved(p.type, p.packed, p.stride, p.rows, weights.front().neuron_len,
                                                      prepared.interleaved.data_ptr(), prepared.tokens, p.output,
                                                      result_type == ::tyloi::kFloat16, stream.stream());
            else if (result_type == ::tyloi::kFloat16)
                tyloi::cuda::gguf::matvec_q8_f16(p.type, p.packed, p.stride, p.rows, weights.front().neuron_len,
                                                 prepared.native.data_ptr(), prepared.tokens, p.output,
                                                 stream.stream());
            else
                tyloi::cuda::gguf::matvec_q8(p.type, p.packed, p.stride, p.rows, weights.front().neuron_len,
                                             prepared.native.data_ptr(), prepared.tokens, static_cast<float*>(p.output),
                                             stream.stream());
        }
    };
    const auto batch = [&] {
        if (split_group)
            tyloi::cuda::gguf::project_q8_split_group(projections.data(), projections.size(),
                                                      weights.front().neuron_len, prepared.interleaved.data_ptr(),
                                                      prepared.tokens, result_type == kFloat16, stream.stream());
        else if (prepared.aligned_m1)
            tyloi::cuda::gguf::matvec_group_m1_aligned(projections.data(), projections.size(),
                                                       weights.front().neuron_len, prepared.native.data_ptr(),
                                                       result_type == ::tyloi::kFloat16, stream.stream());
        else
            tyloi::cuda::gguf::matvec_group(projections.data(), projections.size(), weights.front().neuron_len,
                                            prepared.native.defined() ? prepared.native.data_ptr() : nullptr,
                                            prepared.interleaved.defined() ? prepared.interleaved.data_ptr() : nullptr,
                                            prepared.tokens, result_type == ::tyloi::kFloat16, stream.stream());
    };
    const bool selected = split_group || tiled ||
                          mfq_gguf_dense_schedule::choose_batch(projections, weights.front().packed.get_device(),
                                                                weights.front().neuron_len, prepared.tokens,
                                                                result_type == ::tyloi::kFloat16, stream.stream(),
                                                                separate, batch, prepared.aligned_m1);
    if (selected)
        batch();
    else
        separate();
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &status));
        if (status == cudaStreamCaptureStatusActive)
            std::fprintf(stderr,
                         "native_gguf_dense_schedule_use actual_match=1 M=%lld matrices=%zu selected=%s captured=1\n",
                         static_cast<long long>(prepared.tokens), weights.size(), selected ? "batch" : "separate");
    }
    for (const auto i : projection_indices) {
        auto output_shape = prepared.shape;
        output_shape.back() = weights[i].out;
        output[i] = output[i].to(prepared.dtype).reshape(output_shape);
    }
    return output;
}

::tyloi::DenseTensor project_m1(const GgmlQuantizedTensor& w, const ::tyloi::DenseTensor& activation,
                                ::tyloi::ScalarType dtype) {
    if (!(!original_input(w) && tyloi::cuda::gguf::supports_m1_aligned(w.type) && w.packed.is_cuda() &&
          activation.is_cuda() && activation.device() == w.packed.device() && activation.is_contiguous() &&
          activation.scalar_type() == ::tyloi::kUInt8 &&
          activation.nbytes() == tyloi::cuda::gguf::q8_row_bytes(w.neuron_len) &&
          (dtype == ::tyloi::kFloat16 || dtype == ::tyloi::kFloat32)))
        throw std::runtime_error("Aligned GGUF M=1 activation geometry/device/type differs");
    const MfqCudaGuard guard(w.packed.get_device());
    const auto stream = mfq_get_current_cuda_stream(w.packed.get_device());
    auto output = ::tyloi::cuda::empty({1, w.out}, w.packed.options().dtype(dtype));
    for (const auto& tensor : {activation, w.packed, output})
        mfq_cuda_record_stream(tensor, stream);
    if (quad_ready(w))
        tyloi::cuda::gguf::matvec_quad_m1(quad_projection(w, output.data_ptr()), w.neuron_len, activation.data_ptr(),
                                          true, dtype == ::tyloi::kFloat16, nullptr, stream.stream());
    else {
        const auto image = canonical_packed(w);
        mfq_cuda_record_stream(image, stream);
        tyloi::cuda::gguf::matvec_m1_aligned(w.type, image.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                             activation.data_ptr(), output.data_ptr(), dtype == ::tyloi::kFloat16,
                                             stream.stream());
    }
    return output;
}

bool position_major_q8(const GgmlQuantizedTensor& w, std::int64_t tokens) {
    // Three/four queries share coordinate words through aligned vector loads.
    // The two-query native packet retains its smaller register working set.
    if (tokens >= 3 && tokens <= 8 && quad_ready(w) &&
        (w.type == GGML_TYPE_IQ2_XXS || w.type == GGML_TYPE_IQ2_XS || w.type == GGML_TYPE_IQ2_S))
        return true;
    if (tokens >= 5 && tokens <= 8 && w.packed.defined() && w.packed.is_cuda() &&
        tyloi::cuda::gguf::supports_dense_split_window_q8(w.type, w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                                          tokens))
        return true;
    if (tokens >= 5 && tokens <= 8 && quad_ready(w) &&
        (w.type == GGML_TYPE_IQ1_S || w.type == GGML_TYPE_IQ1_M || w.type == GGML_TYPE_Q2_K))
        return true;
    return tyloi::cuda::gguf::supports_interleaved_activation(w.type, tokens) &&
           !(quad_ready(w) && tyloi::cuda::gguf::supports_quad_small_m(w.type, tokens));
}

DenseTensor project_gated(const GgmlQuantizedTensor& weight, const DenseTensor& input, const DenseTensor& gate,
                          bool silu) {
    if (original_input(weight) || !weight.packed.defined() || !input.defined() || !gate.defined() || !input.is_cuda() ||
        input.device() != weight.packed.device() || gate.device() != input.device() || input.dim() < 1 ||
        input.size(-1) != weight.neuron_len || weight.neuron_len <= 0 || weight.neuron_len > INT_MAX ||
        input.scalar_type() != gate.scalar_type() || !input.is_contiguous() || weight.neuron_len % 32 ||
        (input.scalar_type() != kFloat16 && input.scalar_type() != kFloat32))
        return {};
    const auto width = weight.neuron_len;
    const auto rows = input.numel() / width;
    if (rows < 1 || rows > 32)
        return {};
    const bool head_gate = input.dim() == 3 && gate.dim() == 4;
    if (head_gate) {
        const auto heads = gate.size(2), head_width = gate.size(3);
        if (gate.size(0) != input.size(0) || gate.size(1) != input.size(1) || heads <= 0 || head_width <= 0 ||
            width % head_width || width / head_width != heads || gate.stride(3) != 1 || gate.stride(2) < head_width ||
            gate.stride(1) < (heads - 1) * gate.stride(2) + head_width ||
            gate.stride(0) < (gate.size(1) - 1) * gate.stride(1) + (heads - 1) * gate.stride(2) + head_width)
            return {};
    } else if (input.sizes() != gate.sizes() || !gate.is_contiguous()) {
        return {};
    }

    const cuda::DeviceGuard device(input.get_device());
    const auto stream = cuda::current_stream(input.get_device());
    const bool interleaved = position_major_q8(weight, rows);
    const bool aligned = rows == 1 && prefers_m1_aligned(weight.type);
    const auto bytes = interleaved ? interleaved_activation_bytes(rows, width) : rows * q8_row_bytes(width);
    auto activation = cuda::empty({static_cast<std::int64_t>(bytes)}, input.options().dtype(kUInt8));
    for (const auto& tensor : {input, gate, activation})
        mfq_cuda_record_stream(tensor, stream);
    const auto half = input.scalar_type() == kFloat16;
    if (head_gate) {
        if (interleaved)
            quantize_gated_head_input_interleaved(input.data_ptr(), gate.data_ptr(), half, gate.size(0), gate.size(1),
                                                  gate.size(2), gate.size(3), gate.stride(0), gate.stride(1),
                                                  gate.stride(2), silu, activation.data_ptr(), stream.stream());
        else
            quantize_gated_head_input(input.data_ptr(), gate.data_ptr(), half, gate.size(0), gate.size(1), gate.size(2),
                                      gate.size(3), gate.stride(0), gate.stride(1), gate.stride(2), silu, aligned,
                                      activation.data_ptr(), stream.stream());
    } else {
        const auto quantize = interleaved ? quantize_gated_input_interleaved
                              : aligned   ? quantize_gated_input_m1_aligned
                                          : quantize_gated_input;
        quantize(input.data_ptr(), gate.data_ptr(), half, rows, width, silu, activation.data_ptr(), stream.stream());
    }
    auto shape = input.sizes().vec();
    shape.back() = weight.out;
    auto output = aligned ? project_m1(weight, activation, input.scalar_type())
                          : project_q8(weight, activation, rows, input.scalar_type(), interleaved);
    return output.reshape(shape);
}

DenseTensor project_swiglu(const GgmlQuantizedTensor& weight, const DenseTensor& gate_up) {
    if (!gate_up.defined() || gate_up.dim() != 2 || weight.neuron_len <= 0 || weight.neuron_len > INT_MAX ||
        gate_up.size(1) != 2 * weight.neuron_len)
        return {};
    return project_swiglu(weight, gate_up.narrow(1, 0, weight.neuron_len),
                          gate_up.narrow(1, weight.neuron_len, weight.neuron_len));
}

DenseTensor project_swiglu(const GgmlQuantizedTensor& weight, const DenseTensor& gate, const DenseTensor& up) {
    if (original_input(weight) || !weight.packed.defined() || !gate.defined() || !up.defined() || !gate.is_cuda() ||
        weight.packed.device() != gate.device() || up.device() != gate.device() || gate.dim() != 2 ||
        up.sizes() != gate.sizes() || gate.scalar_type() != kFloat16 || up.scalar_type() != kFloat16 ||
        weight.neuron_len <= 0 || weight.neuron_len > INT_MAX || weight.neuron_len % 32 ||
        gate.size(1) != weight.neuron_len)
        return {};
    const auto rows = gate.size(0), width = weight.neuron_len;
    if (rows < 1 || rows > 32)
        return {};
    const cuda::DeviceGuard guard(gate.get_device());
    const auto stream = cuda::current_stream(gate.get_device());
    const auto g = gate.stride(1) == 1 && gate.stride(0) >= width ? gate : gate.contiguous();
    const auto u = up.stride(1) == 1 && up.stride(0) >= width ? up : up.contiguous();
    const auto interleaved = position_major_q8(weight, rows);
    const auto bytes = interleaved ? interleaved_activation_bytes(rows, width) : rows * q8_row_bytes(width);
    auto activation = cuda::empty({static_cast<std::int64_t>(bytes)}, gate.options().dtype(kUInt8));
    mfq_cuda_record_stream(g, stream);
    mfq_cuda_record_stream(u, stream);
    mfq_cuda_record_stream(activation, stream);
    gate_up_swiglu_q8_f16(g.data_ptr(), u.data_ptr(), g.stride(0), u.stride(0), rows, width, activation.data_ptr(),
                          interleaved, stream.stream());
    return project_q8(weight, activation, rows, gate.scalar_type(), interleaved);
}

::tyloi::DenseTensor project_q8(const GgmlQuantizedTensor& w, const ::tyloi::DenseTensor& activation,
                                std::int64_t tokens, ::tyloi::ScalarType dtype, bool position_major) {
    if (!(!w.rotation && !w.correction))
        throw std::runtime_error(
            "GGUF rotated/residual projection requires its original activation before Q8 quantization");
    const auto bytes_per_row = tyloi::cuda::gguf::q8_row_bytes(w.neuron_len);
    const auto bytes = position_major ? tyloi::cuda::gguf::interleaved_activation_bytes(tokens, w.neuron_len)
                                      : std::uint64_t(tokens) * bytes_per_row;
    if (!(w.packed.is_cuda() && activation.is_cuda() && activation.device() == w.packed.device() &&
          activation.is_contiguous() && activation.scalar_type() == ::tyloi::kUInt8 && tokens >= 1 &&
          std::uint64_t(tokens) <= std::numeric_limits<std::uint64_t>::max() / bytes_per_row &&
          (dtype == ::tyloi::kFloat16 || dtype == ::tyloi::kFloat32) &&
          (!position_major || tyloi::cuda::gguf::supports_interleaved_activation(w.type, tokens) ||
           position_major_q8(w, tokens)) &&
          activation.nbytes() == bytes))
        throw std::runtime_error("GGUF prepared activation geometry/device/type differs");
    const MfqCudaGuard guard(w.packed.get_device());
    const auto stream_handle = mfq_get_current_cuda_stream(w.packed.get_device());
    const auto stream = stream_handle.stream();
    auto result = ::tyloi::cuda::empty({tokens, w.out}, w.packed.options().dtype(dtype));
    for (const auto& tensor : {activation, w.packed, result})
        mfq_cuda_record_stream(tensor, stream_handle);
    if (tokens == 1 && !position_major && quad_ready(w)) {
        tyloi::cuda::gguf::matvec_quad_m1(quad_projection(w, result.data_ptr()), w.neuron_len, activation.data_ptr(),
                                          false, dtype == ::tyloi::kFloat16, nullptr, stream);
        return result;
    }
    if (quad_ready(w) && tyloi::cuda::gguf::supports_quad_small_m(w.type, tokens)) {
        tyloi::cuda::gguf::matvec_quad_small_m(quad_projection(w, result.data_ptr()), w.neuron_len,
                                               activation.data_ptr(), tokens, position_major,
                                               dtype == ::tyloi::kFloat16, stream);
        return result;
    }
    if (!position_major && tiled_quad_window(w, tokens)) {
        const auto* input = activation.data_ptr<std::uint8_t>();
        auto* output = static_cast<std::uint8_t*>(result.data_ptr());
        const bool half = dtype == ::tyloi::kFloat16;
        for (std::int64_t offset = 0; offset < tokens; offset += quad_small_m_limit) {
            const auto count = std::min(tokens - offset, quad_small_m_limit);
            const auto projection = quad_projection(w, output + offset * w.out * result.element_size());
            const auto* tile = input + offset * bytes_per_row;
            if (count == 1)
                matvec_quad_m1(projection, w.neuron_len, tile, false, half, nullptr, stream);
            else
                matvec_quad_small_m(projection, w.neuron_len, tile, count, false, half, stream);
        }
        return result;
    }
    const auto image = canonical_packed(w);
    mfq_cuda_record_stream(image, stream_handle);
    if (position_major && tyloi::cuda::gguf::project_dense_split_window_q8(
                              w.type, image.data_ptr(), w.row_bytes, w.out, w.neuron_len, activation.data_ptr(), tokens,
                              result.data_ptr(), dtype == ::tyloi::kFloat16, stream))
        return result;
    if (position_major)
        tyloi::cuda::gguf::matvec_interleaved(w.type, image.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                              activation.data_ptr(), tokens, result.data_ptr(),
                                              dtype == ::tyloi::kFloat16, stream);
    else if (dtype == ::tyloi::kFloat16)
        tyloi::cuda::gguf::matvec_q8_f16(w.type, image.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                         activation.data_ptr(), tokens, result.data_ptr(), stream);
    else
        tyloi::cuda::gguf::matvec_q8(w.type, image.data_ptr(), w.row_bytes, w.out, w.neuron_len, activation.data_ptr(),
                                     tokens, result.data_ptr<float>(), stream);
    return result;
}
static bool supports_mmq_prefill(const GgmlQuantizedTensor& weight, int device) {
    const auto* mmq_setting = cuda::env_lookup("TYLOINFER_GGUF_PREFILL_MMQ");
    return (!mmq_setting || mmq_setting[0] != '0') && !weight.correction && !weight.quad_storage_rows &&
           mmq::fits(weight.type, weight.out, device) && weight.neuron_len > 0 &&
           weight.neuron_len % ggml_blck_size(weight.type) == 0 &&
           weight.row_bytes == ggml_row_size(weight.type, weight.neuron_len);
}

static bool direct_mmq_prefill(const GgmlQuantizedTensor& weight, int device) {
    const auto* direct_setting = cuda::env_lookup("TYLOINFER_GGUF_PREFILL_DIRECT");
    return (!direct_setting || direct_setting[0] != '0') &&
           mmq::direct_fits(weight.type, weight.out, weight.neuron_len, device);
}

static std::shared_ptr<RoutePlanStaging> route_plan_staging(int device) {
    // One bounded staging block per executor/device, shared by serial layers.
    // Executor::clear drops it; host-pressure reclamation can drop it sooner.
    static const auto owner = std::make_shared<const char>();
    return Executor::current().operator_resources().get<RoutePlanStaging>(owner, device, [&] {
        auto value = std::make_shared<RoutePlanStaging>(device);
        register_host_cache(value);
        return value;
    });
}

static bool project_routed_mmq(std::span<const GgmlQuantizedTensor> images, const weights::ExpertRows& rows,
                               std::size_t first, const DenseTensor& source, const DenseTensor& indexes,
                               DenseTensor& output) {
    const auto type = source.scalar_type();
    if (images.empty() || rows.tokens <= 32 || rows.routes > INT_MAX / rows.tokens ||
        (type != kFloat16 && type != kFloat32) || output.scalar_type() != type ||
        cuda::Executor::current().mmq().mode != KlMmqMode::Default)
        return false;
    const auto& weight = images.front();
    if (!supports_mmq_prefill(weight, source.get_device()) || !direct_mmq_prefill(weight, source.get_device()) ||
        std::any_of(images.begin(), images.end(), [&](const auto& image) {
            return image.correction || image.quad_storage_rows || !same_input_basis(weight, image);
        }))
        return false;

    const bool device_scatter = type == kFloat32 && output.is_contiguous() && output.size(-1) == weight.out &&
                                output.numel() == rows.tokens * rows.routes * weight.out;
    struct Wave {
        std::size_t begin, experts;
        std::int64_t row, count, plan, maximum = 0;
        std::array<const void*, mmq::group_capacity> addresses{};
    };
    std::vector<Wave> waves;
    std::int64_t plan_size = 0, max_rows = 0;
    for (std::size_t begin = 0; begin < images.size(); begin += mmq::group_capacity) {
        const auto experts = std::min<std::size_t>(mmq::group_capacity, images.size() - begin);
        const auto& group = rows.groups[first + begin];
        const auto& last = rows.groups[first + begin + experts - 1];
        const auto count = last.begin + last.count - group.begin;
        waves.push_back({begin, experts, group.begin, count, plan_size});
        plan_size += static_cast<std::int64_t>(experts + 1);
        if (!device_scatter)
            plan_size += count + mmq::id_guard;
        max_rows = std::max(max_rows, count);
    }
    auto staging = route_plan_staging(source.get_device());
    auto host = staging->acquire(plan_size);
    for (auto& wave : waves) {
        auto* bounds = host.data_ptr<std::int32_t>() + wave.plan;
        for (std::size_t i = 0; i < wave.experts; ++i) {
            const auto& expert = rows.groups[first + wave.begin + i];
            bounds[i] = static_cast<std::int32_t>(expert.begin - wave.row);
            wave.addresses[i] = images[wave.begin + i].packed.data_ptr();
            wave.maximum = std::max(wave.maximum, expert.count);
        }
        bounds[wave.experts] = static_cast<std::int32_t>(wave.count);
        if (!device_scatter) {
            auto* ids = bounds + wave.experts + 1;
            std::iota(ids, ids + wave.count, 0);
            std::fill_n(ids + wave.count, mmq::id_guard, 0);
        }
    }
    const auto route_plan = staging->upload(host);
    auto input_float = source.contiguous();
    if (weight.rotation)
        input_float = apply_rotation(*weight.rotation, std::move(input_float));
    input_float = input_float.to(kFloat32);
    const auto stream = cuda::current_stream(source.get_device());
    const auto gpu_indexes = indexes.to(kInt32);
    const auto slots = rows.indices().slots.to(kInt32);
    auto gpu_slots = slots;
    if (device_scatter) {
        // MMQ can target the actual route destinations directly. Its tile
        // loader may read masked IDs through the end of the final tile.
        gpu_slots = cuda::empty({slots.numel() + mmq::id_guard}, slots.options());
        gpu_slots.narrow(0, 0, slots.numel()).copy_(slots);
        gpu_slots.narrow(0, slots.numel(), mmq::id_guard).zero_();
    }
    auto activation = cuda::empty({static_cast<std::int64_t>(mmq::activation_bytes(max_rows, weight.neuron_len))},
                                  source.options().dtype(kUInt8));
    auto result = device_scatter ? output : cuda::empty({max_rows, weight.out}, source.options().dtype(kFloat32));
    mmq::Context context;
    for (const auto& wave : waves) {
        const auto* bounds = route_plan.data_ptr<std::int32_t>() + wave.plan;
        mmq::quantize(input_float.data_ptr<float>(), gpu_indexes.data_ptr<std::int32_t>() + wave.row,
                      activation.data_ptr(), weight.type, weight.neuron_len, wave.count, stream.stream());
        const auto* ids = device_scatter ? gpu_slots.data_ptr<std::int32_t>() + wave.row : bounds + wave.experts + 1;
        context.run({nullptr, weight.type, weight.out, weight.neuron_len, std::size_t(weight.row_bytes * weight.out),
                     static_cast<int>(wave.experts), activation.data_ptr(), bounds, ids, wave.count, wave.maximum,
                     result.data_ptr<float>(), weight.out, wave.addresses.data()},
                    stream.stream());
        if (!device_scatter)
            mmq::scatter(result.data_ptr<float>(), output.data_ptr(), slots.data_ptr<std::int32_t>() + wave.row,
                         wave.count, weight.out, stream.stream(), type == kFloat16);
    }
    if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
        static std::atomic<bool> reported_f32{false};
        if (type == kFloat32 && !reported_f32.exchange(true))
            std::fprintf(stderr, "native_gguf_routed_mmq actual_match=1 input=f32 output=f32\n");
    }
    return true;
}

static bool compact_prefill_weight(const GgmlQuantizedTensor& weight) {
    return weight.type >= GGML_TYPE_TQ2_T && weight.type <= GGML_TYPE_TQK4 && weight.neuron_len % 8 == 0 &&
           !weight.correction && !weight.quad_storage_rows;
}

static bool grouped_routed_f16(const GgmlQuantizedTensor& weight, int device) {
    return weight.neuron_len % 8 == 0 && grouped_f16_available(device);
}

static bool grouped_routed_f16_job(const GgmlQuantizedTensor& image, std::int64_t rows) {
    return rows >= 32 && rows < 512 && !image.rotation && !image.correction && !image.quad_storage_rows;
}

static bool project_routed_compact(std::span<const GgmlQuantizedTensor> images, const weights::ExpertRows& rows,
                                   std::size_t first, const DenseTensor& source, bool routed_input,
                                   DenseTensor& output) {
    if (images.empty() || rows.tokens <= 32 || source.scalar_type() != kFloat16 || output.scalar_type() != kFloat16 ||
        !grouped_f16_available(source.get_device()))
        return false;
    const auto& weight = images.front();
    if (!compact_prefill_weight(weight) || std::any_of(images.begin(), images.end(), [&](const auto& image) {
            return !compact_prefill_weight(image) || !same_input_basis(weight, image);
        }))
        return false;

    const auto groups = std::span{rows.groups}.subspan(first, images.size());
    const auto order = routed_prefill_order(groups);
    const auto context = cuda::default_context(source.get_device());
    const auto available = context->available_memory() / 2;
    const auto decoded_elements = std::size_t(weight.out) * std::size_t(weight.neuron_len);
    const auto bytes_per_expert = [&](std::int64_t tokens) {
        return sizeof(std::uint16_t) *
               (decoded_elements + std::size_t(tokens) * std::size_t(weight.neuron_len + weight.out));
    };
    if (bytes_per_expert(groups[order.front()].count) > available)
        return false;

    // Rotate the common source once, then gather expert-major activation tiles.
    auto input = source.contiguous();
    if (weight.rotation)
        input = apply_rotation(*weight.rotation, std::move(input));
    const auto stream = cuda::current_stream(input.get_device());
    std::vector<GemmJob> jobs;
    for (std::size_t begin = 0; begin < order.size();) {
        const auto tokens = groups[order[begin]].count;
        const auto selected = routed_prefill_tile(groups, std::span{order}.subspan(begin),
                                                  std::min(std::size_t(65535), available / bytes_per_expert(tokens)));
        jobs.clear();
        for (const auto index : selected) {
            const auto& group = groups[index];
            jobs.push_back({images[index].packed.data_ptr(),
                            rows.indices().slots.data_ptr<std::int64_t>() + group.begin, group.count});
        }
        const auto batch = static_cast<std::int64_t>(jobs.size());
        auto plan =
            cuda::empty({static_cast<std::int64_t>(jobs.size() * sizeof(GemmJob))}, input.options().dtype(kUInt8));
        auto* device_jobs = static_cast<GemmJob*>(plan.data_ptr());
        stage_grouped_jobs(jobs.data(), device_jobs, jobs.size(), stream.stream());

        auto gathered = cuda::empty({batch, tokens, weight.neuron_len}, input.options());
        auto decoded = cuda::empty({batch, weight.out, weight.neuron_len}, input.options());
        grouped_gather_f16(device_jobs, static_cast<int>(batch), tokens, weight.neuron_len, input.data_ptr(),
                           routed_input ? 1 : rows.routes, gathered.data_ptr(), stream.stream());
        grouped_decode_f16(weight.type, device_jobs, static_cast<int>(batch), weight.row_bytes, weight.out,
                           weight.neuron_len, decoded.data_ptr(), stream.stream());
        auto projected = cuda::bmm(gathered, decoded.transpose(1, 2));
        grouped_scatter_f16(device_jobs, static_cast<int>(batch), tokens, weight.out, projected.data_ptr(),
                            output.data_ptr(), stream.stream());
        begin += selected.size();
    }
    return true;
}

std::optional<std::size_t> grouped_routed_scratch(const GgmlQuantizedTensor& weight, std::size_t rows, ScalarType type,
                                                  int device) {
    if (!rows || rows > INT_MAX || type != kFloat16)
        return std::nullopt;
    using engine::prefill_budget_add;
    using engine::prefill_budget_mul;
    const auto columns = std::size_t(weight.neuron_len);
    const auto outputs = std::size_t(weight.out);
    if (cuda::Executor::current().mmq().mode == KlMmqMode::Default && supports_mmq_prefill(weight, device) &&
        direct_mmq_prefill(weight, device)) {
        const auto elements =
            prefill_budget_mul(rows, prefill_budget_add(prefill_budget_mul(weight.rotation ? 2 : 1, columns), outputs));
        // Each MMQ tile has its own bounded route plan and readable ID tail.
        const auto ids = prefill_budget_add(prefill_budget_mul(3, rows), mmq::id_guard + 2);
        return prefill_budget_add(mmq::activation_bytes(rows, columns),
                                  prefill_budget_mul(prefill_budget_add(elements, ids), sizeof(std::int32_t)));
    }
    if (grouped_routed_f16(weight, device)) {
        if (compact_prefill_weight(weight)) {
            const auto activations = prefill_budget_mul(
                rows, prefill_budget_add(prefill_budget_mul(weight.rotation ? 2 : 1, columns), outputs));
            return prefill_budget_add(
                sizeof(GemmJob),
                prefill_budget_mul(sizeof(std::uint16_t),
                                   prefill_budget_add(prefill_budget_mul(columns, outputs), activations)));
        }
        if (grouped_routed_f16_job(weight, rows))
            return sizeof(GemmJob);
    }
    return std::nullopt;
}

namespace {
class RoutedMmqPrefill {
  public:
    RoutedMmqPrefill(const weights::ExpertRows& rows, std::span<const std::size_t> order,
                     const GgmlQuantizedTensor& gate, const GgmlQuantizedTensor& up, const DenseTensor& source,
                     const DenseTensor& gate_input, const DenseTensor& up_input, std::array<bool, 3> direct)
        : slots_(rows.tokens * rows.routes), offsets_(order.size() + 1), stream_(mfq_current_cuda_stream()),
          direct_(direct) {
        constexpr auto bound_stride = mmq::group_capacity + 1;
        auto staging = route_plan_staging(source.get_device());
        auto host = staging->acquire(slots_ + int64_t(order.size()) * bound_stride);
        auto* plan = host.data_ptr<std::int32_t>();
        std::vector<std::int32_t> cursor(std::size_t(rows.experts), -1);
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto& group = rows.groups[order[i]];
            cursor.at(std::size_t(group.expert)) = static_cast<std::int32_t>(offsets_[i]);
            offsets_[i + 1] = offsets_[i] + group.count;
        }
        if (offsets_.back() != slots_)
            throw std::invalid_argument("GGUF MMQ route plan does not cover its token slots");
        const auto& ids = rows.host_ids;
        const auto* id32 = ids.scalar_type() == kInt32 ? ids.data_ptr<std::int32_t>() : nullptr;
        const auto* id64 = ids.scalar_type() == kInt64 ? ids.data_ptr<std::int64_t>() : nullptr;
        if (!id32 && !id64)
            throw std::invalid_argument("GGUF MMQ route IDs must be I32 or I64");
        for (std::int64_t slot = 0; slot < slots_; ++slot) {
            const auto packed = cursor.at(std::size_t(id32 ? id32[slot] : id64[slot]))++;
            if (packed < 0 || packed >= slots_)
                throw std::invalid_argument("GGUF MMQ route is missing its compact position");
            plan[slot] = packed;
        }
        // Each group has a relative bounds vector for any following MMQ tile.
        // The upload waves can choose their size after this plan is submitted.
        for (std::size_t start = 0; start < order.size(); ++start)
            for (int i = 0; i < bound_stride; ++i)
                plan[slots_ + start * bound_stride + i] = static_cast<std::int32_t>(
                    offsets_[std::min(start + std::size_t(i), order.size())] - offsets_[start]);
        route_plan_ = staging->upload(host);
        output_ids_ = cuda::empty({2 * slots_ + mmq::id_guard}, route_plan_.options());
        mmq::scatter_output_ids(route_plan_.data_ptr<std::int32_t>(), output_ids_.data_ptr<std::int32_t>(), slots_,
                                stream_);
        const auto quantize = [&](const GgmlQuantizedTensor& weight, const DenseTensor& input) {
            const bool half_input =
                input.scalar_type() == kFloat16 && reinterpret_cast<std::uintptr_t>(input.data_ptr()) % 8 == 0;
            auto values = half_input ? input.contiguous() : input.to(kFloat32).contiguous();
            auto packet = cuda::empty({int64_t(mmq::activation_bytes(slots_, weight.neuron_len))},
                                      source.options().dtype(kUInt8));
            mmq::quantize_scatter(values.data_ptr(), route_plan_.data_ptr<std::int32_t>(), packet.data_ptr(),
                                  weight.type, weight.neuron_len, rows.tokens, static_cast<int>(rows.routes), stream_,
                                  half_input);
            return packet;
        };
        gate_input_ = quantize(gate, gate_input);
        up_input_ = same_input_basis(gate, up) && mmq::same_activation_layout(gate.type, up.type)
                        ? gate_input_
                        : quantize(up, up_input);
    }

    std::size_t hidden_bytes(const GgmlQuantizedTensor& down, std::size_t first, std::size_t count) const {
        return mmq::activation_bytes(rows(first, count), down.neuron_len);
    }

    void reserve_arithmetic(const GgmlQuantizedTensor& gate, const GgmlQuantizedTensor& down,
                            std::span<const std::size_t> tile_ends, bool joined, bool float_output) {
        std::int64_t maximum = 0;
        std::size_t start = 0;
        for (const auto end : tile_ends) {
            maximum = std::max(maximum, rows(start, end - start));
            start = end;
        }
        // Down consumes the quantized activation only after the last Gate/Up
        // tile has read its products. The two phases use the same CUDA stream.
        const auto width = joined ? gate.out : 2 * gate.out;
        (void)scratch(maximum, float_output ? width : std::max(width, down.out));
    }

    const DenseTensor& hidden_workspace(std::int64_t bytes) {
        if (!hidden_.defined() || hidden_.numel() < bytes) {
            hidden_ = {};
            hidden_ = cuda::empty({bytes}, gate_input_.options().dtype(kUInt8));
        }
        return hidden_;
    }

    void gate_up(const GgmlQuantizedTensor& gate, const GgmlQuantizedTensor& up, const GgmlQuantizedTensor& down,
                 std::span<const DenseTensor> gate_images, std::span<const DenseTensor> up_images, std::size_t first,
                 std::int64_t max_rows, std::optional<double> limit, DenseTensor& activation,
                 const std::function<DenseTensor(const DenseTensor&)>& joined_activation) {
        const auto count = rows(first, gate_images.size());
        const auto width = joined_activation ? gate.out : 2 * gate.out;
        auto gu = scratch(count, width);
        product(gate, gate_images, first, max_rows, gate_input_, gu.data_ptr<float>(), width, true, direct_[0]);
        if (joined_activation) {
            auto hidden = joined_activation(gu);
            if (!hidden.defined() || hidden.device() != gu.device() || hidden.scalar_type() != kFloat32 ||
                !hidden.is_contiguous() || hidden.dim() != 2 || hidden.size(0) != count ||
                hidden.size(1) != down.neuron_len)
                throw std::invalid_argument("joined expert activation has incompatible output geometry");
            if (down.rotation)
                hidden = apply_rotation(*down.rotation, std::move(hidden));
            mmq::quantize(hidden.data_ptr<float>(), nullptr, activation.data_ptr(), down.type, down.neuron_len, count,
                          stream_);
            return;
        }
        product(up, up_images, first, max_rows, up_input_, gu.data_ptr<float>() + gate.out, width, true, direct_[1]);
        const auto cap = float(limit.value_or(0.0));
        if (!down.rotation) {
            mmq::swiglu_quantize(gu.data_ptr<float>(), activation.data_ptr(), down.type, down.neuron_len, count, cap,
                                 stream_);
        } else {
            auto hidden = cuda::empty({count, down.neuron_len}, gu.options());
            mmq::swiglu(gu.data_ptr<float>(), hidden.data_ptr<float>(), count, down.neuron_len, cap, stream_);
            hidden = apply_rotation(*down.rotation, std::move(hidden));
            mmq::quantize(hidden.data_ptr<float>(), nullptr, activation.data_ptr(), down.type, down.neuron_len, count,
                          stream_);
        }
    }

    void down(const GgmlQuantizedTensor& weight, std::span<const DenseTensor> images, std::size_t first,
              std::int64_t max_rows, const DenseTensor& activation, DenseTensor& pairs) {
        const auto count = rows(first, images.size());
        const bool direct_output = pairs.scalar_type() == kFloat32;
        auto output = direct_output ? pairs : scratch(count, weight.out);
        product(weight, images, first, max_rows, activation, output.data_ptr<float>(), weight.out, false, direct_[2],
                direct_output);
        if (!direct_output)
            mmq::scatter(output.data_ptr<float>(), pairs.data_ptr(),
                         output_ids_.data_ptr<std::int32_t>() + offsets_[first], count, weight.out, stream_);
    }

  private:
    std::int64_t rows(std::size_t first, std::size_t experts) const {
        return offsets_[first + experts] - offsets_[first];
    }

    DenseTensor scratch(std::int64_t count, std::int64_t width) {
        if (!products_.defined() || products_.numel() / width < count) {
            products_ = {};
            products_ = cuda::empty({count, width}, gate_input_.options().dtype(kFloat32));
        }
        if (products_.size(1) == width)
            return products_.narrow(0, 0, count);
        return products_.reshape({-1}).narrow(0, 0, count * width).reshape({count, width});
    }

    void product(const GgmlQuantizedTensor& weight, std::span<const DenseTensor> images, std::size_t first,
                 std::int64_t max_rows, const DenseTensor& activation, float* output, std::int64_t stride,
                 bool layer_packet, bool direct, bool direct_output = false) {
        std::array<const void*, mmq::group_capacity> addresses{};
        for (std::size_t i = 0; i < images.size(); ++i)
            addresses[i] = images[i].data_ptr();
        const auto expert_bytes = std::size_t(weight.row_bytes * weight.out);
        if (!direct) {
            // The contiguous scheduler masks end rows but may still read
            // past the final compressed matrix while filling a tile.
            const auto guard = 128 * ggml_type_size(weight.type);
            const auto bytes = static_cast<std::int64_t>(expert_bytes * images.size() + guard);
            if (!packed_.defined() || packed_.numel() < bytes)
                packed_ = cuda::empty({bytes}, gate_input_.options().dtype(kUInt8));
            mmq::Copy copy[3]{};
            std::copy_n(addresses.data(), images.size(), copy[0].source);
            copy[0].destination = packed_.data_ptr();
            copy[0].bytes = copy[0].stride = expert_bytes;
            copy[0].guard_bytes = guard;
            mmq::gather(copy, static_cast<int>(images.size()), stream_);
        }
        const auto* plan = route_plan_.data_ptr<std::int32_t>();
        mmq_.run({direct ? nullptr : packed_.data_ptr(), weight.type, weight.out, weight.neuron_len, expert_bytes,
                  static_cast<int>(images.size()), activation.data_ptr(),
                  plan + slots_ + first * (mmq::group_capacity + 1),
                  output_ids_.data_ptr<std::int32_t>() + (direct_output ? offsets_[first] : slots_),
                  rows(first, images.size()), max_rows, output, stride, direct ? addresses.data() : nullptr,
                  layer_packet ? slots_ : 0, layer_packet ? offsets_[first] : 0},
                 stream_);
    }

    std::int64_t slots_;
    std::vector<std::int64_t> offsets_;
    cudaStream_t stream_;
    std::array<bool, 3> direct_;
    DenseTensor route_plan_, output_ids_, gate_input_, up_input_, products_, hidden_, packed_;
    mmq::Context mmq_;
};
} // namespace

static DenseTensor project_prefill_moe_impl(const GgmlExpertBank& gate, const GgmlExpertBank& up,
                                            const GgmlExpertBank& down, const weights::ExpertRows& rows,
                                            const DenseTensor& input, std::optional<double> expert_swiglu_limit,
                                            const std::function<DenseTensor(const DenseTensor&)>& joined_activation) {
    const bool joined = bool(joined_activation);
    const auto& g = gate.image;
    const auto& u = up.image;
    const auto& d = down.image;
    if (rows.tokens <= 32 || rows.groups.empty() || rows.device_ids.defined() ||
        input.scalar_type() != (joined ? kFloat32 : kFloat16) || input.dim() != 2 || input.size(0) != rows.tokens ||
        !gate.cache || !up.cache || !down.cache || input.device() != gate.device() || input.device() != up.device() ||
        input.device() != down.device() || gate.experts != rows.experts || up.experts != rows.experts ||
        down.experts != rows.experts || g.neuron_len != input.size(1) || u.neuron_len != g.neuron_len ||
        u.out != g.out || g.out != d.neuron_len * (joined ? 2 : 1))
        return {};
    const bool use_mmq = rows.host_ids.defined() && rows.routes <= INT_MAX / rows.tokens &&
                         cuda::Executor::current().mmq().mode == KlMmqMode::Default &&
                         supports_mmq_prefill(g, input.get_device()) && supports_mmq_prefill(u, input.get_device()) &&
                         supports_mmq_prefill(d, input.get_device());
    if (!use_mmq && (joined || !compact_prefill_weight(g) || !compact_prefill_weight(u) || !compact_prefill_weight(d) ||
                     !grouped_f16_available(input.get_device())))
        return {};

    const cuda::DeviceGuard guard(input.get_device());
    const auto groups = std::span{rows.groups};
    const auto order = routed_prefill_order(groups);
    std::vector<std::size_t> mmq_tile_ends;
    if (use_mmq) {
        for (std::size_t begin = 0; begin < order.size();) {
            begin += routed_prefill_tile(groups, std::span{order}.subspan(begin), mmq::group_capacity).size();
            mmq_tile_ends.push_back(begin);
        }
    }
    const auto compute = cuda::current_stream(input.get_device());
    const auto stream = compute.stream();
    const std::array direct{use_mmq && direct_mmq_prefill(g, input.get_device()),
                            use_mmq && direct_mmq_prefill(u, input.get_device()),
                            use_mmq && direct_mmq_prefill(d, input.get_device())};
    const auto gathered = std::max(
        {direct[0] ? 0 : gate.expert_bytes, direct[1] ? 0 : up.expert_bytes, direct[2] ? 0 : down.expert_bytes});
    const auto shared_basis = same_input_basis(g, u);
    const auto source = input.contiguous();
    const auto gate_input = g.rotation ? apply_rotation(*g.rotation, source) : source;
    const auto up_input = shared_basis ? gate_input : (u.rotation ? apply_rotation(*u.rotation, source) : source);
    std::optional<RoutedMmqPrefill> mmq_plan;
    if (use_mmq) {
        try {
            mmq_plan.emplace(rows, order, g, u, source, gate_input, up_input, direct);
            // These outputs are reused by one arithmetic tile at a time.
            // Size the transfer waves against the space left after reserving
            // them, regardless of how many tiles share an upload.
            mmq_plan->reserve_arithmetic(g, d, mmq_tile_ends, joined, source.scalar_type() == kFloat32);
        } catch (const ResourceExhausted& error) {
            (void)cudaGetLastError();
            if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false))
                std::fprintf(stderr, "runtime_routed_prefill_fallback reason=mmq_setup detail=%s\n", error.what());
            return {};
        }
    }
    auto result = cuda::empty({rows.tokens * rows.routes, d.out}, source.options());
    const std::array banks{&gate, &up, &down};
    const std::array joined_banks{&gate, &down};
    const auto active =
        joined ? std::span<const GgmlExpertBank* const>{joined_banks} : std::span<const GgmlExpertBank* const>{banks};
    std::vector<GemmJob> jobs;
    struct Tile {
        std::size_t first;
        std::span<const std::size_t> indices;
        DenseTensor activation;
    };
    std::vector<Tile> tiles;
    const auto decoded_elements =
        use_mmq ? 0 : std::size_t(2 * g.out) * g.neuron_len + std::size_t(d.out) * d.neuron_len;
    const auto scratch = [&](std::size_t tokens) {
        return (use_mmq ? gathered : 0) +
               (use_mmq ? mmq::activation_bytes(tokens, d.neuron_len) +
                              (joined ? std::size_t(tokens) * d.neuron_len * sizeof(float) : 0) +
                              (d.rotation ? 2 * std::size_t(tokens) * d.neuron_len * sizeof(float) : 0)
                        : sizeof(std::uint16_t) *
                              (decoded_elements +
                               std::size_t(tokens) * ((shared_basis ? 1 : 2) * g.neuron_len + 3 * g.out + d.out)));
    };
    const auto prepare_wave = [&](const RoutedPrefillWave& current) {
        const auto begin = current.first;
        const auto wave = current.indices;
        auto boundary = std::upper_bound(mmq_tile_ends.begin(), mmq_tile_ends.end(), begin);
        tiles.clear();
        std::int64_t hidden_bytes = 0;
        for (std::size_t first = 0; first < wave.size();) {
            const auto tile = use_mmq ? wave.subspan(first, std::min(*boundary - (begin + first), wave.size() - first))
                                      : routed_prefill_tile(groups, wave.subspan(first), wave.size() - first);
            tiles.push_back({first, tile, {}});
            if (mmq_plan)
                hidden_bytes += mmq_plan->hidden_bytes(d, begin + first, tile.size());
            first += tile.size();
            if (use_mmq)
                ++boundary;
        }
        if (mmq_plan) {
            const auto& hidden = mmq_plan->hidden_workspace(hidden_bytes);
            std::int64_t offset = 0;
            for (auto& tile : tiles) {
                const auto bytes = mmq_plan->hidden_bytes(d, begin + tile.first, tile.indices.size());
                tile.activation = hidden.narrow(0, offset, bytes);
                offset += bytes;
            }
        }
    };
    const auto stage = [&](const weights::RoutedImages& weights, const RoutedPrefillWave& current) {
        jobs.clear();
        for (std::size_t i = 0; i < current.indices.size(); ++i) {
            const auto& group = groups[current.indices[i]];
            jobs.push_back({weights.images[i].data_ptr(), rows.indices().slots.data_ptr<std::int64_t>() + group.begin,
                            group.count});
        }
        auto plan =
            cuda::empty({static_cast<std::int64_t>(jobs.size() * sizeof(GemmJob))}, source.options().dtype(kUInt8));
        stage_grouped_jobs(jobs.data(), static_cast<GemmJob*>(plan.data_ptr()), jobs.size(), stream);
        return plan;
    };
    const auto gate_up = [&](const RoutedPrefillWave& current, std::span<weights::RoutedImages> images) {
        const auto begin = current.first;
        if (mmq_plan) {
            for (auto& tile : tiles) {
                const auto n = tile.indices.size();
                const auto up_images = joined ? std::span<const DenseTensor>{}
                                              : std::span<const DenseTensor>{images[1].images}.subspan(tile.first, n);
                mmq_plan->gate_up(g, u, d, std::span{images[0].images}.subspan(tile.first, n), up_images,
                                  begin + tile.first, groups[tile.indices.front()].count, expert_swiglu_limit,
                                  tile.activation, joined_activation);
            }
        } else {
            const auto gate_jobs = stage(images[0], current);
            const auto up_jobs = stage(images[1], current);
            for (auto& tile : tiles) {
                const auto batch = static_cast<std::int64_t>(tile.indices.size());
                const auto count = groups[tile.indices.front()].count;
                const auto* gate_plan = static_cast<const GemmJob*>(gate_jobs.data_ptr()) + tile.first;
                const auto* up_plan = static_cast<const GemmJob*>(up_jobs.data_ptr()) + tile.first;
                const auto gather = [&](const GemmJob* plan, const DenseTensor& x) {
                    auto gathered = cuda::empty({batch, count, g.neuron_len}, source.options());
                    grouped_gather_f16(plan, static_cast<int>(batch), count, g.neuron_len, x.data_ptr(), rows.routes,
                                       gathered.data_ptr(), stream);
                    return gathered;
                };
                const auto x = gather(gate_plan, gate_input);
                auto decoded = cuda::empty({batch, 2 * g.out, g.neuron_len}, source.options());
                const auto gate_matrix = decoded.narrow(1, 0, g.out);
                const auto up_matrix = decoded.narrow(1, g.out, g.out);
                const auto stride = 2 * g.out * g.neuron_len;
                grouped_decode_f16(g.type, gate_plan, static_cast<int>(batch), g.row_bytes, g.out, g.neuron_len,
                                   gate_matrix.data_ptr(), stream, stride);
                grouped_decode_f16(u.type, up_plan, static_cast<int>(batch), u.row_bytes, u.out, u.neuron_len,
                                   up_matrix.data_ptr(), stream, stride);
                const auto values = shared_basis
                                        ? cuda::bmm(x, decoded.transpose(1, 2))
                                        : cuda::cat({cuda::bmm(x, gate_matrix.transpose(1, 2)),
                                                     cuda::bmm(gather(up_plan, up_input), up_matrix.transpose(1, 2))},
                                                    -1);
                if (expert_swiglu_limit) {
                    tile.activation = cuda::expert_activation(
                        ::tyloi::ops::MlpActivation::silu_gated, values.narrow(-1, 0, g.out).contiguous(),
                        values.narrow(-1, g.out, g.out).contiguous(), *expert_swiglu_limit,
                        cuda::SwiGluExpression::sigmoid_product);
                } else {
                    tile.activation = cuda::empty({batch, count, g.out}, source.options());
                    gate_up_swiglu_f16(values.data_ptr(), batch * count, g.out, tile.activation.data_ptr(), 0, stream);
                }
            }
        }
    };
    const auto project_down = [&](const RoutedPrefillWave& current, const weights::RoutedImages& images) {
        const auto begin = current.first;
        if (mmq_plan) {
            for (const auto& tile : tiles)
                mmq_plan->down(d, std::span{images.images}.subspan(tile.first, tile.indices.size()), begin + tile.first,
                               groups[tile.indices.front()].count, tile.activation, result);
        } else {
            const auto down_jobs = stage(images, current);
            for (const auto& tile : tiles) {
                const auto batch = static_cast<std::int64_t>(tile.indices.size());
                const auto count = groups[tile.indices.front()].count;
                if (d.rotation)
                    apply_rotation_inplace(*d.rotation, tile.activation);
                auto decoded = cuda::empty({batch, d.out, d.neuron_len}, source.options());
                const auto* plan = static_cast<const GemmJob*>(down_jobs.data_ptr()) + tile.first;
                grouped_decode_f16(d.type, plan, static_cast<int>(batch), d.row_bytes, d.out, d.neuron_len,
                                   decoded.data_ptr(), stream);
                const auto projected = cuda::bmm(tile.activation, decoded.transpose(1, 2));
                grouped_scatter_f16(plan, static_cast<int>(batch), count, d.out, projected.data_ptr(),
                                    result.data_ptr(), stream);
            }
        }
    };
    RoutedPrefillStats stats;
    if (!run_routed_prefill(active, rows, order, source.options(), mmq_tile_ends, scratch, prepare_wave, gate_up,
                            project_down, stats))
        return {};
    if (const auto* trace = cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
        static std::atomic<bool> reported{false};
        static std::atomic<bool> reported_mmq{false};
        if (!(use_mmq ? reported_mmq : reported).exchange(true))
            std::fprintf(stderr,
                         "native_gguf_moe_prefill mmq=%d shared_input=%d overlap_down=1 upload_waves=%zu arenas=%zu "
                         "wave_experts=%zu\n",
                         int(use_mmq), int(shared_basis && (!use_mmq || mmq::same_activation_layout(g.type, u.type))),
                         stats.waves, stats.buffers, stats.capacity);
    }
    return result.reshape({rows.tokens, rows.routes, d.out});
}

DenseTensor project_prefill_moe(const GgmlExpertBank& gate, const GgmlExpertBank& up, const GgmlExpertBank& down,
                                const weights::ExpertRows& rows, const DenseTensor& input,
                                std::optional<double> expert_swiglu_limit) {
    return project_prefill_moe_impl(gate, up, down, rows, input, expert_swiglu_limit, {});
}

DenseTensor project_prefill_moe(const GgmlExpertBank& joined_gate_up, const GgmlExpertBank& down,
                                const weights::ExpertRows& rows, const DenseTensor& input,
                                const std::function<DenseTensor(const DenseTensor&)>& activate) {
    if (!activate)
        return {};
    return project_prefill_moe_impl(joined_gate_up, joined_gate_up, down, rows, input, std::nullopt, activate);
}

bool project_routed(std::span<const GgmlQuantizedTensor> images, const weights::ExpertRows& rows, std::size_t first,
                    const DenseTensor& input, DenseTensor& output, bool grouped_only) {
    const auto& indexes = input.dim() == 3 ? rows.indices().slots : rows.indices().inputs;
    const auto source = input.reshape({-1, input.size(-1)});
    if (project_routed_mmq(images, rows, first, source, indexes, output) ||
        project_routed_compact(images, rows, first, source, input.dim() == 3, output))
        return true;
    const auto project_one = [&](std::size_t i) {
        const auto& group = rows.groups[first + i];
        auto value = project(images[i], source.index_select(0, indexes.narrow(0, group.begin, group.count)));
        output.index_copy_(0, rows.indices().slots.narrow(0, group.begin, group.count), value);
    };
    if (input.scalar_type() == kFloat16 && rows.tokens > 32 && images.size() > 1 && images.size() <= 65535 &&
        source.is_contiguous() && reinterpret_cast<std::uintptr_t>(source.data_ptr()) % 16 == 0 &&
        grouped_routed_f16(images.front(), input.get_device())) {
        std::vector<GemmJob> jobs;
        std::vector<std::size_t> fallback;
        jobs.reserve(images.size());
        std::int64_t maximum = 0;
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto& image = images[i];
            const auto& group = rows.groups[first + i];
            if (!grouped_routed_f16_job(image, group.count)) {
                fallback.push_back(i);
                continue;
            }
            jobs.push_back(
                {image.packed.data_ptr(), rows.indices().slots.data_ptr<std::int64_t>() + group.begin, group.count});
            maximum = std::max(maximum, group.count);
        }
        if (jobs.size() > 1 && (!grouped_only || fallback.empty())) {
            const auto& weight = images.front();
            const auto stream = cuda::current_stream(input.get_device());
            auto plan =
                cuda::empty({static_cast<std::int64_t>(jobs.size() * sizeof(GemmJob))}, source.options().dtype(kUInt8));
            auto* device_jobs = static_cast<GemmJob*>(plan.data_ptr());
            stage_grouped_jobs(jobs.data(), device_jobs, jobs.size(), stream.stream());
            grouped_matmul_f16(weight.type, device_jobs, static_cast<int>(jobs.size()), maximum, weight.row_bytes,
                               weight.out, weight.neuron_len, source.data_ptr(), rows.routes, input.dim() == 3,
                               output.data_ptr(), stream.stream());
            for (const auto i : fallback)
                project_one(i);
            return true;
        }
    }
    if (grouped_only)
        return false;
    for (std::size_t i = 0; i < images.size(); ++i)
        project_one(i);
    return true;
}

bool supports_indexed_routed(const GgmlQuantizedTensor& weight) {
    if (weight.correction)
        return false;
    if (weight.type >= GGML_TYPE_TQ2_T && weight.type <= GGML_TYPE_TQK4) {
        const auto* enabled = cuda::env_lookup("TYLOINFER_GGUF_COMPACT_ROUTED");
        return !enabled || enabled[0] != '0';
    }
    switch (weight.type) {
#define SUPPORTED(name)                                                                                                \
    case GGML_TYPE_##name:                                                                                             \
        return true;
        TYLOINFER_GGUF_LEGACY_FORMATS(SUPPORTED)
#undef SUPPORTED
    case GGML_TYPE_PTQ1_0:
        return true;
    default:
        return false;
    }
}

namespace {
void project_indexed_prepared(const GgmlQuantizedTensor& weight, const DenseTensor& addresses,
                              const weights::ExpertRows& rows, const DenseTensor& activation, bool routed_input,
                              DenseTensor& output, bool preserve_missing) {
    const auto inputs = rows.tokens * (routed_input ? rows.routes : 1);
    if (!addresses.defined() || addresses.numel() != rows.experts || !supports_indexed_routed(weight) ||
        rows.tokens < 1 || rows.tokens > 32 || rows.routes <= 0 || (rows.tokens > 1 && !rows.device_groups.defined()) ||
        !activation.is_contiguous())
        throw std::invalid_argument("invalid indexed GGML routed projection");
    const auto stream = cuda::current_stream(activation.get_device());
    weight.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    addresses.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    activation.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    const auto* groups = rows.device_groups.defined() ? rows.device_groups.data_ptr<RouteGroup>() : nullptr;
    if (floating_codebook(weight)) {
        if ((activation.scalar_type() != kFloat16 && activation.scalar_type() != kFloat32) ||
            activation.numel() != inputs * weight.neuron_len)
            throw std::invalid_argument("compact indexed projection requires original activations");
        compact_project_indexed(CompactFormat(weight.type), addresses.data_ptr<std::uint64_t>(), weight.row_bytes,
                                rows.experts, weight.out, weight.neuron_len, rows.device_ids.data_ptr<std::int64_t>(),
                                groups, rows.tokens, rows.routes, activation.data_ptr(),
                                activation.scalar_type() == kFloat16 ? CompactInput::Float16 : CompactInput::Float32,
                                routed_input, output.data_ptr<float>(), preserve_missing, stream.stream());
        return;
    }
    if (activation.scalar_type() != kUInt8 || activation.nbytes() != inputs * q8_row_bytes(weight.neuron_len))
        throw std::invalid_argument("indexed integer projection requires packed Q8 activations");
    grouped_routed_matvec_q8(weight.type, addresses.data_ptr<std::uint64_t>(), weight.row_bytes, rows.experts,
                             weight.out, weight.neuron_len, rows.device_ids.data_ptr<std::int64_t>(), groups,
                             rows.tokens, rows.routes, activation.data_ptr(), routed_input, output.data_ptr<float>(),
                             stream.stream(), preserve_missing);
}
} // namespace

namespace {
const std::int8_t* indexed_rotation_signs(const GgmlInputRotation& rotation, const DenseTensor& input) {
    if (!rotation.signs_cpu.empty() &&
        (!rotation.signs_device.defined() || rotation.signs_device.device() != input.device() ||
         rotation.signs_device.numel() != input.size(-1)))
        throw std::invalid_argument("GGUF indexed rotation signs differ from the input");
    return rotation.signs_device.defined() ? rotation.signs_device.data_ptr<std::int8_t>() : nullptr;
}
} // namespace

DenseTensor prepare_indexed_input(const GgmlQuantizedTensor& weight, const DenseTensor& input,
                                  float* mapped_unrotated_input) {
    const auto dtype = input.scalar_type();
    if ((dtype != kFloat16 && dtype != kFloat32) || input.dim() != 2 || input.size(1) != weight.neuron_len)
        throw std::invalid_argument("indexed GGML projection requires a FP16 or FP32 matrix");
    ProjectionInputScope::Key key{floating_codebook(weight) ? &indexed_float_layout : &indexed_input_layout};
    if (const auto& rotation = weight.rotation; rotation) {
        (void)indexed_rotation_signs(*rotation, input);
        key.variant = rotation->block;
        key.basis = rotation->signs_cpu;
        // Canonical CPU signs describe an immutable loaded rotation. A
        // device-only transform can be shared only with that exact view.
        if (rotation->signs_cpu.empty() && rotation->signs_device.defined())
            key.device_basis = &rotation->signs_device;
    }
    if (!mapped_unrotated_input) {
        auto packet = ProjectionInputScope::find(input, key);
        if (!packet.empty())
            return packet.front();
    }
    auto source = input.contiguous();
    const auto columns = source.size(1);
    if (floating_codebook(weight)) {
        if (mapped_unrotated_input) {
            if (weight.rotation)
                throw std::invalid_argument("mapped indexed input requires an unrotated basis");
            auto packed = cuda::empty({static_cast<std::int64_t>(source.size(0) * q8_row_bytes(columns))},
                                      source.options().dtype(kUInt8));
            prepare_moe_input(source.data_ptr(), dtype == kFloat16 ? InputType::Float16 : InputType::Float32,
                              source.size(0), columns, source.stride(0), source.stride(1), packed.data_ptr(),
                              mapped_unrotated_input, cuda::current_stream(input.get_device()).stream());
        }
        if (weight.rotation)
            source = apply_rotation(*weight.rotation, source);
        return ProjectionInputScope::publish(input, key, {source}).front();
    }
    auto activation = cuda::empty({static_cast<std::int64_t>(source.size(0) * q8_row_bytes(columns))},
                                  source.options().dtype(kUInt8));
    const auto stream = cuda::current_stream(input.get_device());
    const auto type = dtype == kFloat16 ? InputType::Float16 : InputType::Float32;
    if (mapped_unrotated_input) {
        if (weight.rotation)
            throw std::invalid_argument("mapped indexed input requires an unrotated basis");
        prepare_moe_input(source.data_ptr(), type, source.size(0), columns, source.stride(0), source.stride(1),
                          activation.data_ptr(), mapped_unrotated_input, stream.stream());
        return ProjectionInputScope::publish(input, key, {activation}).front();
    }
    if (const auto& rotation = weight.rotation; rotation) {
        const auto* signs = indexed_rotation_signs(*rotation, source);
        if (try_prepare_rotated_moe_input(source.data_ptr(), type, source.size(0), columns, source.stride(0),
                                          source.stride(1), signs, rotation->block, activation.data_ptr(), nullptr,
                                          stream.stream()))
            return ProjectionInputScope::publish(input, key, {activation}).front();
        source = apply_rotation(*rotation, source);
    }
    if (dtype == kFloat16)
        quantize_input_f16(source.data_ptr(), source.size(0), columns, activation.data_ptr(), stream.stream());
    else
        quantize_input(source.data_ptr<float>(), source.size(0), columns, activation.data_ptr(), stream.stream());
    return ProjectionInputScope::publish(input, key, {activation}).front();
}

DenseTensor project_indexed(const GgmlQuantizedTensor& weight, const DenseTensor& addresses,
                            const weights::ExpertRows& rows, const DenseTensor& input) {
    const auto source = input.scalar_type() == kBFloat16 ? input.to(kFloat32) : input;
    auto activation = prepare_indexed_input(weight, source.reshape({-1, weight.neuron_len}));
    auto output = cuda::empty({rows.tokens, rows.routes, weight.out}, input.options().dtype(kFloat32));
    project_indexed_prepared(weight, addresses, rows, activation, input.dim() == 3, output, false);
    return output.to(input.scalar_type() == kBFloat16 ? kFloat16 : input.scalar_type());
}

DenseTensor try_prepare_indexed_situ_input(const GgmlQuantizedTensor& weight, const DenseTensor& gate_up, float beta,
                                           float linear_beta) {
    const auto columns = weight.neuron_len;
    if (floating_codebook(weight) || weight.rotation || !gate_up.is_cuda() || !gate_up.is_contiguous() ||
        gate_up.dim() != 3 || gate_up.scalar_type() != kFloat32 || columns <= 0 || columns > INT_MAX || columns % 32 ||
        gate_up.size(2) != 2 * columns || beta <= 0 || !std::isfinite(beta) || linear_beta < 0 ||
        !std::isfinite(linear_beta))
        return {};
    const auto rows = gate_up.numel() / (2 * columns);
    if (rows < 1 || rows > INT_MAX / columns)
        return {};
    auto packed = cuda::empty({static_cast<int64_t>(rows * q8_row_bytes(columns))}, gate_up.options().dtype(kUInt8));
    gate_up_situ_q8(gate_up.data_ptr<float>(), rows, columns, beta, linear_beta, packed.data_ptr(),
                    cuda::current_stream(gate_up.get_device()).stream());
    return packed;
}

void project_indexed_down(const GgmlQuantizedTensor& weight, const DenseTensor& addresses,
                          const weights::ExpertRows& rows, const DenseTensor& activation, DenseTensor& pairs,
                          bool preserve_missing) {
    project_indexed_prepared(weight, addresses, rows, activation, true, pairs, preserve_missing);
}

DenseTensor prepare_indexed_swiglu_input(const GgmlQuantizedTensor& weight, const DenseTensor& gate_up) {
    const auto width = weight.neuron_len;
    if (gate_up.dim() != 3 || gate_up.size(2) != 2 * width || gate_up.scalar_type() != kFloat16)
        throw std::invalid_argument("indexed SwiGLU requires a half Gate/Up matrix");
    const auto rows = gate_up.size(0) * gate_up.size(1);
    if (floating_codebook(weight) || weight.rotation) {
        auto hidden = cuda::empty({rows, width}, gate_up.options());
        gate_up_swiglu_f16(gate_up.data_ptr(), rows, width, hidden.data_ptr(), 0,
                           cuda::current_stream(gate_up.get_device()).stream());
        return prepare_indexed_input(weight, hidden);
    }
    auto packed = cuda::empty({static_cast<std::int64_t>(rows * q8_row_bytes(width))}, gate_up.options().dtype(kUInt8));
    gate_up_swiglu_q8_f16(gate_up.data_ptr(), rows, width, packed.data_ptr(), false,
                          cuda::current_stream(gate_up.get_device()).stream());
    return packed;
}

DenseTensor project_indexed_gate_up(const GgmlQuantizedTensor& gate, const GgmlQuantizedTensor& up,
                                    const GgmlQuantizedTensor& down, const DenseTensor& gate_addresses,
                                    const DenseTensor& up_addresses, const weights::ExpertRows& rows,
                                    const DenseTensor& gate_input, const DenseTensor& up_input) {
    const auto columns = gate.neuron_len;
    if (!(supports_indexed_routed(gate) && supports_indexed_routed(up) && columns == up.neuron_len &&
          gate.out == up.out && gate.out == down.neuron_len && gate_addresses.numel() == rows.experts &&
          up_addresses.numel() == rows.experts && rows.tokens >= 1 && rows.tokens <= 32 && rows.routes > 0 &&
          gate_input.is_contiguous() && up_input.is_contiguous() && up_input.device() == gate_input.device()))
        throw std::invalid_argument("invalid indexed GGML Gate/Up projection");

    const auto stream = cuda::current_stream(gate_input.get_device());
    const auto pairs = rows.tokens * rows.routes;
    if (floating_codebook(gate) || floating_codebook(up) || floating_codebook(down)) {
        auto first = cuda::empty({pairs, gate.out}, gate_input.options().dtype(kFloat32));
        auto second = cuda::empty_like(first);
        project_indexed_prepared(gate, gate_addresses, rows, gate_input, false, first, false);
        project_indexed_prepared(up, up_addresses, rows, up_input, false, second, false);
        auto hidden = cuda::empty({pairs, gate.out}, gate_input.options().dtype(kFloat16));
        materialize_moe_hidden(first.data_ptr<float>(), second.data_ptr<float>(), pairs, gate.out, true, 0,
                               hidden.data_ptr(), stream.stream());
        return prepare_indexed_input(down, hidden);
    }
    if (gate_input.scalar_type() != kUInt8 || up_input.scalar_type() != kUInt8 ||
        gate_input.nbytes() != rows.tokens * q8_row_bytes(columns) || up_input.nbytes() != gate_input.nbytes())
        throw std::invalid_argument("indexed integer Gate/Up requires packed Q8 activations");
    auto hidden = cuda::empty({static_cast<std::int64_t>(pairs * q8_row_bytes(gate.out))}, gate_input.options());
    gate.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    up.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    for (const auto& addresses : {gate_addresses, up_addresses})
        addresses.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    const auto* gate_table = gate_addresses.data_ptr<std::uint64_t>();
    const auto* up_table = up_addresses.data_ptr<std::uint64_t>();
    const auto* ids = rows.device_ids.data_ptr<std::int64_t>();
    const auto* groups = rows.device_groups.defined() ? rows.device_groups.data_ptr<RouteGroup>() : nullptr;
    const bool paired = gate.type == up.type && gate_input.data_ptr() == up_input.data_ptr();
    // Keep batched pairs on the smaller planar projection tile. Its
    // separate epilogue avoids the larger fused block at multi-row widths.
    if (paired && rows.tokens == 1 && !down.rotation &&
        try_gate_up_hidden_q8(gate.type, gate_table, up_table, gate.row_bytes, up.row_bytes, rows.experts, gate.out,
                              columns, ids, groups, rows.tokens, rows.routes, gate_input.data_ptr(), hidden.data_ptr(),
                              true, 0.0f, stream.stream()))
        return hidden;

    auto output = cuda::empty({2, pairs, gate.out}, gate_input.options().dtype(kFloat32));
    auto* first = output.data_ptr<float>();
    auto* second = first + output.numel() / 2;
    if (!paired || !try_gate_up_matvec_q8(gate.type, gate_table, up_table, gate.row_bytes, up.row_bytes, rows.experts,
                                          gate.out, columns, ids, groups, rows.tokens, rows.routes,
                                          gate_input.data_ptr(), first, second, stream.stream())) {
        grouped_routed_matvec_q8(gate.type, gate_table, gate.row_bytes, rows.experts, gate.out, columns, ids, groups,
                                 rows.tokens, rows.routes, gate_input.data_ptr(), false, first, stream.stream());
        grouped_routed_matvec_q8(up.type, up_table, up.row_bytes, rows.experts, up.out, columns, ids, groups,
                                 rows.tokens, rows.routes, up_input.data_ptr(), false, second, stream.stream());
    }
    if (const auto& rotation = down.rotation; rotation) {
        const auto* signs = indexed_rotation_signs(*rotation, output);
        if (try_quantize_rotated_moe_hidden(first, second, pairs, gate.out, true, 0.0f, signs, rotation->block,
                                            hidden.data_ptr(), stream.stream()))
            return hidden;
        auto materialized = cuda::empty({pairs, gate.out}, gate_input.options().dtype(kFloat16));
        materialize_moe_hidden(first, second, pairs, gate.out, true, 0.0f, materialized.data_ptr(), stream.stream());
        return prepare_indexed_input(down, materialized);
    }
    quantize_moe_hidden(first, second, pairs, gate.out, true, 0.0f, hidden.data_ptr(), stream.stream());
    return hidden;
}

::tyloi::DenseTensor project(const GgmlQuantizedTensor& w, ::tyloi::DenseTensor input, bool allow_mmq) {
    auto output = project_base(w, input, allow_mmq);
    if (w.correction)
        output = add_correction(*w.correction, input, std::move(output));
    return output;
}

bool can_prefill_residual(const GgmlQuantizedTensor& w, int64_t tokens, const ::tyloi::DenseTensor& residual) {
    return !original_input(w) && w.packed.defined() &&
           can_prefill_f16_residual(tokens, w.out, w.neuron_len, w.packed.device(), residual);
}

DenseTensor project_prefill_residual(const GgmlQuantizedTensor& weight, DenseTensor input,
                                     const DenseTensor& residual) {
    return project_base(weight, std::move(input), true, residual);
}

::tyloi::DenseTensor project_base(const GgmlQuantizedTensor& w, ::tyloi::DenseTensor input, bool allow_mmq) {
    return project_base(w, std::move(input), allow_mmq, {});
}

::tyloi::DenseTensor project_base(const GgmlQuantizedTensor& w, ::tyloi::DenseTensor input, bool allow_mmq,
                                  const ::tyloi::DenseTensor& prefill_residual) {
    if (input.dim() < 1 || input.size(-1) != w.neuron_len)
        throw std::runtime_error("GGML projection input width mismatch");
    auto shape = input.sizes().vec();
    shape.back() = w.out;
    // CUDA attention and sampling consume FP16/FP32 activations. BF16 norms
    // from a GGUF source must not propagate BF16 logits into the sampler.
    const auto dtype = input.scalar_type() == ::tyloi::kBFloat16 ? ::tyloi::kFloat16 : input.scalar_type();
    auto x = input.reshape({-1, w.neuron_len}).contiguous();
    if (w.rotation)
        x = apply_rotation(*w.rotation, x);
    if (prefill_residual.defined() &&
        (!allow_mmq || dtype != ::tyloi::kFloat16 || !can_prefill_residual(w, x.size(0), prefill_residual)))
        throw std::runtime_error("invalid GGML prefill residual projection");
    if (!w.packed.is_cuda())
        return ::tyloi::cuda::matmul(x.to(::tyloi::kFloat32), dequantize_stored(w).transpose(0, 1))
            .to(dtype)
            .reshape(shape);
    MfqCudaGuard guard(w.packed.get_device());
    if (!x.is_cuda() || x.get_device() != w.packed.get_device())
        throw std::runtime_error("GGML weight and input must share a device");
    const auto tokens = x.size(0);
    if (w.quad_storage_rows && tokens <= 32) {
        // x already has the input rotation; project() applies the correction
        // to the original activation once. Prepared base math must not reenter
        // that wrapper because its descriptor still carries either operation.
        auto base = w;
        base.rotation.reset();
        base.correction.reset();
        if (tokens == 1 || (quad_ready(base) && tyloi::cuda::gguf::supports_quad_small_m(base.type, tokens)) ||
            (!original_input(base) && !position_major_q8(base, tokens) && tiled_quad_window(base, tokens))) {
            const auto prepared = prepare_input({base}, x);
            return project_prepared(prepared, base).to(dtype).reshape(shape);
        }
        base.packed = canonical_packed(w);
        base.quad_storage_rows = 0;
        base.quad_row_begin = 0;
        return project_base(base, x, allow_mmq).to(dtype).reshape(shape);
    }
    const auto output_dtype = dtype == ::tyloi::kFloat16 ? ::tyloi::kFloat16 : ::tyloi::kFloat32;
    auto output = ::tyloi::cuda::empty({tokens, w.out}, w.packed.options().dtype(output_dtype));
    const auto stream = mfq_get_current_cuda_stream(w.packed.get_device());
    mfq_cuda_record_stream(w.packed, stream);
    mfq_cuda_record_stream(output, stream);
    if (prefill_residual.defined())
        mfq_cuda_record_stream(prefill_residual, stream);
    // Trellis weights decode to floating-point codebook entries. Preserve the
    // original activation instead of requantizing it to Q8 for a float dot.
    // Large prefill batches retain the tensor-core path below.
    if (w.type >= GGML_TYPE_TQ2_T && w.type <= GGML_TYPE_TQK4 && tokens <= 32) {
        auto source = x.scalar_type() == ::tyloi::kFloat16 ? x : x.to(::tyloi::kFloat32).contiguous();
        mfq_cuda_record_stream(source, stream);
        tyloi::cuda::gguf::compact_project(
            tyloi::cuda::gguf::CompactFormat(w.type), w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len,
            source.data_ptr(),
            source.scalar_type() == ::tyloi::kFloat16 ? tyloi::cuda::gguf::CompactInput::Float16
                                                      : tyloi::cuda::gguf::CompactInput::Float32,
            tokens, output.data_ptr(), output_dtype == ::tyloi::kFloat16, mfq_current_cuda_stream());
        return output.to(dtype).reshape(shape);
    }
    if (tokens <= 32) {
        auto source = x.scalar_type() == ::tyloi::kFloat16 ? x : x.to(::tyloi::kFloat32).contiguous();
        mfq_cuda_record_stream(source, stream);
        const bool interleaved = position_major_q8(w, tokens);
        const bool aligned_m1 = tokens == 1 && tyloi::cuda::gguf::prefers_m1_aligned(w.type);
        auto activation =
            ::tyloi::cuda::empty({static_cast<std::int64_t>(
                                     interleaved ? tyloi::cuda::gguf::interleaved_activation_bytes(tokens, w.neuron_len)
                                                 : tokens * tyloi::cuda::gguf::q8_row_bytes(w.neuron_len))},
                                 w.packed.options());
        mfq_cuda_record_stream(activation, stream);
        if (aligned_m1)
            tyloi::cuda::gguf::quantize_input_m1_aligned(source.data_ptr(), source.scalar_type() == ::tyloi::kFloat16,
                                                         w.neuron_len, activation.data_ptr(),
                                                         mfq_current_cuda_stream());
        else if (interleaved)
            tyloi::cuda::gguf::quantize_input_interleaved(source.data_ptr(), source.scalar_type() == ::tyloi::kFloat16,
                                                          tokens, w.neuron_len, activation.data_ptr(), nullptr,
                                                          mfq_current_cuda_stream());
        else if (source.scalar_type() == ::tyloi::kFloat16)
            tyloi::cuda::gguf::quantize_input_f16(source.data_ptr(), tokens, w.neuron_len, activation.data_ptr(),
                                                  mfq_current_cuda_stream());
        else
            tyloi::cuda::gguf::quantize_input(source.data_ptr<float>(), tokens, w.neuron_len, activation.data_ptr(),
                                              mfq_current_cuda_stream());
        if (aligned_m1)
            tyloi::cuda::gguf::matvec_m1_aligned(w.type, w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                                 activation.data_ptr(), output.data_ptr(),
                                                 output_dtype == ::tyloi::kFloat16, mfq_current_cuda_stream());
        else if (interleaved &&
                 tyloi::cuda::gguf::project_dense_split_window_q8(
                     w.type, w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len, activation.data_ptr(), tokens,
                     output.data_ptr(), output_dtype == ::tyloi::kFloat16, mfq_current_cuda_stream())) {
        } else if (interleaved)
            tyloi::cuda::gguf::matvec_interleaved(w.type, w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                                  activation.data_ptr(), tokens, output.data_ptr(),
                                                  output_dtype == ::tyloi::kFloat16, mfq_current_cuda_stream());
        else if (output_dtype == ::tyloi::kFloat16)
            tyloi::cuda::gguf::matvec_q8_f16(w.type, w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                             activation.data_ptr(), tokens, output.data_ptr(),
                                             mfq_current_cuda_stream());
        else
            tyloi::cuda::gguf::matvec_q8(w.type, w.packed.data_ptr(), w.row_bytes, w.out, w.neuron_len,
                                         activation.data_ptr(), tokens, output.data_ptr<float>(),
                                         mfq_current_cuda_stream());
    } else {
        namespace mmq = tyloi::cuda::gguf::mmq;
        const auto* mmq_setting = tyloi::cuda::env_lookup("TYLOINFER_GGUF_DENSE_MMQ");
        const auto* fast_setting = tyloi::cuda::prefill_tensorcore_setting();
        // Large prompts amortize decoding over many tokens. Keep MMQ for short
        // matrices and explicit non-MMQ reference calls. An explicit 1/0
        // permits enabling/disabling the reduced-accumulation GEMM mode.
        const bool fast_prefill = ((fast_setting && fast_setting[0] == '1') ||
                                   ((!fast_setting || fast_setting[0] == 'a') && tokens >= 512 && allow_mmq)) &&
                                  tyloi::cuda::gguf::grouped_f16_available(w.packed.get_device());
        const auto mmq_rows =
            fast_prefill ? 0 : tyloi::cuda::prefill_weight_rows(w.out, w.row_bytes, 128, w.packed.get_device());
        const auto final_rows = mmq_rows > 0 ? w.out % mmq_rows : 0;
        if (allow_mmq && (!mmq_setting || mmq_setting[0] != '0') && mmq_rows > 0 && tokens <= INT_MAX &&
            w.neuron_len <= INT_MAX && (dtype == ::tyloi::kFloat16 || dtype == ::tyloi::kFloat32) &&
            mmq::fits(w.type, mmq_rows, w.packed.get_device()) &&
            (!final_rows || mmq::fits(w.type, final_rows, w.packed.get_device()))) {
            const auto [activation, exponents] = GgufPrefillInputScope::prepare_mmq(x, int(w.type));
            auto result = output_dtype == ::tyloi::kFloat32
                              ? output
                              : ::tyloi::cuda::empty({tokens, w.out}, w.packed.options().dtype(::tyloi::kFloat32));
            const auto guard_bytes = std::size_t(128) * ggml_type_size(w.type);
            // The package may reuse an unchanged canonical weight image only
            // when the existing MMQ predicate proves complete row/K tiles.
            // Tile geometry, arithmetic, result layout and fixup remain exact.
            const bool direct =
                customized_mmq_direct_weights && !w.quad_storage_rows &&
                w.row_bytes == ggml_row_size(w.type, w.neuron_len) &&
                mmq::direct_fits(w.type, std::min(mmq_rows, w.out), w.neuron_len, w.packed.get_device()) &&
                (!final_rows || mmq::direct_fits(w.type, final_rows, w.neuron_len, w.packed.get_device()));
            auto weight =
                direct ? DenseTensor{}
                       : ::tyloi::cuda::empty({std::int64_t(mmq_rows * w.row_bytes + guard_bytes)}, w.packed.options());
            for (const auto& tensor : {result, weight})
                if (tensor.defined())
                    mfq_cuda_record_stream(tensor, stream);
            mmq::Context context;
            for (std::int64_t begin = 0; begin < w.out; begin += mmq_rows) {
                const auto count = std::min(mmq_rows, w.out - begin);
                const auto bytes = std::uint64_t(count) * w.row_bytes;
                const void* matrix = w.packed.data_ptr<std::uint8_t>() + begin * w.row_bytes;
                if (!direct) {
                    if (w.quad_storage_rows)
                        tyloi::cuda::gguf::unpack_quad_storage(
                            w.type, w.packed.data_ptr(), w.quad_storage_rows, w.neuron_len, w.quad_row_begin + begin,
                            count, nullptr, count, weight.data_ptr(), w.row_bytes, mfq_current_cuda_stream());
                    else
                        TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(weight.data_ptr(), matrix, bytes, cudaMemcpyDeviceToDevice,
                                                             mfq_current_cuda_stream()));
                    TYLOINFER_CUDA_CHECK(cudaMemsetAsync(weight.data_ptr<std::uint8_t>() + bytes, 0, guard_bytes,
                                                         mfq_current_cuda_stream()));
                    matrix = weight.data_ptr();
                }
                context.run({matrix, int(w.type), count, w.neuron_len, std::size_t(bytes), 1, activation.data_ptr(),
                             nullptr, nullptr, tokens, tokens, result.data_ptr<float>() + begin, w.out},
                            mfq_current_cuda_stream());
            }
            if (exponents.defined())
                tyloi::cuda::gguf::rescale_f32(result.data_ptr<float>(), exponents.data_ptr<std::int32_t>(), tokens,
                                               w.out, mfq_current_cuda_stream());
            if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH");
                trace && trace[0] == '1') {
                static std::atomic<bool> reported[GGML_TYPE_COUNT]{};
                if (!reported[int(w.type)].exchange(true, std::memory_order_relaxed))
                    std::fprintf(stderr,
                                 "native_gguf_dense_mmq actual_match=1 format=%d tokens=%lld rows=%lld columns=%lld "
                                 "scaled_fp32=%d tile_rows=%lld\n",
                                 int(w.type), static_cast<long long>(tokens), static_cast<long long>(w.out),
                                 static_cast<long long>(w.neuron_len), int(exponents.defined()),
                                 static_cast<long long>(mmq_rows));
            }
            return result.to(dtype).reshape(shape);
        }
        // Prefill shares each decoded tile across every token. Temporary weight
        // expansion is bounded and never changes permanent compressed storage.
        const bool half = dtype == ::tyloi::kFloat16;
        const auto* setting = tyloi::cuda::prefill_tensorcore_setting();
        const bool scaled_half = !half && dtype == ::tyloi::kFloat32 &&
                                 (fast_prefill || !setting || setting[0] != '0') &&
                                 tyloi::cuda::gguf::grouped_f16_available(w.packed.get_device());
        x = x.to(half ? ::tyloi::kFloat16 : ::tyloi::kFloat32).contiguous();
        const auto cached_exponents =
            fast_prefill && scaled_half ? prefill_cached_exponents(w) : ::tyloi::DenseTensor{};
        const bool fused_scaled = cached_exponents.defined();
        // Include both decoded and optional scaled source images. Direct BLAS
        // output removes the tile result and its strided copy for tensor cores.
        const auto workspace_row_bytes = std::uint64_t(w.neuron_len) * (half || fused_scaled ? 2 : 4) +
                                         (scaled_half && !fused_scaled ? std::uint64_t(w.neuron_len) * 2 : 0) +
                                         (!half && !scaled_half ? std::uint64_t(tokens) * 4 : 0) +
                                         (fast_prefill ? std::uint64_t(tokens) * 2 : 0);
        const auto tile_rows =
            tyloi::cuda::prefill_weight_rows(w.out, workspace_row_bytes, 32, w.packed.get_device(), true);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(mfq_current_cuda_stream(), &capture));
        // Graph warmup and capture must use the same streams and buffers.
        const bool pipelined = tile_rows < w.out && capture == cudaStreamCaptureStatusNone &&
                               !GraphAllocationPlan::current() && !GraphAllocationPlan::warming();
        const auto decoder = pipelined ? tyloi::cuda::stream_from_pool(false, w.packed.get_device()) : stream;
        const int buffers = pipelined ? 2 : 1;
        ::tyloi::DenseTensor tile[2], scaled_weight[2], weight_exponents[2], scaled_x, x_exponents;
        auto tile_output = fast_prefill && !half
                               ? ::tyloi::cuda::empty({tokens, tile_rows}, x.options().dtype(::tyloi::kFloat16))
                               : ::tyloi::DenseTensor{};
        if (tile_output.defined())
            mfq_cuda_record_stream(tile_output, stream);
        const auto pack_half =
            fast_prefill ? tyloi::cuda::gguf::pack_scaled_f16_unit : tyloi::cuda::gguf::pack_scaled_f16;
        std::optional<tyloi::cuda::Event> ready[2], consumed[2];
        for (int i = 0; i < buffers; ++i) {
            tile[i] = ::tyloi::cuda::empty({tile_rows, w.neuron_len},
                                           x.options().dtype(fused_scaled ? ::tyloi::kFloat16 : x.scalar_type()));
            mfq_cuda_record_stream(tile[i], stream);
            mfq_cuda_record_stream(tile[i], decoder);
            if (scaled_half && !fused_scaled) {
                scaled_weight[i] =
                    ::tyloi::cuda::empty({tile_rows, w.neuron_len}, x.options().dtype(::tyloi::kFloat16));
                weight_exponents[i] = ::tyloi::cuda::empty({tile_rows}, x.options().dtype(::tyloi::kInt32));
                for (const auto& tensor : {scaled_weight[i], weight_exponents[i]}) {
                    mfq_cuda_record_stream(tensor, stream);
                    mfq_cuda_record_stream(tensor, decoder);
                }
            }
            if (pipelined) {
                ready[i].emplace();
                consumed[i].emplace();
            }
        }
        const auto context = tyloi::cuda::default_context(w.packed.get_device());
        auto& blas = context->blas(mfq_current_cuda_stream());
        if (scaled_half && !(fast_prefill && GgufPrefillInputScope::lookup(x, scaled_x, x_exponents))) {
            scaled_x = ::tyloi::cuda::empty(x.sizes(), x.options().dtype(::tyloi::kFloat16));
            x_exponents = ::tyloi::cuda::empty({tokens}, x.options().dtype(::tyloi::kInt32));
            for (const auto& tensor : {scaled_x, x_exponents})
                mfq_cuda_record_stream(tensor, stream);
            pack_half(x.data_ptr<float>(), scaled_x.data_ptr(), x_exponents.data_ptr<std::int32_t>(), tokens,
                      w.neuron_len, mfq_current_cuda_stream());
        }
        if (pipelined) {
            tyloi::cuda::Event source_ready;
            source_ready.record(mfq_current_cuda_stream());
            TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(decoder.stream(), source_ready.get(), 0));
            mfq_cuda_record_stream(w.packed, decoder);
        }
        const auto prepare = [&](std::int64_t index) {
            const auto begin = index * tile_rows, count = std::min(tile_rows, w.out - begin);
            const int slot = int(index % buffers);
            if (fused_scaled) {
                const auto* e = cached_exponents.data_ptr<std::int32_t>() + begin;
                if (w.quad_storage_rows)
                    tyloi::cuda::gguf::decode_quad_rows_scaled(w.type, w.packed.data_ptr(), w.quad_storage_rows,
                                                               w.neuron_len, w.quad_row_begin + begin, count, e,
                                                               tile[slot].data_ptr(), decoder.stream());
                else
                    tyloi::cuda::gguf::dequantize_rows_scaled(
                        w.type, w.packed.data_ptr<std::uint8_t>() + begin * w.row_bytes, w.row_bytes, count,
                        w.neuron_len, e, tile[slot].data_ptr(), decoder.stream());
                mfq_cuda_record_stream(cached_exponents, decoder);
            } else if (w.quad_storage_rows)
                tyloi::cuda::gguf::decode_quad_rows(w.type, w.packed.data_ptr(), w.quad_storage_rows, w.neuron_len,
                                                    w.quad_row_begin + begin, count, nullptr, count,
                                                    tile[slot].data_ptr(), half, decoder.stream());
            else
                tyloi::cuda::gguf::dequantize_rows(w.type, w.packed.data_ptr<std::uint8_t>() + begin * w.row_bytes,
                                                   w.row_bytes, count, w.neuron_len, tile[slot].data_ptr(), half,
                                                   decoder.stream());
            if (scaled_half && !fused_scaled)
                pack_half(tile[slot].data_ptr<float>(), scaled_weight[slot].data_ptr(),
                          weight_exponents[slot].data_ptr<std::int32_t>(), count, w.neuron_len, decoder.stream());
            if (pipelined)
                ready[slot]->record(decoder.stream());
        };
        const auto tiles = (w.out + tile_rows - 1) / tile_rows;
        DenseTensor residual_scratch;
        for (int i = 0; i < buffers && i < tiles; ++i)
            prepare(i);
        for (std::int64_t index = 0; index < tiles; ++index) {
            const auto begin = index * tile_rows, count = std::min(tile_rows, w.out - begin);
            const int slot = int(index % buffers);
            if (pipelined)
                TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(mfq_current_cuda_stream(), ready[slot]->get(), 0));
            if (fast_prefill && half) {
                auto* destination = static_cast<std::uint8_t*>(output.data_ptr()) + begin * output.element_size();
                if (prefill_residual.defined()) {
                    prefill_f16_residual_tile(x, tile[slot], prefill_residual, output, begin, count, blas.get(),
                                              residual_scratch);
                } else
                    tyloi::cuda::gguf::prefill_gemm_f16_accum(x.data_ptr(), tile[slot].data_ptr(), nullptr, destination,
                                                              true, nullptr, nullptr, tokens, count, w.neuron_len,
                                                              w.out, blas.get(), mfq_current_cuda_stream());
            } else if (fast_prefill) {
                auto* destination = static_cast<std::uint8_t*>(output.data_ptr()) + begin * output.element_size();
                tyloi::cuda::gguf::prefill_gemm_f16_accum(
                    scaled_x.data_ptr(), fused_scaled ? tile[slot].data_ptr() : scaled_weight[slot].data_ptr(),
                    tile_output.data_ptr(), destination, output_dtype == ::tyloi::kFloat16,
                    x_exponents.data_ptr<std::int32_t>(),
                    fused_scaled ? cached_exponents.data_ptr<std::int32_t>() + begin
                                 : weight_exponents[slot].data_ptr<std::int32_t>(),
                    tokens, count, w.neuron_len, w.out, blas.get(), mfq_current_cuda_stream());
            } else if (half || scaled_half) {
                auto* destination = static_cast<std::uint8_t*>(output.data_ptr()) + begin * output.element_size();
                tyloi::cuda::gguf::prefill_gemm_f16(
                    scaled_half ? scaled_x.data_ptr() : x.data_ptr(),
                    scaled_half ? scaled_weight[slot].data_ptr() : tile[slot].data_ptr(), destination, half,
                    scaled_half ? x_exponents.data_ptr<std::int32_t>() : nullptr,
                    scaled_half ? weight_exponents[slot].data_ptr<std::int32_t>() : nullptr, tokens, count,
                    w.neuron_len, w.out, blas.get(), mfq_current_cuda_stream());
            } else
                output.slice(1, begin, begin + count)
                    .copy_(dense_projection(x, tile[slot].narrow(0, 0, count)).to(output_dtype));
            if (index + buffers < tiles) {
                if (pipelined) {
                    consumed[slot]->record(mfq_current_cuda_stream());
                    TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(decoder.stream(), consumed[slot]->get(), 0));
                }
                prepare(index + buffers);
            }
        }
        if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
            static std::atomic<bool> reported[GGML_TYPE_COUNT][2]{};
            if (!reported[int(w.type)][int(pipelined)].exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr,
                             "native_gguf_prefill_stream actual_match=1 format=%d M=%lld N=%lld K=%lld tile_rows=%lld "
                             "buffers=%d direct_output=%d f16_accum=%d fused_scale_decode=%d\n",
                             int(w.type), static_cast<long long>(tokens), static_cast<long long>(w.out),
                             static_cast<long long>(w.neuron_len), static_cast<long long>(tile_rows), buffers,
                             int(half || scaled_half), int(fast_prefill), int(fused_scaled));
        }
    }
    return output.to(dtype).reshape(shape);
}

} // namespace tyloi::cuda::gguf
