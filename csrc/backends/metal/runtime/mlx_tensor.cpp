#include "mlx_tensor.h"
#include "tyloinfer/channel_fp8.h"
#include "mlx_kernel_prepare.h"
#include "mlx_moe_ops.h"
#include "engine/backends/metal/native/env.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/tensor.h"
#include "engine/backends/metal/ops/projection/dense.h"
#include "engine/backends/metal/ops/rope/adjacent.h"
#include "engine/weights/memory.h"
#include "engine/backends/metal/ops/gguf/native/mlx_native_gguf.h"
#include "engine/backends/metal/ops/gguf/mlx_gguf_rotation.h"
#include "mlx_platform.h"
#include "engine/backends/metal/native/allocation.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace tyloi::metal {
namespace {

using mlx::core::Dtype;
using mlx::core::Shape;
using mlx::core::array;

std::atomic_bool g_predequantize_fp16{false};
thread_local unsigned int g_fp16_weight_scopes = 0;

template <typename Variant>
array materialize_weight_fp16(
    const Variant& weight,
    int output_size) {
    const auto row_ids = mlx::core::arange(
        0,
        output_size,
        1,
        mlx::core::int32);
    auto dense = std::visit(
        [&](const auto& value) -> array {
            using Weight = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<Weight, tyloi::Tensor>) {
                return tyloi::metal::array(
                    tyloi::metal::ops::cast(value, tyloi::ScalarType::float16));
            } else if constexpr (
                std::is_same_v<Weight, MlxMxWeight>
            ) {
                return value.dequantize(mlx::core::float16);
            } else {
                return value.embedding(
                    row_ids,
                    mlx::core::float16);
            }
        },
        weight);
    dense.eval();
    return dense;
}

template <typename Variant>
std::optional<array> unpack_quantized_weight(const Variant& weight, int output_size) {
    if (const auto* gguf = std::get_if<MlxGgufWeight>(&weight)) return gguf->dequantize();
    if (const auto* affine = std::get_if<MlxAffineWeight>(&weight)) return affine->dequantize();
    if (const auto* tq = std::get_if<MlxTqWeight>(&weight))
        return tq->embedding(mlx::core::arange(output_size, mlx::core::int32), mlx::core::float16);
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (const auto* packed = std::get_if<MlxNintWeight>(&weight)) return packed->embedding(mlx::core::arange(output_size, mlx::core::int32), mlx::core::float16);
    if (const auto* packed = std::get_if<MlxNint8ZeroWeight>(&weight)) return packed->embedding(mlx::core::arange(output_size, mlx::core::int32), mlx::core::float16);
    if (const auto* packed = std::get_if<MlxVqWeight>(&weight)) return packed->embedding(mlx::core::arange(output_size, mlx::core::int32), mlx::core::float16);
    if (const auto* packed = std::get_if<MlxFp8SqWeight>(&weight)) return packed->embedding(mlx::core::arange(output_size, mlx::core::int32), mlx::core::float16);
    if (const auto* packed = std::get_if<MlxMxfp4SqWeight>(&weight)) return packed->embedding(mlx::core::arange(output_size, mlx::core::int32), mlx::core::float16);
#endif
    return std::nullopt;
}

array dense_reference_matmul(
    const array& dense,
    const array& input) {
    auto source = input.dtype() == mlx::core::float16
        ? input
        : mlx::core::astype(
              input,
              mlx::core::float16);
    return mlx::core::matmul(source, mlx::core::transpose(dense));
}


} // namespace

void set_mlx_predequantize_fp16(bool enabled) noexcept {
    g_predequantize_fp16.store(enabled, std::memory_order_relaxed);
}

bool mlx_predequantize_fp16_enabled() noexcept {
    return g_fp16_weight_scopes > 0 || g_predequantize_fp16.load(std::memory_order_relaxed);
}

MlxFp16WeightScope::MlxFp16WeightScope(bool enabled) noexcept : enabled_(enabled) {
    if (enabled_) ++g_fp16_weight_scopes;
}
MlxFp16WeightScope::~MlxFp16WeightScope() {
    if (enabled_) --g_fp16_weight_scopes;
}

MlxChannelFp8Weight MlxChannelFp8Weight::from_blob(std::span<const std::uint8_t> blob) {
    namespace mx = mlx::core;
    const auto layout = channel_fp8::parse(reinterpret_cast<const std::byte*>(blob.data()), blob.size());
    const auto outputs = static_cast<int>(layout.outputs);
    const auto width = static_cast<int>(layout.width);
    if (width % 32)
        throw std::invalid_argument("Metal channel FP8 requires a weight width divisible by 32");

    auto values = array(mx::allocator::malloc(layout.scales - channel_fp8::header_bytes),
        {outputs, width / 4}, mx::uint32);
    std::memcpy(values.data<std::uint32_t>(), blob.data() + channel_fp8::header_bytes, values.nbytes());
    const auto dtype = layout.scale_kind == channel_fp8::ScaleKind::Bf16 ? mx::bfloat16
        : layout.scale_kind == channel_fp8::ScaleKind::F16 ? mx::float16 : mx::float32;
    auto scales = array(mx::allocator::malloc(layout.bytes - layout.scales), {outputs}, dtype);
    std::memcpy(scales.data<std::uint8_t>(), blob.data() + layout.scales, scales.nbytes());

    // E8M0 byte 127 contributes a factor of one. Apply the checkpoint's
    // actual per-channel scales after the product.
    auto units = mx::full(Shape{outputs, width / 32}, array(127, mx::uint8));
    units.eval();
    tyloi::metal::AllocationScope::record(values);
    tyloi::metal::AllocationScope::record(scales);
    tyloi::metal::AllocationScope::record(units);
    return MlxChannelFp8Weight(std::move(values), std::move(units), std::move(scales), layout.dynamic_activations);
}

MlxChannelFp8Weight::MlxChannelFp8Weight(array values, array unit_scales,
    array channel_scales, bool dynamic_activations)
    : values_(std::move(values)), unit_scales_(std::move(unit_scales)),
      channel_scales_(std::move(channel_scales)), dynamic_activations_(dynamic_activations) {
    for (const auto* value : {&values_, &unit_scales_, &channel_scales_}) {
        auto weight = tyloi::metal::tensor(*value);
        tyloi::weights::observe_weight(weight);
        const auto storage = weight.backings();
        backings_.insert(backings_.end(), storage.begin(), storage.end());
    }
}

MlxChannelFp8Weight::Activation MlxChannelFp8Weight::quantize(const array& input) {
    namespace mx = mlx::core;
    if (input.ndim() == 0 || input.size() == 0)
        throw std::invalid_argument("Metal channel FP8 activation must be non-empty");
    const auto width = input.shape(-1);
    const auto rows = static_cast<int>(input.size() / width);
    const auto flat = mx::reshape(input, {rows, width});
    if (input.dtype() != mx::bfloat16 || rows < 64 || rows > std::numeric_limits<int>::max() / 256 ||
        !mx::metal::is_available()) {
        const auto x = mx::astype(flat, mx::float32);
        const auto scales = mx::maximum(mx::max(mx::abs(x), -1, true), array(1e-12f)) / array(448.f);
        const auto dtype = input.dtype() == mx::float32 ? mx::float32 : mx::bfloat16;
        return {mx::from_fp8(mx::to_fp8(mx::clip(x / scales, array(-448.f), array(448.f))), dtype), scales};
    }

    static const auto kernel = mx::fast::metal_kernel(
        "tylo_channel_fp8_quantize_rows", {"x"}, {"q", "scales"}, R"METAL(
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const ulong base = ulong(row) * K;
        float largest = 1e-12f;
        for (uint k = tid; k < K; k += 256u)
            largest = max(largest, abs(float(x[base + k])));
        largest = simd_max(largest);
        threadgroup float maxima[8];
        if (thread_index_in_simdgroup == 0u)
            maxima[simdgroup_index_in_threadgroup] = largest;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        largest = 1e-12f;
        for (uint group = 0u; group < 8u; ++group) largest = max(largest, maxima[group]);
        const float scale = largest / 448.0f;
        if (tid == 0u) scales[row] = scale;
        for (uint k = tid; k < K; k += 256u) {
            const float v = clamp(float(x[base + k]) / scale, -448.0f, 448.0f);
            const int exp = int((as_type<uint>(abs(v)) >> 23) & 255u) - 130;
            const float step = as_type<float>(uint(max(exp, -9) + 127) << 23);
            q[base + k] = bfloat(rint(v / step) * step);
        }
        )METAL", "", true, false, CompileOptions(static_cast<int>(MathMode::Safe)));
    auto packed = kernel({flat}, {{rows, width}, {rows, 1}}, {mx::bfloat16, mx::float32},
        {rows * 256, 1, 1}, {256, 1, 1}, {{"K", width}}, std::nullopt, false, {});
    return {std::move(packed[0]), std::move(packed[1])};
}

array MlxChannelFp8Weight::product(const array& source) const {
    namespace mx = mlx::core;
    if (source.dtype() == mx::bfloat16 && source.shape(0) >= 4096 &&
        mlx_apple_chip_starts_with("Apple M5") && !mlx_metal_nax_disabled()) {
        const auto expanded = values_.nbytes() * 2;
        const auto active = mx::get_active_memory(), limit = mx::get_memory_limit();
        if (expanded <= (256u << 20) && active < limit && expanded <= (limit - active) / 4) {
            // The 8-bit checkpoint remains resident. Dense prefill consumes
            // this projection's temporary expansion and releases it.
            const auto dense = mx::from_fp8(mx::view(values_, mx::uint8), mx::bfloat16);
            return mx::matmul(source, mx::transpose(dense));
        }
    }
    return mx::quantized_matmul(source, values_, unit_scales_, std::nullopt, true, 32, 8, "mxfp8");
}

array MlxChannelFp8Weight::matmul(const array& input) const {
    namespace mx = mlx::core;
    if (input.ndim() == 0 || input.shape(-1) != input_size())
        throw std::invalid_argument("Metal channel FP8 input width mismatch");
    auto output_shape = input.shape();
    output_shape.back() = output_size();
    if (input.size() == 0) return mx::zeros(output_shape, input.dtype());
    if (dynamic_activations_) return matmul(input, quantize(input));

    const auto dtype = input.dtype() == mx::float32 ? mx::float32 : mx::bfloat16;
    const auto source = mx::astype(mx::reshape(input, {-1, input_size()}), dtype);
    const auto result = product(source);
    return mx::reshape(mx::astype(mx::astype(result, mx::float32) *
        mx::astype(channel_scales_, mx::float32), input.dtype()), output_shape);
}

array MlxChannelFp8Weight::matmul(const array& input, const Activation& activation) const {
    namespace mx = mlx::core;
    auto shape = input.shape();
    shape.back() = output_size();
    const auto projected = product(activation.values);
    if (input.dtype() == mx::bfloat16 && projected.shape(0) >= 64 &&
        projected.size() <= std::size_t(std::numeric_limits<int>::max()) && mx::metal::is_available()) {
        static const auto kernel = mx::fast::metal_kernel(
            "tylo_channel_fp8_scale_product", {"x", "token", "channel"}, {"y"}, R"METAL(
            const uint i = thread_position_in_grid.x;
            y[i] = bfloat((float(x[i]) * token[i / N]) * float(channel[i % N]));
            )METAL", "", true, false, CompileOptions(static_cast<int>(MathMode::Safe)));
        return kernel({projected, activation.scales, channel_scales_}, {shape}, {mx::bfloat16},
            {static_cast<int>(projected.size()), 1, 1}, {256, 1, 1}, {{"N", output_size()}},
            std::nullopt, false, {}).front();
    }
    const auto result = mx::astype(projected, mx::float32) * activation.scales *
        mx::astype(channel_scales_, mx::float32);
    return mx::reshape(mx::astype(result, input.dtype()), shape);
}

std::optional<array> MlxChannelFp8Weight::fused_swiglu(const MlxChannelFp8Weight& up, const array& input) const {
    namespace mx = mlx::core;
    if (!dynamic_activations_ || !up.dynamic_activations_ || input.dtype() != mx::bfloat16 ||
        input.ndim() < 2 || input.shape(-1) != input_size() || input_size() != up.input_size() ||
        output_size() != up.output_size() || !mx::metal::is_available())
        return std::nullopt;
    const auto rows = input.size() / input_size();
    const auto count = rows * output_size();
    if (rows < 64 || count > std::size_t(std::numeric_limits<int>::max())) return std::nullopt;
    const auto activation = quantize(input);
    const auto gate_product = product(activation.values);
    const auto up_product = up.product(activation.values);
    auto shape = input.shape();
    shape.back() = output_size();
    static const auto kernel = mx::fast::metal_kernel(
        "tylo_channel_fp8_scale_swiglu", {"gate", "up", "token", "gc", "uc"}, {"y"}, R"METAL(
        const uint i = thread_position_in_grid.x;
        const uint row = i / N;
        const uint col = i % N;
        const float g = float(bfloat((float(gate[i]) * token[row]) * float(gc[col])));
        const float u = float(bfloat((float(up[i]) * token[row]) * float(uc[col])));
        y[i] = bfloat((g / (1.0f + exp(-g))) * u);
        )METAL", "", true, false, CompileOptions(static_cast<int>(MathMode::Safe)));
    return kernel({gate_product, up_product, activation.scales, channel_scales_, up.channel_scales_},
        {shape}, {mx::bfloat16}, {static_cast<int>(count), 1, 1}, {256, 1, 1},
        {{"N", output_size()}}, std::nullopt, false, {}).front();
}

array MlxChannelFp8Weight::embedding(const array& rows, Dtype dtype) const {
    namespace mx = mlx::core;
    const auto values = mx::from_fp8(mx::view(mx::take(values_, rows, 0), mx::uint8), mx::float32);
    const auto scales = mx::expand_dims(mx::astype(mx::take(channel_scales_, rows, 0), mx::float32), -1);
    return mx::astype(values * scales, dtype);
}



#if TYLOINFER_ENABLE_MFQ_COMPAT
MlxLinear::MlxLinear(MlxNintWeight weight)
    : weight_(weight), input_size_(weight.input_size()), output_size_(weight.output_size()) {}
MlxLinear::MlxLinear(MlxNint8ZeroWeight weight)
    : weight_(weight), input_size_(weight.input_size()), output_size_(weight.output_size()) {}
MlxLinear::MlxLinear(MlxVqWeight weight)
    : weight_(weight), input_size_(weight.input_size()), output_size_(weight.output_size()) {}
MlxLinear::MlxLinear(MlxFp8SqWeight weight)
    : weight_(weight), input_size_(weight.input_size()), output_size_(weight.output_size()) {}
MlxLinear::MlxLinear(MlxMxfp4SqWeight weight)
    : weight_(weight), input_size_(weight.input_size()), output_size_(weight.output_size()) {}
#endif

namespace {
using StorageList = std::vector<std::shared_ptr<tyloi::TensorStorage>>;
void append_backings(StorageList& result, const tyloi::Tensor& value) {
    auto items = value.backings();
    result.insert(result.end(), items.begin(), items.end());
}
void append_backings(StorageList& result, const array& value) {
    auto items = tyloi::metal::backings(value);
    result.insert(result.end(), items.begin(), items.end());
}
}

std::vector<std::shared_ptr<tyloi::TensorStorage>> MlxLinear::backings() const {
    return std::visit([](const auto& weight) { return weight.backings(); }, weight_);
}
std::vector<std::shared_ptr<tyloi::TensorStorage>> MlxTqWeight::backings() const {
    StorageList result;
    append_backings(result, words_); append_backings(result, descriptors_); append_backings(result, scales_);
    return result;
}
std::vector<std::shared_ptr<tyloi::TensorStorage>> MlxGgufWeight::backings() const {
    StorageList result;
    append_backings(result, bytes_);
    if (planes_) for (const auto& plane : *planes_) append_backings(result, plane);
    if (native_) for (const auto& plane : native_->planes) append_backings(result, plane);
    if (mixed_layout_) append_backings(result, *mixed_layout_);
    if (rotation_) append_backings(result, rotation_->signs);
    return result;
}
std::vector<std::shared_ptr<tyloi::TensorStorage>> MlxAffineWeight::backings() const {
    StorageList result;
    append_backings(result, values_); append_backings(result, scales_); append_backings(result, biases_);
    if (native_) for (const auto& plane : native_->planes) append_backings(result, plane);
    return result;
}
#if TYLOINFER_ENABLE_MFQ_COMPAT
std::vector<std::shared_ptr<tyloi::TensorStorage>> MlxNintWeight::backings() const {
    StorageList result;
    for (const auto& item : {q_packed_, sub_scale_, sub_min_, row_metadata_}) append_backings(result, item);
    return result;
}
std::vector<std::shared_ptr<tyloi::TensorStorage>> MlxNint8ZeroWeight::backings() const {
    StorageList result;
    append_backings(result, q_); append_backings(result, scales_);
    return result;
}
std::vector<std::shared_ptr<tyloi::TensorStorage>> MlxVqWeight::backings() const {
    StorageList result;
    for (const auto& item : {indices_packed_, state_packed_, aux_packed_, anchors_, codebooks_,
            scale_lut_, state_to_codebank_, bank_ids_, rotation_signs_, parameters_,
            residual_codebook_, residual_first_, residual_second_}) append_backings(result, item);
    return result;
}
std::vector<std::shared_ptr<tyloi::TensorStorage>> MlxFp8SqWeight::backings() const {
    StorageList result;
    for (const auto& item : {blob_, row_q_, row_symbol_byte_offsets_, palette_values_, palette_quads_, palette_pairs_})
        append_backings(result, item);
    return result;
}
std::vector<std::shared_ptr<tyloi::TensorStorage>> MlxMxfp4SqWeight::backings() const {
    StorageList result;
    for (const auto& item : {blob_, row_q_, row_symbol_byte_offsets_, row_auxiliary_}) append_backings(result, item);
    return result;
}
#endif

MlxLinear::MlxLinear(MlxTqWeight weight)
    : weight_(weight), input_size_(weight.input_size()), output_size_(weight.output_size()) {}
MlxLinear::MlxLinear(MlxGgufWeight weight)
    : weight_(weight), input_size_(weight.input_size()), output_size_(weight.output_size()) {}
MlxLinear::MlxLinear(MlxAffineWeight weight)
    : weight_(weight), input_size_(weight.input_size()), output_size_(weight.output_size()) {
    std::get<MlxAffineWeight>(weight_).prepare_native();
}


MlxLinear::MlxLinear(MlxMxWeight weight)
    : input_size_(weight.input_size()),
      output_size_(weight.output_size()),
      weight_(std::move(weight)) {}


MlxLinear::MlxLinear(MlxChannelFp8Weight weight)
    : weight_(weight), input_size_(weight.input_size()), output_size_(weight.output_size()) {}

MlxLinear::MlxLinear(array weight)
    : weight_(tyloi::metal::tensor(std::move(weight))) {
    const auto& dense = std::get<tyloi::Tensor>(weight_);
    if (dense.dim() != 2) {
        throw std::runtime_error("dense linear weight must have rank two");
    }
    output_size_ = dense.size(0);
    input_size_ = dense.size(1);
}

std::optional<array> MlxLinear::greedy_argmax(
    const array& input) const {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (const auto* weight = std::get_if<MlxNintWeight>(&weight_)) return weight->greedy_argmax(input);
#endif
    return std::nullopt;
}

array MlxLinear::project_rows(const array& input, const array& rows) const {
    namespace mx = mlx::core;
    if (const auto* weight = gguf_weight_ref())
        return mx::matmul(mx::astype(input, mx::float32), mx::transpose(weight->embedding(rows, mx::float32)));
    if (const auto* weight = dense_weight_ref())
        return mx::matmul(mx::astype(input, mx::float32), mx::transpose(mx::astype(mx::take(*weight, rows, 0), mx::float32)));
    return mx::astype(mx::take((*this)(input), rows, -1), mx::float32);
}

array MlxLinear::operator()(const array& input) const {
    if (input.ndim() == 0 || input.shape(-1) != input_size_)
        throw std::runtime_error("linear input width mismatch");
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (const auto* weight = std::get_if<MlxNintWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxNint8ZeroWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxVqWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxFp8SqWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxMxfp4SqWeight>(&weight_)) return weight->matmul(input);
#endif
    if (const auto* weight = std::get_if<MlxTqWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxGgufWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxAffineWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxChannelFp8Weight>(&weight_)) return weight->matmul(input);
    if (mlx_reference_enabled())
        if (auto dense = unpack_quantized_weight(weight_, output_size_))
            return dense_reference_matmul(*dense, input);
    if (const auto* weight = std::get_if<MlxMxWeight>(&weight_)) {
        auto result = weight->matmul(input);
        return input.dtype() == mlx::core::bfloat16 && result.dtype() != input.dtype()
            ? mlx::core::astype(result, input.dtype()) : result;
    }
    return tyloi::metal::array(tyloi::metal::ops::dense_project(
        tyloi::metal::tensor(input), std::get<tyloi::Tensor>(weight_)));
}

array MlxLinear::moe_shared(
    const array& input,
    const array& routed_pairs,
    const array& route_weights,
    const array& gate_logits) const {
    return moe_weighted_reduce_shared_gate(
        routed_pairs,
        route_weights,
        (*this)(input),
        gate_logits);
}

void MlxLinear::prepare_grouped_row_matmul(int group_count) const {
    if (!tq_weight_ref() && !gguf_weight_ref()) return;
    if (auto* preparation = MlxKernelPreparation::current()) preparation->collect([&] {
        for (const auto rows : preparation->row_buckets())
            for (auto dtype : {mlx::core::float16, mlx::core::float32})
                preparation->add(grouped_row_matmul(
                    mlx::core::zeros(Shape{rows, group_count, input_size_}, dtype), group_count));
    });
}

array MlxLinear::grouped_row_matmul(
    const array& input,
    int group_count) const {
    if (group_count <= 0 ||
        input.ndim() < 2 ||
        input.shape(-2) != group_count ||
        input.shape(-1) != input_size_ ||
        output_size_ % group_count != 0) {
        throw std::runtime_error(
            "grouped-row linear shape/group mismatch");
    }
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (const auto* weight = std::get_if<MlxNintWeight>(&weight_)) {
        if (auto output = weight->grouped_row_matmul(input, group_count)) return *output;
    }
    if (const auto* weight = std::get_if<MlxNint8ZeroWeight>(&weight_)) return weight->grouped_row_matmul(input, group_count);
#endif
    if (const auto* tq = std::get_if<MlxTqWeight>(&weight_)) return tq->grouped_row_matmul(input, group_count);
    if (const auto* gguf = std::get_if<MlxGgufWeight>(&weight_)) return gguf->grouped_row_matmul(input, group_count);
    if (mlx_reference_enabled()) {
        if (auto dense = unpack_quantized_weight(
                weight_, output_size_)) {
            auto source = input.dtype() == mlx::core::float16
                ? input
                : mlx::core::astype(
                      input,
                      mlx::core::float16);
            const auto grouped_weight = mlx::core::reshape(
                *dense,
                Shape{
                    group_count,
                    output_size_ / group_count,
                    input_size_,
                });
            return mlx::core::sum(
                mlx::core::expand_dims(source, -2)
                    * grouped_weight,
                -1);
        }
    }
    if (const auto* packed =
            std::get_if<MlxMxWeight>(&weight_);
        packed != nullptr && packed->bits() == 8) {
        return packed->grouped_row_matmul(
            input,
            group_count);
    }
    if (const auto* weight =
            std::get_if<tyloi::Tensor>(&weight_)) {
        const auto* dense = &tyloi::metal::array(*weight);
        auto source = input;
        if (source.dtype() != dense->dtype()) {
            source = mlx::core::astype(
                source,
                dense->dtype());
        }
        const std::array<std::int64_t, 3> shape{
            group_count, output_size_ / group_count, input_size_};
        const auto grouped = tyloi::metal::ops::reshape(*weight, shape);
        const auto& grouped_weight = tyloi::metal::array(grouped);
        return mlx::core::sum(
            mlx::core::expand_dims(source, -2) *
                grouped_weight,
            -1);
    }

    // The fallback intentionally stays on the original packed representation:
    // project each input group, then keep the output rows assigned to that
    // group. This keeps correctness for uncommon O-LoRA weight formats.
    const auto complete = (*this)(input);
    const int output_per_group =
        output_size_ / group_count;
    std::vector<array> pieces;
    pieces.reserve(
        static_cast<std::size_t>(group_count));
    for (int group = 0; group < group_count; ++group) {
        auto selected = mlx::core::take(
            complete,
            group,
            complete.ndim() - 2);
        Shape starts(
            static_cast<std::size_t>(selected.ndim()),
            0);
        Shape stops = selected.shape();
        starts.back() = group * output_per_group;
        stops.back() = (group + 1) * output_per_group;
        pieces.push_back(
            mlx::core::slice(
                selected,
                starts,
                stops));
    }
    return mlx::core::stack(pieces, input.ndim() - 2);
}

array MlxLinear::grouped_row_matmul_inverse_rope(
    const array& value,
    int group_count,
    const array& cosine,
    const array& sine,
    int head_dimension,
    int rotary_dimension) const {
    if (value.ndim() != 4 ||
        group_count <= 0 ||
        head_dimension <= 0 ||
        rotary_dimension <= 0 ||
        rotary_dimension > head_dimension ||
        rotary_dimension % 2 != 0 ||
        value.shape(-1) != head_dimension ||
        value.shape(-2) * head_dimension != group_count * input_size_) {
        throw std::runtime_error(
            "inverse-RoPE grouped-row linear shape/group mismatch");
    }
    const int batch = value.shape(0);
    const int tokens = value.shape(1);
    const auto grouped_shape = Shape{
        batch,
        tokens,
        group_count,
        input_size_,
    };
    auto grouped = mlx::core::reshape(value, grouped_shape);

    if (const auto* packed = std::get_if<MlxMxWeight>(&weight_)) {
        const auto rows = static_cast<std::int64_t>(batch) * tokens;
        const bool block32_eligible =
            packed->scale_column_block_size() == 32 &&
            rows == 1 &&
            (value.dtype() == mlx::core::float32 || value.dtype() == mlx::core::float16);
        const bool block128_eligible =
            packed->scale_column_block_size() == 128 &&
            rows >= 1 && rows <= 6;
        if (packed->bits() == 8 &&
            cosine.ndim() == 2 &&
            cosine.shape(0) == rows &&
            (block32_eligible || block128_eligible)) {
            return packed->grouped_row_matmul_inverse_rope(
                grouped,
                group_count,
                cosine,
                sine,
                head_dimension,
                rotary_dimension);
        }
    }

    // Adjacent RoPE treats rotary_dimension as a suffix width, matching
    // DeepSeek's decoupled-RoPE layout while preserving the leading content
    // channels in the same kernel dispatch.
    auto unrotated = tyloi::metal::ops::adjacent_rope(
        value,
        rotary_dimension,
        cosine,
        sine,
        true);
    return grouped_row_matmul(
        mlx::core::reshape(std::move(unrotated), grouped_shape),
        group_count);
}

std::optional<MlxGroupedLinearWeightRef>
MlxLinear::grouped_weight_ref() const noexcept {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (const auto* weight = std::get_if<MlxNintWeight>(&weight_)) return MlxGroupedLinearWeightRef{weight};
    if (const auto* weight = std::get_if<MlxNint8ZeroWeight>(&weight_)) return MlxGroupedLinearWeightRef{weight};
    if (const auto* weight = std::get_if<MlxVqWeight>(&weight_)) return MlxGroupedLinearWeightRef{weight};
    if (const auto* weight = std::get_if<MlxFp8SqWeight>(&weight_)) return MlxGroupedLinearWeightRef{weight};
    if (const auto* weight = std::get_if<MlxMxfp4SqWeight>(&weight_)) return MlxGroupedLinearWeightRef{weight};
#endif
    if (mlx_reference_enabled()) {
        if (const auto* packed =
                std::get_if<MlxMxWeight>(&weight_)) {
            if (packed->bits() == 8 &&
                (packed->scale_row_block_size() != 128 ||
                 packed->scale_column_block_size() != 128)) {
                return std::nullopt;
            }
            return MlxGroupedLinearWeightRef{packed};
        }
        return std::nullopt;
    }
    if (const auto* packed =
            std::get_if<MlxMxWeight>(&weight_)) {
        return MlxGroupedLinearWeightRef{packed};
    }
    if (const auto* dense =
            std::get_if<tyloi::Tensor>(&weight_)) {
        return MlxGroupedLinearWeightRef{&tyloi::metal::array(*dense)};
    }
    return std::nullopt;
}


const MlxMxWeight* MlxLinear::mx_weight_ref() const noexcept {
    return std::get_if<MlxMxWeight>(&weight_);
}

#if TYLOINFER_ENABLE_MFQ_COMPAT
const MlxNintWeight* MlxLinear::nint_weight_ref() const noexcept {
    return std::get_if<MlxNintWeight>(&weight_);
}
#endif

const MlxTqWeight* MlxLinear::tq_weight_ref() const noexcept {
    return std::get_if<MlxTqWeight>(&weight_);
}

const MlxAffineWeight* MlxLinear::affine_weight_ref() const noexcept {
    return std::get_if<MlxAffineWeight>(&weight_);
}

const MlxGgufWeight* MlxLinear::gguf_weight_ref() const noexcept {
    return std::get_if<MlxGgufWeight>(&weight_);
}

void MlxLinear::prepare_grouped_gguf() {
    if (auto* weight = std::get_if<MlxGgufWeight>(&weight_)) weight->prepare_grouped();
}

const MlxChannelFp8Weight* MlxLinear::channel_fp8_weight_ref() const noexcept {
    return std::get_if<MlxChannelFp8Weight>(&weight_);
}

const array* MlxLinear::dense_weight_ref() const noexcept {
    const auto* dense = std::get_if<tyloi::Tensor>(&weight_);
    return dense ? &tyloi::metal::array(*dense) : nullptr;
}

void MlxLinear::materialize_fp16() {
    if (std::holds_alternative<MlxChannelFp8Weight>(weight_)) return;
    if (std::holds_alternative<MlxAffineWeight>(weight_)) return;
    if (std::holds_alternative<MlxGgufWeight>(weight_)) return;
    if (std::holds_alternative<MlxTqWeight>(weight_)) return;
    if (const auto* dense = std::get_if<tyloi::Tensor>(&weight_);
        dense && (!g_fp16_weight_scopes || tyloi::metal::array(*dense).dtype() == mlx::core::float16)) return;
    auto dense = materialize_weight_fp16(weight_, output_size_);
    weight_ = tyloi::metal::tensor(std::move(dense));
    tyloi::weights::observe_weight(std::get<tyloi::Tensor>(weight_));
}

#if TYLOINFER_ENABLE_MFQ_COMPAT
MlxEmbedding::MlxEmbedding(MlxNintWeight weight)
    : weight_(weight), vocabulary_size_(weight.output_size()), hidden_size_(weight.input_size()) {}
MlxEmbedding::MlxEmbedding(MlxNint8ZeroWeight weight)
    : weight_(weight), vocabulary_size_(weight.output_size()), hidden_size_(weight.input_size()) {}
MlxEmbedding::MlxEmbedding(MlxVqWeight weight)
    : weight_(weight), vocabulary_size_(weight.output_size()), hidden_size_(weight.input_size()) {}
MlxEmbedding::MlxEmbedding(MlxFp8SqWeight weight)
    : weight_(weight), vocabulary_size_(weight.output_size()), hidden_size_(weight.input_size()) {}
MlxEmbedding::MlxEmbedding(MlxMxfp4SqWeight weight)
    : weight_(weight), vocabulary_size_(weight.output_size()), hidden_size_(weight.input_size()) {}
#endif

MlxEmbedding::MlxEmbedding(MlxTqWeight weight)
    : weight_(weight), vocabulary_size_(weight.output_size()), hidden_size_(weight.input_size()) {}
MlxEmbedding::MlxEmbedding(MlxGgufWeight weight)
    : weight_(weight), vocabulary_size_(weight.output_size()), hidden_size_(weight.input_size()) {}
MlxEmbedding::MlxEmbedding(MlxAffineWeight weight)
    : weight_(weight), vocabulary_size_(weight.output_size()), hidden_size_(weight.input_size()) {}


MlxEmbedding::MlxEmbedding(MlxMxWeight weight)
    : vocabulary_size_(weight.output_size()),
      hidden_size_(weight.input_size()),
      weight_(std::move(weight)) {}

MlxEmbedding::MlxEmbedding(array weight)
    : weight_(tyloi::metal::tensor(std::move(weight))) {
    const auto& dense = std::get<tyloi::Tensor>(weight_);
    if (dense.dim() != 2) {
        throw std::runtime_error("dense embedding weight must have rank two");
    }
    vocabulary_size_ = dense.size(0);
    hidden_size_ = dense.size(1);
}

void MlxEmbedding::materialize_fp16() {
    if (std::holds_alternative<MlxAffineWeight>(weight_)) return;
    if (std::holds_alternative<MlxGgufWeight>(weight_)) return;
    if (std::holds_alternative<MlxTqWeight>(weight_)) return;
    if (const auto* dense = std::get_if<tyloi::Tensor>(&weight_);
        dense && (!g_fp16_weight_scopes || tyloi::metal::array(*dense).dtype() == mlx::core::float16)) return;
    auto dense = materialize_weight_fp16(weight_, vocabulary_size_);
    weight_ = tyloi::metal::tensor(std::move(dense));
    tyloi::weights::observe_weight(std::get<tyloi::Tensor>(weight_));
}

Dtype MlxEmbedding::preferred_activation_dtype() const noexcept {
    if (activation_dtype_) return *activation_dtype_;
    if (const auto* weight = std::get_if<MlxAffineWeight>(&weight_)) return weight->activation_dtype();
    return mlx::core::float16;
}

void MlxEmbedding::set_activation_dtype(Dtype dtype) {
    if (dtype != mlx::core::bfloat16 && dtype != mlx::core::float16 && dtype != mlx::core::float32)
        throw std::invalid_argument("embedding activation precision must be floating point");
    activation_dtype_ = dtype;
}

array MlxEmbedding::operator()(
    const array& token_ids,
    Dtype dtype) const {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (const auto* weight = std::get_if<MlxNintWeight>(&weight_)) return weight->embedding(token_ids, dtype);
    if (const auto* weight = std::get_if<MlxNint8ZeroWeight>(&weight_)) return weight->embedding(token_ids, dtype);
    if (const auto* weight = std::get_if<MlxVqWeight>(&weight_)) return weight->embedding(token_ids, dtype);
    if (const auto* weight = std::get_if<MlxFp8SqWeight>(&weight_)) return weight->embedding(token_ids, dtype);
    if (const auto* weight = std::get_if<MlxMxfp4SqWeight>(&weight_)) return weight->embedding(token_ids, dtype);
#endif
    if (const auto* tq = std::get_if<MlxTqWeight>(&weight_)) return tq->embedding(token_ids, dtype);
    if (const auto* gguf = std::get_if<MlxGgufWeight>(&weight_)) return gguf->embedding(token_ids, dtype);
    if (const auto* affine = std::get_if<MlxAffineWeight>(&weight_)) return affine->embedding(token_ids, dtype);
    if (const auto* packed = std::get_if<MlxMxWeight>(&weight_)) {
        auto result = packed->embedding(
            token_ids,
            dtype == mlx::core::bfloat16
                ? mlx::core::float16
                : dtype);
        return result.dtype() == dtype
            ? result
            : mlx::core::astype(result, dtype);
    }
    auto ids = token_ids;
    if (ids.dtype() != mlx::core::int32 && ids.dtype() != mlx::core::int64) {
        ids = mlx::core::astype(ids, mlx::core::int32);
    }
    auto result = tyloi::metal::array(tyloi::metal::ops::dense_embedding(
        tyloi::metal::tensor(std::move(ids)), std::get<tyloi::Tensor>(weight_)));
    return result.dtype() == dtype
        ? result
        : mlx::core::astype(result, dtype);
}

array MlxEmbedding::project(const array& input) const {
    if (input.ndim() == 0 || input.shape(-1) != hidden_size_) {
        throw std::runtime_error(
            "embedding projection input width mismatch");
    }
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (const auto* weight = std::get_if<MlxNintWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxNint8ZeroWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxVqWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxFp8SqWeight>(&weight_)) return weight->matmul(input);
    if (const auto* weight = std::get_if<MlxMxfp4SqWeight>(&weight_)) return weight->matmul(input);
#endif
    if (const auto* tq = std::get_if<MlxTqWeight>(&weight_)) return tq->matmul(input);
    if (const auto* gguf = std::get_if<MlxGgufWeight>(&weight_)) return gguf->matmul(input);
    if (const auto* affine = std::get_if<MlxAffineWeight>(&weight_)) return affine->matmul(input);
    if (mlx_reference_enabled()) {
        if (auto dense = unpack_quantized_weight(
                weight_, vocabulary_size_)) {
            return dense_reference_matmul(*dense, input);
        }
    }
    if (const auto* packed = std::get_if<MlxMxWeight>(&weight_)) {
        return packed->matmul(input);
    }
    return tyloi::metal::array(tyloi::metal::ops::dense_project(
        tyloi::metal::tensor(input), std::get<tyloi::Tensor>(weight_)));
}

} // namespace tyloi::metal
