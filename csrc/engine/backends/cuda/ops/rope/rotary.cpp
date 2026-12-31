#include "engine/backends/cuda/ops/attention/launch.h"
#include "engine/backends/cuda/kernels/rope/raw.h"

#include <stdexcept>
#include <algorithm>
#include <climits>
#include <cmath>
#include <utility>
#include <vector>

namespace raw = tyloi::cuda::rope_raw;
using RotaryProjectionLayout = raw::Layout;
using RotaryNormalizedProjection = raw::Projection;
using RotaryNormalizedGroup = raw::Group;

static tyloi::cuda::NumericType raw_type(const tyloi::tensor::DenseTensor& value) {
    return value.scalar_type() == tyloi::tensor::kFloat32 ? tyloi::cuda::NumericType::f32
                                                          : tyloi::cuda::NumericType::f16;
}

tyloi::tensor::DenseTensor rope_ext_cuda(tyloi::tensor::DenseTensor, tyloi::tensor::DenseTensor, double, int64_t,
                                         tyloi::tensor::DenseTensor);

void qsa_pool_rotary_cache_cuda(const tyloi::tensor::DenseTensor& index, const tyloi::tensor::DenseTensor& weight,
                                const tyloi::tensor::DenseTensor& positions, const tyloi::tensor::DenseTensor& cache,
                                const tyloi::tensor::DenseTensor& frequencies, const tyloi::tensor::DenseTensor& axes,
                                const tyloi::tensor::DenseTensor& output, int64_t pool, int64_t maximum,
                                int64_t rotary_maximum, double eps, double attention_factor) {

    if (!(index.is_cuda() && index.dim() == 3 && index.size(0) == 1 && index.size(2) > 0 &&
          index.size(2) <= (index.scalar_type() == tyloi::tensor::kInt16 ? 258 : 256) &&
          (index.scalar_type() == tyloi::tensor::kFloat16 || index.scalar_type() == tyloi::tensor::kFloat32 ||
           index.scalar_type() == tyloi::tensor::kInt16) &&
          pool > 0 && pool <= INT_MAX && maximum > 0 && maximum <= index.size(1) && maximum <= INT_MAX &&
          rotary_maximum > 0 && rotary_maximum <= INT_MAX && std::isfinite(eps) && eps >= 0 &&
          std::isfinite(attention_factor) && attention_factor > 0))
        throw std::runtime_error("invalid pooled rotary geometry");
    if (!(cache.device() == index.device() && cache.is_contiguous() && cache.dim() == 1 && cache.numel() > 0 &&
          cache.numel() <= 32 && cache.scalar_type() == tyloi::tensor::kInt64 && positions.device() == index.device() &&
          positions.is_contiguous() && positions.dim() >= 1 && positions.dim() <= 3 &&
          positions.size(-1) == cache.numel() && (positions.dim() < 3 || positions.size(1) == 1) &&
          (positions.scalar_type() == tyloi::tensor::kInt32 || positions.scalar_type() == tyloi::tensor::kInt64)))
        throw std::runtime_error("invalid pooled rotary positions");
    if (!(output.device() == index.device() && output.is_contiguous() && output.dim() == 3 && output.size(0) == 1 &&
          output.size(1) >= (maximum + pool - 1) / pool && output.size(2) == index.size(2) &&
          output.scalar_type() == index.scalar_type() && weight.device() == index.device() && weight.is_contiguous() &&
          weight.scalar_type() == tyloi::tensor::kFloat32 &&
          weight.numel() == index.size(2) - (index.scalar_type() == tyloi::tensor::kInt16 ? 2 : 0) &&
          frequencies.device() == index.device() && frequencies.is_contiguous() &&
          frequencies.scalar_type() == tyloi::tensor::kFloat32 && frequencies.dim() == 1 && frequencies.numel() > 0 &&
          frequencies.numel() <= (index.size(2) - (index.scalar_type() == tyloi::tensor::kInt16 ? 2 : 0)) / 2 &&
          axes.device() == index.device() && axes.is_contiguous() && axes.scalar_type() == tyloi::tensor::kInt32 &&
          axes.sizes() == frequencies.sizes()))
        throw std::runtime_error("invalid pooled rotary storage");
    MfqCudaGuard guard(index.device());
    const int width = int(index.size(2)) - (index.scalar_type() == tyloi::tensor::kInt16 ? 2 : 0);
    raw::Pool args{index.data_ptr(),
                   weight.data_ptr<float>(),
                   positions.data_ptr(),
                   cache.data_ptr<int64_t>(),
                   frequencies.data_ptr<float>(),
                   axes.data_ptr<int32_t>(),
                   output.data_ptr(),
                   int(cache.numel()),
                   width,
                   int(pool),
                   int(maximum),
                   int(rotary_maximum),
                   int(frequencies.numel()),
                   positions.dim() == 1 ? 1 : int(positions.size(0)),
                   float(eps),
                   index.stride(1),
                   index.stride(2),
                   positions.scalar_type() == tyloi::tensor::kInt64,
                   false,
                   attention_factor,
                   index.scalar_type() == tyloi::tensor::kFloat16 ? raw::PoolType::f16
                   : index.scalar_type() == tyloi::tensor::kInt16 ? raw::PoolType::affine
                                                                  : raw::PoolType::f32};
    raw::pool(args, mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_pool_rotary_cuda(const tyloi::tensor::DenseTensor& index, const tyloi::tensor::DenseTensor& weight,
                          const tyloi::tensor::DenseTensor& positions, const tyloi::tensor::DenseTensor& frequencies,
                          const tyloi::tensor::DenseTensor& axes, const tyloi::tensor::DenseTensor& output,
                          int64_t pool, int64_t rotary_maximum, double eps, double attention_factor,
                          const tyloi::tensor::DenseTensor& completion_position,
                          const tyloi::tensor::DenseTensor& first_position, bool complete_only) {

    if (!(index.is_cuda() && index.dim() == 3 && index.size(0) == 1 && index.size(1) > 0 && index.size(1) <= INT_MAX &&
          index.size(2) > 0 && index.size(2) <= (index.scalar_type() == tyloi::tensor::kInt16 ? 258 : 256) &&
          pool > 0 && pool <= INT_MAX && index.size(1) % pool == 0 &&
          (index.scalar_type() == tyloi::tensor::kFloat16 || index.scalar_type() == tyloi::tensor::kFloat32 ||
           index.scalar_type() == tyloi::tensor::kInt16) &&
          rotary_maximum > 0 && rotary_maximum <= INT_MAX && std::isfinite(eps) && eps >= 0 &&
          std::isfinite(attention_factor) && attention_factor > 0))
        throw std::runtime_error("invalid compact pooled rotary geometry");
    const int64_t tokens = index.size(1) / pool;
    if (!(positions.device() == index.device() && positions.is_contiguous() && positions.dim() >= 1 &&
          positions.dim() <= 3 && positions.size(-1) == tokens && (positions.dim() < 3 || positions.size(1) == 1) &&
          (positions.scalar_type() == tyloi::tensor::kInt32 || positions.scalar_type() == tyloi::tensor::kInt64) &&
          output.device() == index.device() && output.is_contiguous() && output.dim() == 3 && output.size(0) == 1 &&
          output.size(1) == tokens && output.size(2) == index.size(2) && output.scalar_type() == index.scalar_type() &&
          weight.device() == index.device() && weight.is_contiguous() &&
          weight.scalar_type() == tyloi::tensor::kFloat32 &&
          weight.numel() == index.size(2) - (index.scalar_type() == tyloi::tensor::kInt16 ? 2 : 0) &&
          frequencies.device() == index.device() && frequencies.is_contiguous() &&
          frequencies.scalar_type() == tyloi::tensor::kFloat32 && frequencies.dim() == 1 && frequencies.numel() > 0 &&
          frequencies.numel() <= (index.size(2) - (index.scalar_type() == tyloi::tensor::kInt16 ? 2 : 0)) / 2 &&
          axes.device() == index.device() && axes.is_contiguous() && axes.scalar_type() == tyloi::tensor::kInt32 &&
          axes.sizes() == frequencies.sizes()))
        throw std::runtime_error("invalid compact pooled rotary storage");
    const auto position_axes = positions.dim() == 1 ? 1 : positions.size(0);
    if ((complete_only && !completion_position.defined()) ||
        (completion_position.defined() &&
         (tokens != 1 || completion_position.device() != index.device() || !completion_position.is_contiguous() ||
          completion_position.scalar_type() != tyloi::tensor::kInt64 || completion_position.numel() != 1)) ||
        (first_position.defined() &&
         (!completion_position.defined() || first_position.device() != index.device() ||
          !first_position.is_contiguous() || first_position.scalar_type() != tyloi::tensor::kInt64 ||
          first_position.numel() != 4 || (position_axes != 1 && position_axes != 3))))
        throw std::runtime_error("invalid compact pooled rotary completion position");
    MfqCudaGuard guard(index.device());
    const int width = int(index.size(2)) - (index.scalar_type() == tyloi::tensor::kInt16 ? 2 : 0);
    raw::Pool args{index.data_ptr(),
                   weight.data_ptr<float>(),
                   positions.data_ptr(),
                   completion_position.defined() ? completion_position.data_ptr<int64_t>() : nullptr,
                   frequencies.data_ptr<float>(),
                   axes.data_ptr<int32_t>(),
                   output.data_ptr(),
                   int(tokens),
                   width,
                   int(pool),
                   int(index.size(1)),
                   int(rotary_maximum),
                   int(frequencies.numel()),
                   positions.dim() == 1 ? 1 : int(positions.size(0)),
                   float(eps),
                   index.stride(1),
                   index.stride(2),
                   positions.scalar_type() == tyloi::tensor::kInt64,
                   true,
                   attention_factor,
                   index.scalar_type() == tyloi::tensor::kFloat16 ? raw::PoolType::f16
                   : index.scalar_type() == tyloi::tensor::kInt16 ? raw::PoolType::affine
                                                                  : raw::PoolType::f32,
                   first_position.defined() ? first_position.data_ptr<int64_t>() : nullptr,
                   complete_only};
    raw::pool(args, mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
}

tyloi::tensor::DenseTensor prepare_rotary_shared_angles(const RotaryNormalizedProjection& p,
                                                        const tyloi::tensor::DenseTensor& like) {

    auto angles = ::tyloi::cuda::empty({int64_t(p.batches), int64_t(p.tokens), int64_t(p.pairs), 2},
                                       like.options().dtype(tyloi::tensor::kFloat32));
    const auto count = angles.numel() / 2;
    raw::angles(p, reinterpret_cast<float2*>(angles.data_ptr<float>()), count, mfq_current_cuda_stream());
    return angles;
}

bool same_rotary_angles(const RotaryNormalizedProjection& a, const RotaryNormalizedProjection& b) {
    return a.positions == b.positions && a.wide_positions == b.wide_positions && a.frequencies == b.frequencies &&
           a.selected_axes == b.selected_axes && a.tokens == b.tokens && a.pairs == b.pairs && a.axes == b.axes &&
           a.batches == b.batches && a.maximum == b.maximum;
}

static std::pair<tyloi::tensor::DenseTensor, RotaryNormalizedProjection>
prepare_rotary_normalized(tyloi::tensor::DenseTensor input, tyloi::tensor::DenseTensor weight,
                          tyloi::tensor::DenseTensor positions, tyloi::tensor::DenseTensor frequencies,
                          tyloi::tensor::DenseTensor axes, int64_t maximum, double eps,
                          tyloi::tensor::DenseTensor key_cache, tyloi::tensor::DenseTensor cache_positions,
                          tyloi::tensor::DenseTensor projected_value, tyloi::tensor::DenseTensor value_cache) {
    const auto half_or_float = [](const auto& x) {
        return x.scalar_type() == tyloi::tensor::kFloat16 || x.scalar_type() == tyloi::tensor::kFloat32;
    };
    const auto integer = [](const auto& x) {
        return x.scalar_type() == tyloi::tensor::kInt32 || x.scalar_type() == tyloi::tensor::kInt64;
    };
    if (!(input.is_cuda() && input.dim() == 4 && half_or_float(input) && weight.is_cuda() &&
          weight.device() == input.device() && weight.is_contiguous() &&
          weight.scalar_type() == tyloi::tensor::kFloat32 && weight.dim() == 1 && weight.numel() == input.size(3)))
        throw std::runtime_error("normalized rotary input/weight mismatch");
    const auto batches = input.size(0), tokens = input.size(1), heads = input.size(2), width = input.size(3);
    if (!(batches > 0 && tokens > 0 && heads > 0 && width > 0 && width <= INT_MAX && tokens <= INT_MAX &&
          heads <= INT_MAX && input.numel() / width <= INT_MAX && maximum > 0 && maximum <= INT_MAX &&
          std::isfinite(eps) && eps >= 0))
        throw std::runtime_error("normalized rotary geometry/epsilon mismatch");
    if (!(positions.is_cuda() && positions.device() == input.device() && positions.is_contiguous() &&
          integer(positions) && positions.dim() >= 1 && positions.dim() <= 3 && positions.size(-1) == tokens))
        throw std::runtime_error("normalized rotary positions mismatch");
    const auto position_axes = positions.dim() == 1 ? 1 : positions.size(0);
    const auto position_batches = positions.dim() < 3 ? 1 : positions.size(1);
    if (!(position_axes > 0 && position_axes <= INT_MAX && position_batches <= INT_MAX &&
          (position_batches == 1 || position_batches == batches) && frequencies.is_cuda() && axes.is_cuda() &&
          frequencies.device() == input.device() && axes.device() == input.device() && frequencies.is_contiguous() &&
          axes.is_contiguous() && frequencies.scalar_type() == tyloi::tensor::kFloat32 &&
          axes.scalar_type() == tyloi::tensor::kInt32 && frequencies.dim() == 1 &&
          frequencies.sizes() == axes.sizes() && frequencies.numel() > 0 && frequencies.numel() <= width / 2))
        throw std::runtime_error("normalized rotary frequency/axis mismatch");
    if (!(key_cache.defined() == cache_positions.defined() && projected_value.defined() == value_cache.defined() &&
          (!value_cache.defined() || key_cache.defined())))
        throw std::runtime_error("normalized rotary cache arguments must be complete");
    int64_t capacity = 0;
    if (key_cache.defined()) {
        if (!(key_cache.is_cuda() && key_cache.device() == input.device() && key_cache.is_contiguous() &&
              key_cache.scalar_type() == tyloi::tensor::kFloat16 && key_cache.dim() == 4 &&
              key_cache.size(0) == batches && key_cache.size(1) == heads && key_cache.size(2) > 0 &&
              key_cache.size(3) == width && cache_positions.is_cuda() && cache_positions.device() == input.device() &&
              cache_positions.is_contiguous() && integer(cache_positions) && cache_positions.dim() == 1 &&
              cache_positions.numel() == tokens))
            throw std::runtime_error("normalized rotary key cache mismatch");
        capacity = key_cache.size(2);
    }
    if (value_cache.defined()) {
        if (!(value_cache.is_cuda() && value_cache.device() == input.device() && value_cache.is_contiguous() &&
              value_cache.scalar_type() == tyloi::tensor::kFloat16 && value_cache.sizes() == key_cache.sizes() &&
              projected_value.is_cuda() && projected_value.device() == input.device() &&
              half_or_float(projected_value) && projected_value.sizes() == input.sizes()))
            throw std::runtime_error("normalized rotary value cache mismatch");
    }
    MfqCudaGuard guard(input.device());
    auto output = key_cache.defined() ? tyloi::tensor::DenseTensor{}
                                      : ::tyloi::cuda::empty({batches, heads, tokens, width}, input.options());
    const auto layout = [](const auto& x) {
        return RotaryProjectionLayout{x.stride(0), x.stride(1), x.stride(2), x.stride(3)};
    };
    const auto threads = width <= 32 ? 32 : width <= 64 ? 64 : width <= 128 ? 128 : 256;
    RotaryNormalizedProjection projection{
        input.data_ptr(),
        weight.data_ptr<float>(),
        positions.data_ptr(),
        frequencies.data_ptr<float>(),
        axes.data_ptr<int32_t>(),
        output.defined() ? output.data_ptr() : nullptr,
        int(heads),
        int(tokens),
        int(width),
        int(frequencies.numel()),
        int(position_axes),
        int(position_batches),
        int(maximum),
        int(threads),
        positions.scalar_type() == tyloi::tensor::kInt64,
        float(eps),
        layout(input),
        key_cache.defined() ? key_cache.data_ptr() : nullptr,
        cache_positions.defined() ? cache_positions.data_ptr() : nullptr,
        cache_positions.defined() && cache_positions.scalar_type() == tyloi::tensor::kInt64,
        capacity,
        projected_value.defined() ? projected_value.data_ptr() : nullptr,
        projected_value.defined() && projected_value.scalar_type() == tyloi::tensor::kFloat32,
        projected_value.defined() ? layout(projected_value) : RotaryProjectionLayout{},
        value_cache.defined() ? value_cache.data_ptr() : nullptr,
        input.numel() / width};
    return {output, projection};
}

tyloi::tensor::DenseTensor rotary_normalized_cached_cuda(
    tyloi::tensor::DenseTensor input, tyloi::tensor::DenseTensor weight, tyloi::tensor::DenseTensor positions,
    tyloi::tensor::DenseTensor frequencies, tyloi::tensor::DenseTensor axes, int64_t maximum, double eps,
    tyloi::tensor::DenseTensor key_cache, tyloi::tensor::DenseTensor cache_positions,
    tyloi::tensor::DenseTensor projected_value, tyloi::tensor::DenseTensor value_cache, double attention_factor) {
    if (!(std::isfinite(attention_factor) && attention_factor > 0))
        throw std::runtime_error("invalid rotary attention factor");
    auto prepared = prepare_rotary_normalized(input, weight, positions, frequencies, axes, maximum, eps, key_cache,
                                              cache_positions, projected_value, value_cache);
    prepared.second.attention_factor = attention_factor;
    MfqCudaGuard guard(input.device());
    tyloi::tensor::DenseTensor angles;
    if (prepared.second.heads > 1 &&
        raw::share_angles(raw_type(input), false, true, prepared.second.threads, prepared.second.rows)) {
        angles = prepare_rotary_shared_angles(prepared.second, input);
        prepared.second.rotations = reinterpret_cast<const float2*>(angles.data_ptr<float>());
    }
    raw::normalized(prepared.second, raw_type(input), mfq_current_cuda_stream());
    return prepared.first;
}

std::vector<tyloi::tensor::DenseTensor> rotary_normalized_grouped_cuda(
    const std::vector<tyloi::tensor::DenseTensor>& inputs, const std::vector<tyloi::tensor::DenseTensor>& weights,
    tyloi::tensor::DenseTensor positions, tyloi::tensor::DenseTensor frequencies, tyloi::tensor::DenseTensor axes,
    int64_t maximum, double eps, int cache_entry, tyloi::tensor::DenseTensor key_cache,
    tyloi::tensor::DenseTensor cache_positions, tyloi::tensor::DenseTensor projected_value,
    tyloi::tensor::DenseTensor value_cache, const std::vector<tyloi::tensor::DenseTensor>& entry_positions,
    double attention_factor) {

    if (!(std::isfinite(attention_factor) && attention_factor > 0))
        throw std::runtime_error("invalid grouped rotary attention factor");
    if (!(!inputs.empty() && inputs.size() <= 3 && weights.size() == inputs.size()))
        throw std::runtime_error("normalized rotary group must contain one to three input/weight pairs");
    if (!(entry_positions.empty() || entry_positions.size() == inputs.size()))
        throw std::runtime_error("normalized rotary positions must match the input group");
    if (!((cache_entry >= 0 && cache_entry < int(inputs.size())) ||
          (!key_cache.defined() && !cache_positions.defined() && !projected_value.defined() && !value_cache.defined())))
        throw std::runtime_error("normalized rotary cache entry is outside the group");
    RotaryNormalizedGroup group{};
    group.count = int(inputs.size());
    std::vector<tyloi::tensor::DenseTensor> outputs;
    outputs.reserve(inputs.size());
    int64_t rows = 0;
    int threads = 32;
    bool uniform = true;
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto prepared = prepare_rotary_normalized(
            inputs[i], weights[i], entry_positions.empty() ? positions : entry_positions[i], frequencies, axes, maximum,
            eps, int(i) == cache_entry ? key_cache : tyloi::tensor::DenseTensor{},
            int(i) == cache_entry ? cache_positions : tyloi::tensor::DenseTensor{},
            int(i) == cache_entry ? projected_value : tyloi::tensor::DenseTensor{},
            int(i) == cache_entry ? value_cache : tyloi::tensor::DenseTensor{});
        if (!(inputs[i].device() == inputs[0].device()))
            throw std::runtime_error("normalized rotary group device mismatch");
        uniform = uniform && inputs[i].scalar_type() == inputs[0].scalar_type();
        group.entries[i] = prepared.second;
        group.entries[i].attention_factor = attention_factor;
        outputs.push_back(std::move(prepared.first));
        rows += prepared.second.rows;
        threads = std::max(threads, prepared.second.threads);
    }
    MfqCudaGuard guard(inputs[0].device());
    std::vector<tyloi::tensor::DenseTensor> angles(inputs.size());
    if (raw::share_angles(raw_type(inputs[0]), true, uniform, threads, rows))
        for (int i = 0; i < group.count; ++i) {
            auto& p = group.entries[i];
            int64_t sharing_heads = 0;
            for (int j = 0; j < group.count; ++j)
                if (same_rotary_angles(p, group.entries[j])) {
                    sharing_heads += group.entries[j].heads;
                    if (j < i && group.entries[j].rotations)
                        p.rotations = group.entries[j].rotations;
                }
            if (!p.rotations && sharing_heads > 1) {
                angles[i] = prepare_rotary_shared_angles(p, inputs[i]);
                p.rotations = reinterpret_cast<const float2*>(angles[i].data_ptr<float>());
            }
        }
    if (!uniform || rows > INT_MAX) {
        for (size_t i = 0; i < inputs.size(); ++i)
            raw::normalized(group.entries[i], raw_type(inputs[i]), mfq_current_cuda_stream());
    } else {
        raw::normalized_group(group, rows, threads, raw_type(inputs[0]), mfq_current_cuda_stream());
    }
    return outputs;
}

tyloi::tensor::DenseTensor rotary_embedding_cached_cuda(tyloi::tensor::DenseTensor input,
                                                        tyloi::tensor::DenseTensor positions,
                                                        tyloi::tensor::DenseTensor frequencies,
                                                        tyloi::tensor::DenseTensor axes, int64_t maximum,
                                                        double attention_factor) {

    if (!(std::isfinite(attention_factor) && attention_factor > 0))
        throw std::runtime_error("invalid rotary attention factor");
    if (!(input.is_cuda() && positions.is_cuda() && frequencies.is_cuda() && axes.is_cuda() &&
          input.device() == positions.device() && input.device() == frequencies.device() &&
          input.device() == axes.device()))
        throw std::runtime_error("cached rotary tensors must share a CUDA device");
    if (!(input.is_contiguous() && positions.is_contiguous() && frequencies.is_contiguous() && axes.is_contiguous() &&
          input.dim() == 4 && positions.dim() >= 1 && positions.dim() <= 3 && frequencies.dim() == 1 &&
          axes.sizes() == frequencies.sizes() && positions.scalar_type() == tyloi::tensor::kInt32 &&
          frequencies.scalar_type() == tyloi::tensor::kFloat32 && axes.scalar_type() == tyloi::tensor::kInt32 &&
          (input.scalar_type() == tyloi::tensor::kFloat16 || input.scalar_type() == tyloi::tensor::kFloat32)))
        throw std::runtime_error("cached rotary layout/dtype mismatch");
    const int64_t pairs = frequencies.numel();
    const int64_t batches = positions.dim() < 3 ? 1 : positions.size(1),
                  position_axes = positions.dim() == 1 ? 1 : positions.size(0);
    if (!(pairs > 0 && pairs <= input.size(3) / 2 && input.size(0) > 0 && input.size(1) > 0 && input.size(2) > 0 &&
          positions.size(-1) == input.size(2) && (batches == 1 || batches == input.size(0)) && position_axes > 0 &&
          maximum > 0 && maximum <= INT_MAX && input.size(1) <= INT_MAX && input.size(2) <= INT_MAX &&
          input.size(3) <= INT_MAX && batches <= INT_MAX && position_axes <= INT_MAX))
        throw std::runtime_error("cached rotary geometry mismatch");
    auto output = ::tyloi::cuda::empty_like(input);
    const int64_t rows = input.numel() / input.size(3);
    raw::cached(input.data_ptr(), positions.data_ptr<int32_t>(), frequencies.data_ptr<float>(),
                axes.data_ptr<int32_t>(), output.data_ptr(), rows, int(input.size(1)), int(input.size(2)),
                int(input.size(3)), int(pairs), int(position_axes), int(batches), int(maximum), attention_factor,
                raw_type(input), mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor rope_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor pos, double base) {
    return rope_ext_cuda(
        x, pos, base, x.size(-1),
        ::tyloi::cuda::empty({0},
                             tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kInt64).device(tyloi::tensor::kCPU)));
}

tyloi::tensor::DenseTensor rope_ext_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor pos, double base,
                                         int64_t rotary_dim, tyloi::tensor::DenseTensor sections) {
    if (!(x.is_cuda() && x.is_contiguous() && x.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("rope: x must be cuda contiguous f32");
    if (!(pos.is_cuda() && pos.is_contiguous() && pos.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("rope: pos must be cuda contiguous f32");
    int T = (int)x.size(-2);
    int D = (int)x.size(-1);
    int RD = (int)rotary_dim;
    if (!(RD > 0 && RD <= D && RD % 2 == 0))
        throw std::runtime_error("rope: rotary_dim must be positive even and <= D");
    if (!(pos.dim() == 1 || pos.dim() == 2))
        throw std::runtime_error("rope: pos must be [T] or [A,T]");
    int pos_axes = pos.dim() == 1 ? 1 : (int)pos.size(0);
    if (!(pos.size(-1) == T))
        throw std::runtime_error("rope: pos last dim must match T");
    int s0 = 0, s1 = 0, s2 = 0;
    if (sections.numel() > 0) {
        if (!(!sections.is_cuda() && sections.is_contiguous() && sections.scalar_type() == tyloi::tensor::kInt64))
            throw std::runtime_error("rope: sections must be CPU contiguous int64");
        if (!(sections.numel() == 3))
            throw std::runtime_error("rope: sections must have 3 entries");
        const int64_t* sp = sections.data_ptr<int64_t>();
        s0 = (int)sp[0];
        s1 = (int)sp[1];
        s2 = (int)sp[2];
        if (!(s0 + s1 + s2 == RD / 2))
            throw std::runtime_error("rope: sections must sum to rotary_dim/2");
    }
    int MT = (int)(x.numel() / ((size_t)T * D));
    const int pos_batches = sections.numel() == 0 && pos.dim() == 2 ? (int)pos.size(0) : 0;
    if (!(pos_batches == 0 || MT % pos_batches == 0))
        throw std::runtime_error("rope: batch positions do not match x leading dimensions");
    auto out = ::tyloi::cuda::empty_like(x);
    raw::rope(x.data_ptr<float>(), pos.data_ptr<float>(), out.data_ptr<float>(), MT * T, T, D, RD, pos_axes,
              pos_batches, s0, s1, s2, float(base), mfq_current_cuda_stream());
    return out;
}

tyloi::tensor::DenseTensor rope_table_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor pos,
                                           tyloi::tensor::DenseTensor cos, tyloi::tensor::DenseTensor sin,
                                           int64_t rotary_dim, tyloi::tensor::DenseTensor sections) {
    if (!(x.is_cuda() && x.is_contiguous() && x.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("rope_table: x must be cuda contiguous f32");
    if (!(pos.is_cuda() && pos.is_contiguous() && pos.scalar_type() == tyloi::tensor::kInt64))
        throw std::runtime_error("rope_table: pos must be cuda contiguous int64");
    if (!(cos.is_cuda() && cos.is_contiguous() && cos.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("rope_table: cos must be cuda contiguous f32");
    if (!(sin.is_cuda() && sin.is_contiguous() && sin.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("rope_table: sin must be cuda contiguous f32");
    int T = (int)x.size(-2);
    int D = (int)x.size(-1);
    int RD = (int)rotary_dim;
    int half = RD / 2;
    if (!(RD > 0 && RD <= D && RD % 2 == 0))
        throw std::runtime_error("rope_table: rotary_dim must be positive even and <= D");
    if (!(pos.dim() == 1 || pos.dim() == 2))
        throw std::runtime_error("rope_table: pos must be [T] or [A,T]");
    int pos_axes = pos.dim() == 1 ? 1 : (int)pos.size(0);
    if (!(pos.size(-1) == T))
        throw std::runtime_error("rope_table: pos last dim must match T");
    if (!(cos.dim() == 2 && sin.dim() == 2 && cos.sizes() == sin.sizes()))
        throw std::runtime_error("rope_table: cos/sin must be [table_len, rotary_dim/2]");
    if (!(cos.size(1) == half))
        throw std::runtime_error("rope_table: cos/sin width mismatch");
    int table_len = (int)cos.size(0);
    int s0 = 0, s1 = 0, s2 = 0;
    if (sections.numel() > 0) {
        if (!(!sections.is_cuda() && sections.is_contiguous() && sections.scalar_type() == tyloi::tensor::kInt64))
            throw std::runtime_error("rope_table: sections must be CPU contiguous int64");
        if (!(sections.numel() == 3))
            throw std::runtime_error("rope_table: sections must have 3 entries");
        const int64_t* sp = sections.data_ptr<int64_t>();
        s0 = (int)sp[0];
        s1 = (int)sp[1];
        s2 = (int)sp[2];
        if (!(s0 + s1 + s2 == half))
            throw std::runtime_error("rope_table: sections must sum to rotary_dim/2");
    }
    int MT = (int)(x.numel() / ((size_t)T * D));
    const int pos_batches = sections.numel() == 0 && pos.dim() == 2 ? (int)pos.size(0) : 0;
    if (!(pos_batches == 0 || MT % pos_batches == 0))
        throw std::runtime_error("rope_table: batch positions do not match x leading dimensions");
    auto out = ::tyloi::cuda::empty_like(x);
    raw::table(x.data_ptr<float>(), pos.data_ptr<int64_t>(), cos.data_ptr<float>(), sin.data_ptr<float>(),
               out.data_ptr<float>(), MT * T, T, D, RD, table_len, pos_axes, pos_batches, s0, s1, s2,
               mfq_current_cuda_stream());
    return out;
}

tyloi::tensor::DenseTensor rope_table_bf16_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor pos,
                                                tyloi::tensor::DenseTensor cos, tyloi::tensor::DenseTensor sin,
                                                int64_t rotary_dim) {
    if (!(x.is_cuda() && x.is_contiguous() && x.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("rope_table_bf16: x must be cuda contiguous bf16");
    if (!(pos.is_cuda() && pos.is_contiguous() && pos.scalar_type() == tyloi::tensor::kInt64 && pos.dim() == 1))
        throw std::runtime_error("rope_table_bf16: pos must be cuda contiguous int64 [T]");
    if (!(cos.is_cuda() && cos.is_contiguous() && cos.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("rope_table_bf16: cos must be cuda contiguous f32");
    if (!(sin.is_cuda() && sin.is_contiguous() && sin.scalar_type() == tyloi::tensor::kFloat32 &&
          cos.sizes() == sin.sizes()))
        throw std::runtime_error("rope_table_bf16: sin must match cos");
    const int T = (int)x.size(-2);
    const int D = (int)x.size(-1);
    const int RD = (int)rotary_dim;
    if (!(pos.numel() == T))
        throw std::runtime_error("rope_table_bf16: position count must match T");
    if (!(RD > 0 && RD <= D && RD % 2 == 0 && cos.dim() == 2 && cos.size(1) == RD / 2))
        throw std::runtime_error("rope_table_bf16: invalid rotary geometry");
    const int rows = (int)(x.numel() / D);
    auto out = ::tyloi::cuda::empty_like(x);
    raw::table_bf16(x.data_ptr(), pos.data_ptr<int64_t>(), cos.data_ptr<float>(), sin.data_ptr<float>(), out.data_ptr(),
                    rows, T, D, RD, int(cos.size(0)), mfq_current_cuda_stream());
    return out;
}

tyloi::tensor::DenseTensor
minicpm_bf16_rope_cache_write_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                   tyloi::tensor::DenseTensor v, tyloi::tensor::DenseTensor rope_pos,
                                   tyloi::tensor::DenseTensor write_pos, tyloi::tensor::DenseTensor cos,
                                   tyloi::tensor::DenseTensor sin, tyloi::tensor::DenseTensor k_cache,
                                   tyloi::tensor::DenseTensor v_cache, int64_t rotary_dim) {
    const auto bf16 = tyloi::tensor::kBFloat16;
    if (!(q.is_cuda() && k.is_cuda() && v.is_cuda() && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
          q.scalar_type() == bf16 && k.scalar_type() == bf16 && v.scalar_type() == bf16))
        throw std::runtime_error("minicpm_rope_kv: q/k/v must be cuda contiguous bf16");
    if (!(k_cache.is_cuda() && v_cache.is_cuda() && k_cache.is_contiguous() && v_cache.is_contiguous() &&
          k_cache.scalar_type() == bf16 && v_cache.scalar_type() == bf16))
        throw std::runtime_error("minicpm_rope_kv: caches must be cuda contiguous bf16");
    if (!(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && k_cache.dim() == 4 && v_cache.dim() == 4))
        throw std::runtime_error("minicpm_rope_kv: tensors must be rank four");
    if (!(k.sizes() == v.sizes() && k_cache.sizes() == v_cache.sizes()))
        throw std::runtime_error("minicpm_rope_kv: k/v shapes must match");
    if (!(q.size(0) == k.size(0) && q.size(2) == 1 && k.size(2) == 1 && q.size(1) == 32 && k.size(1) == 8 &&
          q.size(3) == 128 && k.size(3) == 128))
        throw std::runtime_error("minicpm_rope_kv: expected Bx32x1x128 Q and Bx8x1x128 K/V");
    if (!(k_cache.size(0) == k.size(0) && k_cache.size(1) == k.size(1) && k_cache.size(3) == k.size(3)))
        throw std::runtime_error("minicpm_rope_kv: cache shape mismatch");
    if (!(rope_pos.is_cuda() && write_pos.is_cuda() && rope_pos.is_contiguous() && write_pos.is_contiguous() &&
          rope_pos.scalar_type() == tyloi::tensor::kInt64 && write_pos.scalar_type() == tyloi::tensor::kInt64 &&
          rope_pos.numel() == 1 && write_pos.numel() == 1))
        throw std::runtime_error("minicpm_rope_kv: positions must be cuda contiguous int64[1]");
    if (!(cos.is_cuda() && sin.is_cuda() && cos.is_contiguous() && sin.is_contiguous() &&
          cos.scalar_type() == tyloi::tensor::kFloat32 && sin.scalar_type() == tyloi::tensor::kFloat32 &&
          cos.sizes() == sin.sizes() && cos.dim() == 2))
        throw std::runtime_error("minicpm_rope_kv: cos/sin must be matching cuda contiguous f32 tables");
    if (!(rotary_dim == 128 && cos.size(1) == 64))
        throw std::runtime_error("minicpm_rope_kv: expected rotary_dim 128");

    auto q_out = ::tyloi::cuda::empty_like(q);
    const int B = (int)q.size(0);
    const int Hq = (int)q.size(1);
    const int Hk = (int)k.size(1);
    raw::minicpm(q.data_ptr(), k.data_ptr(), v.data_ptr(), rope_pos.data_ptr<int64_t>(), write_pos.data_ptr<int64_t>(),
                 cos.data_ptr<float>(), sin.data_ptr<float>(), q_out.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
                 B, Hq, Hk, int(cos.size(0)), int(k_cache.size(2)), mfq_current_cuda_stream());
    return q_out;
}
