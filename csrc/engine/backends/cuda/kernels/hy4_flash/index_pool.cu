#include "attention.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <climits>
#include <cmath>
#include <math_constants.h>

namespace tyloi::cuda::hy4_flash {
namespace {

constexpr int kThreads = 128;
namespace tb = ::tyloi::cuda;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::invalid_argument(message);
}

bool float_on(const tensor::DenseTensor& tensor, const tensor::DenseTensor& owner) {
    return tensor.is_cuda() && tensor.is_contiguous() && tensor.device() == owner.device() &&
           tensor.scalar_type() == tensor::kFloat32;
}

__global__ void complete_groups(const float* values, const float* logits, const int64_t* positions,
                                const float* pending_values, const float* pending_logits, const float* bias,
                                const float* norm, const float* cosine, const float* sine, float* keys, int64_t* slots,
                                int tokens, int groups, int group_width, int width, int record_capacity,
                                int rotary_pairs, int rope_rows, bool packed, float epsilon) {
    const int batch = blockIdx.y, candidate = blockIdx.x, thread = threadIdx.x;
    const int64_t first = positions[packed ? int64_t(batch) * tokens : 0];
    const int64_t group = first >= 0 ? first / group_width + candidate : -1;
    const int64_t base = group * group_width;
    const int64_t row = int64_t(batch) * groups + candidate;
    const bool complete =
        group >= 0 && group < record_capacity && base + group_width <= first + tokens && base < rope_rows;
    if (thread == 0)
        slots[row] = complete ? int64_t(batch) * record_capacity + group : -1;
    if (!complete)
        return;
    values += int64_t(batch) * tokens * width;
    logits += int64_t(batch) * tokens * width;
    pending_values += int64_t(batch) * group_width * width;
    pending_logits += int64_t(batch) * group_width * width;
    keys += row * width;
    extern __shared__ float pooled[];
    __shared__ float squares[kThreads / 32], inverse;
    float square = 0;
    for (int c = thread; c < width; c += kThreads) {
        float maximum = -CUDART_INF_F;
        for (int s = 0; s < group_width; ++s) {
            const int64_t offset = base + s - first;
            const float logit = offset < 0 ? pending_logits[s * width + c] : logits[offset * width + c];
            maximum = fmaxf(maximum, logit + bias[s * width + c]);
        }
        float total = 0, result = 0;
        for (int s = 0; s < group_width; ++s) {
            const int64_t offset = base + s - first;
            const float logit = offset < 0 ? pending_logits[s * width + c] : logits[offset * width + c];
            const float value = offset < 0 ? pending_values[s * width + c] : values[offset * width + c];
            const float weight = expf(logit + bias[s * width + c] - maximum);
            result = fmaf(weight, value, result);
            total += weight;
        }
        const float average = result / total;
        pooled[c] = average;
        square = fmaf(average, average, square);
    }
    for (int shift = 16; shift; shift /= 2)
        square += __shfl_down_sync(0xffffffff, square, shift);
    if (thread % 32 == 0)
        squares[thread / 32] = square;
    __syncthreads();
    if (thread == 0) {
        float sum = 0;
        for (int warp = 0; warp < kThreads / 32; ++warp)
            sum += squares[warp];
        inverse = rsqrtf(sum / width + epsilon);
    }
    __syncthreads();
    const int unrotated = width - 2 * rotary_pairs;
    for (int c = thread; c < unrotated; c += kThreads)
        keys[c] = pooled[c] * inverse * norm[c];
    for (int p = thread; p < rotary_pairs; p += kThreads) {
        const int c = unrotated + 2 * p;
        const auto angle = base * rotary_pairs + p;
        const float x = pooled[c] * inverse * norm[c], y = pooled[c + 1] * inverse * norm[c + 1];
        keys[c] = fmaf(-y, sine[angle], x * cosine[angle]);
        keys[c + 1] = fmaf(x, sine[angle], y * cosine[angle]);
    }
}

__global__ void save_pending_group(const float* values, const float* logits, const int64_t* positions,
                                   float* pending_values, float* pending_logits, int tokens, int group_width, int width,
                                   bool packed) {
    const auto element = blockIdx.x * blockDim.x + threadIdx.x;
    if (element >= group_width * width)
        return;
    const auto batch = blockIdx.y;
    const auto first = positions[packed ? int64_t(batch) * tokens : 0];
    if (first < 0)
        return;
    const auto end = first + tokens;
    const auto offset = end - end % group_width + element / width - first;
    if (offset < 0 || offset >= tokens)
        return;
    const auto at = (int64_t(batch) * tokens + offset) * width + element % width;
    const auto tail = int64_t(batch) * group_width * width + element;
    pending_values[tail] = values[at];
    pending_logits[tail] = logits[at];
}

} // namespace

IndexPoolAppend index_pool_append(const tensor::DenseTensor& values, const tensor::DenseTensor& logits,
                                  const tensor::DenseTensor& positions, tensor::DenseTensor& pending_values,
                                  tensor::DenseTensor& pending_logits, const tensor::DenseTensor& bias,
                                  const tensor::DenseTensor& norm, const tensor::DenseTensor& cosine,
                                  const tensor::DenseTensor& sine, int capacity, float epsilon) {
    require(values.dim() == 3 && float_on(values, values) && float_on(logits, values) &&
                logits.sizes() == values.sizes() && values.size(0) > 0 && values.size(0) <= 65535 &&
                values.size(1) > 0 && values.size(1) <= INT_MAX && values.size(2) > 0 && values.size(2) <= 4096 &&
                pending_values.dim() == 3 && float_on(pending_values, values) && float_on(pending_logits, values) &&
                pending_values.sizes() == pending_logits.sizes() && pending_values.size(0) == values.size(0) &&
                pending_values.size(1) >= 2 && pending_values.size(1) <= 64 &&
                pending_values.size(2) == values.size(2) && float_on(bias, values) && bias.dim() == 2 &&
                bias.size(0) == pending_values.size(1) && bias.size(1) == values.size(2) && float_on(norm, values) &&
                norm.numel() == values.size(2) && std::isfinite(epsilon) && epsilon > 0 && float_on(cosine, values) &&
                float_on(sine, values) && cosine.dim() == 2 && sine.sizes() == cosine.sizes() && cosine.size(0) > 0 &&
                cosine.size(0) <= INT_MAX && cosine.size(1) <= values.size(2) / 2 && capacity > 0 &&
                int64_t(capacity) * values.size(0) <= INT_MAX,
            "invalid IndexPool append geometry");
    const auto b = values.size(0), tokens = values.size(1), width = values.size(2), group = pending_values.size(1);
    require(positions.is_cuda() && positions.device() == values.device() && positions.is_contiguous() &&
                positions.scalar_type() == tensor::kInt64 &&
                ((positions.dim() == 1 && positions.size(0) == tokens) ||
                 (positions.dim() == 2 && positions.size(0) == b && positions.size(1) == tokens)),
            "invalid IndexPool positions");
    const auto groups = (tokens + group - 1) / group;
    IndexPoolAppend result{tb::empty({b, groups, width}, values.options()),
                           tb::empty({b, groups}, values.options().dtype(tensor::kInt64))};
    const auto stream = mfq_current_cuda_stream();
    complete_groups<<<dim3(unsigned(groups), unsigned(b)), kThreads, width * sizeof(float), stream>>>(
        values.data_ptr<float>(), logits.data_ptr<float>(), positions.data_ptr<int64_t>(),
        pending_values.data_ptr<float>(), pending_logits.data_ptr<float>(), bias.data_ptr<float>(),
        norm.data_ptr<float>(), cosine.data_ptr<float>(), sine.data_ptr<float>(), result.keys.data_ptr<float>(),
        result.record_positions.data_ptr<int64_t>(), int(tokens), int(groups), int(group), int(width), capacity,
        int(cosine.size(1)), int(cosine.size(0)), positions.dim() == 2, epsilon);
    save_pending_group<<<dim3(unsigned((group * width + kThreads - 1) / kThreads), unsigned(b)), kThreads, 0, stream>>>(
        values.data_ptr<float>(), logits.data_ptr<float>(), positions.data_ptr<int64_t>(),
        pending_values.data_ptr<float>(), pending_logits.data_ptr<float>(), int(tokens), int(group), int(width),
        positions.dim() == 2);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

} // namespace tyloi::cuda::hy4_flash
