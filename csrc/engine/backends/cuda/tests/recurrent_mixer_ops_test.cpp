// Native checks for the recurrent-mixer operators that Mamba-style linear
// attention layers need: the selective state scan (decode step and any-length
// prefill), the grouped gated RMSNorm and the relu^2 activation.
//
// Every case compares against a double-precision CPU reference implementation
// of the same mathematics, so a wrong grouping, a wrong gate order or a wrong
// dt clamp is caught numerically rather than by inspection.

#include "engine/backends/cuda/ops/activation.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/attention/gdn/launch.h"
#include "engine/backends/cuda/ops/attention/scan.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/ops/ops.h"
#include "engine/state/recurrent/state.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

std::vector<tyloi::tensor::DenseTensor>
linear_conv_qkv_decode_f32_cuda(tyloi::tensor::DenseTensor state, tyloi::tensor::DenseTensor input,
                                tyloi::tensor::DenseTensor weight, tyloi::tensor::DenseTensor bias, int64_t key_heads,
                                int64_t value_heads, int64_t key_width, int64_t value_width, double epsilon);

namespace {

namespace tb = tyloi::cuda;
using DenseTensor = tyloi::tensor::DenseTensor;

constexpr double kUnboundedLimit = std::numeric_limits<double>::infinity();

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void close_value(float actual, double expected, float atol, float rtol, const std::string& label) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > atol + rtol * std::abs(expected)) {
        throw std::runtime_error(label + " mismatch: actual=" + std::to_string(actual) +
                                 " expected=" + std::to_string(expected));
    }
}

void close_vector(const std::vector<float>& actual, const std::vector<double>& expected, float atol, float rtol,
                  const std::string& label) {
    require(actual.size() == expected.size(), label + " size mismatch");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        close_value(actual[index], expected[index], atol, rtol, label + "[" + std::to_string(index) + "]");
    }
}

float peak_difference(const std::vector<float>& actual, const std::vector<double>& expected) {
    require(actual.size() == expected.size(), "difference size mismatch");
    float peak = 0.0f;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        peak = std::max(peak, (float)std::abs(actual[index] - expected[index]));
    }
    return peak;
}

std::vector<double> widen(const std::vector<float>& values) {
    return std::vector<double>(values.begin(), values.end());
}

std::vector<float> narrow(const std::vector<double>& values) {
    std::vector<float> result(values.size());
    std::transform(values.begin(), values.end(), result.begin(), [](double value) { return (float)value; });
    return result;
}

// Deterministic, well-spread test data inside [-amplitude, amplitude].
std::vector<float> pattern(std::size_t count, float amplitude, float salt) {
    std::vector<float> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        values[index] = amplitude * std::sin(float(index) * 0.173f + salt) +
                        0.25f * amplitude * std::cos(float(index) * 0.061f - 3.0f * salt);
    }
    return values;
}

tyloi::tensor::DenseTensor upload(const std::vector<float>& values, std::initializer_list<std::int64_t> shape) {
    return tb::tensor(values).reshape(shape).to(tyloi::tensor::kCUDA).contiguous();
}

std::vector<float> download(const tyloi::tensor::DenseTensor& tensor) {
    auto host = tensor.contiguous().to(tyloi::tensor::kFloat32).cpu();
    return std::vector<float>(host.data_ptr<float>(), host.data_ptr<float>() + host.numel());
}

// Round through the storage dtype so the reference sees exactly the values the
// kernel reads: storage quantization belongs to the caller, not to the op.
std::vector<float> round_to(const std::vector<float>& values, std::initializer_list<std::int64_t> shape,
                            tyloi::tensor::ScalarType dtype) {
    if (dtype == tyloi::tensor::kFloat32) {
        return values;
    }
    return download(upload(values, shape).to(dtype));
}

tyloi::tensor::DenseTensor upload_as(const std::vector<float>& values, std::initializer_list<std::int64_t> shape,
                                     tyloi::tensor::ScalarType dtype) {
    return upload(values, shape).to(dtype).contiguous();
}

// ---------------------------------------------------------------------------
// Selective state scan
// ---------------------------------------------------------------------------

struct ScanShape {
    int batches = 1;
    int tokens = 1;
    int heads = 1;
    int columns = 1;
    int state_width = 32;
    int groups = 1;
};

struct ScanData {
    ScanShape shape;
    std::vector<double> x;      // [B,T,H,P]
    std::vector<double> dt;     // [B,T,H]
    std::vector<double> b;      // [B,T,G,N]
    std::vector<double> c;      // [B,T,G,N]
    std::vector<float> dt_bias; // [H] f32 parameter
    std::vector<float> a_log;   // [H] f32 parameter
    std::vector<float> d;       // [H] f32 parameter
};

struct ScanReference {
    std::vector<double> y;     // [B,T,H,P]
    std::vector<double> state; // [B,H,P,N] after the last token
    std::vector<double> steps; // [T][B,H,P,N] state after each token
};

double reference_dt(double raw, double bias, double limit_lo, double limit_hi) {
    const double shifted = raw + bias;
    const double softplus = shifted > 0.0 ? shifted + std::log1p(std::exp(-shifted)) : std::log1p(std::exp(shifted));
    return std::min(std::max(softplus, limit_lo), limit_hi);
}

ScanReference reference_scan(const ScanData& data, const std::vector<double>& initial_state, double limit_lo,
                             double limit_hi) {
    const ScanShape& shape = data.shape;
    const int heads_per_group = shape.heads / shape.groups;
    require(shape.heads % shape.groups == 0, "reference head/group mismatch");
    require(initial_state.size() == (std::size_t)shape.batches * shape.heads * shape.columns * shape.state_width,
            "reference initial state size");
    std::vector<double> state = initial_state;
    const std::size_t plane = (std::size_t)shape.heads * shape.columns * shape.state_width;
    ScanReference result;
    result.y.assign((std::size_t)shape.batches * shape.tokens * shape.heads * shape.columns, 0.0);
    result.steps.assign((std::size_t)shape.tokens * state.size(), 0.0);
    for (int batch = 0; batch < shape.batches; ++batch) {
        for (int token = 0; token < shape.tokens; ++token) {
            for (int head = 0; head < shape.heads; ++head) {
                const int group = head / heads_per_group;
                const std::size_t dt_index = ((std::size_t)batch * shape.tokens + token) * shape.heads + head;
                const double dt_value = reference_dt(data.dt[dt_index], data.dt_bias[head], limit_lo, limit_hi);
                const double decay = std::exp(dt_value * -std::exp(data.a_log[head]));
                for (int column = 0; column < shape.columns; ++column) {
                    const std::size_t state_base =
                        (((std::size_t)batch * shape.heads + head) * shape.columns + column) * shape.state_width;
                    const double x_value =
                        data.x[(((std::size_t)batch * shape.tokens + token) * shape.heads + head) * shape.columns +
                               column];
                    double accumulated = 0.0;
                    for (int index = 0; index < shape.state_width; ++index) {
                        const std::size_t gate =
                            ((std::size_t)batch * shape.tokens + token) * shape.groups * shape.state_width +
                            (std::size_t)group * shape.state_width + index;
                        const double updated = state[state_base + index] * decay + dt_value * x_value * data.b[gate];
                        state[state_base + index] = updated;
                        accumulated += updated * data.c[gate];
                    }
                    result.y[(((std::size_t)batch * shape.tokens + token) * shape.heads + head) * shape.columns +
                             column] = accumulated + data.d[head] * x_value;
                }
            }
            const auto batch_state = state.begin() + (std::size_t)batch * plane;
            std::copy(batch_state, batch_state + plane,
                      result.steps.begin() + ((std::size_t)batch * shape.tokens + token) * plane);
        }
    }
    result.state = state;
    return result;
}

ScanData make_scan_data(const ScanShape& shape, tyloi::tensor::ScalarType dtype, float x_scale, float dt_scale) {
    require(shape.heads % shape.groups == 0, "test head/group mismatch");
    require(shape.state_width % 32 == 0, "test state width must be 32-aligned");
    ScanData data;
    data.shape = shape;
    const std::int64_t batches = shape.batches, tokens = shape.tokens;
    const std::int64_t heads = shape.heads, columns = shape.columns;
    const std::int64_t groups = shape.groups, width = shape.state_width;
    const std::size_t x_count = (std::size_t)batches * tokens * heads * columns;
    const std::size_t gate_count = (std::size_t)batches * tokens * groups * width;
    data.x = widen(round_to(pattern(x_count, x_scale, 0.7f), {batches, tokens, heads, columns}, dtype));
    data.dt = widen(
        round_to(pattern((std::size_t)batches * tokens * heads, dt_scale, 1.9f), {batches, tokens, heads}, dtype));
    data.b = widen(round_to(pattern(gate_count, 0.9f, 4.4f), {batches, tokens, groups, width}, dtype));
    data.c = widen(round_to(pattern(gate_count, 0.8f, 5.6f), {batches, tokens, groups, width}, dtype));
    data.dt_bias = pattern(heads, 0.4f, 2.3f);
    data.a_log = pattern(heads, 0.6f, 3.1f);
    data.d = pattern(heads, 0.5f, 6.2f);
    return data;
}

std::vector<float> make_state(const ScanShape& shape, float scale) {
    return pattern((std::size_t)shape.batches * shape.heads * shape.columns * shape.state_width, scale, 8.1f);
}

std::vector<float> gather_x(const ScanData& data, int token) {
    const ScanShape& shape = data.shape;
    std::vector<float> values((std::size_t)shape.batches * shape.heads * shape.columns);
    for (int batch = 0; batch < shape.batches; ++batch) {
        for (int head = 0; head < shape.heads; ++head) {
            for (int column = 0; column < shape.columns; ++column) {
                values[((std::size_t)batch * shape.heads + head) * shape.columns + column] =
                    (float)data
                        .x[(((std::size_t)batch * shape.tokens + token) * shape.heads + head) * shape.columns + column];
            }
        }
    }
    return values;
}

std::vector<float> gather_dt(const ScanData& data, int token) {
    const ScanShape& shape = data.shape;
    std::vector<float> values((std::size_t)shape.batches * shape.heads);
    for (int batch = 0; batch < shape.batches; ++batch) {
        for (int head = 0; head < shape.heads; ++head) {
            values[(std::size_t)batch * shape.heads + head] =
                (float)data.dt[((std::size_t)batch * shape.tokens + token) * shape.heads + head];
        }
    }
    return values;
}

std::vector<float> gather_gate(const std::vector<double>& source, const ScanData& data, int token) {
    const ScanShape& shape = data.shape;
    std::vector<float> values((std::size_t)shape.batches * shape.groups * shape.state_width);
    for (int batch = 0; batch < shape.batches; ++batch) {
        for (int group = 0; group < shape.groups; ++group) {
            for (int index = 0; index < shape.state_width; ++index) {
                values[((std::size_t)batch * shape.groups + group) * shape.state_width + index] =
                    (float)source[((std::size_t)batch * shape.tokens + token) * shape.groups * shape.state_width +
                                  (std::size_t)group * shape.state_width + index];
            }
        }
    }
    return values;
}

tyloi::tensor::DenseTensor upload_parameter(const std::vector<float>& values, int count) {
    return upload(values, {(std::int64_t)count});
}

struct ScanTensors {
    tyloi::tensor::DenseTensor x;  // [B,T,H,P]
    tyloi::tensor::DenseTensor dt; // [B,T,H]
    tyloi::tensor::DenseTensor b;  // [B,T,G,N]
    tyloi::tensor::DenseTensor c;  // [B,T,G,N]
};

ScanTensors upload_scan(const ScanData& data, tyloi::tensor::ScalarType dtype) {
    const ScanShape& shape = data.shape;
    return {upload_as(narrow(data.x), {shape.batches, shape.tokens, shape.heads, shape.columns}, dtype),
            upload_as(narrow(data.dt), {shape.batches, shape.tokens, shape.heads}, dtype),
            upload_as(narrow(data.b), {shape.batches, shape.tokens, shape.groups, shape.state_width}, dtype),
            upload_as(narrow(data.c), {shape.batches, shape.tokens, shape.groups, shape.state_width}, dtype)};
}

struct ScanParameters {
    tyloi::tensor::DenseTensor dt_bias; // [H] f32
    tyloi::tensor::DenseTensor a_log;   // [H] f32
    tyloi::tensor::DenseTensor skip;    // [H] f32
};

ScanParameters upload_parameters(const ScanData& data) {
    const int heads = data.shape.heads;
    return {upload_parameter(data.dt_bias, heads), upload_parameter(data.a_log, heads),
            upload_parameter(data.d, heads)};
}

// The reference keeps y as [B,T,H,P]; the tests also need it step-major
// [T][B,H,P] to line up with per-step decode outputs.
template <class Value> std::vector<Value> step_major(const std::vector<Value>& values, const ScanShape& shape) {
    std::vector<Value> result(values.size(), Value{});
    for (int batch = 0; batch < shape.batches; ++batch) {
        for (int token = 0; token < shape.tokens; ++token) {
            for (int head = 0; head < shape.heads; ++head) {
                for (int column = 0; column < shape.columns; ++column) {
                    result[(((std::size_t)token * shape.batches + batch) * shape.heads + head) * shape.columns +
                           column] =
                        values[(((std::size_t)batch * shape.tokens + token) * shape.heads + head) * shape.columns +
                               column];
                }
            }
        }
    }
    return result;
}

// Compare decode steps with the double reference, including the in-place state
// evolution and the grouped (G < H) B/C broadcast.
void check_decode(const ScanShape& shape, tyloi::tensor::ScalarType dtype, float x_scale, float dt_scale) {
    const ScanData data = make_scan_data(shape, dtype, x_scale, dt_scale);
    const std::vector<float> initial_values = make_state(shape, 0.5f);
    const ScanReference reference = reference_scan(data, widen(initial_values), 0.0, kUnboundedLimit);

    auto state = upload(initial_values, {(std::int64_t)shape.batches, (std::int64_t)shape.heads,
                                         (std::int64_t)shape.columns, (std::int64_t)shape.state_width});
    const ScanParameters parameters = upload_parameters(data);
    const std::vector<double> reference_steps = step_major(reference.y, shape);
    const std::size_t plane = (std::size_t)shape.heads * shape.columns * shape.state_width;
    for (int token = 0; token < shape.tokens; ++token) {
        // Successive calls on the same state buffer must chain exactly like the
        // recurrence: the op owns the in-place update.
        auto x = upload_as(gather_x(data, token), {shape.batches, shape.heads, shape.columns}, dtype);
        auto dt = upload_as(gather_dt(data, token), {shape.batches, shape.heads}, dtype);
        auto b = upload_as(gather_gate(data.b, data, token), {shape.batches, shape.groups, shape.state_width}, dtype);
        auto c = upload_as(gather_gate(data.c, data, token), {shape.batches, shape.groups, shape.state_width}, dtype);
        auto y = selective_state_scan_decode_cuda(state, x, dt, parameters.dt_bias, parameters.a_log, b, c,
                                                  parameters.skip, 0.0, kUnboundedLimit);
        require(y.sizes().vec() == std::vector<std::int64_t>({shape.batches, shape.heads, shape.columns}),
                "decode y shape");
        require(y.scalar_type() == tyloi::tensor::kFloat32, "decode y must be f32");
        const std::size_t step = (std::size_t)shape.batches * shape.heads * shape.columns;
        close_vector(download(y),
                     std::vector<double>(reference_steps.begin() + (std::size_t)token * step,
                                         reference_steps.begin() + (std::size_t)(token + 1) * step),
                     1.0e-5f, 1.0e-4f, "decode y token=" + std::to_string(token));
        std::vector<double> expected_state;
        for (int batch = 0; batch < shape.batches; ++batch) {
            const auto begin = reference.steps.begin() + ((std::size_t)batch * shape.tokens + token) * plane;
            expected_state.insert(expected_state.end(), begin, begin + plane);
        }
        close_vector(download(state), expected_state, 1.0e-5f, 1.0e-4f, "decode state token=" + std::to_string(token));
    }
}

// Prefill must equal the token-by-token recurrence for any T, with and without
// an initial state, and must return the carried final state.
void check_prefill(const ScanShape& shape, tyloi::tensor::ScalarType dtype, bool with_initial_state) {
    const ScanData data = make_scan_data(shape, dtype, 0.9f, 0.7f);
    const std::vector<float> initial_values =
        with_initial_state
            ? make_state(shape, 0.4f)
            : std::vector<float>((std::size_t)shape.batches * shape.heads * shape.columns * shape.state_width, 0.0f);
    const ScanReference reference = reference_scan(data, widen(initial_values), 0.0, kUnboundedLimit);

    const ScanTensors inputs = upload_scan(data, dtype);
    const ScanParameters parameters = upload_parameters(data);
    tyloi::tensor::DenseTensor initial_state;
    tyloi::tensor::DenseTensor initial_copy;
    if (with_initial_state) {
        initial_state = upload(initial_values, {(std::int64_t)shape.batches, (std::int64_t)shape.heads,
                                                (std::int64_t)shape.columns, (std::int64_t)shape.state_width});
        initial_copy = initial_state.clone();
    }
    auto result = selective_state_scan_prefill_cuda(inputs.x, inputs.dt, parameters.dt_bias, parameters.a_log, inputs.b,
                                                    inputs.c, parameters.skip, initial_state, 0.0, kUnboundedLimit);
    require(result.size() == 2, "prefill must return y and final_state");
    const tyloi::tensor::DenseTensor& y = result[0];
    const tyloi::tensor::DenseTensor& final_state = result[1];
    require(y.sizes().vec() == std::vector<std::int64_t>({shape.batches, shape.tokens, shape.heads, shape.columns}),
            "prefill y shape");
    require(final_state.sizes().vec() ==
                std::vector<std::int64_t>({shape.batches, shape.heads, shape.columns, shape.state_width}),
            "prefill final state shape");
    require(y.scalar_type() == tyloi::tensor::kFloat32 && final_state.scalar_type() == tyloi::tensor::kFloat32,
            "prefill outputs must be f32");
    close_vector(download(y), reference.y, 1.0e-5f, 1.0e-4f, "prefill y");
    close_vector(download(final_state), reference.state, 1.0e-5f, 1.0e-4f, "prefill final state");
    if (with_initial_state) {
        close_vector(download(initial_state), widen(download(initial_copy)), 0.0f, 0.0f,
                     "prefill must not mutate initial_state");
    }

    // Same inputs through the decode entry point, token by token.
    auto state =
        with_initial_state
            ? upload(initial_values, {(std::int64_t)shape.batches, (std::int64_t)shape.heads,
                                      (std::int64_t)shape.columns, (std::int64_t)shape.state_width})
            : tb::zeros({(std::int64_t)shape.batches, (std::int64_t)shape.heads, (std::int64_t)shape.columns,
                         (std::int64_t)shape.state_width},
                        tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kFloat32).device(tyloi::tensor::kCUDA));
    std::vector<double> stepwise_y(reference.y.size(), 0.0);
    const std::size_t step = (std::size_t)shape.batches * shape.heads * shape.columns;
    for (int token = 0; token < shape.tokens; ++token) {
        auto step_y = selective_state_scan_decode_cuda(
            state, upload_as(gather_x(data, token), {shape.batches, shape.heads, shape.columns}, dtype),
            upload_as(gather_dt(data, token), {shape.batches, shape.heads}, dtype), parameters.dt_bias,
            parameters.a_log,
            upload_as(gather_gate(data.b, data, token), {shape.batches, shape.groups, shape.state_width}, dtype),
            upload_as(gather_gate(data.c, data, token), {shape.batches, shape.groups, shape.state_width}, dtype),
            parameters.skip, 0.0, kUnboundedLimit);
        const std::vector<float> values = download(step_y);
        for (std::size_t index = 0; index < step; ++index) {
            stepwise_y[(std::size_t)token * step + index] = values[index];
        }
    }
    close_vector(step_major(download(y), shape), stepwise_y, 1.0e-5f, 1.0e-4f, "prefill versus stepwise decode y");
    close_vector(download(final_state), widen(download(state)), 1.0e-5f, 1.0e-4f,
                 "prefill versus stepwise decode final state");
}

// A finite upper clamp must change the result and must match the clamped
// reference.
void check_dt_clamp() {
    ScanShape shape;
    shape.batches = 1;
    shape.tokens = 5;
    shape.heads = 4;
    shape.columns = 3;
    shape.state_width = 32;
    shape.groups = 2;
    const ScanData data = make_scan_data(shape, tyloi::tensor::kFloat32, 1.1f, 6.0f);
    const std::vector<float> initial_values = make_state(shape, 0.3f);
    const ScanTensors inputs = upload_scan(data, tyloi::tensor::kFloat32);
    const ScanParameters parameters = upload_parameters(data);
    auto initial_state = upload(initial_values, {shape.batches, shape.heads, shape.columns, shape.state_width});

    const double limit_hi = 0.05;
    auto clamped = selective_state_scan_prefill_cuda(inputs.x, inputs.dt, parameters.dt_bias, parameters.a_log,
                                                     inputs.b, inputs.c, parameters.skip, initial_state, 0.0, limit_hi);
    auto free_running =
        selective_state_scan_prefill_cuda(inputs.x, inputs.dt, parameters.dt_bias, parameters.a_log, inputs.b, inputs.c,
                                          parameters.skip, initial_state, 0.0, kUnboundedLimit);
    const ScanReference clamped_reference = reference_scan(data, widen(initial_values), 0.0, limit_hi);
    const ScanReference free_reference = reference_scan(data, widen(initial_values), 0.0, kUnboundedLimit);
    close_vector(download(clamped[0]), clamped_reference.y, 1.0e-5f, 1.0e-4f, "clamped prefill y");
    close_vector(download(clamped[1]), clamped_reference.state, 1.0e-5f, 1.0e-4f, "clamped prefill final state");
    close_vector(download(free_running[0]), free_reference.y, 1.0e-5f, 1.0e-4f, "unclamped prefill y");
    const float separation = peak_difference(download(clamped[0]), widen(download(free_running[0])));
    require(separation > 1.0e-3f,
            "a finite dt_limit_hi must change the scan output, separation=" + std::to_string(separation));
}

// ---------------------------------------------------------------------------
// Grouped gated RMSNorm
// ---------------------------------------------------------------------------

// Gate first, then the group mean square (see grouped_gated_rms_norm_cuda).
std::vector<double> reference_gated_norm(const std::vector<double>& x, const std::vector<double>& gate,
                                         const std::vector<double>& weight, int rows, int width, int group,
                                         double eps) {
    std::vector<double> output(x.size(), 0.0);
    for (int row = 0; row < rows; ++row) {
        for (int index = 0; index < width / group; ++index) {
            const int base = row * width + index * group;
            std::vector<double> gated(group);
            double square = 0.0;
            for (int column = 0; column < group; ++column) {
                const double z = gate[base + column];
                gated[column] = x[base + column] * (z / (1.0 + std::exp(-z)));
                square += gated[column] * gated[column];
            }
            const double inverse = 1.0 / std::sqrt(square / group + eps);
            for (int column = 0; column < group; ++column) {
                output[base + column] = weight[index * group + column] * gated[column] * inverse;
            }
        }
    }
    return output;
}

// The order the operator must *not* implement: normalize first, gate after.
std::vector<double> reference_norm_then_gate(const std::vector<double>& x, const std::vector<double>& gate,
                                             const std::vector<double>& weight, int rows, int width, int group,
                                             double eps) {
    std::vector<double> output(x.size(), 0.0);
    for (int row = 0; row < rows; ++row) {
        for (int index = 0; index < width / group; ++index) {
            const int base = row * width + index * group;
            double square = 0.0;
            for (int column = 0; column < group; ++column) {
                square += x[base + column] * x[base + column];
            }
            const double inverse = 1.0 / std::sqrt(square / group + eps);
            for (int column = 0; column < group; ++column) {
                const double z = gate[base + column];
                output[base + column] =
                    weight[index * group + column] * x[base + column] * inverse * (z / (1.0 + std::exp(-z)));
            }
        }
    }
    return output;
}

void check_gated_norm(tyloi::tensor::ScalarType x_dtype, tyloi::tensor::ScalarType gate_dtype) {
    const int rows = 5, width = 16, group = 4;
    const double eps = 1.0e-6;
    // A 10x amplitude gap between x and the gate is what makes a reversed gate
    // order visible: the two orders differ by a gate-dependent normalizer.
    std::vector<float> x_values = pattern((std::size_t)rows * width, 1.0f, 1.3f);
    std::vector<float> gate_values = pattern((std::size_t)rows * width, 0.1f, 9.7f);
    std::vector<float> weight_values = pattern((std::size_t)width, 0.5f, 2.9f);
    for (int index = 0; index < width; ++index) {
        weight_values[index] += 1.0f;
    }
    const std::vector<float> rounded_x = round_to(x_values, {rows, width}, x_dtype);
    const std::vector<float> rounded_gate = round_to(gate_values, {rows, width}, gate_dtype);

    auto x = upload_as(x_values, {rows, width}, x_dtype);
    auto gate = upload_as(gate_values, {rows, width}, gate_dtype);
    auto weight = upload(weight_values, {width});
    auto y = grouped_gated_rms_norm_cuda(x, gate, weight, group, eps);
    require(y.sizes().vec() == std::vector<std::int64_t>({rows, width}), "gated norm output shape");
    require(y.scalar_type() == x_dtype, "gated norm output must keep the x dtype");

    const std::vector<double> expected =
        reference_gated_norm(widen(rounded_x), widen(rounded_gate), widen(weight_values), rows, width, group, eps);
    const bool wide_output = x_dtype != tyloi::tensor::kFloat32;
    close_vector(download(y), expected, wide_output ? 5.0e-3f : 1.0e-5f, wide_output ? 1.0e-2f : 1.0e-4f, "gated norm");

    // Reversing the order (normalize first) must be a different function.
    const std::vector<double> reversed =
        reference_norm_then_gate(widen(rounded_x), widen(rounded_gate), widen(weight_values), rows, width, group, eps);
    const float separation = peak_difference(download(y), reversed);
    require(separation > 1.0e-2f, "gated norm must apply the gate before the group mean square, "
                                  "separation=" +
                                      std::to_string(separation));
}

// ---------------------------------------------------------------------------
// relu^2
// ---------------------------------------------------------------------------

void check_relu_squared(tyloi::tensor::ScalarType dtype) {
    const std::vector<float> values = {-8.0f, -3.5f, -1.0f, -0.25f, 0.0f, 0.125f, 1.0f, 2.5f, 7.75f, -12.5f, 4.0f};
    const std::int64_t count = (std::int64_t)values.size();
    const std::vector<float> rounded = round_to(values, {count}, dtype);
    auto x = upload_as(values, {count}, dtype);
    auto y = relu_squared_cuda(x);
    require(y.sizes().vec() == std::vector<std::int64_t>({count}), "relu_squared output shape");
    require(y.scalar_type() == dtype, "relu_squared must keep the input dtype");
    std::vector<double> expected(rounded.size(), 0.0);
    for (std::size_t index = 0; index < rounded.size(); ++index) {
        const double relu = std::max((double)rounded[index], 0.0);
        expected[index] = relu * relu;
    }
    const bool wide_output = dtype != tyloi::tensor::kFloat32;
    close_vector(download(y), expected, wide_output ? 2.0e-2f : 1.0e-6f, wide_output ? 2.0e-2f : 1.0e-6f,
                 "relu_squared");
}

void check_rms_input_conversion() {
    int cases = 0;
    for (int rows : {1, 3, 48})
        for (int width : {127, 768, 5120, 8193})
            for (auto dtype : {tyloi::tensor::kFloat32, tyloi::tensor::kFloat16, tyloi::tensor::kBFloat16})
                for (double offset : {0., 1.}) {
                    auto host = tb::empty(
                        {rows, width},
                        tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
                    auto wh = tb::empty({width}, host.options());
                    for (int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = i % 17 == 0 ? 1e-7f : std::sin(float(i) * .173f) * 2.f;
                    for (int i = 0; i < width; ++i)
                        wh.data_ptr<float>()[i] = std::cos(float(i) * .31f) * .73f;
                    auto x = host.to(tyloi::tensor::kCUDA, dtype), weight = wh.to(tyloi::tensor::kCUDA);
                    auto expected = rms_norm_offset_cuda(x.to(tyloi::tensor::kFloat32), weight, 1e-5, offset).cpu();
                    auto actual = rms_norm_offset_cuda(x, weight, 1e-5, offset).cpu();
                    require(actual.scalar_type() == tyloi::tensor::kFloat32 && actual.sizes() == expected.sizes() &&
                                std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes()) == 0,
                            "RMSNorm input fusion changed FP32 results");
                    auto dispatched = tyloi::ops::rms_norm(tyloi::tensor::Tensor{x}, tyloi::tensor::Tensor{weight},
                                                           1e-5, offset, tyloi::tensor::kFloat32)
                                          .dense()
                                          .cpu();
                    require(dispatched.sizes() == expected.sizes() &&
                                std::memcmp(dispatched.data_ptr(), expected.data_ptr(), dispatched.nbytes()) == 0,
                            "public RMSNorm dispatch changed FP32 results");
                    if (offset == 0.) {
                        auto plain = rms_norm_cuda(x, weight, 1e-5).cpu();
                        require(std::memcmp(plain.data_ptr(), expected.data_ptr(), plain.nbytes()) == 0,
                                "RMSNorm plain input fusion changed FP32 results");
                    }
                    ++cases;
                }
    for (auto dtype : {tyloi::tensor::kFloat64, tyloi::tensor::kInt16}) {
        auto x = upload(pattern(3 * 127, 3.f, 1.f), {3, 127}).to(dtype);
        auto weight = upload(pattern(127, .7f, .2f), {127});
        auto expected = rms_norm_offset_cuda(x.to(tyloi::tensor::kFloat32), weight, 1e-5, 1.).cpu();
        auto actual = tyloi::ops::rms_norm(tyloi::tensor::Tensor{x}, tyloi::tensor::Tensor{weight}, 1e-5, 1.,
                                           tyloi::tensor::kFloat32)
                          .dense()
                          .cpu();
        require(std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes()) == 0,
                "public RMSNorm conversion fallback changed FP32 results");
    }
    std::cout << "RMSNorm FP16/BF16/FP32 input to FP32 output: " << cases << " exact cases PASS\n";
}

void check_residual_input_conversion() {
    int cases = 0;
    for (int rows : {1, 3, 48})
        for (int width : {127, 768, 2048, 2049, 4096, 5120, 8192, 8193})
            for (double offset : {0., 1.}) {
                auto host = tb::empty(
                    {rows, width},
                    tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
                auto other = tb::empty_like(host), wh = tb::empty({width}, host.options());
                for (int64_t i = 0; i < host.numel(); ++i) {
                    host.data_ptr<float>()[i] = std::sin(float(i) * .173f) * 2.f;
                    // Include half-way rounding and subnormal input values.
                    other.data_ptr<float>()[i] =
                        i % 13 == 0 ? 1.00048828125f : (i % 17 == 0 ? 1e-7f : std::cos(float(i) * .31f) * .73f);
                }
                for (int i = 0; i < width; ++i)
                    wh.data_ptr<float>()[i] = std::cos(float(i) * .27f) * .73f;
                auto a = host.to(tyloi::tensor::kCUDA, tyloi::tensor::kFloat16), b = other.to(tyloi::tensor::kCUDA),
                     weight = wh.to(tyloi::tensor::kCUDA);
                auto expected = acc_rms_norm_f16_cuda(a, b.to(tyloi::tensor::kFloat16), weight, 1e-5, offset);
                auto actual = acc_rms_norm_f16_cuda(a, b, weight, 1e-5, offset);
                for (int output = 0; output < 2; ++output) {
                    auto e = expected[output].cpu(), v = actual[output].cpu();
                    require(v.scalar_type() == tyloi::tensor::kFloat16 && v.sizes() == e.sizes() &&
                                std::memcmp(v.data_ptr(), e.data_ptr(), v.nbytes()) == 0,
                            "residual RMSNorm input conversion changed rounding");
                }
                auto sums = actual[0].cpu().to(tyloi::tensor::kFloat32),
                     norms = actual[1].cpu().to(tyloi::tensor::kFloat32);
                for (int row = 0; row < rows; ++row) {
                    double squared = 0.;
                    for (int i = 0; i < width; ++i) {
                        const double v = sums.data_ptr<float>()[row * width + i];
                        squared += v * v;
                    }
                    const double inverse = 1. / std::sqrt(squared / width + 1e-5);
                    for (int i = 0; i < width; ++i)
                        close_value(norms.data_ptr<float>()[row * width + i],
                                    sums.data_ptr<float>()[row * width + i] * inverse *
                                        (wh.data_ptr<float>()[i] + offset),
                                    1e-5f, 1e-3f, "residual RMSNorm double reference");
                }
                ++cases;
            }
    std::cout << "Residual RMSNorm FP32 projection conversion: " << cases << " exact cases PASS\n";
}

void check_f32_convolution_decode() {
    int cases = 0;
    for (int batch : {1, 2})
        for (int width : {64, 128, 255})
            for (int taps : {2, 4})
                for (int layout : {0, 1, 2})
                    for (bool has_bias : {false, true}) {
                        constexpr int nk = 2, nv = 6, dv = 96;
                        const int channels = 2 * nk * width + nv * dv;
                        auto state =
                            upload(pattern(batch * (taps - 1) * channels, .3f, 1.f), {batch, taps - 1, channels});
                        auto input = upload(pattern(batch * channels, .4f, 2.f), {batch, 1, channels});
                        auto weight = upload(pattern(channels * taps, .2f, 3.f), {channels, 1, taps});
                        if (layout == 1)
                            weight = weight.reshape({channels, taps});
                        if (layout == 2)
                            weight = weight.reshape({channels, taps}).transpose(0, 1).contiguous();
                        auto bias = upload(pattern(has_bias ? channels : 0, .1f, 4.f), {has_bias ? channels : 0});
                        auto expected_state = state.clone(), actual_state = state.clone();
                        auto conv = ssm_conv_silu_decode_cuda(expected_state, input, weight, bias);
                        auto q = conv.narrow(2, 0, nk * width).contiguous().reshape({batch, nk, 1, width});
                        auto k = conv.narrow(2, nk * width, nk * width).contiguous().reshape({batch, nk, 1, width});
                        auto v = conv.narrow(2, 2 * nk * width, nv * dv).contiguous().reshape({batch, nv, 1, dv});
                        auto expected = std::vector<tyloi::tensor::DenseTensor>{
                            l2_norm_cuda(q.reshape({-1, width}), 1e-6).reshape_as(q),
                            l2_norm_cuda(k.reshape({-1, width}), 1e-6).reshape_as(k), v, expected_state};
                        auto actual =
                            linear_conv_qkv_decode_f32_cuda(actual_state, input, weight, bias, nk, nv, width, dv, 1e-6);
                        actual.push_back(actual_state);
                        for (int output = 0; output < 4; ++output) {
                            auto e = expected[output].cpu(), a = actual[output].cpu();
                            require(a.sizes() == e.sizes() && std::memcmp(a.data_ptr(), e.data_ptr(), a.nbytes()) == 0,
                                    "F32 convolution/QK normalization changed values or recurrent state");
                        }
                        ++cases;
                    }
    std::cout << "Unified F32 convolution/QK normalization decode: " << cases << " exact cases PASS\n";
}

void check_packed_convolution_prefill(int batch, int tokens, int width, tyloi::tensor::ScalarType dtype, bool scaled) {
    constexpr int nk = 2, nv = 6, taps = 4;
    const int channels = (2 * nk + nv) * width;
    const auto input_state = upload(pattern(batch * (taps - 1) * channels, .1f, 1.f), {batch, taps - 1, channels});
    const auto weight = upload(pattern(channels * taps, .3f, 2.f), {channels, 1, taps});
    const auto dt = upload(pattern(nv, .1f, 3.f), {nv});
    const auto a_log = upload(pattern(nv, .1f, 4.f), {nv});
    const auto alpha =
        upload_as(pattern(batch * tokens * (nv + 7), .2f, 5.f), {batch, tokens, nv + 7}, dtype).narrow(2, 0, nv);
    const auto beta =
        upload_as(pattern(batch * tokens * (nv + 7), .2f, 6.f), {batch, tokens, nv + 7}, dtype).narrow(2, 0, nv);
    const auto projected =
        upload_as(pattern(batch * tokens * (channels + 17), .2f, 7.f), {batch, tokens, channels + 17}, dtype)
            .narrow(2, 0, channels);

    tyloi::ops::ScaledProjection product;
    auto reference_input = projected;
    if (scaled) {
        auto values = projected.to(tyloi::tensor::kFloat16).contiguous().reshape({batch * tokens, channels});
        auto restored = values.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
        const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt32);
        auto rows = tb::empty({batch * tokens}, options);
        auto columns = tb::empty({channels}, options);
        auto* row_exponents = rows.data_ptr<int32_t>();
        auto* column_exponents = columns.data_ptr<int32_t>();
        for (int r = 0; r < batch * tokens; ++r)
            row_exponents[r] = (r % 7) - 3;
        for (int c = 0; c < channels; ++c)
            column_exponents[c] = (c % 9) - 4;
        auto* data = restored.data_ptr<float>();
        for (int r = 0; r < batch * tokens; ++r)
            for (int c = 0; c < channels; ++c)
                data[r * channels + c] = std::ldexp(data[r * channels + c], row_exponents[r] + column_exponents[c]);
        reference_input = restored.to(tyloi::tensor::kCUDA).reshape({batch, tokens, channels});
        product = {tyloi::tensor::Tensor(values), tyloi::tensor::Tensor(rows.to(tyloi::tensor::kCUDA)),
                   tyloi::tensor::Tensor(columns.to(tyloi::tensor::kCUDA))};
    }

    auto bias = tb::empty({0}, input_state.options());
    const int qk_channels = 2 * nk * width;
    const auto expected = linear_conv_qkv_prefill_cuda(
        input_state, reference_input.narrow(2, 0, qk_channels).contiguous(),
        reference_input.narrow(2, qk_channels, nv * width).contiguous(), weight, bias, nk, nv, width, width, 1e-6);
    const auto gates = linear_gate_beta_cuda(alpha.to(tyloi::tensor::kFloat32).contiguous(),
                                             beta.to(tyloi::tensor::kFloat32).contiguous(), dt, a_log, false);
    tyloi::tensor::Tensor state(input_state.clone());
    const auto actual = tyloi::ops::linear_prefill(
        state, tyloi::tensor::Tensor(projected), product, tyloi::tensor::Tensor(alpha), tyloi::tensor::Tensor(beta),
        tyloi::tensor::Tensor(weight), tyloi::tensor::Tensor(dt), tyloi::tensor::Tensor(a_log), nk, nv, width, 1e-6);
    require(actual.has_value(), "packed GDN convolution rejected supported prefill inputs");
    for (std::size_t i = 0; i < actual->qkv.size(); ++i)
        close_vector(download(actual->qkv[i].dense()), widen(download(expected[i])), 2e-6f, 2e-5f,
                     "packed GDN convolution Q/K/V");
    for (std::size_t i = 0; i < actual->gates.size(); ++i)
        close_vector(download(actual->gates[i].dense()), widen(download(gates[i])), 2e-6f, 2e-5f,
                     "packed GDN convolution gates");
    close_vector(download(state.dense()), widen(download(expected[3])), 0.f, 0.f, "packed GDN convolution state");
}

void check_packed_gdn_prefill() {
    check_packed_convolution_prefill(1, 17, 128, tyloi::tensor::kFloat16, false);
    check_packed_convolution_prefill(2, 257, 129, tyloi::tensor::kFloat16, false);
    check_packed_convolution_prefill(1, 513, 128, tyloi::tensor::kFloat32, false);
    check_packed_convolution_prefill(2, 257, 129, tyloi::tensor::kFloat32, true);
    std::cout << "Packed GDN prefill convolution, scaling, gates and state PASS\n";
}

void check_independent_gdn_decode() {
    using tyloi::state::Recurrent;
    using tyloi::tensor::Tensor;
    constexpr int nk = 2, nv = 4, width = 32, taps = 4;
    constexpr int channels = (2 * nk + nv) * width, value = nv * width;
    const tyloi::tensor::Tensor weight(upload(pattern(channels * taps, .2f, .7f), {channels, 1, taps}));
    const tyloi::tensor::Tensor bias(upload(pattern(nv, .2f, -.6f), {nv}));
    const tyloi::tensor::Tensor decay(upload(pattern(nv, .2f, .2f), {nv}));
    const tyloi::tensor::Tensor norm(upload(pattern(width, .2f, .1f), {width}));
    const tyloi::tensor::Tensor output_weight(upload(pattern(65 * value, .15f, .1f), {65, value}));
    std::array<Recurrent, 3> batched, single;
    for (std::size_t i = 0; i < batched.size(); ++i) {
        auto& state = batched[i].view();
        state = {tyloi::tensor::Tensor(upload(pattern((taps - 1) * channels, .2f, float(i)), {1, taps - 1, channels})),
                 tyloi::tensor::Tensor(upload(pattern(nv * width * width, .2f, float(i) + 1), {1, nv, width, width})),
                 true};
        single[i].view() = Recurrent::clone(state);
    }
    const auto decode = [&](const std::array<tyloi::tensor::Tensor, 4>& inputs, Recurrent& state,
                            const tyloi::tensor::Tensor& addresses = {}) {
        auto view = state.decode_view();
        auto result = tyloi::ops::linear_decode(
            inputs[0], inputs[1], inputs[2], inputs[3], view.convolution, view.recurrent, view.decode_workspace, weight,
            bias, decay, norm, output_weight, nk, nv, width, 1e-6, view.transposed, false, false, addresses);
        require(result.has_value(), "CUDA GDN rejected valid decode inputs");
        return std::move(result->output);
    };
    for (const auto& lanes : {std::vector{0, 1, 2}, std::vector{2, 0}, std::vector{1, 0, 2}}) {
        const auto count = static_cast<std::int64_t>(lanes.size());
        std::vector<tyloi::state::RecurrentView> views;
        for (auto lane : lanes)
            views.push_back(batched[lane].decode_view());
        const auto addresses = tyloi::ops::prepare_linear_decode_rows(views, nk, nv, width, taps);
        require(addresses.defined(), "CUDA GDN rejected independent recurrent states");
        const std::array<tyloi::tensor::Tensor, 4> inputs{
            tyloi::tensor::Tensor(upload(pattern(count * channels, .3f, .4f), {count, 1, channels})),
            tyloi::tensor::Tensor(upload(pattern(count * value, .5f, .9f), {count, 1, value})),
            tyloi::tensor::Tensor(upload(pattern(count * nv, .2f, .2f), {count, 1, nv})),
            tyloi::tensor::Tensor(upload(pattern(count * nv, .2f, .7f), {count, 1, nv}))};
        const auto joined = decode(inputs, batched[lanes.front()], addresses);
        for (std::int64_t i = 0; i < count; ++i) {
            const auto lane = lanes[i];
            std::array<tyloi::tensor::Tensor, 4> row;
            for (std::size_t j = 0; j < row.size(); ++j)
                row[j] = tyloi::tensor::Tensor(inputs[j].dense().narrow(0, i, 1));
            const auto expected = decode(row, single[lane]);
            close_vector(download(joined.dense().narrow(0, i, 1)), widen(download(expected.dense())), 2e-5f, 2e-5f,
                         "independent GDN output");
        }
        for (std::size_t lane = 0; lane < batched.size(); ++lane) {
            close_vector(download(batched[lane].view().recurrent.dense()),
                         widen(download(single[lane].view().recurrent.dense())), 2e-6f, 2e-5f,
                         "independent GDN recurrent state");
            close_vector(download(batched[lane].view().convolution.dense()),
                         widen(download(single[lane].view().convolution.dense())), 0.f, 0.f,
                         "independent GDN convolution");
        }
    }
}

} // namespace

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "recurrent mixer ops: no CUDA device\n";
        return 77;
    }
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();

    check_rms_input_conversion();
    check_residual_input_conversion();
    check_f32_convolution_decode();
    check_packed_gdn_prefill();
    check_independent_gdn_decode();
    int cases = 0;
    // Decode: grouped B/C (G < H), several successive in-place steps.
    for (auto dtype : {tyloi::tensor::kFloat32, tyloi::tensor::kBFloat16}) {
        ScanShape shape;
        shape.batches = 2;
        shape.tokens = 3;
        shape.heads = 8;
        shape.columns = 4;
        shape.state_width = 32;
        shape.groups = 2;
        check_decode(shape, dtype, 1.0f, 0.8f);
        ++cases;
        ScanShape narrow;
        narrow.batches = 1;
        narrow.tokens = 2;
        narrow.heads = 4;
        narrow.columns = 3;
        narrow.state_width = 64;
        narrow.groups = 1;
        check_decode(narrow, dtype, 1.4f, 1.6f);
        ++cases;
    }
    // Prefill: T = 1, T = 257 (not a chunk multiple), B = 2, with/without an
    // initial state, checked against both the reference and stepwise decode.
    for (bool with_initial : {false, true}) {
        ScanShape single;
        single.batches = 2;
        single.tokens = 1;
        single.heads = 4;
        single.columns = 4;
        single.state_width = 32;
        single.groups = 2;
        check_prefill(single, tyloi::tensor::kFloat32, with_initial);
        ++cases;
        ScanShape long_form = single;
        long_form.tokens = 257;
        check_prefill(long_form, tyloi::tensor::kFloat32, with_initial);
        ++cases;
        ScanShape bf16_form = long_form;
        bf16_form.tokens = 65;
        check_prefill(bf16_form, tyloi::tensor::kBFloat16, with_initial);
        ++cases;
    }
    {
        // A long prompt (1024 tokens) must stay exact against the reference
        // even though it is far beyond any internal chunking.
        ScanShape long_form;
        long_form.batches = 1;
        long_form.tokens = 1024;
        long_form.heads = 4;
        long_form.columns = 4;
        long_form.state_width = 32;
        long_form.groups = 2;
        check_prefill(long_form, tyloi::tensor::kFloat32, true);
        ++cases;
    }
    check_dt_clamp();
    ++cases;
    check_gated_norm(tyloi::tensor::kFloat32, tyloi::tensor::kFloat32);
    ++cases;
    check_gated_norm(tyloi::tensor::kFloat32, tyloi::tensor::kBFloat16);
    ++cases;
    check_gated_norm(tyloi::tensor::kBFloat16, tyloi::tensor::kBFloat16);
    ++cases;
    check_gated_norm(tyloi::tensor::kFloat16, tyloi::tensor::kFloat16);
    ++cases;
    for (auto dtype : {tyloi::tensor::kFloat32, tyloi::tensor::kFloat16, tyloi::tensor::kBFloat16}) {
        check_relu_squared(dtype);
        ++cases;
    }

    std::cout << "recurrent_mixer_ops cases=" << cases << " PASS\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
