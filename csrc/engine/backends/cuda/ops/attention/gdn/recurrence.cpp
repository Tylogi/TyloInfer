#include "backend.h"
#include "env.h"
#include "engine/backends/cuda/kernels/recurrent/gdn/raw.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include <stdexcept>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#define GGML_COMMON_DECL_CPP
#include "engine/tensor/encoding/ggml/src/ggml-common.h"
namespace raw = ::tyloi::cuda::gdn_raw;
static std::vector<::tyloi::DenseTensor> gdn_cuda_impl(::tyloi::DenseTensor q, ::tyloi::DenseTensor k,
                                                       ::tyloi::DenseTensor v, ::tyloi::DenseTensor g,
                                                       ::tyloi::DenseTensor beta,
                                                       MfqOptional<::tyloi::DenseTensor> state, bool inplace_state,
                                                       bool transposed_state = false, bool tiled_heads = false) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == ::tyloi::kFloat32))
        throw std::runtime_error("q must be cuda contiguous f32");
    int B = q.size(0), Hq = q.size(1), T = q.size(2), D = q.size(3);
    int Hv = v.size(1);
    int kda = (g.dim() == 4) ? 1 : 0;
    auto opts = q.options();
    if (!(k.is_cuda() && k.is_contiguous() && k.scalar_type() == ::tyloi::kFloat32))
        throw std::runtime_error("k must be cuda contiguous f32");
    if (!(v.is_cuda() && v.is_contiguous() && v.scalar_type() == ::tyloi::kFloat32))
        throw std::runtime_error("v must be cuda contiguous f32");
    if (!(k.size(0) == B && k.size(1) == Hq && k.size(2) == T && k.size(3) == D))
        throw std::runtime_error("GDN CUDA: k shape mismatch");
    if (!(v.size(0) == B && v.size(2) == T && v.size(3) == D))
        throw std::runtime_error("GDN CUDA: v shape mismatch");
    if (!(Hv % Hq == 0))
        throw std::runtime_error("GDN CUDA: value heads must be divisible by key heads");
    if (!(beta.is_cuda() && beta.is_contiguous() && beta.scalar_type() == ::tyloi::kFloat32))
        throw std::runtime_error("beta must be cuda contiguous f32");
    if (!(beta.dim() == 3 && beta.size(0) == B && beta.size(1) == Hv && beta.size(2) == T))
        throw std::runtime_error("GDN CUDA: beta must be [B,Hv,T]");
    if (!(g.is_cuda() && g.is_contiguous() && g.scalar_type() == ::tyloi::kFloat32))
        throw std::runtime_error("g must be cuda contiguous f32");
    if (kda) {
        if (!(g.size(0) == B && g.size(1) == Hv && g.size(2) == T && g.size(3) == D))
            throw std::runtime_error("GDN CUDA: KDA g must be [B,Hv,T,D]");
    } else {
        if (!(g.dim() == 3 && g.size(0) == B && g.size(1) == Hv && g.size(2) == T))
            throw std::runtime_error("GDN CUDA: g must be [B,Hv,T]");
    }
    auto out = ::tyloi::cuda::empty({B, Hv, T, D}, opts);
    if (!(!inplace_state || (state.has_value() && state->defined() && state->numel() > 0)))
        throw std::runtime_error("GDN CUDA inplace: state is required");
    auto s_out = inplace_state ? state.value() : ::tyloi::cuda::empty({B, Hv, D, D}, opts);
    if (!(s_out.is_cuda() && s_out.is_contiguous() && s_out.scalar_type() == ::tyloi::kFloat32))
        throw std::runtime_error("GDN CUDA: output state must be cuda contiguous f32");
    if (!(s_out.size(0) == B && s_out.size(1) == Hv && s_out.size(2) == D && s_out.size(3) == D))
        throw std::runtime_error("GDN CUDA: state shape must be [B,Hv,D,D]");

    auto initial_state =
        state.has_value() && state->defined() && state->numel() > 0 ? state->contiguous() : ::tyloi::DenseTensor{};
    const auto* col_env = tyloi::cuda::env_lookup("TYLOINFER_GDN_COLUMN");
    const auto* warp_env = tyloi::cuda::env_lookup("TYLOINFER_GDN_WARP");
    const bool warp = tiled_heads || transposed_state || !(warp_env && warp_env[0] == '0');
    const auto* columns_env = tyloi::cuda::env_lookup("TYLOINFER_GDN_PREFILL_COLUMNS");
    const int columns = columns_env ? std::atoi(columns_env) : (B * Hv >= 16 ? (T == 2 ? 2 : 4) : 0);
    const auto* short_option = tyloi::cuda::env_lookup("TYLOINFER_GDN_SHORT_COLUMNS");
    const bool short_columns = !short_option || short_option[0] != '0';
    const bool column_path =
        warp && !kda && D == 128 && (T > 8 || (T > 1 && short_columns)) && (columns == 2 || columns == 4);
    bool prepared = false;
    ::tyloi::DenseTensor decay;
    if (column_path) {
        const auto* option = tyloi::cuda::env_lookup("TYLOINFER_GDN_PREFILL_PREPARED_DECAY");
        prepared = T >= 128 && (!option || std::atoi(option) != 0);
        if (prepared)
            decay = ::tyloi::cuda::empty(g.sizes(), opts);
    }
    raw::Recurrence args{q.data_ptr<float>(),
                         k.data_ptr<float>(),
                         v.data_ptr<float>(),
                         g.data_ptr<float>(),
                         beta.data_ptr<float>(),
                         initial_state.defined() ? initial_state.data_ptr<float>() : nullptr,
                         out.data_ptr<float>(),
                         s_out.data_ptr<float>(),
                         decay.defined() ? decay.data_ptr<float>() : nullptr,
                         B,
                         Hq,
                         Hv,
                         T,
                         D,
                         columns,
                         bool(kda),
                         transposed_state,
                         tiled_heads,
                         warp,
                         col_env && col_env[0] == '1',
                         short_columns,
                         prepared};
    raw::recurrence(args, mfq_current_cuda_stream());
    return {out, s_out};
}

std::vector<::tyloi::DenseTensor> gdn_cuda(::tyloi::DenseTensor q, ::tyloi::DenseTensor k, ::tyloi::DenseTensor v,
                                           ::tyloi::DenseTensor g, ::tyloi::DenseTensor beta,
                                           MfqOptional<::tyloi::DenseTensor> state) {
    return gdn_cuda_impl(q, k, v, g, beta, state, false, false);
}

std::vector<::tyloi::DenseTensor> gdn_inplace_cuda(::tyloi::DenseTensor q, ::tyloi::DenseTensor k,
                                                   ::tyloi::DenseTensor v, ::tyloi::DenseTensor g,
                                                   ::tyloi::DenseTensor beta, ::tyloi::DenseTensor state) {
    return gdn_cuda_impl(q, k, v, g, beta, state, true, false);
}

std::vector<::tyloi::DenseTensor> gdn_transposed_cuda(::tyloi::DenseTensor q, ::tyloi::DenseTensor k,
                                                      ::tyloi::DenseTensor v, ::tyloi::DenseTensor g,
                                                      ::tyloi::DenseTensor beta,
                                                      MfqOptional<::tyloi::DenseTensor> state) {
    return gdn_cuda_impl(q, k, v, g, beta, state, false, true);
}

std::vector<::tyloi::DenseTensor> gdn_inplace_transposed_cuda(::tyloi::DenseTensor q, ::tyloi::DenseTensor k,
                                                              ::tyloi::DenseTensor v, ::tyloi::DenseTensor g,
                                                              ::tyloi::DenseTensor beta, ::tyloi::DenseTensor state) {
    return gdn_cuda_impl(q, k, v, g, beta, state, true, true);
}

std::vector<::tyloi::DenseTensor> gdn_inplace_tiled_cuda(::tyloi::DenseTensor q, ::tyloi::DenseTensor k,
                                                         ::tyloi::DenseTensor v, ::tyloi::DenseTensor g,
                                                         ::tyloi::DenseTensor beta, ::tyloi::DenseTensor state) {
    return gdn_cuda_impl(q, k, v, g, beta, state, true, false, true);
}

std::vector<::tyloi::DenseTensor> gdn_inplace_transposed_tiled_cuda(::tyloi::DenseTensor q, ::tyloi::DenseTensor k,
                                                                    ::tyloi::DenseTensor v, ::tyloi::DenseTensor g,
                                                                    ::tyloi::DenseTensor beta,
                                                                    ::tyloi::DenseTensor state) {
    return gdn_cuda_impl(q, k, v, g, beta, state, true, true, true);
}

std::vector<::tyloi::DenseTensor> gdn_tiled_cuda(::tyloi::DenseTensor q, ::tyloi::DenseTensor k, ::tyloi::DenseTensor v,
                                                 ::tyloi::DenseTensor g, ::tyloi::DenseTensor beta,
                                                 MfqOptional<::tyloi::DenseTensor> state) {
    return gdn_cuda_impl(q, k, v, g, beta, state, false, false, true);
}

std::vector<::tyloi::DenseTensor> gdn_transposed_tiled_cuda(::tyloi::DenseTensor q, ::tyloi::DenseTensor k,
                                                            ::tyloi::DenseTensor v, ::tyloi::DenseTensor g,
                                                            ::tyloi::DenseTensor beta,
                                                            MfqOptional<::tyloi::DenseTensor> state) {
    return gdn_cuda_impl(q, k, v, g, beta, state, false, true, true);
}

int gdn_decode_tiles(int device, std::int64_t batch, std::int64_t value_heads) {
    if (const auto* value = tyloi::cuda::env_lookup("TYLOINFER_GDN_DECODE_TILES"); value && *value) {
        if (std::strcmp(value, "4") == 0)
            return 4;
        if (std::strcmp(value, "2") == 0)
            return 2;
        if (std::strcmp(value, "1") == 0)
            return 1;
        throw std::runtime_error("TYLOINFER_GDN_DECODE_TILES must be 1, 2 or 4");
    }
    static thread_local int cached_device = -1;
    static thread_local int processors = 0;
    if (cached_device != device) {
        TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device));
        cached_device = device;
    }
    // Keep two blocks per SM available for state loads. More column tiles
    // duplicate convolution and normalization once the heads provide that work.
    const auto heads = batch * value_heads;
    if (heads >= 2LL * processors)
        return 1;
    return heads >= processors ? 2 : 4;
}

tyloi::DenseTensor gdn_decode_state_host_addresses(std::span<const std::array<const tyloi::DenseTensor*, 3>> rows) {
    const auto options = tyloi::TensorOptions{}.device(tyloi::kCPU).dtype(tyloi::kInt64);
    auto addresses = tyloi::cuda::empty({static_cast<std::int64_t>(rows.size()), 3}, options);
    auto* address = addresses.data_ptr<std::int64_t>();
    for (const auto& row : rows)
        for (const auto* tensor : row)
            *address++ = tensor ? reinterpret_cast<std::int64_t>(tensor->data_ptr()) : 0;
    return addresses;
}

tyloi::DenseTensor gdn_decode_state_addresses(std::span<const std::array<const tyloi::DenseTensor*, 3>> rows,
                                              tyloi::Device device) {
    return gdn_decode_state_host_addresses(rows).to(device);
}

static std::vector<::tyloi::DenseTensor> gdn_decode_core_impl(
    ::tyloi::DenseTensor qkv, ::tyloi::DenseTensor output_gate, ::tyloi::DenseTensor alpha, ::tyloi::DenseTensor beta,
    ::tyloi::DenseTensor convolution_state, ::tyloi::DenseTensor recurrent_state,
    ::tyloi::DenseTensor convolution_weight, ::tyloi::DenseTensor dt_bias, ::tyloi::DenseTensor a_log,
    ::tyloi::DenseTensor norm_weight, int64_t key_heads, int64_t value_heads, int64_t width, double convolution_eps,
    double norm_eps, bool silu_gate, bool output_half, bool transposed_state, ::tyloi::DenseTensor workspace,
    bool inplace_state, ::tyloi::DenseTensor state_addresses, ::tyloi::DenseTensor checkpoint_convolution = {},
    ::tyloi::DenseTensor checkpoint_recurrent = {}, bool tiled_heads = false, bool quantize_output = false,
    bool position_major = false, bool (*numeric)(const void*, std::uintptr_t) = nullptr) {
    constexpr int threads = 256;
    if (!(width == 32 || width == 64 || width == 128))
        throw std::runtime_error("GDN decode core width unsupported");
    if (!(threads == 256 || threads == 512 || threads == 1024))
        throw std::runtime_error("GDN decode core block width unsupported");
    if (!(qkv.dim() == 3 && qkv.size(0) > 0 && key_heads > 0 && value_heads > 0 && value_heads % key_heads == 0 &&
          key_heads <= std::numeric_limits<int>::max() / width &&
          value_heads <= std::numeric_limits<int>::max() / width))
        throw std::runtime_error("GDN decode core heads/batch disagree");
    const int64_t batch = qkv.size(0), channels = (2 * key_heads + value_heads) * width,
                  taps = convolution_state.size(1) + 1;
    if (!(channels <= std::numeric_limits<int>::max() && taps > 1 && taps <= std::numeric_limits<int>::max() &&
          batch <= std::numeric_limits<int>::max() / value_heads && std::isfinite(convolution_eps) &&
          convolution_eps > 0 && std::isfinite(norm_eps) && norm_eps > 0))
        throw std::runtime_error("GDN decode core geometry/epsilon exceeds supported bounds");
    if (!(qkv.is_cuda() && qkv.stride(2) == 1 && qkv.stride(0) >= channels &&
          (qkv.scalar_type() == ::tyloi::kFloat16 || qkv.scalar_type() == ::tyloi::kFloat32) &&
          qkv.sizes().vec() == std::vector<int64_t>({batch, 1, channels})))
        throw std::runtime_error("GDN decode core qkv disagrees");
    const auto device = qkv.device();
    const int tiles = gdn_decode_tiles(device.index, batch, value_heads);
    if (batch > std::numeric_limits<int>::max() / value_heads / tiles)
        throw std::runtime_error("GDN decode core tiled launch exceeds supported bounds");
    const auto real = [&](const ::tyloi::DenseTensor& t) {
        return t.is_cuda() && t.device() == device && t.is_contiguous() && t.scalar_type() == ::tyloi::kFloat32;
    };
    const bool independent = state_addresses.defined();
    if (!(!independent || (inplace_state && state_addresses.is_cuda() && state_addresses.device() == device &&
                           state_addresses.is_contiguous() && state_addresses.scalar_type() == ::tyloi::kInt64 &&
                           state_addresses.sizes().vec() == std::vector<int64_t>({batch, 3}))))
        throw std::runtime_error("GDN independent state addresses require inplace CUDA int64 [B,3]");
    if (!(real(convolution_state) && real(recurrent_state) && real(convolution_weight) && real(dt_bias) &&
          real(a_log) && real(norm_weight)))
        throw std::runtime_error("GDN decode core parameters disagree");
    if (!(!checkpoint_convolution.defined() ||
          (!independent && real(checkpoint_convolution) && real(checkpoint_recurrent) &&
           checkpoint_convolution.sizes() == convolution_state.sizes() &&
           checkpoint_recurrent.sizes() == recurrent_state.sizes() &&
           checkpoint_convolution.data_ptr() != convolution_state.data_ptr() &&
           checkpoint_recurrent.data_ptr() != recurrent_state.data_ptr())))
        throw std::runtime_error("GDN core checkpoint storage disagrees");
    const int64_t state_batch = independent ? 1 : batch;
    if (!(convolution_state.sizes().vec() == std::vector<int64_t>({state_batch, taps - 1, channels}) &&
          recurrent_state.sizes().vec() == std::vector<int64_t>({state_batch, value_heads, width, width})))
        throw std::runtime_error("GDN decode core state shape disagrees");
    const bool channels_first = convolution_weight.sizes().vec() == std::vector<int64_t>({channels, 1, taps});
    if (!(channels_first || convolution_weight.sizes().vec() == std::vector<int64_t>({taps, channels})))
        throw std::runtime_error("GDN decode core conv weight disagrees");
    if (!(output_gate.is_cuda() && alpha.is_cuda() && beta.is_cuda() && output_gate.device() == device &&
          alpha.device() == device && beta.device() == device && output_gate.dim() == 3 && output_gate.stride(2) == 1 &&
          output_gate.stride(0) >= value_heads * width &&
          output_gate.sizes().vec() == std::vector<int64_t>({batch, 1, value_heads * width}) &&
          alpha.sizes().vec() == std::vector<int64_t>({batch, 1, value_heads}) && beta.sizes() == alpha.sizes() &&
          output_gate.scalar_type() == alpha.scalar_type() && alpha.scalar_type() == beta.scalar_type() &&
          (alpha.scalar_type() == ::tyloi::kFloat16 || alpha.scalar_type() == ::tyloi::kFloat32)))
        throw std::runtime_error("GDN decode core gate inputs disagree");
    if (!(dt_bias.numel() == value_heads && a_log.numel() == value_heads && norm_weight.numel() == width))
        throw std::runtime_error("GDN decode core vector width disagrees");
    MfqCudaGuard guard(device);
    TYLOINFER_RUNTIME_CHECK(!position_major || quantize_output, "GDN position-major output requires Q8 preparation");
    auto output =
        quantize_output
            ? ::tyloi::cuda::empty(
                  {position_major ? int64_t(tyloi::cuda::gguf::interleaved_activation_bytes(batch, value_heads * width))
                                  : batch * value_heads * (width / 32) * int64_t(sizeof(block_q8_1))},
                  qkv.options().dtype(::tyloi::kUInt8))
            : ::tyloi::cuda::empty({batch, 1, value_heads * width},
                                   qkv.options().dtype(output_half ? ::tyloi::kFloat16 : ::tyloi::kFloat32));
    const auto* conv_option = tyloi::cuda::env_lookup("TYLOINFER_GDN_INPLACE_CONV");
    const bool conv_default = transposed_state;
    const bool inplace_conv = (conv_option ? conv_option[0] != '0' : conv_default) && inplace_state && tiles > 1 &&
                              value_heads / key_heads <= 24;
    auto conv = inplace_conv ? (independent ? ::tyloi::DenseTensor{} : convolution_state)
                             : ::tyloi::cuda::empty({batch, taps - 1, channels}, convolution_state.options());
    auto state = inplace_state ? recurrent_state : ::tyloi::cuda::empty_like(recurrent_state);
    if (tiles > 1 && !workspace.defined() && !independent)
        workspace = ::tyloi::cuda::zeros({batch, value_heads, width + 1}, convolution_state.options());
    if (!(!workspace.defined() ||
          (real(workspace) && workspace.sizes().vec() == std::vector<int64_t>({state_batch, value_heads, width + 1}))))
        throw std::runtime_error("GDN decode core workspace shape/device/dtype disagrees");
    const auto* reductions = tyloi::cuda::env_lookup("TYLOINFER_GDN_WARP_REDUCTIONS");
    raw::Decode args{};
    args.qkv = qkv.data_ptr();
    args.gate = output_gate.data_ptr();
    args.alpha = alpha.data_ptr();
    args.beta = beta.data_ptr();
    args.conv_state = convolution_state.data_ptr<float>();
    args.state = recurrent_state.data_ptr<float>();
    args.weight = convolution_weight.data_ptr<float>();
    args.dt_bias = dt_bias.data_ptr<float>();
    args.a_log = a_log.data_ptr<float>();
    args.norm = norm_weight.data_ptr<float>();
    args.output = output.data_ptr();
    args.conv_out = conv.defined() ? conv.data_ptr<float>() : nullptr;
    args.state_out = state.data_ptr<float>();
    args.workspace = workspace.defined() ? workspace.data_ptr<float>() : nullptr;
    args.checkpoint_conv = checkpoint_convolution.defined() ? checkpoint_convolution.data_ptr<float>() : nullptr;
    args.checkpoint_state = checkpoint_recurrent.defined() ? checkpoint_recurrent.data_ptr<float>() : nullptr;
    args.state_addresses = independent ? state_addresses.data_ptr<int64_t>() : nullptr;
    args.batch = int(batch);
    args.key_heads = int(key_heads);
    args.value_heads = int(value_heads);
    args.width = int(width);
    args.taps = int(taps);
    args.tiles = tiles;
    args.layout = channels_first ? 0 : 1;
    args.conv_eps = float(convolution_eps);
    args.norm_eps = norm_eps;
    args.silu = silu_gate;
    args.output_half = output_half;
    args.gate_half = alpha.scalar_type() == ::tyloi::kFloat16;
    args.transposed = transposed_state;
    args.inplace_conv = inplace_conv;
    args.warp_reductions = !reductions || reductions[0] != '0';
    args.probe = tyloi::cuda::env_lookup("TYLOINFER_GDN_PROBE_RESOURCES") != nullptr;
    args.tiled = tiled_heads;
    args.qkv_float = qkv.scalar_type() == ::tyloi::kFloat32;
    args.quantize_output = quantize_output;
    args.position_major = position_major;
    args.alpha_stride0 = alpha.stride(0);
    args.alpha_stride2 = alpha.stride(2);
    args.beta_stride0 = beta.stride(0);
    args.beta_stride2 = beta.stride(2);
    args.qkv_stride0 = qkv.stride(0);
    args.gate_stride0 = output_gate.stride(0);
    const auto stream = mfq_current_cuda_stream();
    if (!numeric || !numeric(&args, reinterpret_cast<std::uintptr_t>(stream)))
        raw::decode(args, stream);
    return {output, conv, state};
}

std::vector<::tyloi::DenseTensor>
gdn_decode_core_cuda(::tyloi::DenseTensor qkv, ::tyloi::DenseTensor output_gate, ::tyloi::DenseTensor alpha,
                     ::tyloi::DenseTensor beta, ::tyloi::DenseTensor convolution_state,
                     ::tyloi::DenseTensor recurrent_state, ::tyloi::DenseTensor convolution_weight,
                     ::tyloi::DenseTensor dt_bias, ::tyloi::DenseTensor a_log, ::tyloi::DenseTensor norm_weight,
                     int64_t key_heads, int64_t value_heads, int64_t width, double convolution_eps, double norm_eps,
                     bool silu_gate, bool output_half, bool transposed_state, ::tyloi::DenseTensor workspace,
                     bool inplace_state, ::tyloi::DenseTensor state_addresses, bool tiled_heads, bool quantize_output,
                     bool position_major, bool (*numeric)(const void*, std::uintptr_t)) {
    return gdn_decode_core_impl(qkv, output_gate, alpha, beta, convolution_state, recurrent_state, convolution_weight,
                                dt_bias, a_log, norm_weight, key_heads, value_heads, width, convolution_eps, norm_eps,
                                silu_gate, output_half, transposed_state, workspace, inplace_state, state_addresses, {},
                                {}, tiled_heads, quantize_output, position_major, numeric);
}

std::vector<::tyloi::DenseTensor> gdn_decode_core_checkpoint_cuda(
    ::tyloi::DenseTensor qkv, ::tyloi::DenseTensor output_gate, ::tyloi::DenseTensor alpha, ::tyloi::DenseTensor beta,
    ::tyloi::DenseTensor convolution_state, ::tyloi::DenseTensor recurrent_state,
    ::tyloi::DenseTensor convolution_weight, ::tyloi::DenseTensor dt_bias, ::tyloi::DenseTensor a_log,
    ::tyloi::DenseTensor norm_weight, int64_t key_heads, int64_t value_heads, int64_t width, double convolution_eps,
    double norm_eps, bool silu_gate, bool output_half, bool transposed_state, ::tyloi::DenseTensor workspace,
    bool inplace_state, ::tyloi::DenseTensor checkpoint_convolution, ::tyloi::DenseTensor checkpoint_recurrent,
    bool tiled_heads, bool quantize_output, bool position_major) {
    return gdn_decode_core_impl(qkv, output_gate, alpha, beta, convolution_state, recurrent_state, convolution_weight,
                                dt_bias, a_log, norm_weight, key_heads, value_heads, width, convolution_eps, norm_eps,
                                silu_gate, output_half, transposed_state, workspace, inplace_state, {},
                                checkpoint_convolution, checkpoint_recurrent, tiled_heads, quantize_output,
                                position_major);
}
