#include "engine/ops/gdn.h"

#include "engine/ops/ops.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#include "engine/backends/cuda/native/allocation.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/attention/gdn/replay.h"
#include "engine/backends/cuda/native/matmul_rows.h"
#include "engine/backends/cuda/ops/attention/gdn/launch.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/ops/projection/scaled.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/native/env.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <map>

#include <optional>
#include <stdexcept>
#include <utility>

namespace tyloi::ops {
struct Gdn::State::Impl {
    Tensor core_workspace{DenseTensor{}};
    std::shared_ptr<Gdn::VerificationCommit> verification;
    std::int64_t verification_position = 0, verification_tokens = 0;
    // Keep failed graph bridge allocations alive until the runtime drains and resets the request.
    std::vector<DenseTensor> failed_conv, failed_state;
    DenseTensor failed_output;
};
namespace detail {
inline thread_local int64_t gdn_projection_rows = 0;
class GdnCore {
  public:
    using State = ::tyloi::ops::Gdn::State;
    GdnCore(std::shared_ptr<const GdnWeights> weights, int64_t key_heads, int64_t value_heads, int64_t width,
            int64_t kernel, double eps, bool silu_gate, bool fused_decode = true, bool transposed_state = true,
            bool fused_output = true, bool grouped_projection = true, bool fused_preparation = true,
            bool fused_core = true)
        : w_(std::move(weights)), nk_(key_heads), nv_(value_heads), d_(width), kernel_(kernel), eps_(eps),
          silu_gate_(silu_gate), fused_decode_(fused_decode),
          transposed_state_(fused_decode && transposed_state && (width == 32 || width == 64 || width == 128)),
          fused_output_(fused_output), grouped_projection_(grouped_projection), fused_preparation_(fused_preparation),
          fused_core_(fused_core) {
        if (!(nk_ > 0 && nv_ > 0 && nv_ % nk_ == 0 && d_ > 0 && kernel_ > 1 && eps_ > 0))
            throw std::runtime_error("invalid Qwen4 GDN head/convolution geometry");
    }
    void reset(State& request, bool retain_storage = false) {
        request.impl_->verification.reset();
        request.impl_->failed_conv.clear();
        request.impl_->failed_state.clear();
        request.impl_->failed_output = {};
        if (retain_storage) {
            if (request.conv.dense().defined())
                request.conv.dense().zero_();
            if (request.recurrent.dense().defined())
                request.recurrent.dense().zero_();
            if (request.impl_->core_workspace.dense().defined())
                request.impl_->core_workspace.dense().zero_();
        } else {
            request.conv.dense() = DenseTensor();
            request.recurrent.dense() = DenseTensor();
            request.impl_->core_workspace.dense() = DenseTensor();
        }
        commit(request);
    }
    void commit(State& request) {
        if (request.impl_->verification) {
            request.impl_->verification->resolve(request.impl_->verification_tokens);
            request.impl_->verification.reset();
        }
        request.saved_conv = Tensor{};
        request.saved_state = Tensor{};
        request.saved_prefix_conv.clear();
        request.saved_prefix_state.clear();
        request.saved_prefix_position = -1;
    }
    void rollback(State& request, int64_t keep = -1) {
        if (request.impl_->verification) {
            const auto count = keep - request.impl_->verification_position;
            if (count < 1 || count > request.impl_->verification_tokens)
                throw std::invalid_argument("recorded GDN rollback prefix is out of range");
            request.impl_->verification->resolve(count);
            request.impl_->verification.reset();
            commit(request);
            return;
        }
        if (!request.saved_conv.defined())
            throw std::runtime_error("Qwen4 GDN has no speculative checkpoint");
        if (keep >= 0 && request.saved_prefix_position >= 0) {
            const auto index = keep - request.saved_prefix_position;
            if (!(index >= 0 && index < int64_t(request.saved_prefix_conv.size())))
                throw std::runtime_error("Qwen4 GDN prefix checkpoint is out of range");
            request.saved_conv = request.saved_prefix_conv[index];
            request.saved_state = request.saved_prefix_state[index];
        }
        if (request.conv.dense().defined())
            cuda::copy_recurrent_state(request.conv.dense(), request.saved_conv.dense());
        else
            request.conv.dense() = request.saved_conv.dense();
        if (request.recurrent.dense().defined())
            cuda::copy_recurrent_state(request.recurrent.dense(), request.saved_state.dense());
        else
            request.recurrent.dense() = request.saved_state.dense();
        commit(request);
    }
    const DenseTensor& conv_state(const State& request) const { return request.conv.dense(); }
    void initialize_request_cache(State& request, bool allocate_counters = true) {
        // Recurrence is allocated on first use, outside temporary pool pages.
        // Keep the reusable decode counters out of graph scratch as well.
        ::tyloi::cuda::ResidentAllocationScope resident;
        auto options = w_->norm.dense().options().dtype(::tyloi::kFloat32);
        if (allocate_counters && !request.impl_->core_workspace.dense().defined() && fused_core_ && fused_decode_ &&
            fused_preparation_ && fused_output_ && transposed_state_)
            request.impl_->core_workspace.dense() = ::tyloi::cuda::zeros({1, nv_, d_ + 1}, options);
    }
    std::size_t growth_bytes(const State& request) const {
        return (request.conv.dense().defined() ? 0 : std::size_t(kernel_ - 1) * (2 * nk_ + nv_) * d_ * sizeof(float)) +
               (request.recurrent.dense().defined() ? 0 : std::size_t(nv_) * d_ * d_ * sizeof(float));
    }
    std::pair<std::size_t, std::size_t> ordinary_growth_bytes(const State& request, int64_t batch,
                                                              int64_t tokens) const {
        if (!(batch > 0 && tokens > 0 && nk_ > 0 && nv_ > 0 && d_ > 0 && kernel_ > 1 &&
              nk_ <= (std::numeric_limits<int64_t>::max() - nv_) / 2 &&
              tokens <= std::numeric_limits<int64_t>::max() - (kernel_ - 1)))
            throw std::runtime_error("invalid GDN growth geometry");
        if (request.conv.dense().defined()) {
            if (!(request.conv.dense().size(0) == batch))
                throw std::runtime_error("GDN batch changed");
        }
        const auto device = w_->norm.device();
        const auto bytes = [&](const auto& shape) {
            return ::tyloi::make_contiguous_view(nullptr, shape, ::tyloi::kFloat32, device).nbytes();
        };
        std::size_t retained = 0, temporary = 0;
        const auto add = [](std::size_t& total, std::size_t value) {
            if (total > std::numeric_limits<std::size_t>::max() - value)
                throw std::overflow_error("GDN growth overflow");
            total += value;
        };
        const std::array<int64_t, 4> joined{batch, kernel_ - 1 + tokens, 2 * nk_ + nv_, d_};
        const std::array<int64_t, 4> conv{batch, kernel_ - 1, 2 * nk_ + nv_, d_};
        const std::array<int64_t, 4> recurrent{batch, nv_, d_, d_};
        const auto joined_bytes = bytes(joined), conv_bytes = bytes(conv), recurrent_bytes = bytes(recurrent);
        add(temporary, joined_bytes);
        if (!request.conv.dense().defined()) {
            add(temporary, conv_bytes);
            add(retained, conv_bytes);
        } else if (batch > 1)
            add(temporary, conv_bytes);
        if (request.recurrent.dense().defined())
            add(temporary, recurrent_bytes);
        else {
            add(retained, recurrent_bytes);
            if (device.is_cuda())
                add(temporary, recurrent_bytes);
        }
        if (tokens == 1 && request.conv.dense().defined() && request.recurrent.dense().defined() &&
            !request.impl_->core_workspace.dense().defined() && fused_core_ && fused_decode_ && fused_preparation_ &&
            fused_output_ && transposed_state_) {
            if (d_ == std::numeric_limits<int64_t>::max())
                throw std::overflow_error("GDN workspace overflow");
            const std::array<int64_t, 3> workspace{batch, nv_, d_ + 1};
            add(retained, bytes(workspace));
        }
        return {retained, temporary};
    }
    std::size_t checkpoint_growth_bytes(const State& request, int64_t batch, int64_t tokens, int64_t confirmed) const {
        if (tokens <= 8) {
            if (!(request.conv.dense().defined() && request.recurrent.dense().defined()))
                throw std::runtime_error("GDN verification requires committed recurrent state");
        }
        const auto count = tokens <= 8 ? tokens - confirmed : 1;
        const std::array<int64_t, 4> conv{batch, kernel_ - 1, 2 * nk_ + nv_, d_};
        const std::array<int64_t, 4> recurrent{batch, nv_, d_, d_};
        const auto a = ::tyloi::make_contiguous_view(nullptr, conv, ::tyloi::kFloat32, w_->norm.device()).nbytes();
        const auto b = ::tyloi::make_contiguous_view(nullptr, recurrent, ::tyloi::kFloat32, w_->norm.device()).nbytes();
        if (a > std::numeric_limits<std::size_t>::max() - b ||
            (a + b && std::size_t(count) > std::numeric_limits<std::size_t>::max() / (a + b)))
            throw std::overflow_error("GDN checkpoint growth overflow");
        return (a + b) * std::size_t(count);
    }
    std::size_t request_cache_growth_bytes(const State& request) const {
        return growth_bytes(request) + (fused_core_ && fused_decode_ && fused_preparation_ && fused_output_ &&
                                                transposed_state_ && !request.impl_->core_workspace.dense().defined()
                                            ? std::size_t(nv_) * (d_ + 1) * sizeof(float)
                                            : 0);
    }
    void restore_session(State& request, const DenseTensor& convolution, const DenseTensor& recurrent,
                         bool retain_storage = false) {
        request.impl_->verification.reset();
        if (!(convolution.defined() && recurrent.defined()))
            throw std::runtime_error("missing Qwen4 GDN session state");
        if (retain_storage) {
            if (!(request.conv.dense().defined() && request.recurrent.dense().defined() &&
                  request.conv.dense().sizes() == convolution.sizes() &&
                  request.recurrent.dense().sizes() == recurrent.sizes()))
                throw std::runtime_error("Qwen4 GDN graph session geometry changed");
            commit(request);
            request.conv.dense().copy_(convolution);
            request.recurrent.dense().copy_(recurrent);
        } else {
            reset(request);
            request.conv.dense() = convolution.clone();
            request.recurrent.dense() = recurrent.clone();
        }
    }
    DenseTensor recurrent_state(const State& request) const {
        return request.recurrent.dense().defined() && transposed_state_ ? request.recurrent.dense().transpose(-1, -2)
                                                                        : request.recurrent.dense();
    }
    std::vector<::tyloi::Tensor*> graph_state(State& request) { return {&request.conv, &request.recurrent}; }
    std::vector<DenseTensor> project_inputs(const DenseTensor& x) const;
    DenseTensor project_output(const DenseTensor& x) const;
    const GgmlQuantizedTensor* q8_output_weight(const DenseTensor& source) const;
    DenseTensor project_output_q8(const GgmlQuantizedTensor& weight, const DenseTensor& packed,
                                  const DenseTensor& source, bool position_major) const;
    static DenseTensor independent_host_addresses(const std::vector<std::pair<const GdnCore*, State*>>& rows) {
        if (rows.size() < 2 || rows.size() > 32)
            return {};
        const auto inplace = ::tyloi::cuda::options::gdn_inplace_state();
        if (inplace && !*inplace)
            return {};
        const auto& first = *rows.front().first;
        const auto& first_state = *rows.front().second;
        const auto eligible = [](const auto& entry) {
            const auto& row = *entry.first;
            const auto& request = *entry.second;
            return row.fused_core_ && row.fused_decode_ && row.fused_preparation_ && row.fused_output_ &&
                   row.transposed_state_ && (row.d_ == 32 || row.d_ == 64 || row.d_ == 128) &&
                   request.conv.dense().defined() && request.recurrent.dense().defined() &&
                   request.impl_->core_workspace.dense().defined() && request.conv.dense().is_cuda() &&
                   request.recurrent.dense().is_cuda() && request.impl_->core_workspace.dense().is_cuda() &&
                   request.conv.dense().is_contiguous() && request.recurrent.dense().is_contiguous() &&
                   request.impl_->core_workspace.dense().is_contiguous() &&
                   request.conv.dense().scalar_type() == ::tyloi::kFloat32 &&
                   request.recurrent.dense().scalar_type() == ::tyloi::kFloat32 &&
                   request.impl_->core_workspace.dense().scalar_type() == ::tyloi::kFloat32 &&
                   request.conv.dense().sizes().vec() ==
                       std::vector<int64_t>({1, row.kernel_ - 1, (2 * row.nk_ + row.nv_) * row.d_}) &&
                   request.recurrent.dense().sizes().vec() == std::vector<int64_t>({1, row.nv_, row.d_, row.d_}) &&
                   request.impl_->core_workspace.dense().sizes().vec() ==
                       std::vector<int64_t>({1, row.nv_, row.d_ + 1});
        };
        if (::tyloi::cuda::options::gdn_independent_batch_trace())
            std::fprintf(stderr,
                         "gdn_batch_state eligible=%d flags=%d%d%d%d%d conv=%d state=%d counters=%d "
                         "geometry=%lld/%lld/%lld/%lld\n",
                         int(eligible(rows.front())), int(first.fused_core_), int(first.fused_decode_),
                         int(first.fused_preparation_), int(first.fused_output_), int(first.transposed_state_),
                         int(first_state.conv.dense().defined()), int(first_state.recurrent.dense().defined()),
                         int(first_state.impl_->core_workspace.dense().defined()), (long long)first.nk_,
                         (long long)first.nv_, (long long)first.d_, (long long)first.kernel_);
        if (!eligible(rows.front()))
            return {};
        for (const auto& row : rows)
            if (!eligible(row) || row.first->nk_ != first.nk_ || row.first->nv_ != first.nv_ ||
                row.first->d_ != first.d_ || row.first->kernel_ != first.kernel_ || row.first->eps_ != first.eps_ ||
                row.first->w_->tiled_heads != first.w_->tiled_heads || row.first->silu_gate_ != first.silu_gate_ ||
                row.second->recurrent.dense().device() != first_state.recurrent.dense().device() ||
                row.second->conv.dense().device() != first_state.recurrent.dense().device() ||
                row.second->impl_->core_workspace.dense().device() != first_state.recurrent.dense().device() ||
                row.first->w_->conv.dense().data_ptr() != first.w_->conv.dense().data_ptr() ||
                row.first->w_->norm.dense().data_ptr() != first.w_->norm.dense().data_ptr() ||
                row.first->w_->dt_bias.dense().data_ptr() != first.w_->dt_bias.dense().data_ptr() ||
                row.first->w_->a_log.dense().data_ptr() != first.w_->a_log.dense().data_ptr())
                return {};
        std::vector<std::array<const DenseTensor*, 3>> sources;
        sources.reserve(rows.size());
        for (const auto& row : rows)
            sources.push_back({&row.second->conv.dense(), &row.second->recurrent.dense(),
                               &row.second->impl_->core_workspace.dense()});
        return gdn_decode_state_host_addresses(sources);
    }
    DenseTensor forward_independent_batch(State& request, const DenseTensor& x,
                                          const std::vector<DenseTensor>& projections, const DenseTensor& addresses) {
        if (::tyloi::cuda::options::gdn_independent_batch_trace() && projections.size() == 4)
            std::fprintf(stderr, "gdn_batch_projection input=%d qkv=%d gate=%d alpha=%d beta=%d rows=%lld\n",
                         int(x.scalar_type()), int(projections[0].scalar_type()), int(projections[1].scalar_type()),
                         int(projections[2].scalar_type()), int(projections[3].scalar_type()), (long long)x.size(0));
        if (!addresses.defined() || projections.size() != 4 || x.size(1) != 1 ||
            (x.scalar_type() != ::tyloi::kFloat16 && x.scalar_type() != ::tyloi::kFloat32) ||
            (projections[0].scalar_type() != ::tyloi::kFloat16 && projections[0].scalar_type() != ::tyloi::kFloat32) ||
            projections[1].scalar_type() != projections[2].scalar_type() ||
            projections[2].scalar_type() != projections[3].scalar_type() ||
            (projections[1].scalar_type() != ::tyloi::kFloat16 && projections[1].scalar_type() != ::tyloi::kFloat32))
            return {};
        if (::tyloi::cuda::options::gdn_independent_batch_trace())
            std::fprintf(stderr, "gdn_batch_core rows=%lld\n", (long long)x.size(0));
        auto weight = w_->conv.dense();
        if (weight.dim() == 2 && weight.size(0) == (2 * nk_ + nv_) * d_ && weight.size(1) == kernel_)
            weight = weight.reshape({(2 * nk_ + nv_) * d_, 1, kernel_});
        const auto stride_setting = ::tyloi::cuda::options::gdn_strided_projections();
        const auto direct = [&](const DenseTensor& value) {
            return !stride_setting || *stride_setting ? value : value.contiguous();
        };
        const auto* q8_output = q8_output_weight(x);
        auto result = gdn_decode_core_cuda(
            direct(projections[0]), direct(projections[1]), projections[2].reshape({x.size(0), 1, nv_}),
            projections[3].reshape({x.size(0), 1, nv_}), request.conv.dense(), request.recurrent.dense(), weight,
            w_->dt_bias.dense(), w_->a_log.dense(), w_->norm.dense(), nk_, nv_, d_, 1e-6, eps_, silu_gate_,
            x.scalar_type() == ::tyloi::kFloat16, true, request.impl_->core_workspace.dense(), true, addresses,
            w_->tiled_heads, q8_output != nullptr);
        if (auto* window = tyloi::cuda::DecodeWindow::recording())
            window->mark_current("gdn_recurrence_end");
        return q8_output ? project_output_q8(*q8_output, result[0], x, false) : project_output(result[0]);
    }
    bool records_verification(const State& request, std::int64_t tokens) const {
        const auto* enabled = tyloi::cuda::env_lookup("TYLOINFER_MTP_GDN_REPLAY");
        return (!enabled || enabled[0] != '0') && tokens >= 2 && tokens <= 8 && d_ == 128 && kernel_ == 4 &&
               nv_ <= 65535 && fused_core_ && fused_decode_ && fused_preparation_ && fused_output_ &&
               transposed_state_ && request.conv.defined() && request.recurrent.defined() &&
               request.recurrent.is_cuda() && request.recurrent.size(0) == 1;
    }
    DenseTensor verify_readonly_batch(std::span<const State* const> requests, const DenseTensor& x,
                                      std::span<Gdn::VerificationRecord> records, std::vector<DenseTensor> inputs,
                                      const DenseTensor& addresses, bool project_final) const {
        if (requests.empty() || x.dim() != 3 || x.size(0) != int64_t(requests.size()) ||
            records.size() != requests.size() || (requests.size() > 1 && !addresses.defined()))
            throw std::invalid_argument("invalid GDN verification batch geometry");
        for (const auto* request : requests)
            if (!request || !records_verification(*request, x.size(1)))
                throw std::invalid_argument("unsupported GDN verification record geometry");
        if (inputs.empty())
            inputs = project_inputs(x);
        if (inputs.size() != 4)
            throw std::invalid_argument("GDN verification requires four projections");
        const auto real = [](const DenseTensor& value) {
            return value.scalar_type() == kFloat16 || value.scalar_type() == kFloat32;
        };
        if (!real(inputs[0]))
            inputs[0] = inputs[0].to(kFloat32);
        if (!real(inputs[1]) || inputs[1].scalar_type() != inputs[2].scalar_type() ||
            inputs[1].scalar_type() != inputs[3].scalar_type())
            for (std::size_t i = 1; i < inputs.size(); ++i)
                inputs[i] = inputs[i].to(kFloat32);
        const auto width = x.size(1);
        auto weight = w_->conv.dense();
        if (weight.dim() == 2)
            weight = weight.reshape({(2 * nk_ + nv_) * d_, 1, kernel_});
        const auto batch = x.size(0);
        const auto* output = project_final ? q8_output_weight(x) : nullptr;
        const bool position_major = output && cuda::gguf::position_major_q8(*output, batch * width);
        const auto& request = *requests.front();
        auto verified = gdn_verify_window_cuda(
            inputs[0], inputs[1], inputs[2].reshape({batch, width, nv_}), inputs[3].reshape({batch, width, nv_}),
            request.conv.dense(), request.recurrent.dense(), weight, w_->dt_bias.dense(), w_->a_log.dense(),
            w_->norm.dense(), int(nk_), int(nv_), 1e-6, eps_, silu_gate_, x.scalar_type() == kFloat16,
            transposed_state_, w_->tiled_heads, output != nullptr, position_major, addresses);
        for (std::size_t row = 0; row < requests.size(); ++row) {
            auto updates = batch == 1 ? verified[3] : verified[3].narrow(0, row, 1).reshape({width, nv_, 257});
            records[row] = {Tensor(inputs[0].narrow(0, row, 1)), Tensor(updates), int(nk_), transposed_state_,
                            w_->tiled_heads};
        }
        if (auto* window = tyloi::cuda::DecodeWindow::recording())
            window->mark_current("gdn_recurrence_end");
        return output          ? project_output_q8(*output, verified[0], x, position_major)
               : project_final ? project_output(verified[0])
                               : verified[0];
    }
    DenseTensor graph_addresses(std::span<const Gdn::GraphRow> rows, int64_t width) const {
        if (rows.size() < 2 || rows.size() > 65535 || width < 2 || width > 8 || d_ != 128 || kernel_ != 4 ||
            nv_ > 65535 || !fused_core_ || !fused_decode_ || !fused_preparation_ || !fused_output_ ||
            !transposed_state_ || !::tyloi::cuda::options::gdn_independent_batch() ||
            !::tyloi::cuda::options::gdn_inplace_state().value_or(true))
            return {};
        for (const auto* name : {"TYLOINFER_MTP_GDN_REGISTER_WINDOW", "TYLOINFER_MTP_GDN_FUSED_CHECKPOINT"})
            if (const auto* flag = tyloi::cuda::env_lookup(name); flag && flag[0] == '0')
                return {};
        const auto channels = (2 * nk_ + nv_) * d_;
        const auto target = w_->norm.device();
        const auto real = [&](const Tensor& value, const std::vector<int64_t>& shape) {
            return value.defined() && value.device() == target && value.scalar_type() == kFloat32 &&
                   value.dense().is_contiguous() && value.dense().sizes().vec() == shape;
        };
        auto host = ::tyloi::cuda::empty({int64_t(rows.size()), 2 + 2 * (width - 1)},
                                         TensorOptions().device(kCPU).dtype(kInt64));
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const auto& item = rows[row];
            if (std::any_of(rows.begin(), rows.begin() + row,
                            [&](const auto& previous) { return previous.state == item.state; }))
                return {};
            if (!item.state || item.confirmed != 1 || item.convolution.size() != std::size_t(width - 1) ||
                item.recurrent.size() != item.convolution.size() || !real(item.state->conv, {1, 3, channels}) ||
                !real(item.state->recurrent, {1, nv_, 128, 128}))
                return {};
            auto* addresses = host.data_ptr<int64_t>() + row * host.size(1);
            addresses[0] = reinterpret_cast<int64_t>(item.state->conv.dense().data_ptr());
            addresses[1] = reinterpret_cast<int64_t>(item.state->recurrent.dense().data_ptr());
            for (std::size_t i = 0; i < item.convolution.size(); ++i) {
                if (!real(item.convolution[i], {1, 3, channels}) || !real(item.recurrent[i], {1, nv_, 128, 128}))
                    return {};
                if (item.convolution[i].dense().data_ptr() == item.state->conv.dense().data_ptr() ||
                    item.recurrent[i].dense().data_ptr() == item.state->recurrent.dense().data_ptr())
                    return {};
                addresses[2 + 2 * i] = reinterpret_cast<int64_t>(item.convolution[i].dense().data_ptr());
                addresses[3 + 2 * i] = reinterpret_cast<int64_t>(item.recurrent[i].dense().data_ptr());
            }
        }
        return host.to(target);
    }
    DenseTensor forward_graph_batch(std::span<const Gdn::GraphRow> rows, const DenseTensor& x,
                                    const std::vector<DenseTensor>& projected, const DenseTensor& addresses,
                                    const std::vector<DenseTensor>& checkpoint_conv,
                                    const std::vector<DenseTensor>& checkpoint_state, bool project_final) {
        if (!addresses.defined() || projected.size() != 4 || x.dim() != 3 || x.size(0) != int64_t(rows.size()) ||
            projected[0].dim() != 3 || projected[0].size(0) != x.size(0) || projected[0].size(1) != x.size(1))
            return {};
        if ((projected[0].scalar_type() != kFloat16 && projected[0].scalar_type() != kFloat32) ||
            projected[1].scalar_type() != projected[2].scalar_type() ||
            projected[2].scalar_type() != projected[3].scalar_type() ||
            (projected[1].scalar_type() != kFloat16 && projected[1].scalar_type() != kFloat32) ||
            (x.scalar_type() != kFloat16 && x.scalar_type() != kFloat32))
            return {};
        auto weight = w_->conv.dense();
        if (weight.dim() == 2)
            weight = weight.reshape({(2 * nk_ + nv_) * d_, 1, kernel_});
        auto& first = *rows.front().state;
        if (::tyloi::cuda::options::gdn_independent_batch_trace())
            std::fprintf(stderr, "gdn_batch_verification rows=%zu tokens=%lld\n", rows.size(), (long long)x.size(1));
        const auto* output = project_final ? q8_output_weight(x) : nullptr;
        const bool position_major = output && cuda::gguf::position_major_q8(*output, x.size(0) * x.size(1));
        auto result = gdn_decode_window_cuda(
            projected[0], projected[1], projected[2].reshape({x.size(0), x.size(1), nv_}),
            projected[3].reshape({x.size(0), x.size(1), nv_}), first.conv.dense(), first.recurrent.dense(), weight,
            w_->dt_bias.dense(), w_->a_log.dense(), w_->norm.dense(), int(nk_), int(nv_), 1, 1e-6, eps_, silu_gate_,
            x.scalar_type() == kFloat16, true, checkpoint_conv, checkpoint_state, w_->tiled_heads, output != nullptr,
            position_major, addresses);
        for (std::size_t row = 0; row < rows.size(); ++row)
            rows[row].state->conv.dense().copy_(result[1].narrow(0, row, 1));
        if (auto* window = tyloi::cuda::DecodeWindow::recording())
            window->mark_current("gdn_recurrence_end");
        return output          ? project_output_q8(*output, result[0], x, position_major)
               : project_final ? project_output(result[0])
                               : result[0];
    }
    DenseTensor forward_graph(State& request, const DenseTensor& x, int64_t confirmed,
                              std::vector<DenseTensor>& checkpoint_conv, std::vector<DenseTensor>& checkpoint_state,
                              std::vector<DenseTensor> projected = {}, bool project_final = true) {
        if (!confirmed)
            return forward_chunk(request, x, true, std::move(projected), project_final);
        if (projected.empty()) {
            const auto batch = ::tyloi::cuda::options::gdn_batch_projection();
            if (tyloi::cuda::Executor::current().compute().attention_grouped.value_or(grouped_projection_) &&
                ::tyloi::ops::grouped(w_->input_projection) && x.size(1) <= 8 && (!batch || *batch))
                projected = project_inputs(x);
        }
        const bool grouped = !projected.empty();
        if (grouped && projected.size() != 4)
            throw std::invalid_argument("GDN graph requires four input projections");
        const auto* window_option = tyloi::cuda::env_lookup("TYLOINFER_MTP_GDN_REGISTER_WINDOW");
        const auto inplace_option = ::tyloi::cuda::options::gdn_inplace_state();
        const auto* checkpoint_option = tyloi::cuda::env_lookup("TYLOINFER_MTP_GDN_FUSED_CHECKPOINT");
        if (grouped && confirmed == 1 && x.size(0) == 1 && x.size(1) >= 2 && x.size(1) <= 8 &&
            (!window_option || window_option[0] != '0') && nv_ <= 65535 && (!inplace_option || *inplace_option) &&
            (!checkpoint_option || checkpoint_option[0] != '0') && d_ == 128 && kernel_ == 4 && fused_core_ &&
            fused_decode_ && fused_preparation_ && fused_output_ && transposed_state_ &&
            request.conv.dense().defined() && request.recurrent.dense().defined() && projected.size() == 4 &&
            (projected[0].scalar_type() == ::tyloi::kFloat16 || projected[0].scalar_type() == ::tyloi::kFloat32) &&
            projected[1].scalar_type() == projected[2].scalar_type() &&
            projected[2].scalar_type() == projected[3].scalar_type() &&
            (projected[1].scalar_type() == ::tyloi::kFloat16 || projected[1].scalar_type() == ::tyloi::kFloat32) &&
            (x.scalar_type() == ::tyloi::kFloat16 || x.scalar_type() == ::tyloi::kFloat32)) {
            auto weight = w_->conv.dense();
            const auto channels = (2 * nk_ + nv_) * d_;
            if (weight.dim() == 2 && weight.size(0) == channels && weight.size(1) == kernel_)
                weight = weight.reshape({channels, 1, kernel_});
            const auto* q8_output = project_final ? q8_output_weight(x) : nullptr;
            const bool position_major = q8_output && cuda::gguf::position_major_q8(*q8_output, x.size(1));
            auto decoded = gdn_decode_window_cuda(
                projected[0], projected[1], projected[2].reshape({1, x.size(1), nv_}),
                projected[3].reshape({1, x.size(1), nv_}), request.conv.dense(), request.recurrent.dense(), weight,
                w_->dt_bias.dense(), w_->a_log.dense(), w_->norm.dense(), int(nk_), int(nv_), int(confirmed), 1e-6,
                eps_, silu_gate_, x.scalar_type() == ::tyloi::kFloat16, true, checkpoint_conv, checkpoint_state,
                w_->tiled_heads, q8_output != nullptr, position_major);
            request.conv.dense().copy_(decoded[1]);
            if (auto* window = tyloi::cuda::DecodeWindow::recording())
                window->mark_current("gdn_recurrence_end");
            return q8_output       ? project_output_q8(*q8_output, decoded[0], x, position_major)
                   : project_final ? project_output(decoded[0])
                                   : decoded[0];
        }
        const auto slice = [&](int64_t begin, int64_t count) {
            std::vector<DenseTensor> result;
            for (const auto& value : projected)
                result.push_back(value.narrow(1, begin, count));
            return result;
        };
        // Project the whole verification window together, but preserve the
        // recurrent state after each prefix. Partial rejection then selects a
        // checkpoint instead of replaying accepted tokens through every layer.
        std::vector<DenseTensor> outputs;
        for (int64_t begin = 0; begin < x.size(1);) {
            const auto count = begin == 0 ? confirmed : 1;
            const auto end = begin + count, index = end - confirmed;
            bool snapshot_written = false;
            outputs.push_back(
                forward_chunk(request, x.narrow(1, begin, count), true, slice(begin, count), !grouped && project_final,
                              end < x.size(1) ? checkpoint_conv[index] : DenseTensor{},
                              end < x.size(1) ? checkpoint_state[index] : DenseTensor{}, &snapshot_written));
            begin = end;
            if (begin < x.size(1) && !snapshot_written) {
                checkpoint_conv[index].copy_(request.conv.dense());
                checkpoint_state[index].copy_(request.recurrent.dense());
            }
        }
        auto result = ::tyloi::cuda::cat(outputs, 1);
        return grouped && project_final ? project_output(result) : result;
    }
    void bind_graph_checkpoint(State& request, const std::vector<DenseTensor>& conv,
                               const std::vector<DenseTensor>& state, int64_t position) {
        if (request.saved_conv.defined())
            throw std::runtime_error("resolve previous GDN checkpoint");
        if (!(!conv.empty() && conv.size() == state.size()))
            throw std::runtime_error("invalid GDN prefix checkpoints");
        request.saved_conv = conv.front();
        request.saved_state = state.front();
        request.saved_prefix_conv.clear();
        request.saved_prefix_state.clear();
        for (const auto& value : conv)
            request.saved_prefix_conv.emplace_back(value);
        for (const auto& value : state)
            request.saved_prefix_state.emplace_back(value);
        request.saved_prefix_position = position;
    }
    DenseTensor forward(State& request, const DenseTensor& x, bool cache, int64_t confirmed = 0,
                        int64_t cache_position = -1, std::vector<DenseTensor> projected = {},
                        bool project_final = true) {
        if (!(x.is_cuda() && x.dim() == 3 && x.size(0) > 0))
            throw std::runtime_error("recurrent attention requires nonempty [B,T,H] input");
        if (cache && cache_position >= 0 && confirmed > 0 && confirmed < x.size(1) && x.size(1) <= 8) {
            if (!(!request.saved_conv.defined() && request.conv.dense().defined() &&
                  request.recurrent.dense().defined()))
                throw std::runtime_error("GDN verification requires committed recurrent state");
            std::vector<DenseTensor> conv, state;
            for (int64_t i = confirmed; i < x.size(1); ++i) {
                conv.push_back(::tyloi::cuda::empty_like(request.conv.dense()));
                state.push_back(::tyloi::cuda::empty_like(request.recurrent.dense()));
            }
            auto result = forward_graph(request, x, confirmed, conv, state, std::move(projected), project_final);
            bind_graph_checkpoint(request, conv, state, cache_position + confirmed);
            return result;
        }
        const auto batch = ::tyloi::cuda::options::gdn_batch_projection();
        const bool grouped =
            !projected.empty() ||
            (cache && confirmed > 0 && confirmed < x.size(1) && x.size(1) <= 8 &&
             tyloi::cuda::Executor::current().compute().attention_grouped.value_or(grouped_projection_) &&
             ::tyloi::ops::grouped(w_->input_projection) && (!batch || *batch));
        if (grouped && projected.empty())
            projected = project_inputs(x);
        const auto run_window = [&](int64_t start, int64_t count) {
            if (!grouped)
                return forward_chunk(request, x.narrow(1, start, count), cache, {}, project_final);
            // Share both projections across the verification window and
            // preserve the same per-prefix recurrent order as the graph.
            std::vector<DenseTensor> outputs;
            for (int64_t begin = start; begin < start + count;) {
                const auto rows = begin == 0 ? count : int64_t(1);
                std::vector<DenseTensor> inputs;
                for (const auto& value : projected)
                    inputs.push_back(value.narrow(1, begin, rows));
                outputs.push_back(forward_chunk(request, x.narrow(1, begin, rows), cache, std::move(inputs), false));
                begin += rows;
            }
            return outputs.size() == 1 ? std::move(outputs.front()) : ::tyloi::cuda::cat(outputs, 1);
        };
        const auto checkpoint = [&] {
            request.saved_conv = request.conv.dense().clone();
            request.saved_state = request.recurrent.dense().clone();
        };
        if (!(x.size(1) > 0 && confirmed >= 0 && confirmed <= x.size(1) && (!confirmed || cache)))
            throw std::runtime_error("invalid recurrent verification window");
        DenseTensor result;
        if (confirmed == 0 || confirmed == x.size(1))
            result = run_window(0, x.size(1));
        else {
            if (request.saved_conv.defined())
                throw std::runtime_error("resolve previous recurrent checkpoint");
            auto prefix = run_window(0, confirmed);
            checkpoint();
            try {
                auto suffix = run_window(confirmed, x.size(1) - confirmed);
                result = ::tyloi::cuda::cat({prefix, suffix}, 1);
            } catch (...) {
                rollback(request);
                throw;
            }
        }
        return grouped && project_final ? project_output(result) : result;
    }
    DenseTensor forward_chunk(State& request, const DenseTensor& x, bool cache,
                              std::vector<DenseTensor> projections = {}, bool project_output = true,
                              DenseTensor checkpoint_conv = {}, DenseTensor checkpoint_state = {},
                              bool* snapshot_written = nullptr) {
        if (snapshot_written)
            *snapshot_written = false;
        const auto b = x.size(0), t = x.size(1), kw = nk_ * d_, vw = nv_ * d_, channels = 2 * kw + vw;
        auto options = x.options().dtype(::tyloi::kFloat32);
        if (!(!cache || !request.conv.dense().defined() ||
              (request.conv.dense().size(0) == b && request.conv.dense().device() == x.device())))
            throw std::runtime_error("reset Qwen4 GDN before changing batch/device");
        auto previous = cache && request.conv.dense().defined()
                            ? request.conv.dense()
                            : ::tyloi::cuda::zeros({b, kernel_ - 1, channels}, options);
        std::array<DenseTensor, 2> prepared_gates;
        const auto prefill_option = ::tyloi::cuda::options::gdn_prefill_fused();
        const bool prefill_fused =
            t > 1 && fused_preparation_ && d_ <= 256 && kernel_ <= 8 && (!prefill_option || *prefill_option != 0);
        if (cache && request.conv.dense().defined() && request.recurrent.dense().defined() && fused_core_ &&
            fused_decode_ && fused_preparation_ && fused_output_ && transposed_state_ && t == 1 &&
            (d_ == 32 || d_ == 64 || d_ == 128) &&
            (x.scalar_type() == ::tyloi::kFloat16 || x.scalar_type() == ::tyloi::kFloat32)) {
            if (projections.empty()) {
                projections = project_inputs(x);
            }
            if (!(projections.size() == 4))
                throw std::runtime_error("GDN input projection count mismatch");
            if ((projections[0].scalar_type() == ::tyloi::kFloat16 ||
                 projections[0].scalar_type() == ::tyloi::kFloat32) &&
                projections[1].scalar_type() == projections[2].scalar_type() &&
                projections[2].scalar_type() == projections[3].scalar_type() &&
                (projections[1].scalar_type() == ::tyloi::kFloat16 ||
                 projections[1].scalar_type() == ::tyloi::kFloat32)) {
                auto weight = w_->conv.dense();
                if (weight.dim() == 2 && weight.size(0) == channels && weight.size(1) == kernel_)
                    weight = weight.reshape({channels, 1, kernel_});
                if (!request.impl_->core_workspace.dense().defined()) {
                    const ::tyloi::cuda::ResidentAllocationScope resident;
                    request.impl_->core_workspace.dense() = ::tyloi::cuda::zeros({b, nv_, d_ + 1}, options);
                }
                const auto stride_setting = ::tyloi::cuda::options::gdn_strided_projections();
                const auto direct = [&](const DenseTensor& value) {
                    return !stride_setting || *stride_setting ? value : value.contiguous();
                };
                const auto* q8_output = project_output ? q8_output_weight(x) : nullptr;
                const auto decode = [&](bool checkpoint) {
                    auto qkv = direct(projections[0]), gate = direct(projections[1]);
                    auto alpha = projections[2].reshape({b, t, nv_}), beta = projections[3].reshape({b, t, nv_});
                    if (checkpoint)
                        return gdn_decode_core_checkpoint_cuda(
                            qkv, gate, alpha, beta, previous, request.recurrent.dense(), weight, w_->dt_bias.dense(),
                            w_->a_log.dense(), w_->norm.dense(), nk_, nv_, d_, 1e-6, eps_, silu_gate_,
                            x.scalar_type() == ::tyloi::kFloat16, true, request.impl_->core_workspace.dense(), true,
                            checkpoint_conv, checkpoint_state, w_->tiled_heads, q8_output != nullptr);
                    return gdn_decode_core_cuda(
                        qkv, gate, projections[2].reshape({b, t, nv_}), projections[3].reshape({b, t, nv_}), previous,
                        request.recurrent.dense(), weight, w_->dt_bias.dense(), w_->a_log.dense(), w_->norm.dense(),
                        nk_, nv_, d_, 1e-6, eps_, silu_gate_, x.scalar_type() == ::tyloi::kFloat16, true,
                        request.impl_->core_workspace.dense(),
                        [] {
                            const auto value = ::tyloi::cuda::options::gdn_inplace_state();
                            return !value || *value;
                        }(),
                        {}, w_->tiled_heads, q8_output != nullptr, false, w_->decode);
                };
                const auto* checkpoint_option = tyloi::cuda::env_lookup("TYLOINFER_MTP_GDN_FUSED_CHECKPOINT");
                const bool fused_snapshot = checkpoint_conv.defined() && checkpoint_state.defined() &&
                                            (!checkpoint_option || checkpoint_option[0] != '0') && [] {
                                                const auto value = ::tyloi::cuda::options::gdn_inplace_state();
                                                return !value || *value;
                                            }();
                auto decoded = decode(fused_snapshot);
                if (snapshot_written)
                    *snapshot_written = fused_snapshot;
                if (fused_snapshot) {
                    static thread_local bool reported = false;
                    if (!reported) {
                        reported = true;
                        std::fprintf(stderr, "runtime_mtp_gdn_checkpoint fused=1 width=%lld heads=%lld\n",
                                     static_cast<long long>(d_), static_cast<long long>(nv_));
                    }
                }
                if (auto* window = tyloi::cuda::DecodeWindow::recording())
                    window->mark_current("gdn_recurrence_end");
                auto output = q8_output        ? project_output_q8(*q8_output, decoded[0], x, false)
                              : project_output ? this->project_output(decoded[0])
                                               : decoded[0];
                if (request.conv.dense().data_ptr() != decoded[1].data_ptr())
                    request.conv.dense().copy_(decoded[1]);
                if (request.recurrent.dense().data_ptr() != decoded[2].data_ptr())
                    request.recurrent.dense().copy_(decoded[2]);
                return output;
            }
        }
        ScaledProjection scaled_qkv;
        const auto project = [&] {
            if (projections.empty() && prefill_fused && t >= 512 && w_->qkv_count == 1 &&
                w_->input_projection.size() == 4 && (gdn_projection_rows <= 0 || t <= gdn_projection_rows)) {
                auto group = project_scaled_prefix(x, w_->input_projection, w_->projection, scaled_qkv);
                for (const auto& item : group)
                    projections.push_back(item.dense());
                if (!projections.empty() && projections.size() != 4)
                    throw std::runtime_error("GDN gate projection count mismatch");
            }
            if (projections.empty() &&
                ((t > 8 && prefill_fused) ||
                 (tyloi::cuda::Executor::current().compute().attention_grouped.value_or(grouped_projection_) &&
                  ::tyloi::ops::grouped(w_->input_projection)))) {
                projections = project_inputs(x);
                if (!(projections.size() == 4))
                    throw std::runtime_error("GDN input projection count mismatch");
            }
            auto projected = projections.empty() ? project_qkv(x) : projections[0];
            if (!(projected.sizes().vec() == std::vector<int64_t>({b, t, channels})))
                throw std::runtime_error("Qwen4 GDN projection width mismatch");
            return projected;
        };
        const auto convolve = [&](DenseTensor projected) {
            if (prefill_fused &&
                (projected.scalar_type() == ::tyloi::kFloat16 || projected.scalar_type() == ::tyloi::kFloat32)) {
                return ::tyloi::ops::measure("prefill.gdn_conv_qkv", [&] {
                    auto weight = w_->conv.dense();
                    if (weight.dim() == 2 && weight.size(0) == channels && weight.size(1) == kernel_)
                        weight = weight.reshape({channels, 1, kernel_});
                    const auto short_option = ::tyloi::cuda::options::gdn_short_fusion();
                    if ((t > 8 || !short_option || *short_option) && projections.size() == 4) {
                        auto alpha = projections[2], beta = projections[3];
                        const auto floating = [](const DenseTensor& value) {
                            const auto type = value.scalar_type();
                            return type == ::tyloi::kFloat16 || type == ::tyloi::kFloat32 || type == ::tyloi::kBFloat16;
                        };
                        if (t > 8 && floating(alpha) && floating(beta) &&
                            (alpha.scalar_type() != beta.scalar_type() || alpha.scalar_type() == ::tyloi::kBFloat16)) {
                            alpha = alpha.to(::tyloi::kFloat32);
                            beta = beta.to(::tyloi::kFloat32);
                        }
                        if (alpha.scalar_type() == beta.scalar_type() &&
                            (alpha.scalar_type() == ::tyloi::kFloat16 || alpha.scalar_type() == ::tyloi::kFloat32) &&
                            alpha.device() == projected.device() && beta.device() == projected.device() &&
                            alpha.numel() == b * t * nv_ && beta.numel() == alpha.numel()) {
                            const auto stride_setting = ::tyloi::cuda::options::gdn_strided_projections();
                            const auto direct = [&](const DenseTensor& value) {
                                const bool row_strided = value.stride(2) == 1 && value.stride(1) >= value.size(2) &&
                                                         (b == 1 || value.stride(0) / t >= value.stride(1));
                                return (!stride_setting || *stride_setting) && row_strided ? value : value.contiguous();
                            };
                            auto a = direct(alpha.reshape({b, t, nv_})), b_gate = direct(beta.reshape({b, t, nv_}));
                            auto qkv = scaled_qkv
                                           ? linear_conv_qkv_gate_scaled_prefill_cuda(
                                                 previous, projected, scaled_qkv.row_exponents.dense(),
                                                 scaled_qkv.column_exponents.dense(), weight, a, b_gate,
                                                 w_->dt_bias.dense(), w_->a_log.dense(), nk_, nv_, d_, 1e-6, true)
                                           : linear_conv_qkv_gate_prefill_cuda(previous, direct(projected), weight, a,
                                                                               b_gate, w_->dt_bias.dense(),
                                                                               w_->a_log.dense(), nk_, nv_, d_, 1e-6);
                            prepared_gates = {qkv[4], qkv[5]};
                            return std::array<DenseTensor, 4>{qkv[0], qkv[1], qkv[2], qkv[3]};
                        }
                    }
                    if (scaled_qkv)
                        projected = materialize(scaled_qkv).dense().reshape({b, t, channels});
                    auto qkv = linear_conv_qkv_prefill_cuda(previous, projected.narrow(-1, 0, 2 * kw).contiguous(),
                                                            projected.narrow(-1, 2 * kw, vw).contiguous(), weight,
                                                            ::tyloi::cuda::empty({0}, options), nk_, nv_, d_, d_, 1e-6);
                    return std::array<DenseTensor, 4>{qkv[0], qkv[1], qkv[2], qkv[3]};
                });
            }
            if (fused_decode_ && t == 1 && d_ <= 256 && projected.scalar_type() == ::tyloi::kFloat16) {
                auto weight = w_->conv.dense();
                if (weight.dim() == 2 && weight.size(0) == channels && weight.size(1) == kernel_)
                    weight = weight.reshape({channels, 1, kernel_});
                auto next_conv = previous.clone();
                auto qk = projected.narrow(-1, 0, 2 * kw).contiguous(),
                     v = projected.narrow(-1, 2 * kw, vw).contiguous();
                std::vector<DenseTensor> qkv;
                if (fused_preparation_) {
                    auto alpha = projections.empty() ? project_weight(w_->input_projection[w_->qkv_count + 1], x)
                                                     : projections[2];
                    auto beta = projections.empty() ? project_weight(w_->input_projection[w_->qkv_count + 2], x)
                                                    : projections[3];
                    if (alpha.scalar_type() != beta.scalar_type() ||
                        (alpha.scalar_type() != ::tyloi::kFloat16 && alpha.scalar_type() != ::tyloi::kFloat32)) {
                        alpha = alpha.to(::tyloi::kFloat32);
                        beta = beta.to(::tyloi::kFloat32);
                    }
                    qkv = linear_conv_qkv_gate_decode_cuda(next_conv, qk, v, weight, alpha.reshape({b, t, nv_}),
                                                           beta.reshape({b, t, nv_}), w_->dt_bias.dense(),
                                                           w_->a_log.dense(), nk_, nv_, d_, d_, 1e-6);
                    prepared_gates = {qkv[3], qkv[4]};
                } else
                    qkv = linear_conv_qkv_decode_cuda(next_conv, qk, v, weight, ::tyloi::cuda::empty({0}, options), nk_,
                                                      nv_, d_, d_, 1e-6);
                return std::array<DenseTensor, 4>{qkv[0], qkv[1], qkv[2], next_conv};
            }
            auto joined = ::tyloi::cuda::cat({previous, projected.to(::tyloi::kFloat32)}, 1).contiguous();
            auto convolved = ssm_conv_silu_cuda(joined, w_->conv.dense(), ::tyloi::cuda::empty({0}, options), t);
            auto next_conv = joined.narrow(1, t, kernel_ - 1).contiguous();
            const auto normalize = [](const DenseTensor& v) {
                return (v / ::tyloi::cuda::clamp_min((v * v).sum(-1, true).sqrt(), 1e-6)).contiguous();
            };
            auto q = normalize(convolved.narrow(-1, 0, kw).reshape({b, t, nk_, d_}).permute({0, 2, 1, 3}));
            auto k = normalize(convolved.narrow(-1, kw, kw).reshape({b, t, nk_, d_}).permute({0, 2, 1, 3}));
            auto v = convolved.narrow(-1, 2 * kw, vw).reshape({b, t, nv_, d_}).permute({0, 2, 1, 3}).contiguous();
            return std::array<DenseTensor, 4>{q, k, v, next_conv};
        };
        const auto gates = [&] {
            if (prepared_gates[0].defined())
                return prepared_gates;
            auto alpha =
                projections.empty() ? project_weight(w_->input_projection[w_->qkv_count + 1], x) : projections[2];
            auto raw_beta =
                projections.empty() ? project_weight(w_->input_projection[w_->qkv_count + 2], x) : projections[3];
            if ((fused_decode_ && t == 1) || prefill_fused) {
                auto gates = linear_gate_beta_cuda(alpha.to(::tyloi::kFloat32).reshape({b, t, nv_}),
                                                   raw_beta.to(::tyloi::kFloat32).reshape({b, t, nv_}),
                                                   w_->dt_bias.dense(), w_->a_log.dense(), true);
                return std::array<DenseTensor, 2>{gates[0], gates[1]};
            }
            auto gate_input =
                alpha.to(::tyloi::kFloat32).reshape({b, t, nv_}) + w_->dt_bias.dense().reshape({1, 1, nv_});
            auto softplus =
                ::tyloi::cuda::clamp_min(gate_input, 0) + ::tyloi::cuda::log1p(::tyloi::cuda::exp(-gate_input.abs()));
            auto decay = (-w_->a_log.dense().exp().reshape({1, 1, nv_}) * softplus).transpose(1, 2).contiguous();
            auto beta = ::tyloi::cuda::sigmoid(raw_beta.to(::tyloi::kFloat32).reshape({b, t, nv_}))
                            .transpose(1, 2)
                            .contiguous();
            return std::array<DenseTensor, 2>{decay, beta};
        };
        const auto recur = [&](const auto& convolution, const auto& gates) {
            auto q = convolution[0], k = convolution[1], v = convolution[2];
            auto decay = gates[0], beta = gates[1];
            auto initial = cache && request.recurrent.dense().defined() ? request.recurrent.dense() : DenseTensor{};
            DenseTensor attended, next_state;
            if (d_ == 32 || d_ == 64 || d_ == 128) {
                auto result = ::tyloi::ops::measure("prefill.gdn_recurrence", [&] {
                    const auto short_option = ::tyloi::cuda::options::gdn_short_inplace();
                    const auto inplace = ::tyloi::cuda::options::gdn_inplace_state();
                    if (cache && initial.defined() && t <= 8 && (!short_option || *short_option) &&
                        (!inplace || *inplace)) {
                        if (w_->tiled_heads)
                            return (transposed_state_ ? gdn_inplace_transposed_tiled_cuda
                                                      : gdn_inplace_tiled_cuda)(q, k, v, decay, beta, initial);
                        return (transposed_state_ ? gdn_inplace_transposed_cuda : gdn_inplace_cuda)(q, k, v, decay,
                                                                                                    beta, initial);
                    }
                    const auto saved = initial.defined() ? MfqOptional<DenseTensor>(initial) : mfq_nullopt;
                    if (w_->tiled_heads)
                        return (transposed_state_ ? gdn_transposed_tiled_cuda : gdn_tiled_cuda)(q, k, v, decay, beta,
                                                                                                saved);
                    return (transposed_state_ ? gdn_transposed_cuda : gdn_cuda)(q, k, v, decay, beta, saved);
                });
                attended = result[0];
                next_state = result[1];
            } else {
                auto head_ids = ::tyloi::cuda::arange(nv_, options.dtype(::tyloi::kInt64));
                auto ids = w_->tiled_heads ? head_ids.remainder(nk_) : head_ids / (nv_ / nk_);
                q = q.index_select(1, ids.to(::tyloi::kInt64));
                k = k.index_select(1, ids.to(::tyloi::kInt64));
                next_state = initial.defined() ? initial : ::tyloi::cuda::zeros({b, nv_, d_, d_}, options);
                std::vector<DenseTensor> out;
                for (int64_t i = 0; i < t; ++i) {
                    auto ki = k.select(2, i), rate = decay.select(2, i).exp().unsqueeze(-1);
                    auto projected_key = (next_state * ki.unsqueeze(-1)).sum(-2);
                    auto delta = (v.select(2, i) - rate * projected_key) * beta.select(2, i).unsqueeze(-1);
                    next_state = rate.unsqueeze(-1) * next_state + ki.unsqueeze(-1) * delta.unsqueeze(-2);
                    out.push_back(
                        ((next_state * q.select(2, i).unsqueeze(-1)).sum(-2) / std::sqrt(double(d_))).unsqueeze(2));
                }
                attended = ::tyloi::cuda::cat(out, 2);
            }
            return std::array<DenseTensor, 2>{attended, next_state};
        };
        std::unique_ptr<cuda::gguf::GgufPrefillInputScope> readout_input;
        const auto norm_gate = [&](DenseTensor attended) {
            const auto stride_setting = ::tyloi::cuda::options::gdn_strided_projections();
            const bool strided = !stride_setting || *stride_setting;
            auto projected_gate = projections.empty() ? project_weight(w_->input_projection[w_->qkv_count], x)
                                  : strided           ? projections[1]
                                                      : projections[1].contiguous();
            projections.clear();
            // Retain the ordinary FP32 output and original projection
            // dispatch; its tensor-core consumer can reuse this packet.
            if (t >= 512 && t <= 8192 && project_output && fused_decode_ && fused_output_ &&
                x.scalar_type() == kFloat32) {
                const auto* weight = w_->output.representation<GgmlQuantizedTensor>();
                if (weight && weight->type == GGML_TYPE_Q8_0 && !cuda::gguf::original_input(*weight) &&
                    weight->neuron_len == 4096 && weight->out == 2048) {
                    DenseTensor normalized;
                    readout_input = cuda::gguf::GgufPrefillInputScope::prepare_gdn(
                        attended, projected_gate, w_->norm.dense(), eps_, silu_gate_, normalized);
                    if (readout_input)
                        return normalized;
                }
            }
            if (fused_decode_ && fused_output_ && attended.is_contiguous() &&
                attended.scalar_type() == ::tyloi::kFloat32 &&
                (projected_gate.is_contiguous() ||
                 (strided && projected_gate.dim() == 3 && projected_gate.stride(2) == 1)) &&
                (projected_gate.scalar_type() == ::tyloi::kFloat16 ||
                 projected_gate.scalar_type() == ::tyloi::kFloat32) &&
                (x.scalar_type() == ::tyloi::kFloat16 || x.scalar_type() == ::tyloi::kFloat32))
                return gdn_rms_norm_gate_cuda(attended, projected_gate, w_->norm.dense(), eps_, silu_gate_,
                                              x.scalar_type() == ::tyloi::kFloat16);
            projected_gate = projected_gate.contiguous();
            auto z = projected_gate.reshape({b, t, nv_, d_}).permute({0, 2, 1, 3}).to(::tyloi::kFloat32);
            auto gate = ::tyloi::cuda::sigmoid(z);
            if (silu_gate_)
                gate = z * gate;
            auto f = attended.to(::tyloi::kFloat32);
            auto normalized =
                (f * ::tyloi::cuda::rsqrt((f * f).mean(-1, true) + eps_) * w_->norm.dense()).to(attended.scalar_type());
            return normalized * gate;
        };
        const auto output = [&](DenseTensor normalized) {
            if (normalized.dim() == 3)
                return project_output ? this->project_output(normalized) : normalized;
            normalized = normalized.permute({0, 2, 1, 3}).reshape({b, t, vw}).to(x.scalar_type());
            if (!project_output)
                return normalized;
            auto result = this->project_output(normalized);
            return result;
        };
        const auto commit_state = [&](const auto& convolution, const DenseTensor& next) {
            if (request.conv.dense().defined())
                request.conv.dense().copy_(convolution[3]);
            else {
                const bool resident = convolution[3].is_cuda();
                ::tyloi::cuda::ResidentAllocationScope allocation(resident);
                const auto& tail = convolution[3];
                // A contiguous tail can still own the entire prompt convolution.
                request.conv.dense() = resident || tail.backing_nbytes() > tail.nbytes() ? tail.clone() : tail;
            }
            if (request.recurrent.dense().defined()) {
                if (request.recurrent.dense().data_ptr() != next.data_ptr())
                    request.recurrent.dense().copy_(next);
            } else {
                // The recurrent state must not retain prefill scratch pages.
                const bool resident = next.is_cuda();
                ::tyloi::cuda::ResidentAllocationScope allocation(resident);
                request.recurrent.dense() = resident ? next.clone() : next;
            }
        };
        auto projected = project();
        auto convolution = convolve(std::move(projected));
        scaled_qkv = {};
        if (!projections.empty())
            projections[0] = {};
        auto decay = gates();
        auto recurrent = recur(convolution, std::move(decay));
        auto result = output(norm_gate(recurrent[0]));
        if (cache)
            commit_state(convolution, recurrent[1]);
        return result;
    }

  private:
    DenseTensor project_weight(const ::tyloi::Tensor& weight, const DenseTensor& source) const;
    DenseTensor project_qkv(const DenseTensor& source) const;
    std::shared_ptr<const GdnWeights> w_;
    int64_t nk_, nv_, d_, kernel_;
    double eps_;
    const bool silu_gate_, fused_decode_, transposed_state_, fused_output_, grouped_projection_, fused_preparation_,
        fused_core_;
};

template <class Project> inline DenseTensor gdn_project_rows(const DenseTensor& source, Project project) {
    const auto rows = gdn_projection_rows;
    if (rows <= 0 || source.dim() != 3 || source.size(0) != 1 || source.size(1) <= rows)
        return project(source);
    const auto parallel_option = ::tyloi::cuda::options::gdn_prefill_projection_streams();
    const int streams = parallel_option ? *parallel_option : 2;
    const auto tail = source.size(1) % rows;
    if (streams > 0 && (tail == 0 || tail > 8)) {
        const tyloi::cuda::MatmulRowsScope gemm_rows(rows, streams);
        return project(source);
    }
    DenseTensor output;
    for (int64_t begin = 0; begin < source.size(1); begin += rows) {
        const auto count = std::min<int64_t>(rows, source.size(1) - begin);
        auto part = project(source.narrow(1, begin, count));
        if (!output.defined()) {
            auto shape = part.sizes().vec();
            shape[1] = source.size(1);
            output = ::tyloi::cuda::empty(shape, part.options());
        }
        output.narrow(1, begin, count).copy_(part);
    }
    return output;
}

inline DenseTensor GdnCore::project_weight(const ::tyloi::Tensor& weight, const DenseTensor& source) const {
    return gdn_project_rows(source,
                            [&](const DenseTensor& input) { return w_->projection.project(input, weight).dense(); });
}

inline DenseTensor GdnCore::project_qkv(const DenseTensor& source) const {
    if (w_->qkv_count == 1)
        return project_weight(w_->input_projection[0], source);
    return gdn_project_rows(source, [&](const DenseTensor& input) {
        return ::tyloi::cuda::cat({w_->projection.project(input, w_->input_projection[0]).dense(),
                                   w_->projection.project(input, w_->input_projection[1]).dense(),
                                   w_->projection.project(input, w_->input_projection[2]).dense()},
                                  -1);
    });
}

inline std::vector<DenseTensor> GdnCore::project_inputs(const DenseTensor& source) const {
    if (!(tyloi::cuda::Executor::current().compute().attention_grouped.value_or(grouped_projection_) &&
          ::tyloi::ops::grouped(w_->input_projection)))
        return {project_qkv(source), project_weight(w_->input_projection[w_->qkv_count], source),
                project_weight(w_->input_projection[w_->qkv_count + 1], source),
                project_weight(w_->input_projection[w_->qkv_count + 2], source)};
    auto* window = tyloi::cuda::DecodeWindow::recording();
    if (window)
        window->mark_current("gdn_input_begin");
    const auto rows = gdn_projection_rows;
    const auto project = [&](const DenseTensor& input) {
        const auto option = ::tyloi::cuda::options::gdn_packed_qkv();
        const size_t prefix = w_->qkv_count == 3 && (!option || *option) ? 3 : 1;
        auto handles = w_->projection.group(input, w_->input_projection, prefix);
        std::vector<DenseTensor> result;
        for (const auto& handle : handles)
            result.push_back(handle.dense());
        if (w_->qkv_count == 3 && prefix == 1) {
            if (!(result.size() == 6))
                throw std::runtime_error("GDN input projection count mismatch");
            result = {::tyloi::cuda::cat({result[0], result[1], result[2]}, -1), result[3], result[4], result[5]};
        }
        if (!(result.size() == 4))
            throw std::runtime_error("GDN input projection count mismatch");
        return result;
    };
    std::vector<DenseTensor> output;
    const auto slice = [&] {
        for (int64_t begin = 0; begin < source.size(1); begin += rows) {
            const auto count = std::min<int64_t>(rows, source.size(1) - begin);
            auto part = project(source.narrow(1, begin, count));
            if (output.empty())
                for (const auto& value : part) {
                    auto shape = value.sizes().vec();
                    shape[1] = source.size(1);
                    output.push_back(::tyloi::cuda::empty(shape, value.options()));
                }
            if (!(part.size() == output.size()))
                throw std::runtime_error("GDN projection count changed across chunks");
            for (size_t i = 0; i < part.size(); ++i)
                output[i].narrow(1, begin, count).copy_(part[i]);
        }
    };
    if (rows <= 0 || source.dim() != 3 || source.size(0) != 1 || source.size(1) <= rows) {
        output = project(source);
    } else {
        const auto parallel_option = ::tyloi::cuda::options::gdn_prefill_projection_streams();
        const int streams = parallel_option ? *parallel_option : 2;
        const auto tail = source.size(1) % rows;
        if (streams > 0 && (tail == 0 || tail > 8)) {
            const tyloi::cuda::MatmulRowsScope gemm_rows(rows, streams);
            output = project(source);
        } else {
            slice();
        }
    }
    if (window)
        window->mark_current("gdn_input_end");
    return output;
}

inline DenseTensor GdnCore::project_output(const DenseTensor& source) const {
    auto* window = tyloi::cuda::DecodeWindow::recording();
    if (window)
        window->mark_current("gdn_output_begin");
    auto output = project_weight(w_->output, source);
    if (window)
        window->mark_current("gdn_output_end");
    return output;
}

inline const GgmlQuantizedTensor* GdnCore::q8_output_weight(const DenseTensor& source) const {
    const auto* weight = w_->output.representation<GgmlQuantizedTensor>();
    if (!weight || !weight->packed.is_cuda() || weight->packed.device() != source.device() ||
        weight->neuron_len != nv_ * d_ || cuda::gguf::original_input(*weight) ||
        cuda::Executor::current().mmq().mode != KlMmqMode::Default)
        return nullptr;
    return weight;
}

inline DenseTensor GdnCore::project_output_q8(const GgmlQuantizedTensor& weight, const DenseTensor& packed,
                                              const DenseTensor& source, bool position_major) const {
    auto* window = cuda::DecodeWindow::recording();
    if (window)
        window->mark_current("gdn_output_begin");
    const auto batch = source.size(0), tokens = source.size(1);
    auto output = cuda::gguf::project_q8(weight, packed, batch * tokens, source.scalar_type(), position_major)
                      .reshape({batch, tokens, weight.out});
    if (window)
        window->mark_current("gdn_output_end");
    return output;
}
} // namespace detail
bool Gdn::supports_tree() const noexcept { return false; }
std::vector<Tensor> Gdn::forward_tree_batch(std::span<const TreeRow>, bool, std::span<const Tensor>, Tensor*) const {
    throw std::logic_error("CUDA GDN tree verification is unavailable");
}
void Gdn::resolve_tree(State&, int) const { throw std::logic_error("CUDA GDN tree verification is unavailable"); }
} // namespace tyloi::ops

namespace tyloi::ops {
namespace {
GdnWeights prepare_gdn_weights(GdnWeights weights, Device target) {
    std::optional<MfqCudaGuard> guard;
    if (target.is_cuda())
        guard.emplace(target);
    const cuda::AllocationScope weight_memory;
    const cuda::ResidentAllocationScope resident(target.is_cuda());
    // Recurrence kernels use FP32 constants in every execution mode.
    for (auto* tensor : {&weights.conv, &weights.dt_bias, &weights.a_log, &weights.norm}) {
        if (!*tensor)
            continue;
        const auto& value = tensor->dense();
        if (value.scalar_type() != kFloat32 || !value.is_contiguous())
            *tensor = Tensor(value.to(kFloat32).contiguous());
    }
    return weights;
}

Tensor hold(DenseTensor value) { return Tensor(std::move(value)); }
std::vector<DenseTensor> views(std::span<const Tensor> values) {
    std::vector<DenseTensor> result;
    result.reserve(values.size());
    for (const auto& value : values) {
        if (value.defined() && !value.representation<DenseTensor>())
            throw std::invalid_argument("GDN activation must be dense");
        result.push_back(value.representation<DenseTensor>() ? value.dense() : DenseTensor{});
    }
    return result;
}
void publish(std::vector<Tensor>& owners, const std::vector<DenseTensor>& values) {
    std::vector<Tensor> result;
    result.reserve(values.size());
    for (const auto& value : values)
        result.push_back(hold(value));
    owners = std::move(result);
}
DenseTensor optional_view(const Tensor& value) {
    if (value.defined() && !value.representation<DenseTensor>())
        throw std::invalid_argument("GDN activation must be dense");
    return value.representation<DenseTensor>() ? value.dense() : DenseTensor{};
}
} // namespace

struct Gdn::Impl {
    Device target;
    detail::GdnCore core;

    Impl(GdnWeights weights, std::int64_t key_heads, std::int64_t value_heads, std::int64_t width, std::int64_t kernel,
         double eps, bool silu_gate, Device device)
        : target(device),
          core(std::make_shared<const GdnWeights>(prepare_gdn_weights(std::move(weights), device)), key_heads,
               value_heads, width, kernel, eps, silu_gate, true, cuda::Executor::current().mode().transposed,
               cuda::Executor::current().options().gdn_fused_output, true,
               cuda::Executor::current().options().gdn_fused_preparation,
               cuda::Executor::current().options().gdn_fused_core) {}
};

Gdn::State::State()
    : conv(DenseTensor{}), recurrent(DenseTensor{}), saved_conv(DenseTensor{}), saved_state(DenseTensor{}),
      impl_(std::make_unique<Impl>()) {}
Gdn::State::~State() = default;
Gdn::State::State(State&&) noexcept = default;
Gdn::State& Gdn::State::operator=(State&&) noexcept = default;

Gdn::Gdn(GdnWeights weights, std::int64_t key_heads, std::int64_t value_heads, std::int64_t width, std::int64_t kernel,
         double eps, bool silu_gate, Device target)
    : impl_(std::make_unique<Impl>(std::move(weights), key_heads, value_heads, width, kernel, eps, silu_gate, target)) {
}
Gdn::~Gdn() = default;
Gdn::Gdn(Gdn&&) noexcept = default;
Gdn& Gdn::operator=(Gdn&&) noexcept = default;

Gdn::ProjectionScope::ProjectionScope(std::int64_t rows) : previous_(detail::gdn_projection_rows) {
    detail::gdn_projection_rows = rows;
}
Gdn::ProjectionScope::~ProjectionScope() { detail::gdn_projection_rows = previous_; }

void Gdn::reset(State& state, bool retain_storage) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda())
        guard.emplace(impl_->target);
    impl_->core.reset(state, retain_storage);
}
void Gdn::commit(State& state) const { impl_->core.commit(state); }
void Gdn::rollback(State& state, std::int64_t keep) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda())
        guard.emplace(impl_->target);
    impl_->core.rollback(state, keep);
}
void Gdn::initialize_request_cache(State& state, bool allocate_counters) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda())
        guard.emplace(impl_->target);
    impl_->core.initialize_request_cache(state, allocate_counters);
}
std::size_t Gdn::growth_bytes(const State& state) const { return impl_->core.growth_bytes(state); }
std::pair<std::size_t, std::size_t> Gdn::ordinary_growth_bytes(const State& state, std::int64_t batch,
                                                               std::int64_t tokens) const {
    return impl_->core.ordinary_growth_bytes(state, batch, tokens);
}
std::size_t Gdn::checkpoint_growth_bytes(const State& state, std::int64_t batch, std::int64_t tokens,
                                         std::int64_t confirmed) const {
    return impl_->core.checkpoint_growth_bytes(state, batch, tokens, confirmed);
}
std::size_t Gdn::request_cache_growth_bytes(const State& state) const {
    return impl_->core.request_cache_growth_bytes(state);
}
void Gdn::restore_session(State& state, const Tensor& convolution, const Tensor& recurrent, bool retain_storage) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda())
        guard.emplace(impl_->target);
    impl_->core.restore_session(state, convolution.dense(), recurrent.dense(), retain_storage);
}
Tensor Gdn::recurrent_state(const State& state) const { return hold(impl_->core.recurrent_state(state)); }
std::vector<Tensor*> Gdn::graph_state(State& state) const { return impl_->core.graph_state(state); }
std::array<Tensor*, 2> Gdn::graph_state_view(State& state) const { return {&state.conv, &state.recurrent}; }
std::vector<Tensor> Gdn::storage(const State& state) const {
    std::vector<Tensor> result;
    const auto add = [&](const Tensor& value) {
        if (value.defined())
            result.push_back(hold(value.dense()));
    };
    add(state.conv);
    add(state.recurrent);
    if (state.impl_) {
        add(state.impl_->core_workspace);
        for (const auto& value : state.impl_->failed_conv)
            if (value.defined())
                result.push_back(hold(value));
        for (const auto& value : state.impl_->failed_state)
            if (value.defined())
                result.push_back(hold(value));
        if (state.impl_->failed_output.defined())
            result.push_back(hold(state.impl_->failed_output));
    }
    add(state.saved_conv);
    add(state.saved_state);
    for (const auto& value : state.saved_prefix_conv)
        add(value);
    for (const auto& value : state.saved_prefix_state)
        add(value);
    return result;
}
std::vector<Tensor> Gdn::project_inputs(const Tensor& input) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda())
        guard.emplace(impl_->target);
    std::vector<Tensor> result;
    result.reserve(4);
    for (int i = 0; i < 4; ++i)
        result.emplace_back(DenseTensor{});
    auto values = impl_->core.project_inputs(input.dense());
    if (values.size() != result.size())
        throw std::logic_error("GDN projection count changed");
    for (std::size_t i = 0; i < values.size(); ++i)
        result[i].dense() = std::move(values[i]);
    return result;
}
Tensor Gdn::project_output(const Tensor& input) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda())
        guard.emplace(impl_->target);
    Tensor result{DenseTensor{}};
    result.dense() = impl_->core.project_output(input.dense());
    return result;
}
std::vector<Tensor> Gdn::prepare_independent_layers(std::span<const IndependentRows> layers) {
    struct Packet {
        std::vector<std::size_t> layers;
        std::vector<DenseTensor> addresses;
    };
    std::map<int, Packet> packets;
    std::vector<Tensor> result(layers.size());
    std::vector<std::pair<const detail::GdnCore*, State*>> cores;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& rows = layers[i];
        cores.clear();
        for (const auto& [gdn, state] : rows)
            cores.emplace_back(&gdn->impl_->core, state);
        auto host = detail::GdnCore::independent_host_addresses(cores);
        if (!host.defined())
            continue;
        auto& packet = packets[rows.front().second->recurrent.dense().get_device()];
        packet.layers.push_back(i);
        packet.addresses.push_back(std::move(host));
    }
    for (const auto& [index, packet] : packets) {
        const Device device(kCUDA, index);
        const MfqCudaGuard guard(device);
        // All layer state pointers are known before the Graph is recorded.
        auto addresses = cuda::cat(packet.addresses, 0).to(device);
        std::int64_t offset = 0;
        for (std::size_t i = 0; i < packet.layers.size(); ++i) {
            const auto count = packet.addresses[i].size(0);
            result[packet.layers[i]] = Tensor(addresses.narrow(0, offset, count));
            offset += count;
        }
    }
    return result;
}
Tensor Gdn::forward_independent_batch(State& state, const Tensor& input, const std::vector<Tensor>& projections,
                                      const Tensor& addresses) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda())
        guard.emplace(impl_->target);
    Tensor result{DenseTensor{}};
    result.dense() =
        impl_->core.forward_independent_batch(state, input.dense(), views(projections), optional_view(addresses));
    return result;
}
Tensor Gdn::prepare_graph_addresses(std::span<const GraphRow> rows, std::int64_t width) const {
    const MfqCudaGuard guard(impl_->target);
    return hold(impl_->core.graph_addresses(rows, width));
}
Tensor Gdn::forward_graph_batch(std::span<const GraphRow> rows, const Tensor& input,
                                const std::vector<Tensor>& projections, const Tensor& addresses,
                                bool project_output) const {
    if (rows.empty() || !addresses.defined())
        return {};
    const MfqCudaGuard guard(impl_->target);
    return hold(impl_->core.forward_graph_batch(rows, input.dense(), views(projections), addresses.dense(),
                                                views(rows.front().convolution), views(rows.front().recurrent),
                                                project_output));
}
Tensor Gdn::forward_graph(State& state, const Tensor& input, std::int64_t confirmed,
                          std::vector<Tensor>& checkpoint_conv, std::vector<Tensor>& checkpoint_state,
                          const std::vector<Tensor>& projections, bool project_output) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda())
        guard.emplace(impl_->target);
    auto conv = views(checkpoint_conv);
    auto recurrent = views(checkpoint_state);
    DenseTensor result;
    try {
        result = impl_->core.forward_graph(state, input.dense(), confirmed, conv, recurrent, views(projections),
                                           project_output);
        publish(checkpoint_conv, conv);
        publish(checkpoint_state, recurrent);
        return hold(result);
    } catch (...) {
        state.impl_->failed_conv = std::move(conv);
        state.impl_->failed_state = std::move(recurrent);
        state.impl_->failed_output = std::move(result);
        throw;
    }
}
void Gdn::bind_graph_checkpoint(State& state, const std::vector<Tensor>& conv, const std::vector<Tensor>& recurrent,
                                std::int64_t position) const {
    impl_->core.bind_graph_checkpoint(state, views(conv), views(recurrent), position);
}
bool Gdn::records_verification(const State& state, std::int64_t width) const {
    return impl_->core.records_verification(state, width);
}
Tensor Gdn::verify_readonly(const State& state, const Tensor& input, VerificationRecord& record) const {
    return verify_readonly(state, input, record, {}, true);
}
Tensor Gdn::verify_readonly(const State& state, const Tensor& input, VerificationRecord& record,
                            const std::vector<Tensor>& projections, bool project_final) const {
    const MfqCudaGuard guard(impl_->target);
    const std::array<const State*, 1> rows{&state};
    return hold(
        impl_->core.verify_readonly_batch(rows, input.dense(), {&record, 1}, views(projections), {}, project_final));
}
Tensor Gdn::verify_readonly_batch(std::span<State* const> states, const Tensor& input,
                                  std::span<VerificationRecord> records, const std::vector<Tensor>& projections,
                                  const Tensor& addresses, bool project_final) const {
    const MfqCudaGuard guard(impl_->target);
    const std::vector<const State*> rows(states.begin(), states.end());
    return hold(impl_->core.verify_readonly_batch(rows, input.dense(), records, views(projections),
                                                  optional_view(addresses), project_final));
}
void Gdn::bind_verification_commit(State& state, std::shared_ptr<VerificationCommit> commit, std::int64_t position,
                                   std::int64_t tokens) const {
    if (!commit || position < 0 || tokens < 1 || state.saved_conv.defined() || state.impl_->verification)
        throw std::logic_error("unresolved or invalid GDN verification transaction");
    state.impl_->verification = std::move(commit);
    state.impl_->verification_position = position;
    state.impl_->verification_tokens = tokens;
}
std::vector<Tensor> Gdn::forward_batch(std::span<const RequestRow> rows, bool project_output) const {
    std::vector<Tensor> result;
    result.reserve(rows.size());
    for (const auto& row : rows) {
        if (!row.state)
            throw std::invalid_argument("GDN batch row has no state");
        if (row.confirmed || (project_output && row.projections.empty())) {
            std::optional<MfqCudaGuard> guard;
            if (impl_->target.is_cuda())
                guard.emplace(impl_->target);
            result.emplace_back(impl_->core.forward(*row.state, row.input.dense(), true, row.confirmed, row.position,
                                                    views(row.projections), project_output));
        } else
            result.push_back(forward_chunk(*row.state, row.input, true, row.projections, project_output));
    }
    return result;
}

Tensor Gdn::forward(State& state, const Tensor& input, bool cache, std::int64_t confirmed,
                    std::int64_t cache_position) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda())
        guard.emplace(impl_->target);
    Tensor result{DenseTensor{}};
    result.dense() = impl_->core.forward(state, input.dense(), cache, confirmed, cache_position);
    return result;
}
Tensor Gdn::forward_chunk(State& state, const Tensor& input, bool cache, std::vector<Tensor> projections,
                          bool project_output, Tensor checkpoint_conv, Tensor checkpoint_state,
                          bool* snapshot_written) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->target.is_cuda())
        guard.emplace(impl_->target);
    Tensor result{DenseTensor{}};
    result.dense() =
        impl_->core.forward_chunk(state, input.dense(), cache, views(projections), project_output,
                                  optional_view(checkpoint_conv), optional_view(checkpoint_state), snapshot_written);
    return result;
}
} // namespace tyloi::ops
