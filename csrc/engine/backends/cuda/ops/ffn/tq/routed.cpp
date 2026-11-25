#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/weights/tq/routed.h"
#include "engine/weights/tq/cache.h"
#include "backend.h"

#include "engine/backends/cuda/ops/projection/tq/layout.h"
#include "engine/backends/cuda/native/blas.h"
#include "engine/backends/cuda/ops/activation.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <utility>


namespace tq_ops {

::tyloi::DenseTensor routed_projection(const ::tyloi::TqBank& bank,
        ::tyloi::DenseTensor input_value, ::tyloi::DenseTensor ids) {
    if(!bank.cache || !bank.source_id || bank.experts<1 || bank.out<1 || bank.input<1 ||
       ids.dim()!=2 || ids.size(1)<1 || ids.size(1)>65535 || input_value.size(-1)!=bank.input ||
       !input_value.is_cuda() || (input_value.dim()!=2 && input_value.dim()!=3))
        throw std::invalid_argument("invalid TQ routed activation geometry");
    const auto tokens=ids.size(0),routes=ids.size(1);
    if(input_value.size(0)!=tokens || (input_value.dim()==3 && input_value.size(1)!=routes))
        throw std::invalid_argument("TQ routed token/route count differs");
    const auto source=input_value.contiguous();
    auto result=::tyloi::cuda::empty({tokens,routes,bank.out},source.options());
    if(!tokens)return result;
    const MfqCudaGuard guard(source.get_device());
    auto host=ids.contiguous().cpu().to(::tyloi::kInt64);
    const auto* selected=host.data_ptr<std::int64_t>();
    for(std::int64_t i=0;i<host.numel();++i) {
        if(selected[i]<0 || selected[i]>=bank.experts)throw std::out_of_range("TQ routed expert ID is out of bounds");
    }
    const auto owners=bank.cache->get(bank.source_id,selected,host.numel(),source.get_device());
    routed_projection(owners,std::move(source),result);
    return result;
}

IndexedJobs make_indexed_jobs(
        std::span<const ::tyloi::encoding::TqTensor> gate, std::span<const ::tyloi::encoding::TqTensor> up,
        std::span<const ::tyloi::encoding::TqTensor> down,
        const std::vector<std::vector<std::int64_t>>& slots,
        std::size_t begin, std::int64_t routes, std::int64_t input,
        std::int64_t hidden, std::int64_t output, bool wide, std::size_t max_rows) {
    IndexedTiles gate_up, down_tiles;
    WideTiles wide_tiles;
    std::vector<TrellisIndexedWidePairJob> wide_gate_up;
    const bool prepare_gate_up = !gate.empty();
    const bool prepare_down = !down.empty();
    const auto short_rows = std::min<std::size_t>(4, max_rows);
    const auto wide_rows = std::min<std::size_t>(8, max_rows);
    const bool wide_down = wide && wide_rows > short_rows;
    for (std::size_t i = 0; i < std::max(gate.size(), down.size()); ++i) {
        const auto& rows = slots[begin + i];
        const auto complete = wide && wide_rows == 8 ? rows.size() / 8 * 8 : 0;
        for (std::size_t start = 0; prepare_gate_up && start < complete; start += 8) {
            TrellisIndexedWidePairJob job{};
            job.weight = tyloi::cuda::tq::view(gate[i]);
            job.second = tyloi::cuda::tq::view(up[i]);
            job.count = 8;
            for (int t = 0; t < 8; ++t) {
                const auto slot = rows[start + t];
                job.input_offsets[t] = (slot / routes) * input;
                job.output_offsets[t] = slot * hidden;
            }
            wide_gate_up.push_back(job);
        }
        // Keep incomplete MMA groups in the short SIMT kernel.
        auto chunks = (rows.size() - complete + short_rows - 1) / short_rows;
        for (std::size_t start = complete; (prepare_gate_up || !wide_down) && start < rows.size(); --chunks) {
            const auto tile = (rows.size() - start + chunks - 1) / chunks;
            TrellisIndexedProjectionJob gu{}, dn{};
            if (prepare_gate_up) {
                gu.weight = tyloi::cuda::tq::view(gate[i]);
                gu.second = tyloi::cuda::tq::view(up[i]);
            }
            if (prepare_down && !wide_down) dn.weight = tyloi::cuda::tq::view(down[i]);
            gu.count = dn.count = int(tile);
            for (int t = 0; t < gu.count; ++t) {
                const auto slot = rows[start + t];
                gu.input_offsets[t] = (slot / routes) * input;
                gu.output_offsets[t] = slot * hidden;
                dn.input_offsets[t] = slot * hidden;
                dn.output_offsets[t] = slot * output;
            }
            if (prepare_gate_up) gate_up[tile - 1].push_back(gu);
            if (prepare_down && !wide_down) down_tiles[tile - 1].push_back(dn);
            start += tile;
        }
        if (prepare_down && wide_down) {
            auto down_chunks = (rows.size() + wide_rows - 1) / wide_rows;
            for (std::size_t start = 0; start < rows.size(); --down_chunks) {
                const auto tile = (rows.size() - start + down_chunks - 1) / down_chunks;
                TrellisIndexedWideProjectionJob job{};
                job.weight = tyloi::cuda::tq::view(down[i]);
                job.count = int(tile);
                for (int t = 0; t < job.count; ++t) {
                    const auto slot = rows[start + t];
                    job.input_offsets[t] = slot * hidden;
                    job.output_offsets[t] = slot * output;
                }
                if (tile > 4) wide_tiles[tile - 5].push_back(job);
                else {
                    TrellisIndexedProjectionJob short_job{};
                    short_job.weight = job.weight;
                    short_job.count = job.count;
                    std::copy_n(job.input_offsets, job.count, short_job.input_offsets);
                    std::copy_n(job.output_offsets, job.count, short_job.output_offsets);
                    down_tiles[tile - 1].push_back(short_job);
                }
                start += tile;
            }
        }
    }
    return {std::move(gate_up), std::move(down_tiles),
            std::move(wide_tiles), std::move(wide_gate_up)};
}

void routed_projection(const std::vector<::tyloi::encoding::TqTensor>& weights,
        ::tyloi::DenseTensor source, ::tyloi::DenseTensor output) {
    source.require_dense(); output.require_dense();
    if (source.dim() != 2 && source.dim() != 3)
        throw std::invalid_argument("invalid prepared TQ routed activation geometry");
    if (output.dim() != 3)
        throw std::invalid_argument("invalid prepared TQ routed output geometry");
    const auto tokens = source.size(0), routes = output.size(1);
    if (tokens < 1 || routes < 1 || output.size(0) != tokens || weights.size() !=
            static_cast<std::size_t>(tokens * routes))
        throw std::invalid_argument("invalid prepared TQ routed projection");
    if (source.dim() == 3 && source.size(1) != routes)
        throw std::invalid_argument("TQ routed source and output route counts differ");
    source = source.contiguous();
    const auto out = weights.front().size(0);
    if (output.size(2) != out || !output.is_cuda() || output.device() != source.device())
        throw std::invalid_argument("invalid prepared TQ routed output tensor");
    std::vector<TrellisProjectionView> views;
    views.reserve(weights.size());
    for (const auto& weight : weights) views.push_back(tyloi::cuda::tq::view(weight));
    const auto bytes = static_cast<std::int64_t>(views.size() * sizeof(views[0]));
    const auto metadata = ::tyloi::cuda::from_blob(
        views.data(), {bytes}, ::tyloi::TensorOptions().dtype(::tyloi::kUInt8))
        .clone().to(source.device(), false, false).contiguous();
    const auto* data = reinterpret_cast<const TrellisProjectionView*>(metadata.data_ptr());
    const auto element = source.element_size();
    for (std::int64_t token = 0; token < tokens; ++token) {
        const auto input_offset = token * (source.dim() == 3 ? routes : 1) *
            weights.front().size(1) * element;
        const auto output_offset = token * routes * out * element;
        tq_detail::status(mfq_tq_gemv_batch(
            data + token * routes,
            static_cast<const std::uint8_t*>(source.data_ptr()) + input_offset,
            static_cast<std::uint8_t*>(output.data_ptr()) + output_offset,
            static_cast<int>(routes), static_cast<int>(out),
            source.dim() == 3 ? static_cast<int>(weights.front().size(1)) : 0,
            static_cast<int>(out), tq_detail::dtype(source.scalar_type()),
            0, 0, mfq_current_cuda_stream()));
    }
}

void run_long_expert(const ::tyloi::encoding::TqTensor& gate, const ::tyloi::encoding::TqTensor& up,
        const ::tyloi::encoding::TqTensor& down, const std::vector<std::int64_t>& slots,
        std::int64_t routes, const ::tyloi::DenseTensor& source, ::tyloi::DenseTensor output,
        tyloi::cuda::BlasResources* blas, float limit) {
    source.require_dense(); output.require_dense();
    std::vector<std::int64_t> token_ids;
    token_ids.reserve(slots.size());
    for (const auto slot : slots) token_ids.push_back(slot / routes);
    const auto token_index = ::tyloi::cuda::from_blob(
        token_ids.data(), {static_cast<std::int64_t>(token_ids.size())},
        ::tyloi::TensorOptions().dtype(::tyloi::kInt64)).clone().to(source.device(), false, false);
    const auto slot_index = ::tyloi::cuda::from_blob(
        const_cast<std::int64_t*>(slots.data()), {static_cast<std::int64_t>(slots.size())},
        ::tyloi::TensorOptions().dtype(::tyloi::kInt64)).clone().to(source.device(), false, false);
    const auto gathered = source.index_select(0, token_index);
    ::tyloi::DenseTensor activated;
    if (limit > 0) {
        const auto gv = tyloi::cuda::tq::project(gate, blas, gathered);
        const auto uv = tyloi::cuda::tq::project(up, blas, gathered);
        if (tq_detail::dtype(source.scalar_type()) == 0)
            activated = clipped_silu_mul_cuda(gv, uv, limit);
        else
            activated = (::tyloi::cuda::silu(::tyloi::cuda::clamp_max(gv.to(::tyloi::kFloat32), limit)) *
                ::tyloi::cuda::clamp(uv.to(::tyloi::kFloat32), -limit, limit))
                .to(source.scalar_type()).contiguous();
    } else {
        activated = TqProjectionGroup({gate, up}).swiglu(blas, gathered);
    }
    output.index_copy_(0, slot_index, tyloi::cuda::tq::project(down, blas, std::move(activated)));
}

void run_indexed(std::span<const ::tyloi::encoding::TqTensor> gate,
        std::span<const ::tyloi::encoding::TqTensor> up, std::span<const ::tyloi::encoding::TqTensor> down,
        const std::vector<std::vector<std::int64_t>>& slots, std::size_t begin,
        std::int64_t routes, const ::tyloi::DenseTensor& source, ::tyloi::DenseTensor activated,
        ::tyloi::DenseTensor pairs, float limit, bool wide) {
    source.require_dense(); activated.require_dense(); pairs.require_dense();
    const auto input = source.size(-1);
    const auto hidden = activated.size(-1);
    const auto output = pairs.size(-1);
    const auto type = tq_detail::dtype(source.scalar_type());
    const auto jobs = make_indexed_jobs(gate, up, down, slots, begin, routes,
        input, hidden, output, wide);
    std::vector<TrellisIndexedProjectionJob> gate_up_jobs, down_jobs;
    std::vector<TrellisIndexedWideProjectionJob> wide_jobs;
    for (int tile = 0; tile < 4; ++tile) {
        gate_up_jobs.insert(gate_up_jobs.end(), jobs.gate_up[tile].begin(), jobs.gate_up[tile].end());
        down_jobs.insert(down_jobs.end(), jobs.down[tile].begin(), jobs.down[tile].end());
        wide_jobs.insert(wide_jobs.end(), jobs.wide[tile].begin(), jobs.wide[tile].end());
    }
    const auto upload_plan = [&](const auto& values) {
        if (values.empty()) return ::tyloi::DenseTensor{};
        const auto bytes = static_cast<std::int64_t>(values.size() * sizeof(values[0]));
        return ::tyloi::cuda::from_blob(const_cast<void*>(static_cast<const void*>(values.data())),
            {bytes}, ::tyloi::TensorOptions().dtype(::tyloi::kUInt8))
            .clone().to(source.device(), false, false).contiguous();
    };
    if (gate_up_jobs.size() > INT_MAX)
        throw std::overflow_error("too many TQ indexed jobs");
    const auto gate_plan = upload_plan(gate_up_jobs);
    const auto down_plan = upload_plan(down_jobs);
    const auto wide_plan = upload_plan(wide_jobs);
    const auto wide_gate_up_plan = upload_plan(jobs.wide_gate_up);
    const auto* gate_ptr = gate_plan.defined()
        ? reinterpret_cast<const TrellisIndexedProjectionJob*>(gate_plan.data_ptr()) : nullptr;
    const auto* down_ptr = down_plan.defined()
        ? reinterpret_cast<const TrellisIndexedProjectionJob*>(down_plan.data_ptr()) : nullptr;
    const auto* wide_ptr = wide_plan.defined()
        ? reinterpret_cast<const TrellisIndexedWideProjectionJob*>(wide_plan.data_ptr()) : nullptr;
    std::size_t first = 0;
    for (int tile = 0; tile < 4; ++tile) {
        const auto count = static_cast<int>(jobs.gate_up[tile].size());
        if (!count) continue;
        tq_detail::status(mfq_tq_indexed_swiglu(gate_ptr + first, source.data_ptr(),
            activated.data_ptr(), count, static_cast<int>(hidden), type, tile + 1,
            limit, mfq_current_cuda_stream()));
        first += jobs.gate_up[tile].size();
    }
    if (!jobs.wide_gate_up.empty())
        tq_detail::status(mfq_tq_indexed_wide_swiglu(
            reinterpret_cast<const TrellisIndexedWidePairJob*>(wide_gate_up_plan.data_ptr()),
            source.data_ptr(), activated.data_ptr(), static_cast<int>(jobs.wide_gate_up.size()),
            static_cast<int>(hidden), type, 8, limit, mfq_current_cuda_stream()));
    first = 0;
    for (int tile = 0; tile < 4; ++tile) {
        const auto count = static_cast<int>(jobs.down[tile].size());
        if (!count) continue;
        tq_detail::status(mfq_tq_indexed(down_ptr + first, activated.data_ptr(),
            pairs.data_ptr(), count, static_cast<int>(output), type, tile + 1,
            mfq_current_cuda_stream()));
        first += jobs.down[tile].size();
    }
    first = 0;
    for (int tile = 0; tile < 4; ++tile) {
        const auto count = static_cast<int>(jobs.wide[tile].size());
        if (!count) continue;
        tq_detail::status(mfq_tq_indexed_wide(wide_ptr + first, activated.data_ptr(),
            pairs.data_ptr(), count, static_cast<int>(output), type, tile + 5,
            mfq_current_cuda_stream()));
        first += jobs.wide[tile].size();
    }
}

} // namespace tq_ops
