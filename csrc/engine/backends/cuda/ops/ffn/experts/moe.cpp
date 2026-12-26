#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/projection/quant.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/projection/nint/input.h"
#include "engine/backends/cuda/ops/projection/vq/nvq1.h"
#include "moe.h"

#include "engine/backends/cuda/ops/projection/quant_linear.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include "engine/backends/cuda/ops/projection/projection.h"

void fp8_sq_moe_matmul(const tyloi::Fp8SqTensor& weight, ::tyloi::DenseTensor input, ::tyloi::DenseTensor expert_ids,
                       ::tyloi::DenseTensor expert_local, int n_experts, int local_experts, int out_per_expert,
                       int neuron_len, ::tyloi::DenseTensor output) {
    if (weight.dtype == "MXFP8-SQ" || weight.dtype == "FP8-128SQ") {
        check_device(weight, input);
        check_device(expert_local, input);
    }
    if (weight.dtype == "MXFP8-SQ") {
        mxfp8_sq_moe_matmul_cuda(weight.blob, weight.row_q, weight.row_symbol_byte_offsets, std::move(input),
                                 std::move(expert_ids), std::move(expert_local), n_experts, local_experts,
                                 out_per_expert, neuron_len, weight.block_rows, weight.block_columns, weight.scale_rows,
                                 weight.scale_columns, weight.palettes_offset, weight.symbols_offset,
                                 weight.scales_offset, std::move(output));
        return;
    }
    if (weight.dtype == "FP8-128SQ") {
        fp8_128_sq_moe_matmul_cuda(weight.blob, weight.row_q, weight.row_symbol_byte_offsets, std::move(input),
                                   std::move(expert_ids), std::move(expert_local), n_experts, local_experts,
                                   out_per_expert, neuron_len, weight.scale_kind, weight.palettes_offset,
                                   weight.symbols_offset, weight.scales_offset, std::move(output));
        return;
    }
    throw std::runtime_error("unsupported FP8-SQ MoE dtype");
}

void MoeScratch::bind(const std::shared_ptr<MixedNintDispatch>& dispatch) {
    if (nint_binding.owner_before(dispatch) || dispatch.owner_before(nint_binding)) {
        nint_input_plans.clear();
        nint_expert_pool = {};
        nint_expert_local = {};
        nint_binding = dispatch;
    }
}

void MoeScratch::bind(const std::shared_ptr<MixedNvqDispatch>& dispatch) {
    if (nvq_binding.owner_before(dispatch) || dispatch.owner_before(nvq_binding)) {
        nvq_expert_pool = {};
        nvq_expert_local = {};
        nvq_binding = dispatch;
    }
}

std::shared_ptr<MoeScratch> tyloi::cuda::MoeScratchCache::get(const std::shared_ptr<const void>& source,
                                                              ::tyloi::DenseTensor x) {
    std::lock_guard lock(mutex);
    for (auto it = values.begin(); it != values.end();) {
        if (it->first.expired())
            it = values.erase(it);
        else
            ++it;
    }
    const int device = x.is_cuda() ? x.get_device() : -1;
    const auto stream =
        x.is_cuda() ? reinterpret_cast<std::uintptr_t>(mfq_get_current_cuda_stream(device).stream()) : 0;
    auto& streams = values[source][source.get()];
    const auto key = std::pair{device, stream};
    auto it = streams.find(key);
    if (it == streams.end())
        it = streams.emplace(key, std::make_shared<MoeScratch>()).first;
    return it->second;
}

MoeActivationWorkspace MoeScratch::activation_workspace(::tyloi::DenseTensor x, int input_rows, int groups, int gs,
                                                        MixedMoeTransformKey transform, bool stable) {
    // Shared quantization publishes an exact-row view. Honor that binding
    // before selecting our own scratch, including graph-sized inputs.
    const MixedMoeActivationKey exact{input_rows, groups, gs, x.get_device(), transform};
    auto found = activation_workspaces.find(exact);
    if (found != activation_workspaces.end())
        return found->second;
    stable = stable && input_rows <= MoeActivationWorkspace::stable_row_limit;
    const int capacity = MoeActivationWorkspace::capacity_rows(input_rows, stable);
    // Permanent capacity buckets bound decode scratch without reserving
    // 2048 rows for a single token. Eager prefill grows independently.
    const MixedMoeActivationKey key{stable ? -capacity : 0, groups, gs, x.get_device(), transform};
    auto it = activation_workspaces.find(key);
    if (it == activation_workspaces.end() || it->second.qx.size(0) < input_rows) {
        // Publish both allocations together so an allocation failure cannot
        // leave new Q8 storage paired with an old scale buffer.
        const tyloi::cuda::ResidentAllocationScope permanent;
        MoeActivationWorkspace workspace;
#ifdef TYLOINFER_NATIVE_CUDA_RUNTIME
        {
            // The capacity bucket outlives a request's borrowed expert workspace.
            const tyloi::cuda::ResidentAllocationScope resident;
#endif
            workspace.qx = ::tyloi::cuda::empty({capacity, groups * gs}, x.options().dtype(::tyloi::kInt8));
            workspace.xscale = ::tyloi::cuda::empty({capacity, groups}, x.options().dtype(::tyloi::kFloat32));
#ifdef TYLOINFER_NATIVE_CUDA_RUNTIME
        }
#endif
        it = activation_workspaces.insert_or_assign(key, std::move(workspace)).first;
    }
    return {it->second.qx.narrow(0, 0, input_rows), it->second.xscale.narrow(0, 0, input_rows)};
}

MoeActivationWorkspace MoeScratch::prefill_activation_workspace(::tyloi::DenseTensor x, int input_rows, int groups,
                                                                int gs, MixedMoeTransformKey transform) {
    return activation_workspace(x, input_rows, groups, gs, transform, false);
}

::tyloi::DenseTensor tyloi::cuda::mixed_project(const MfeTensor& weight, MoeScratch& scratch, const MoeOptions& options,
                                                KlMmqState& kl_mmq, ::tyloi::DenseTensor x, const MoeRoutePlan& route,
                                                bool input_prequantized, int epilogue_mode) {
    const auto& n_experts = weight.n_experts;
    const auto& out_per_expert = weight.out_per_expert;
    const auto& neuron_len = weight.neuron_len;
    const auto& partial_experts = weight.partial_experts;
    const auto& prefill_only = weight.prefill_only;
    const auto& pools = weight.pools;
    const auto& nvq_dispatch = weight.nvq_dispatch;
    const auto& nint_dispatch = weight.nint_dispatch;
    if (epilogue_mode < 0 || epilogue_mode > 2 ||
        (epilogue_mode != 0 && (!weight.nint_only() || (out_per_expert % 2) != 0))) {
        throw std::runtime_error("mixed MFE projection epilogue requires only canonical NINT");
    }
    if (!x.is_cuda() || !x.is_contiguous() || x.scalar_type() != ::tyloi::kFloat16 || (x.dim() != 2 && x.dim() != 3) ||
        x.size(-1) != neuron_len) {
        throw std::runtime_error("mixed MFE input must be contiguous CUDA f16 with exact K");
    }
    const int tokens = (int)route.ids.size(0);
    const int routes = (int)route.ids.size(1);
    if (route.n_experts != n_experts || x.size(0) != tokens || (x.dim() == 3 && x.size(1) != routes)) {
        throw std::runtime_error("mixed MFE input and route shape mismatch");
    }
    if (!pools.empty())
        check_device(route.ids, x);
    scratch.bind(nint_dispatch);
    scratch.bind(nvq_dispatch);
    const int input_rows = x.dim() == 3 ? tokens * routes : tokens;
    const bool stable = input_rows <= MoeActivationWorkspace::stable_row_limit;
    const int result_width = epilogue_mode == 0 ? out_per_expert : out_per_expert / 2;
    auto output = partial_experts
                      ? ::tyloi::cuda::zeros({tokens, routes, result_width}, x.options().dtype(::tyloi::kFloat16))
                      : ::tyloi::cuda::empty({tokens, routes, result_width}, x.options().dtype(::tyloi::kFloat16));
    std::unordered_map<MixedMoeTransformKey, ::tyloi::DenseTensor, MixedMoeTransformKeyHash> prepared_inputs;
    const MixedMoeTransformKey identity{};
    prepared_inputs.emplace(identity, x);
    std::unordered_set<MixedMoeActivationKey, MixedMoeActivationKeyHash> quantized;
    const bool use_f16_mma = options.prefill && (tokens >= options.min_tokens || prefill_only) && route.map_ready &&
                             route.ids_dst.numel() == route.ids.numel();
    const bool use_kl_mmq = kl_mmq.mode != KlMmqMode::Default;
    const bool nvq_hetero_prefill_ready =
        nvq_dispatch &&
        (nvq_dispatch->pool_count > 1 ||
         (out_per_expert >= 128 && static_cast<int64_t>(tokens) * routes > static_cast<int64_t>(n_experts) * 16));
    const bool use_nvq_prefill = use_f16_mma && tokens > 8 && !use_kl_mmq && nvq_hetero_prefill_ready;
    const bool use_nvq_decode = !use_f16_mma && !use_kl_mmq && nvq_dispatch && !nvq_dispatch->dense_groups &&
                                nvq_dispatch->pool_count > 1 && tokens <= 8 && !prefill_only && options.nvq_decode;
    const bool use_active_nvq =
        use_nvq_decode && options.active_decode && route.ids.numel() > 0 && route.ids.numel() <= 1024;
    if (use_active_nvq && (!route.ids.is_cuda() || !route.ids.is_contiguous() ||
                           route.ids.scalar_type() != ::tyloi::kInt32 || route.ids.get_device() != x.get_device())) {
        throw std::runtime_error("active NVQ routes require contiguous int32 IDs on the input CUDA device");
    }
    if (use_nvq_prefill || use_nvq_decode) {
        for (const auto* field : {&nvq_dispatch->map_ptrs, &nvq_dispatch->weight_ptrs, &nvq_dispatch->weight_sizes,
                                  &nvq_dispatch->pool_params})
            check_device(*field, x);
        for (const auto& pool : pools)
            if (pool.family == MixedMoeFamily::Nvq) {
                check_device(pool.expert_local, x);
                check_device(pool.nvq, x);
            }
    }
    if ((use_nvq_prefill || use_nvq_decode) && !scratch.nvq_expert_pool.defined()) {
        check_device(nvq_dispatch->initial_expert_pool, x);
        check_device(nvq_dispatch->initial_expert_local, x);
        auto pool = nvq_dispatch->initial_expert_pool.clone();
        auto local = nvq_dispatch->initial_expert_local.clone();
        scratch.nvq_expert_pool = std::move(pool);
        scratch.nvq_expert_local = std::move(local);
    }
    if (use_nvq_prefill || use_nvq_decode) {
        check_device(scratch.nvq_expert_pool, x);
        check_device(scratch.nvq_expert_local, x);
    }
    ::tyloi::DenseTensor active_nvq_plan;
    if (use_active_nvq) {
        const int pairs = int(route.ids.numel());
        auto found = scratch.nvq_active_plans.find(pairs);
        if (found == scratch.nvq_active_plans.end())
            found = scratch.nvq_active_plans
                        .emplace(pairs, ::tyloi::cuda::empty({1 + int64_t(pairs) * 3}, route.ids.options()))
                        .first;
        active_nvq_plan = found->second;
        tyloi::cuda::moe_plan_nvq_routes(reinterpret_cast<const uint64_t*>(nvq_dispatch->map_ptrs.data_ptr<int64_t>()),
                                         nvq_dispatch->pool_count, n_experts, route.ids.data_ptr<int32_t>(), pairs,
                                         active_nvq_plan.data_ptr<int32_t>(), mfq_current_cuda_stream());
        TYLOINFER_CUDA_CHECK(cudaGetLastError());
    } else if (use_nvq_prefill || use_nvq_decode) {
        tyloi::cuda::moe_update_nvq_maps(reinterpret_cast<const uint64_t*>(nvq_dispatch->map_ptrs.data_ptr<int64_t>()),
                                         nvq_dispatch->pool_count, n_experts,
                                         scratch.nvq_expert_pool.data_ptr<int32_t>(),
                                         scratch.nvq_expert_local.data_ptr<int32_t>(), mfq_current_cuda_stream());
        TYLOINFER_CUDA_CHECK(cudaGetLastError());
    }
    int nint_pool_phase = 0;
    if (input_prequantized && use_kl_mmq) {
        throw std::runtime_error("mixed prequantized activation reuse is unavailable in KLD MMQ mode");
    }
    if (use_kl_mmq) {
        if (!(route.map_ready && route.ids_dst.numel() == route.ids.numel()))
            throw std::runtime_error("KLD mixed routed FP16 requires the compact route map");
    }

    if (use_nvq_prefill) {
        const int routed_rows_per_expert = std::max(1, (tokens * routes + n_experts - 1) / n_experts);
        const bool use_coarse_nvq_tiles = routed_rows_per_expert > 64 && route.wide_tile_m > 8;
        const int nvq_tile_m = use_coarse_nvq_tiles ? route.wide_tile_m : 8;
        const auto& nvq_tile_bounds = use_coarse_nvq_tiles ? route.wide_tile_bounds : route.tile_bounds;
        const auto& nvq_tile_experts = use_coarse_nvq_tiles ? route.wide_tile_experts : route.tile_experts;
        nvq_moe_grouped_matmul_hetero_f16_cuda(
            nvq_dispatch->weight_ptrs, nvq_dispatch->weight_sizes, nvq_dispatch->pool_params, scratch.nvq_expert_pool,
            scratch.nvq_expert_local, x, n_experts, out_per_expert, neuron_len, nvq_tile_m, output, route.ids_dst,
            route.expert_bounds, nvq_tile_bounds, nvq_tile_experts, static_cast<int>(nvq_dispatch->f16_format_group),
            nvq_dispatch->masked_experts);
    }

    if (use_nvq_decode) {
        const int groups = (neuron_len + 23) / 24;
        const MixedMoeActivationKey activation_key{input_rows, groups, 24, x.get_device(), identity};
        auto workspace = scratch.activation_workspace(x, input_rows, groups, 24, identity, stable);
        auto qx = workspace.qx;
        auto xscale = workspace.xscale;
        bool input_quantized = input_prequantized;
        if (use_active_nvq)
            nvq_moe_grouped_matmul_active_ws_cuda(nvq_dispatch->weight_ptrs, nvq_dispatch->weight_sizes,
                                                  nvq_dispatch->pool_params, scratch.nvq_expert_pool,
                                                  scratch.nvq_expert_local, x, route.ids, n_experts, out_per_expert,
                                                  neuron_len, input_quantized, output, qx, xscale, active_nvq_plan);
        else
            nvq_moe_grouped_matmul_hetero_ws_cuda(nvq_dispatch->weight_ptrs, nvq_dispatch->weight_sizes,
                                                  nvq_dispatch->pool_params, scratch.nvq_expert_pool,
                                                  scratch.nvq_expert_local, x, route.ids, n_experts, out_per_expert,
                                                  neuron_len, input_quantized, output, qx, xscale);
        quantized.insert(activation_key);
    }

    const bool use_nint_decode = options.nint_decode && nint_dispatch && !use_f16_mma && !use_kl_mmq && !prefill_only &&
                                 tokens <= 8 && int64_t(tokens) * routes <= 65535 && epilogue_mode == 0;
    if (use_nint_decode) {
        for (int index : nint_dispatch->pools) {
            check_device(pools[index].expert_local, x);
            check_device(pools[index].nint, x);
        }
        auto found = scratch.nint_input_plans.find(input_rows);
        if (found == scratch.nint_input_plans.end()) {
            std::vector<int64_t> pointers, quantize;
            std::unordered_set<MixedMoeActivationKey, MixedMoeActivationKeyHash> geometries;
            MixedNintInputPlan plan;
            for (int index : nint_dispatch->pools) {
                const auto& w = pools[index].nint;
                auto workspace = scratch.activation_workspace(x, input_rows, int(w.ng), int(w.gs), identity, stable);
                pointers.insert(pointers.end(), {reinterpret_cast<int64_t>(w.q_packed.data_ptr()),
                                                 reinterpret_cast<int64_t>(w.row_q_bits.data_ptr()),
                                                 reinterpret_cast<int64_t>(w.row_q_bit_offsets.data_ptr()),
                                                 reinterpret_cast<int64_t>(w.sub_scale.data_ptr()),
                                                 reinterpret_cast<int64_t>(w.sub_min.data_ptr()),
                                                 reinterpret_cast<int64_t>(w.neuron_scale.data_ptr()),
                                                 reinterpret_cast<int64_t>(w.neuron_min.data_ptr()),
                                                 reinterpret_cast<int64_t>(workspace.qx.data_ptr()),
                                                 reinterpret_cast<int64_t>(workspace.xscale.data_ptr())});
                const MixedMoeActivationKey key{input_rows, int(w.ng), int(w.gs), x.get_device(), identity};
                if (geometries.insert(key).second) {
                    quantize.insert(quantize.end(),
                                    {reinterpret_cast<int64_t>(workspace.qx.data_ptr()),
                                     reinterpret_cast<int64_t>(workspace.xscale.data_ptr()), w.ng, w.gs});
                    plan.total_groups += int(w.ng);
                }
            }
            plan.weight_ptrs =
                ::tyloi::cuda::tensor(pointers).reshape({int64_t(nint_dispatch->pools.size()), 9}).to(x.device());
            plan.quantize_descriptors =
                ::tyloi::cuda::tensor(quantize).reshape({int64_t(geometries.size()), 4}).to(x.device());
            found = scratch.nint_input_plans.emplace(input_rows, std::move(plan)).first;
        }
        auto& plan = found->second;
        const auto row_setting = options.row_workspace;
        const auto direct_setting = options.direct_pool;
        const auto group_setting = options.group_dot;
        const auto hint_setting = options.route_hint;
        const auto warp_setting = options.route_warps;
        bool request_rows = row_setting && *row_setting;
        if (!row_setting && tokens == 1 && nint_dispatch->pools.size() == 1) {
            const auto& w = pools[nint_dispatch->pools.front()].nint;
            if (neuron_len == 2560 && out_per_expert == 640 && w.gs == 28 && w.bits == 5 &&
                nint_late_scale_enabled(neuron_len, int(w.bits), x.get_device())) {
                request_rows = true;
            }
        }
        bool prepare_rows = request_rows && nint_dispatch->pools.size() == 1 && (!direct_setting || *direct_setting) &&
                            (!group_setting || *group_setting) && (!hint_setting || *hint_setting) &&
                            (!warp_setting || *warp_setting != 4);
        if (prepare_rows) {
            const auto& pool = pools[nint_dispatch->pools.front()];
            const auto& w = pool.nint;
            prepare_rows = (w.gs == 24 || w.gs == 28) && w.bits >= 4 && w.bits <= 6;
            if (prepare_rows) {
                check_device(plan.quantize_descriptors, x);
                if (!plan.row_metadata_workspace.defined())
                    plan.row_metadata_workspace =
                        ::tyloi::cuda::empty({w.out, 4}, w.q_packed.options().dtype(::tyloi::kInt32));
                moe_quantize_shared_nint_rows_cuda(x.reshape({input_rows, neuron_len}), plan.quantize_descriptors,
                                                   plan.total_groups, !input_prequantized, w.row_q_bit_offsets,
                                                   w.neuron_scale, w.neuron_min, plan.row_metadata_workspace,
                                                   pool.expert_local, route.ids, out_per_expert, pool.local_experts);
            }
        }
        if (!prepare_rows && !input_prequantized) {
            check_device(plan.quantize_descriptors, x);
            moe_quantize_shared_input_cuda(x.reshape({input_rows, neuron_len}), plan.quantize_descriptors,
                                           plan.total_groups);
        }
        for (int index : nint_dispatch->pools) {
            const auto& w = pools[index].nint;
            quantized.insert({input_rows, int(w.ng), int(w.gs), x.get_device(), identity});
        }
        bool direct = false;
        if (nint_dispatch->pools.size() == 1) {
            const auto& pool = pools[nint_dispatch->pools.front()];
            const auto& w = pool.nint;
            auto workspace = scratch.activation_workspace(x, input_rows, int(w.ng), int(w.gs), identity, stable);
            const auto& row_metadata = prepare_rows ? plan.row_metadata_workspace : w.route_metadata;
            const NintSingleRouteWeight view{
                {reinterpret_cast<int64_t>(w.q_packed.data_ptr()), reinterpret_cast<int64_t>(w.row_q_bits.data_ptr()),
                 reinterpret_cast<int64_t>(w.row_q_bit_offsets.data_ptr()),
                 reinterpret_cast<int64_t>(w.sub_scale.data_ptr()), reinterpret_cast<int64_t>(w.sub_min.data_ptr()),
                 reinterpret_cast<int64_t>(w.neuron_scale.data_ptr()),
                 reinterpret_cast<int64_t>(w.neuron_min.data_ptr()), reinterpret_cast<int64_t>(workspace.qx.data_ptr()),
                 reinterpret_cast<int64_t>(workspace.xscale.data_ptr())},
                {int(w.ng), int(w.gs), int(w.q_packed.numel() / pool.local_experts)},
                pool.local_experts};
            direct = tyloi::cuda::try_nint_decode(view, row_metadata, pool.expert_local, route.ids, output,
                                                  x.dim() == 3, int(w.bits), prepare_rows);
        }
        if (!direct) {
            check_device(nint_dispatch->map_ptrs, x);
            check_device(nint_dispatch->pool_params, x);
            check_device(plan.weight_ptrs, x);
            if (!scratch.nint_expert_pool.defined()) {
                check_device(nint_dispatch->initial_expert_pool, x);
                check_device(nint_dispatch->initial_expert_local, x);
                auto pool = nint_dispatch->initial_expert_pool.clone();
                auto local = nint_dispatch->initial_expert_local.clone();
                scratch.nint_expert_pool = std::move(pool);
                scratch.nint_expert_local = std::move(local);
            }
            check_device(scratch.nint_expert_pool, x);
            check_device(scratch.nint_expert_local, x);
            tyloi::cuda::moe_update_nvq_maps(
                reinterpret_cast<const uint64_t*>(nint_dispatch->map_ptrs.data_ptr<int64_t>()),
                int(nint_dispatch->pools.size()), n_experts, scratch.nint_expert_pool.data_ptr<int32_t>(),
                scratch.nint_expert_local.data_ptr<int32_t>(), mfq_current_cuda_stream());
            TYLOINFER_CUDA_CHECK(cudaGetLastError());
            const auto& hint = pools[nint_dispatch->pools.front()].nint;
            nint_moe_grouped_matmul_hinted_cuda(plan.weight_ptrs, nint_dispatch->pool_params, scratch.nint_expert_pool,
                                                scratch.nint_expert_local, route.ids, output, neuron_len, x.dim() == 3,
                                                nint_dispatch->pools.size() == 1 ? int(hint.gs) : 0, int(hint.bits));
        }
    }

    for (const auto& pool : pools) {
        if (pool.family == MixedMoeFamily::Nint && use_nint_decode)
            continue;
        if (pool.family == MixedMoeFamily::Nvq && (use_nvq_prefill || use_nvq_decode)) {
            continue;
        }
        if (!(use_kl_mmq && (pool.family == MixedMoeFamily::Nint || pool.family == MixedMoeFamily::Nint8Zero)) &&
            pool.family != MixedMoeFamily::Fp8Sq)
            check_device(pool.expert_local, x);
        if (pool.family == MixedMoeFamily::Nint && !use_kl_mmq)
            check_device(pool.nint, x);
        else if (pool.family == MixedMoeFamily::Nint8Zero && !use_kl_mmq) {
            check_device(pool.q8_zero.q_packed, x);
            check_device(pool.q8_zero.q8_zero_scale, x);
        } else if (pool.family == MixedMoeFamily::Nvq)
            check_device(pool.nvq, x);
        else if (pool.family == MixedMoeFamily::Mxfp4)
            check_device(pool.mxfp4, x);
        else if (pool.family == MixedMoeFamily::Mxfp4Sq)
            check_device(pool.mxfp4_sq, x);
        else if (pool.family == MixedMoeFamily::Nepq) {
            for (const auto* field : {&pool.nepq.indices_packed, &pool.nepq.aux_packed, &pool.nepq.state_packed,
                                      &pool.nepq.neuron_scale, &pool.nepq.table_pool, &pool.nepq.bank_ids})
                check_device(*field, x);
            if (!use_kl_mmq)
                check_device(pool.nepq.grouped_table_pool, x);
            if (pool.nepq.residual) {
                check_device(pool.nepq.residual_codebook, x);
                check_device(pool.nepq.residual_first, x);
                check_device(pool.nepq.residual_second, x);
            }
        }
        int gs = 24;
        int groups = 0;
        MixedMoeTransformKey transform{};
        ::tyloi::DenseTensor value = x;
        if (pool.family == MixedMoeFamily::Nint) {
            gs = (int)pool.nint.gs;
            groups = (int)pool.nint.ng;
        } else if (pool.family == MixedMoeFamily::Nint8Zero) {
            gs = 32;
            groups = (int)pool.q8_zero.ng;
        } else if (pool.family == MixedMoeFamily::Nvq) {
            gs = (int)pool.nvq.gs;
            groups = (int)pool.nvq.ng;
        } else if (pool.family == MixedMoeFamily::Mxfp4 || pool.family == MixedMoeFamily::Mxfp4Sq ||
                   pool.family == MixedMoeFamily::Fp8Sq) {
            groups = 0;
        } else {
            groups = pool.nepq.ng;
            transform = {
                pool.nepq.rotation_block,
                pool.nepq.rotation_seed,
            };
            if (transform.block != 0 && !input_prequantized) {
                auto found = prepared_inputs.find(transform);
                if (found == prepared_inputs.end()) {
                    check_device(pool.nepq.rotation_signs, x);
                    auto flat = x.reshape({input_rows, neuron_len}).contiguous();
                    auto rotated = nepq_hadamard_input_cuda(flat, pool.nepq.rotation_signs, transform.block);
                    value = x.dim() == 3 ? rotated.reshape({tokens, routes, neuron_len}) : rotated;
                    prepared_inputs.emplace(transform, value);
                } else {
                    value = found->second;
                }
            }
        }
        if (use_kl_mmq) {
            value = kl_mmq.prepare_activation(value);
            ++kl_mmq.moe_calls;
            if (pool.family == MixedMoeFamily::Mxfp4) {
                mxfp4_moe_grouped_matmul_pool_f16_cuda(pool.mxfp4.values, pool.mxfp4.scales, value, route.ids,
                                                       pool.expert_local, n_experts, pool.local_experts, out_per_expert,
                                                       neuron_len, output, route.ids_dst, route.expert_bounds,
                                                       route.tile_bounds, route.tile_experts);
                continue;
            }
            if (pool.family == MixedMoeFamily::Mxfp4Sq) {
                mxfp4_sq_moe_matmul_cuda(pool.mxfp4_sq.blob, pool.mxfp4_sq.row_q, pool.mxfp4_sq.row_symbol_byte_offsets,
                                         pool.mxfp4_sq.row_auxiliary, value, route.ids, pool.expert_local,
                                         pool.mxfp4_sq.bits, n_experts, pool.local_experts, out_per_expert, neuron_len,
                                         pool.mxfp4_sq.matrix_scale_base, pool.mxfp4_sq.q_sum, pool.mxfp4_sq.sq4_rows,
                                         output);
                continue;
            }
            if (pool.family == MixedMoeFamily::Fp8Sq) {
                fp8_sq_moe_matmul(pool.fp8_sq, value, route.ids, pool.expert_local, n_experts, pool.local_experts,
                                  out_per_expert, neuron_len, output);
                continue;
            }
            if (pool.family == MixedMoeFamily::Nvq) {
                nvq_moe_grouped_matmul_pool_f16_cuda(
                    pool.nvq.indices_packed, pool.nvq.aux_packed, pool.nvq.sub_scale_packed, pool.nvq.neuron_scale,
                    pool.nvq.codebook, value, pool.expert_local, n_experts, pool.local_experts, out_per_expert,
                    neuron_len, pool.nvq.gs, pool.nvq.sub_bits, pool.nvq.kernel_format, pool.nvq.sign_mode, output,
                    route.ids_dst, route.expert_bounds, route.tile_bounds, route.tile_experts);
                continue;
            }
            if (pool.family == MixedMoeFamily::Nepq) {
                nepq_moe_grouped_matmul_pool_f16_cuda(
                    pool.nepq.indices_packed, pool.nepq.aux_packed, pool.nepq.state_packed, pool.nepq.neuron_scale,
                    pool.nepq.table_pool, pool.nepq.bank_ids, value, pool.expert_local, n_experts, pool.local_experts,
                    out_per_expert, neuron_len, pool.nepq.state_bits, pool.nepq.format, output, route.ids_dst,
                    route.expert_bounds, route.tile_bounds, route.tile_experts);
                if (pool.nepq.residual) {
                    nepq_sparse_residual_grouped_cuda(pool.nepq.residual_codebook, pool.nepq.residual_first,
                                                      pool.nepq.residual_second, value, route.ids, pool.expert_local,
                                                      out_per_expert, pool.nepq.residual_position_bits,
                                                      pool.nepq.residual_block_vectors, output);
                }
                continue;
            }
            ++kl_mmq.fallback_calls;
            throw std::runtime_error("KLD mixed routed FP16 encountered a non-VQ pool");
        }
        if (pool.family == MixedMoeFamily::Mxfp4) {
            mxfp4_moe_grouped_matmul_pool_f16_cuda(pool.mxfp4.values, pool.mxfp4.scales, value, route.ids,
                                                   pool.expert_local, n_experts, pool.local_experts, out_per_expert,
                                                   neuron_len, output, route.ids_dst, route.expert_bounds,
                                                   route.tile_bounds, route.tile_experts);
            continue;
        }
        if (pool.family == MixedMoeFamily::Mxfp4Sq) {
            mxfp4_sq_moe_matmul_cuda(pool.mxfp4_sq.blob, pool.mxfp4_sq.row_q, pool.mxfp4_sq.row_symbol_byte_offsets,
                                     pool.mxfp4_sq.row_auxiliary, value, route.ids, pool.expert_local,
                                     pool.mxfp4_sq.bits, n_experts, pool.local_experts, out_per_expert, neuron_len,
                                     pool.mxfp4_sq.matrix_scale_base, pool.mxfp4_sq.q_sum, pool.mxfp4_sq.sq4_rows,
                                     output);
            continue;
        }
        if (pool.family == MixedMoeFamily::Fp8Sq) {
            fp8_sq_moe_matmul(pool.fp8_sq, value, route.ids, pool.expert_local, n_experts, pool.local_experts,
                              out_per_expert, neuron_len, output);
            continue;
        }
        if (pool.family == MixedMoeFamily::Nvq &&
            !mixed_uses_quantized_activation(pool.family, use_f16_mma, use_kl_mmq)) {
            nvq_moe_grouped_matmul_pool_f16_cuda(
                pool.nvq.indices_packed, pool.nvq.aux_packed, pool.nvq.sub_scale_packed, pool.nvq.neuron_scale,
                pool.nvq.codebook, value, pool.expert_local, n_experts, pool.local_experts, out_per_expert, neuron_len,
                pool.nvq.gs, pool.nvq.sub_bits, pool.nvq.kernel_format, pool.nvq.sign_mode, output, route.ids_dst,
                route.expert_bounds, route.tile_bounds, route.tile_experts);
            continue;
        }
        MixedMoeActivationKey activation_key{input_rows, groups, gs, x.get_device(), transform};
        auto workspace = scratch.activation_workspace(value, input_rows, groups, gs, transform, stable);
        bool input_quantized = input_prequantized || quantized.find(activation_key) != quantized.end();
        bool activation_quantized_after_call = true;
        auto qx = workspace.qx;
        auto xscale = workspace.xscale;
        if (pool.family == MixedMoeFamily::Nint) {
            const int route_tile_m = tokens <= 8 ? 8 : select_nint_prefill_route_tile(route, tokens, routes, n_experts);
            mfe_nint_matmul_ws_cuda(
                pool.nint.q_packed, pool.nint.row_q_bits, pool.nint.row_q_bit_offsets, pool.nint.sub_scale,
                pool.nint.sub_min, pool.nint.neuron_scale, pool.nint.neuron_min, value, route.ids, pool.expert_local,
                n_experts, pool.local_experts, out_per_expert, gs, epilogue_mode, route.map_ready, input_quantized,
                output, qx, xscale, route.ids_dst, route.expert_bounds, nint_route_tile_bounds(route, route_tile_m),
                nint_route_tile_experts(route, route_tile_m), route_tile_m, nint_pool_phase++);
            activation_quantized_after_call = input_quantized || route_tile_m == 8;
        } else if (pool.family == MixedMoeFamily::Nint8Zero) {
            const int routed_rows_per_expert = std::max(1, (tokens * routes + n_experts - 1) / n_experts);
            const bool use_q8_f16_mma = use_f16_mma && (routed_rows_per_expert >= 5 || tokens >= n_experts * 4);
            const bool use_coarse_q8_tiles = use_q8_f16_mma && route.mma_tile_m == 64 && routed_rows_per_expert > 32;
            nint8_zero_moe_grouped_matmul_pool_ws_cuda(
                pool.q8_zero.q_packed, pool.q8_zero.q8_zero_scale, value, route.ids, pool.expert_local, n_experts,
                pool.local_experts, out_per_expert, route.map_ready, input_quantized, use_q8_f16_mma, output, qx,
                xscale, route.counts, route.cursors, route.ids_dst, route.expert_bounds,
                use_coarse_q8_tiles ? route.mma_tile_bounds : route.tile_bounds,
                use_coarse_q8_tiles ? route.mma_tile_experts : route.tile_experts,
                use_coarse_q8_tiles ? route.mma_tile_m : 8);
        } else if (pool.family == MixedMoeFamily::Nvq) {
            bool decode_done = false;
            if (gs == 24 && epilogue_mode == 0 &&
                ((pool.nvq.kernel_format == 1 && pool.nvq.sub_bits == 3) ||
                 (pool.nvq.kernel_format == 8 && pool.nvq.sub_bits == 4))) {
                const auto& w = pool.nvq;
                Nvq1DecodeView view;
                const std::array<::tyloi::DenseTensor, 5> fields = {w.indices_packed, w.aux_packed, w.sub_scale_packed,
                                                                    w.neuron_scale, w.codebook};
                for (int i = 0; i < 5; ++i)
                    if (fields[i].defined())
                        view.pointers[i] = reinterpret_cast<int64_t>(fields[i].data_ptr());
                view.sizes[0] = w.indices_packed.numel();
                view.sizes[1] = w.aux_packed.numel();
                view.sizes[2] = w.sub_scale_packed.numel();
                view.groups = int(w.ng);
                view.vectors = int((neuron_len + 7) / 8);
                view.format = int(w.kernel_format);
                view.local_experts = pool.local_experts;
                decode_done = tyloi::cuda::try_nvq_decode(view, w.decode_records(), w.integer_codebook, value,
                                                          route.ids, pool.expert_local, qx, xscale, output, n_experts,
                                                          out_per_expert, input_quantized);
            }
            if (decode_done)
                activation_quantized_after_call = true;
            else
                nvq_moe_grouped_matmul_pool_ws_cuda(
                    pool.nvq.indices_packed, pool.nvq.aux_packed, pool.nvq.sub_scale_packed, pool.nvq.neuron_scale,
                    pool.nvq.codebook, value, route.ids, pool.expert_local, n_experts, pool.local_experts,
                    out_per_expert, neuron_len, pool.nvq.gs, pool.nvq.sub_bits, pool.nvq.kernel_format,
                    pool.nvq.sign_mode, input_quantized, output, qx, xscale, route.ids_dst, route.expert_bounds,
                    route.tile_bounds, route.tile_experts);
        } else {
            nepq_moe_grouped_matmul_pool_ws_cuda(
                pool.nepq.indices_packed, pool.nepq.aux_packed, pool.nepq.state_packed, pool.nepq.neuron_scale,
                pool.nepq.table_pool, pool.nepq.bank_ids, pool.nepq.grouped_table_pool, value, route.ids,
                pool.expert_local, n_experts, pool.local_experts, out_per_expert, neuron_len, pool.nepq.state_bits,
                pool.nepq.format, input_quantized, output, qx, xscale, route.ids_dst, route.expert_bounds,
                route.tile_bounds, route.tile_experts);
            if (pool.nepq.residual) {
                nepq_sparse_residual_grouped_cuda(pool.nepq.residual_codebook, pool.nepq.residual_first,
                                                  pool.nepq.residual_second, value, route.ids, pool.expert_local,
                                                  out_per_expert, pool.nepq.residual_position_bits,
                                                  pool.nepq.residual_block_vectors, output);
            }
        }
        if (activation_quantized_after_call) {
            quantized.insert(activation_key);
        }
    }
    return output;
}

::tyloi::DenseTensor tyloi::cuda::mixed_glu(const MfeTensor& weight, MoeScratch& scratch, const MoeOptions& options,
                                            KlMmqState& kl_mmq, ::tyloi::DenseTensor x, const MoeRoutePlan& route,
                                            bool gelu) {
    if (weight.nint_only() && kl_mmq.mode == KlMmqMode::Default) {
        return mixed_project(weight, scratch, options, kl_mmq, x, route, false, gelu ? 2 : 1);
    }
    auto gate_up = mixed_project(weight, scratch, options, kl_mmq, x, route);
    return gelu ? moe_geglu_split_cuda(gate_up) : moe_swiglu_split_cuda(gate_up);
}

bool tyloi::cuda::supports_clamp(const MfeTensor& weight) { return !weight.pools.empty(); }

::tyloi::DenseTensor tyloi::cuda::mixed_clamp(const MfeTensor& weight, MoeScratch& scratch, const MoeOptions& options,
                                              KlMmqState& kl_mmq, ::tyloi::DenseTensor gate_up,
                                              const MoeRoutePlan& route, double limit) {
    const auto n_experts = weight.n_experts;
    const auto neuron_len = weight.neuron_len;
    if (!supports_clamp(weight) || !gate_up.is_cuda() || !gate_up.is_contiguous() ||
        gate_up.scalar_type() != ::tyloi::kFloat16 || gate_up.dim() != 3 || gate_up.size(2) != 2 * neuron_len) {
        throw std::runtime_error("mixed MFE clamped SwiGLU input is unsupported");
    }
    const int tokens = static_cast<int>(route.ids.size(0));
    const int routes = static_cast<int>(route.ids.size(1));
    if (route.n_experts != n_experts || gate_up.size(0) != tokens || gate_up.size(1) != routes) {
        throw std::runtime_error("mixed MFE clamped SwiGLU route shape mismatch");
    }
    auto parts = gate_up.split_with_sizes({neuron_len, neuron_len}, -1);
    auto gate = ::tyloi::cuda::clamp_max(parts[0], limit);
    auto up = ::tyloi::cuda::clamp(parts[1], -limit, limit);
    auto activation = (::tyloi::cuda::silu(gate) * up).contiguous();
    return mixed_project(weight, scratch, options, kl_mmq, activation, route);
}
