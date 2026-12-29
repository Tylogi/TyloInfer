#include "mfq_weight_memory.h"
#include "hip/hip_runtime.h"
#include "weight_loader.h"
#include "float_projection.h"
#include "selected_attention.h"
#include "qwen4_exp.h"
#include <limits>
#include <cstdlib>
#include <optional>
#include <fstream>
#include <iterator>
#include "moe.h"
#include "mfq_hip_moe_ops.h"
#include "moe_expert_cache.h"
#include "mfe_expert_store.h"
#include "moe_quant_range_source.h"

std::shared_ptr<tyloi::NintRows> load_nint_row_table(const mfq::ModelSource& source, const std::string& name,
                                                   bool prefer_mapping) {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

MfeWeight load_mfe_gpu(CudaExecutionContext& execution, const mfq::ModelSource& mfq, const std::string& name,
                       bool cacheable, int layer_id, const std::string& projection_role) {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

std::shared_ptr<MixedMoeRuntime> load_mfe_cpu_offloaded(const mfq::ModelSource& mfq, const std::string& name) {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

namespace mfq::cuda::weight_loader {
namespace tb = mfq_tensor_backend;
namespace {
struct LoadedLinear {
    std::shared_ptr<QuantLinear> weight;
    Tensor operator()(CudaExecutionContext& execution, const Tensor& x) const { return weight->forward(execution, x); }
};
} // namespace

Linear linear(CudaExecutionContext& execution, const mfq::ModelSource& file, const std::string& name) {
    auto weight = std::make_shared<QuantLinear>(load_quant_linear(execution, file, name));
    return LoadedLinear{std::move(weight)};
}
std::shared_ptr<const QuantLinear> linear_weight(const Linear& function) {
    const auto* loaded = function.target<LoadedLinear>();
    return loaded ? loaded->weight : nullptr;
}

LinearGroup grouped_linear(CudaExecutionContext& execution, std::vector<Linear>& functions) {
    if (functions.empty() || execution.loading_cpu_layer)
        return {};
    std::vector<int> tq_indices;
    std::vector<std::shared_ptr<const QuantLinear>> tq_weights;
    for (int i = 0; i < int(functions.size()); ++i) {
        auto weight = linear_weight(functions[i]);
        if (weight && weight->is_tq() && !weight->tensor_parallel()) {
            if (!tq_weights.empty() && weight->neuron_len() != tq_weights.front()->neuron_len())
                return {};
            tq_indices.push_back(i);
            tq_weights.push_back(std::move(weight));
        }
    }
    if (tq_weights.size() > 1 && tq_weights.size() <= 4) {
        const bool qsa_batch = tq_weights.size() == 4 && tq_weights[0]->neuron_len() == 2560 &&
                               tq_weights[0]->tq.out == 12288 && tq_weights[1]->tq.out == 512 &&
                               tq_weights[2]->tq.out == 512 && tq_weights[3]->tq.out == 640;
        return [separate = functions, tq_indices = std::move(tq_indices), tq_weights = std::move(tq_weights),
                qsa_batch](CudaExecutionContext& context, const Tensor& input) {
            std::vector<Tensor> outputs(separate.size());
            const bool concurrent = qsa_batch && input.scalar_type() == tb::kFloat32 && input.dim() == 3 &&
                                    input.size(1) == 1 && input.size(0) >= 2 && input.size(0) <= 6;
            if (!tq_q8_enabled() && input.is_cuda() && (input.numel() == input.size(-1) || concurrent)) {
                std::vector<const TqWeight*> weights;
                for (const auto& weight : tq_weights)
                    weights.push_back(&weight->tq);
                auto fused = tq_forward_group(weights, input);
                for (int i = 0; i < int(tq_indices.size()); ++i)
                    outputs[tq_indices[i]] = std::move(fused[i]);
            }
            for (int i = 0; i < int(separate.size()); ++i)
                if (!outputs[i].defined())
                    outputs[i] = separate[i](context, input);
            return outputs;
        };
    }
    return {};
}

ResidualLinear residual_linear(CudaExecutionContext& execution, const mfq::ModelSource& file, const std::string& name) {
    const mfq::cuda::WeightAllocationScope weight_memory;
    auto weight = std::make_shared<QuantLinear>(load_quant_linear(execution, file, name));
    TYLOINFER_RUNTIME_CHECK(weight->is_dense() || weight->is_nint() || weight->is_tq(),
                            "floating residual projection requires dense, NINT or TQ weights: ", name);
    if (weight->is_tq()) {
        Linear forward = [weight](CudaExecutionContext& execution, const Tensor& input) {
            return weight->forward(execution, input.scalar_type() == tb::kFloat16 ? input : input.to(tb::kFloat32));
        };
        GatedResidualMixProjection mixed = [weight](CudaExecutionContext&, const Tensor& input,
                                                    const Tensor& normalized, int64_t streams) {
            return tq_gr_mix(weight->tq, input, normalized, streams);
        };
        GatedResidualActivationProjection activated = [weight](CudaExecutionContext&, const Tensor& input,
                                                               int64_t streams, bool injection) {
            return tq_gr_activation(weight->tq, input, streams, injection);
        };
        return {std::move(forward), std::move(mixed), std::move(activated), std::move(weight)};
    }
    if (weight->is_dense()) {
        auto right = weight->dense.transpose(-1, -2);
        auto promoted = execution.config.gr_prepared_dense_projection ? right.to(tb::kFloat32) : Tensor{};
        const bool prepare_injection = execution.config.gr_two_stage_dense_injection &&
                                       weight->dense.scalar_type() == tb::kBFloat16 && weight->dense.is_contiguous() &&
                                       weight->dense.dim() == 2 && weight->dense.size(0) > 0 &&
                                       weight->dense.size(0) <= 4;
        auto prepared_right = prepare_injection ? (promoted.defined() ? promoted : right.to(tb::kFloat32)) : Tensor{};
        Linear forward = [right = std::move(right), promoted = std::move(promoted)](CudaExecutionContext& execution,
                                                                                    const Tensor& input) {
            const auto dtype = input.scalar_type() == right.scalar_type() ? input.scalar_type() : tb::kFloat32;
            if (execution.config.gr_prepared_dense_projection && promoted.defined() && dtype == tb::kFloat32)
                return tb::matmul(input.to(tb::kFloat32), promoted);
            return mfq_selected_attention::promoted_matmul(input, right);
        };
        GatedResidualActivationProjection activated;
        if (prepare_injection)
            activated = [weight, forward](CudaExecutionContext& execution, const Tensor& input, int64_t streams,
                                          bool injection) {
                if (injection && input.is_cuda() && input.is_contiguous() && input.scalar_type() == tb::kFloat32 &&
                    input.size(-1) == weight->dense.size(1) && input.numel() / input.size(-1) <= 65535)
                    return dense_gr_injection_cuda(weight->dense, input, streams);
                auto value = forward(execution, input);
                return injection ? mfq_qwen4_exp::gated_residual_injection(value, streams)
                                 : mfq_qwen4_exp::gated_residual_bottleneck(value, streams);
            };
        return {std::move(forward), {}, std::move(activated), std::move(weight), std::move(prepared_right)};
    }
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

Tensor dense(CudaExecutionContext& execution, const mfq::ModelSource& file, const std::string& name) {
    const mfq::cuda::WeightAllocationScope weight_memory;
    const auto& dtype = require_tensor(file, name).dtype;
    const bool dense_storage = dtype == "F32" || dtype == "F16" || dtype == "BF16";
    const bool quantized_storage = mfq::mfq_compat_enabled && (dtype == "NINT" || dtype == "NINT8-0" || dtype == "MFE");
    TYLOINFER_RUNTIME_CHECK(dense_storage || quantized_storage, "expected a dense parameter: ", name);
    auto value = load_dense_gpu(execution, file, name);
    if (!dense_storage)
        return value;
    return value.to(dtype == "F16" ? tb::kFloat16 : dtype == "BF16" ? tb::kBFloat16 : tb::kFloat32);
}

Routed routed(CudaExecutionContext& execution, const mfq::ModelSource& file, const std::string& name, int layer,
              int64_t experts, int64_t output, int64_t input, const std::string& role) {
    const auto& dtype = require_tensor(file, name).dtype;
    if (dtype == "TQ") {
        auto weight = load_tq_routed_weight(file, name, active_weight_load_device(execution), &execution);
        TYLOINFER_RUNTIME_CHECK(weight->experts == experts && weight->out == output && weight->input == input,
                                "TQ routed dimensions differ: ", name);
        Routed result = [weight](CudaExecutionContext&, const Tensor& x, const Tensor& ids) {
            return weight->forward(x, ids);
        };
        result.tq_projections.push_back(std::move(weight));
        return result;
    }
    if (dtype == "F32" || dtype == "F16" || dtype == "BF16") {
        TYLOINFER_RUNTIME_CHECK(!moe_parallel_config(execution).enabled(),
                                "expert parallelism requires packed routed tensors: ", name);
        auto w = dense(execution, file, name);
        TYLOINFER_RUNTIME_CHECK(w.sizes().vec() == std::vector<int64_t>({experts, output, input}),
                                "dense expert tensor shape mismatch: ", name);
        return [w, output, input](CudaExecutionContext&, const Tensor& x, const Tensor& ids) {
            return moe_dense_matmul_hip(w, x, ids);
        };
    }
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

Routed routed_gate_up(CudaExecutionContext& execution, const mfq::ModelSource& file, const std::string& mlp_prefix,
                      int layer, int64_t experts, int64_t width, int64_t input, const std::string& role) {
    const auto base = mlp_prefix + ".experts";
    const auto gate_name = base + ".gate.weight", up_name = base + ".up.weight";
    const bool has_gate = has_tensor(file, gate_name), has_up = has_tensor(file, up_name);
    TYLOINFER_RUNTIME_CHECK(has_gate == has_up, "incomplete routed Gate/Up pair under ", base);
    if (!has_gate)
        return routed(execution, file, base + ".gate_up.weight", layer, experts, 2 * width, input, role);
    auto gate = routed(execution, file, gate_name, layer, experts, width, input, role);
    auto up = routed(execution, file, up_name, layer, experts, width, input, role);
    auto projections = gate.projections;
    projections.insert(projections.end(), up.projections.begin(), up.projections.end());
    auto tq_projections = gate.tq_projections;
    tq_projections.insert(tq_projections.end(), up.tq_projections.begin(), up.tq_projections.end());
    Routed result = [gate = std::move(gate), up = std::move(up)](CudaExecutionContext& execution, const Tensor& x,
                                                                 const Tensor& ids) {
        return tb::cat({gate(execution, x, ids), up(execution, x, ids)}, -1);
    };
    result.projections = std::move(projections);
    result.tq_projections = std::move(tq_projections);
    return result;
}

void validate_load_options(const CudaExecutionContext& execution) {
    if (execution.tensor_parallel.enabled() || execution.layer_placement.enabled() || execution.n_gpu_layers >= 0) {
        throw std::runtime_error("native attention adapter supports expert parallelism, but "
                                 "tensor/layer parallelism and offload require a different placement path");
    }
}

} // namespace mfq::cuda::weight_loader

mfq_tensor_backend::Tensor load_dense_cpu(const CudaExecutionContext& execution, const mfq::ModelSource& source,
                                          const std::string& name) {
    namespace tb = mfq_tensor_backend;
    const auto& record = require_tensor(source, name);
    tb::ScalarType dtype;
    size_t item_size;
    if (record.dtype == "BF16") {
        dtype = tb::kBFloat16;
        item_size = 2;
    } else if (record.dtype == "F16") {
        dtype = tb::kFloat16;
        item_size = 2;
    } else if (record.dtype == "F32") {
        dtype = tb::kFloat32;
        item_size = 4;
    } else if (record.dtype == "I64") {
        dtype = tb::kInt64;
        item_size = 8;
    } else if (record.dtype == "I32") {
        dtype = tb::kInt32;
        item_size = 4;
    } else
        throw std::runtime_error("unsupported dense dtype: " + record.dtype + " tensor " + name);

    auto blob = read_tensor(source, name);
    if (execution.drop_file_cache)
        source.drop_file_cache();
    TYLOINFER_RUNTIME_CHECK(blob.size() >= sizeof(uint32_t), "truncated dense tensor header: ", name);
    size_t offset = 0;
    const auto rank = read_u32_from(blob, offset);
    TYLOINFER_RUNTIME_CHECK(rank <= (blob.size() - offset) / sizeof(int64_t), "truncated dense tensor shape: ", name);
    std::vector<int64_t> shape(rank);
    int64_t numel = 1;
    for (auto& extent : shape) {
        extent = read_i64_from(blob, offset);
        TYLOINFER_RUNTIME_CHECK(extent >= 0 && (extent == 0 || numel <= std::numeric_limits<int64_t>::max() / extent),
                                "invalid dense tensor shape: ", name);
        numel *= extent;
    }
    TYLOINFER_RUNTIME_CHECK(!record.shape || *record.shape == shape, "dense tensor metadata shape mismatch: ", name);
    const auto payload = blob.size() - offset;
    TYLOINFER_RUNTIME_CHECK(payload % item_size == 0 && uint64_t(numel) == payload / item_size,
                            "dense tensor payload size mismatch: ", name);
    return tb::from_blob(blob.data() + offset, shape, tb::TensorOptions().dtype(dtype)).clone();
}

mfq_tensor_backend::Tensor load_dense_native_gpu(CudaExecutionContext& execution, const mfq::ModelSource& source,
                                                 const std::string& name) {
    const mfq::cuda::WeightAllocationScope weight_memory;
    MfqCudaGuard guard(active_weight_load_device(execution));
    return load_dense_cpu(execution, source, name).to(mfq_tensor_backend::kCUDA).contiguous();
}

namespace mfq::cuda {

std::string load_model_config_json(const mfq::ModelSource& source, const std::string& external_path) {
    if (external_path.empty())
        return source.model_config_json();
    std::ifstream input(external_path, std::ios::binary);
    if (!input)
        throw std::runtime_error("cannot open config: " + external_path);
    return {std::istreambuf_iterator<char>(input), {}};
}

void validate_model_source(const mfq::ModelSource& source) {
    if (source.find_tensor("model.token_embedding.weight") == nullptr) {
        throw std::runtime_error("canonical text tensor inventory has no token embedding");
    }
    for (const auto& component : source.resolved_model_graph().components) {
        if (component.tensor_root != "runtime" && !has_tensor_prefix(source, component.tensor_root)) {
            throw std::runtime_error("model graph declares " + component.kind +
                                     " but its canonical tensor inventory is missing");
        }
    }
}

} // namespace mfq::cuda
