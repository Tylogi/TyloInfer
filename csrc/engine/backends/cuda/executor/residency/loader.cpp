#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/residency/prepare/load.h"
#include "engine/backends/cuda/executor/residency/prepare/expert_store.h"
#include "engine/backends/cuda/executor/residency/prepare/quant.h"
#include "engine/backends/cuda/executor/residency/resources.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/weights/loader.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/weight_upload.h"
#include "engine/backends/cuda/ops/projection/quant.h"
#include "engine/backends/cuda/ops/projection/quant_linear.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/error.h"
#include "engine/memory/host.h"
#include "engine/tensor/encoding/fp8/tensor.h"
#include "engine/tensor/encoding/ggml/quant.h"
#include "engine/tensor/encoding/ggml/tensor.h"
#include "engine/tensor/encoding/readers/mfe_quant_expert_store.h"
#include "engine/tensor/encoding/sq/fp8_blob.h"
#include "engine/weights/layout/placement.h"
#include "engine/weights/memory.h"
#include "engine/weights/source/source.h"
#include "engine/weights/tables/rows.h"
#include "engine/weights/tables/tq.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>

namespace tyloi::cuda {
inline std::atomic<std::uint64_t> mapped_embedding_host_bytes{0};
}
namespace {
// Storage strategy adapted from Strata's NativeEmbed::load/gather_dev
// in src/core/native_head.cpp, MIT license in
// NOTICE. Preserve MFQ's native floating dtype
// and gather kernel; only the read-only embedding table changes placement.
tyloi::tensor::Tensor map_dense_embedding(const tyloi::tensor::DenseTensor& cpu, int device,
                                          bool device_read_control = false) {
    if (!(cpu.dim() == 2 &&
          (cpu.scalar_type() == tyloi::tensor::kFloat16 || cpu.scalar_type() == tyloi::tensor::kBFloat16 ||
           cpu.scalar_type() == tyloi::tensor::kFloat32)))
        throw std::runtime_error("mapped embedding requires a rank-2 floating table");
    return std::make_shared<tyloi::tensor::DenseTensor>(
        tyloi::weights::Loader::map_embedding_storage(cpu, device, device_read_control));
}
} // namespace

void tyloi::weights::Loader::drain() const { cuda::Executor::current().drain(); }

tyloi::weights::Loader tyloi::weights::Loader::for_streamed_layers(std::string_view prefix,
                                                                   bool spare_memory_only) const {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    std::size_t retained = 0, temporary = 0;
    for (const auto& tensor : source.tensors()) {
        if (!tensor.name.starts_with(prefix))
            continue;
        if (tensor.nbytes > limit - retained)
            throw std::overflow_error("streamed layer weight size overflow");
        const auto bytes = static_cast<std::size_t>(tensor.nbytes);
        retained += bytes;
        temporary = std::max(temporary, bytes);
    }
    const auto working_set = retained + std::min(temporary, limit - retained);
    auto result = for_layer(tyloi::tensor::Device(tyloi::tensor::kCPU));
    if (spare_memory_only || working_set > memory::sample_host_memory().headroom()) {
        result.layer_files_ = std::make_shared<LayerFileRanges>();
        // Every layer is read on each pass, so cached file pages also benefit from physical headroom.
        if (!spare_memory_only)
            memory::reclaim_host_duplicates(working_set);
    }
    return result;
}

static int cuda_device(const tyloi::weights::Loader::Placement& placement) {
    return placement.target.is_cuda() ? placement.target.index : mfq_current_cuda_device();
}

static tyloi::encoding::ChannelFp8Tensor channel_fp8_to_device(tyloi::encoding::ChannelFp8Tensor value,
                                                               tyloi::tensor::Device target) {
    if (target.is_cpu())
        return value;
    if (!target.is_cuda())
        throw std::invalid_argument("channel FP8 weights require CPU or CUDA");
    MfqCudaGuard guard(target.index);
    value.values = value.values.to(target).contiguous();
    value.scales = value.scales.to(target).contiguous();
    return value;
}

static std::vector<std::uint8_t> read_weight(bool drop_file_cache, const tyloi::weights::Source& source,
                                             std::string_view name) {
    auto result = tyloi::weights::read_tensor(source, name);
    if (drop_file_cache)
        source.drop_file_cache();
    return result;
}

tyloi::tensor::Tensor tyloi::weights::Loader::tensor(const std::string& name) const {
    const auto& mfq = source;
    const tyloi::weights::AllocationScope weight_memory;
    const bool cpu_layer = placement.target.is_cpu();
    MfqCudaGuard guard(cuda_device(placement));
    const auto* record = mfq.find_tensor(name);
    if (record ? record->dtype == "TQ" : tyloi::weights::is_tq_table(mfq, name)) {
        // This entry is for parameters explicitly consumed as dense tensors
        // (norm/function tables), not ordinary quantized projections.
        const auto weight = load_tq_weight(mfq, name, cuda_device(placement));
        auto ids = ::tyloi::cuda::arange(
            weight.size(0), tyloi::tensor::TensorOptions().device(weight.device()).dtype(tyloi::tensor::kInt64));
        auto value = tyloi::cuda::tq::embedding(weight, ids).to(tyloi::tensor::kFloat32).contiguous();
        return std::make_shared<tyloi::tensor::DenseTensor>(cpu_layer ? value.cpu().contiguous() : value);
    }
    const auto& rec = tyloi::weights::require_tensor(mfq, name);
    auto value = host_value(name);
    if (rec.dtype == "BF16" || rec.dtype == "F16")
        value = value.to(tyloi::tensor::kFloat32);
    return std::make_shared<tyloi::tensor::DenseTensor>(
        cpu_layer ? value : value.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, cuda_device(placement))).contiguous());
}

static tyloi::weights::TensorParallelAxis infer_tensor_parallel_axis(const std::string& name) {
    const auto ends_with = [&name](std::string_view suffix) {
        return name.size() >= suffix.size() && std::string_view(name).substr(name.size() - suffix.size()) == suffix;
    };
    if (name == "model.token_embedding.weight" || ends_with(".token_embedding.weight") ||
        ends_with(".text_embedding.weight") ||
        (name.find(".code_embedding.") != std::string::npos && ends_with(".weight"))) {
        return tyloi::weights::TensorParallelAxis::Mirrored;
    }
    if (name == "model.output.weight" || name.find(".code_output.") != std::string::npos) {
        return tyloi::weights::TensorParallelAxis::Output;
    }
    if (ends_with(".mlp.down.weight") || ends_with(".mlp.shared_expert.down.weight") ||
        ends_with(".attention.output.weight") || ends_with(".linear_attention.output.weight") ||
        ends_with(".attention.output_a.weight") || ends_with(".attention.output_b.weight") ||
        ends_with(".projector.output.weight")) {
        return tyloi::weights::TensorParallelAxis::Input;
    }
    return tyloi::weights::TensorParallelAxis::Output;
}

tyloi::tensor::Tensor tyloi::weights::Loader::rows(const std::string& name) const {
    if (tyloi::weights::is_tq_table(source, name))
        return std::make_shared<Rows>(tyloi::weights::tq_table(source, name));
    const auto& dtype = tyloi::weights::require_tensor(source, name).dtype;
    if (tyloi::encoding::ggml::is_quantized(dtype))
        return load_gguf_rows(source, name);
    if (dtype == "BF16" || dtype == "F16" || dtype == "F32") {
        return load_dense_rows(source, name);
    }
    return weight(name);
}

tyloi::tensor::Tensor
tyloi::weights::Loader::weight(const std::string& name, std::optional<tyloi::weights::TensorParallelAxis> axis_override,
                               const std::vector<tyloi::weights::TensorParallelSlice>* slices_override) const {
    const auto& mfq = source;
    const tyloi::weights::AllocationScope weight_memory;
    const bool cpu_layer = placement.target.is_cpu();
    const bool logical_tq = !mfq.find_tensor(name) && tyloi::weights::is_tq_table(mfq, name);
    const std::string dtype = logical_tq ? "TQ" : tyloi::weights::require_tensor(mfq, name).dtype;
    tyloi::tensor::Tensor weight;
    std::vector<tyloi::weights::ShardedTensor::Shard> shards;
    int64_t logical_out = 0, logical_neuron_len = 0;
    const tyloi::weights::TensorParallelAxis axis = axis_override.value_or(infer_tensor_parallel_axis(name));
    if (slices_override != nullptr && axis != tyloi::weights::TensorParallelAxis::Output) {
        throw std::runtime_error("explicit tensor-parallel slices require an output-axis weight");
    }
    auto select_slices = [&](int64_t extent, int64_t preferred) {
        if (slices_override == nullptr) {
            return tyloi::weights::plan_slices(extent, preferred, placement.tensor);
        }
        auto slices = *slices_override;
        tyloi::weights::validate_tensor_parallel_slices(slices, extent, 1);
        if (slices.size() != placement.tensor.devices.size()) {
            throw std::runtime_error("explicit tensor-parallel slice count mismatch");
        }
        for (size_t index = 0; index < slices.size(); ++index) {
            if (slices[index].device != placement.tensor.devices[index]) {
                throw std::runtime_error("explicit tensor-parallel device order mismatch");
            }
        }
        return slices;
    };
    if (dtype == "TQ") {
        const auto shape = tyloi::weights::tq_projection_shape(mfq, name);
        logical_out = shape[0];
        logical_neuron_len = shape[1];
        if (placement.tensor.enabled() && axis != tyloi::weights::TensorParallelAxis::Mirrored) {
            const auto table = logical_tq ? tyloi::weights::tq_table(mfq, name) : nullptr;
            const auto blob =
                logical_tq ? table->slice_rows(0, table->rows()) : read_weight(placement.drop_cache, mfq, name);
            if (logical_tq && placement.drop_cache)
                mfq.drop_file_cache();
            const tyloi::encoding::TqRows rows(blob.size(),
                                               [&](std::uint64_t offset, std::byte* target, std::size_t bytes) {
                                                   if (offset > blob.size() || bytes > blob.size() - offset)
                                                       throw std::out_of_range("TQ shard read");
                                                   std::memcpy(target, blob.data() + offset, bytes);
                                               });
            const auto extent = axis == tyloi::weights::TensorParallelAxis::Output ? shape[0] : (shape[1] + 255) / 256;
            for (const auto& slice :
                 select_slices(extent, axis == tyloi::weights::TensorParallelAxis::Output ? 128 : 1)) {
                tyloi::weights::ShardedTensor::Shard shard;
                shard.device = slice.device;
                shard.output_begin = axis == tyloi::weights::TensorParallelAxis::Output ? slice.begin : 0;
                shard.output_end = axis == tyloi::weights::TensorParallelAxis::Output ? slice.end : shape[0];
                shard.input_begin = axis == tyloi::weights::TensorParallelAxis::Input ? slice.begin * 256 : 0;
                shard.input_end =
                    axis == tyloi::weights::TensorParallelAxis::Input ? std::min(slice.end * 256, shape[1]) : shape[1];
                const auto image = axis == tyloi::weights::TensorParallelAxis::Output
                                       ? rows.slice_rows(slice.begin, slice.end)
                                       : rows.slice_columns(slice.begin * 256, slice.end * 256);
                shard.weight = std::make_shared<tyloi::encoding::TqTensor>(
                    to_device_tq(image, shard.input_end - shard.input_begin, slice.device));
                shards.push_back(std::move(shard));
            }
        } else
            weight = std::make_shared<tyloi::encoding::TqTensor>(
                load_tq_weight(mfq, name, cuda_device(placement), !cpu_layer));
    } else if (dtype == tyloi::encoding::fp8sq::kNativeBlock128Dtype) {
        const auto payload = read_weight(placement.drop_cache, mfq, name);
        const auto layout = tyloi::encoding::fp8sq::parse(dtype, payload.data(), payload.size());
        logical_out = layout.outputs;
        logical_neuron_len = layout.width;
        if (!cpu_layer && placement.tensor.enabled() && axis != tyloi::weights::TensorParallelAxis::Mirrored) {
            const bool output_axis = axis == tyloi::weights::TensorParallelAxis::Output;
            const auto alignment = output_axis ? layout.block_rows : layout.block_columns;
            for (const auto& slice : select_slices(output_axis ? layout.outputs : layout.width, alignment)) {
                tyloi::weights::ShardedTensor::Shard shard;
                shard.device = slice.device;
                shard.output_begin = output_axis ? slice.begin : 0;
                shard.output_end = output_axis ? slice.end : layout.outputs;
                shard.input_begin = output_axis ? 0 : slice.begin;
                shard.input_end = output_axis ? layout.width : slice.end;
                shard.weight = std::make_shared<tyloi::encoding::Fp8SqTensor>(to_device_block_fp8(
                    dtype,
                    tyloi::encoding::fp8sq::slice(dtype, payload, shard.output_begin, shard.output_end,
                                                  shard.input_begin, shard.input_end),
                    true, slice.device));
                shards.push_back(std::move(shard));
            }
        } else {
            weight = std::make_shared<tyloi::encoding::Fp8SqTensor>(
                to_device_block_fp8(dtype, payload, !cpu_layer, cpu_layer ? -1 : cuda_device(placement)));
        }
    } else if (dtype == "MXFP4") {
        const auto cpu = tyloi::encoding::mxfp4::unpack(read_weight(placement.drop_cache, mfq, name));
        logical_out = cpu.out;
        logical_neuron_len = cpu.neuron_len;
        if (placement.tensor.enabled() && axis != tyloi::weights::TensorParallelAxis::Mirrored) {
            const int64_t extent = axis == tyloi::weights::TensorParallelAxis::Output ? cpu.out : cpu.neuron_len;
            const int64_t preferred = axis == tyloi::weights::TensorParallelAxis::Output ? 128 : 32;
            for (const auto& slice : select_slices(extent, preferred)) {
                auto shard_cpu = slice_mxfp4_cpu(cpu, axis, slice.begin, slice.end);
                tyloi::weights::ShardedTensor::Shard shard;
                shard.device = slice.device;
                shard.output_begin = axis == tyloi::weights::TensorParallelAxis::Output ? slice.begin : 0;
                shard.output_end = axis == tyloi::weights::TensorParallelAxis::Output ? slice.end : cpu.out;
                shard.input_begin = axis == tyloi::weights::TensorParallelAxis::Input ? slice.begin : 0;
                shard.input_end = axis == tyloi::weights::TensorParallelAxis::Input ? slice.end : cpu.neuron_len;
                shard.weight =
                    std::make_shared<tyloi::encoding::Mxfp4Tensor>(to_device_mxfp4(shard_cpu, true, slice.device));
                shards.push_back(std::move(shard));
            }
        } else {
            weight = std::make_shared<tyloi::encoding::Mxfp4Tensor>(
                to_device_mxfp4(cpu, !cpu_layer, cpu_layer ? -1 : cuda_device(placement)));
        }
    } else if (dtype == "MXFP8") {
        const auto cpu = tyloi::encoding::mxfp8::unpack(read_weight(placement.drop_cache, mfq, name));
        logical_out = cpu.out;
        logical_neuron_len = cpu.neuron_len;
        if (placement.tensor.enabled() && axis != tyloi::weights::TensorParallelAxis::Mirrored) {
            const int64_t extent = axis == tyloi::weights::TensorParallelAxis::Output ? cpu.out : cpu.neuron_len;
            for (const auto& slice : select_slices(extent, 128)) {
                auto shard_cpu = slice_mxfp8_cpu(cpu, axis, slice.begin, slice.end);
                tyloi::weights::ShardedTensor::Shard shard;
                shard.device = slice.device;
                shard.output_begin = axis == tyloi::weights::TensorParallelAxis::Output ? slice.begin : 0;
                shard.output_end = axis == tyloi::weights::TensorParallelAxis::Output ? slice.end : cpu.out;
                shard.input_begin = axis == tyloi::weights::TensorParallelAxis::Input ? slice.begin : 0;
                shard.input_end = axis == tyloi::weights::TensorParallelAxis::Input ? slice.end : cpu.neuron_len;
                shard.weight =
                    std::make_shared<tyloi::encoding::Mxfp8Tensor>(to_device_mxfp8(shard_cpu, true, slice.device));
                shards.push_back(std::move(shard));
            }
        } else if (cpu_layer) {
            weight = std::make_shared<tyloi::encoding::Mxfp8Tensor>(to_device_mxfp8(cpu, false));
        } else {
            weight = std::make_shared<tyloi::encoding::Mxfp8Tensor>(to_device_mxfp8(cpu, true, cuda_device(placement)));
        }
    } else if (dtype == "FP8-E4M3-CHANNEL") {
        const bool may_shard =
            !cpu_layer && placement.tensor.enabled() && axis != tyloi::weights::TensorParallelAxis::Mirrored;
        const auto load_target = may_shard ? tyloi::tensor::Device(tyloi::tensor::kCPU) : placement.target;
        const auto& record = tyloi::weights::require_tensor(mfq, name);
        auto value = [&] {
            if (layer_files_ && placement.target.is_cpu()) {
                if (const auto range = channel_fp8_file_values(mfq, record)) {
                    try {
                        auto mapped = load_mapped_channel_fp8(mfq, record, *range);
                        layer_files_->emplace(mapped.values.data_ptr(), *range);
                        return mapped;
                    } catch (const std::system_error&) {
                        const auto cap = std::numeric_limits<std::size_t>::max() / 2;
                        memory::reclaim_host_duplicates(
                            static_cast<std::size_t>(std::min<std::uint64_t>(record.nbytes, cap)) * 2);
                    }
                }
            }
            return load_channel_fp8(read_weight(placement.drop_cache, mfq, name), load_target);
        }();
        logical_out = value.out;
        logical_neuron_len = value.neuron_len;
        if (record.shape && *record.shape != std::vector<int64_t>{value.out, value.neuron_len}) {
            throw std::runtime_error("channel FP8 tensor metadata shape mismatch: " + name);
        }
        if (may_shard && (!value.dynamic_activations || axis == tyloi::weights::TensorParallelAxis::Output)) {
            const bool output_axis = axis == tyloi::weights::TensorParallelAxis::Output;
            const int64_t extent = output_axis ? value.out : value.neuron_len;
            for (const auto& slice : select_slices(extent, 1)) {
                tyloi::encoding::ChannelFp8Tensor part = value;
                part.values =
                    value.values.narrow(output_axis ? 0 : 1, slice.begin, slice.end - slice.begin).contiguous();
                if (output_axis) {
                    part.scales = value.scales.narrow(0, slice.begin, slice.end - slice.begin).contiguous();
                    part.out = slice.end - slice.begin;
                } else {
                    part.neuron_len = slice.end - slice.begin;
                }
                tyloi::weights::ShardedTensor::Shard shard;
                shard.device = slice.device;
                shard.output_begin = output_axis ? slice.begin : 0;
                shard.output_end = output_axis ? slice.end : value.out;
                shard.input_begin = output_axis ? 0 : slice.begin;
                shard.input_end = output_axis ? value.neuron_len : slice.end;
                shard.weight = std::make_shared<tyloi::encoding::ChannelFp8Tensor>(
                    channel_fp8_to_device(std::move(part), tyloi::tensor::Device(tyloi::tensor::kCUDA, slice.device)));
                shards.push_back(std::move(shard));
            }
        } else {
            weight = std::make_shared<tyloi::encoding::ChannelFp8Tensor>(
                channel_fp8_to_device(std::move(value), placement.target));
        }
    } else if (tyloi::encoding::ggml::is_quantized(dtype)) {
        const auto* record = mfq.find_tensor(name);
        if (!(record != nullptr && record->shape.has_value() && record->shape->size() == 2))
            throw std::runtime_error(std::string("GGUF projection requires a rank-2 tensor: ") + name);
        const auto shape = *record->shape;
        const auto type = tyloi::encoding::ggml::quant_type(dtype);
        const auto block = ggml_blck_size(type);
        if (!(shape[0] > 0 && shape[1] > 0 && block > 0 && shape[1] % block == 0))
            throw std::runtime_error(std::string("GGUF projection width is not block aligned: ") + name);
        logical_out = shape[0];
        logical_neuron_len = shape[1];
        const bool may_shard =
            !cpu_layer && placement.tensor.enabled() && axis != tyloi::weights::TensorParallelAxis::Mirrored;
        if (!may_shard) {
            weight = std::make_shared<tyloi::encoding::GgmlQuantizedTensor>(
                tyloi::weights::load_gguf(mfq, name, placement.target, 0, -1, 0, -1, layer_files_.get()));
        } else {
            const bool output_axis = axis == tyloi::weights::TensorParallelAxis::Output;
            const int64_t extent = output_axis ? shape[0] : shape[1] / block;
            int64_t preferred = output_axis ? 128 : 1;
            if (!output_axis) {
                const auto transform = tyloi::weights::hadamard(mfq, name);
                const auto basis = transform ? transform->block_size : 1;
                preferred = basis / std::gcd<int64_t>(basis, block);
            }
            for (const auto& slice : select_slices(extent, preferred)) {
                const int64_t row_begin = output_axis ? slice.begin : 0;
                const int64_t row_end = output_axis ? slice.end : shape[0];
                const int64_t column_begin = output_axis ? 0 : slice.begin * block;
                const int64_t column_end = output_axis ? shape[1] : slice.end * block;
                auto part =
                    tyloi::weights::load_gguf(mfq, name, tyloi::tensor::Device(tyloi::tensor::kCUDA, slice.device),
                                              row_begin, row_end, column_begin, column_end);
                tyloi::weights::ShardedTensor::Shard shard;
                shard.device = slice.device;
                shard.output_begin = output_axis ? row_begin : 0;
                shard.output_end = output_axis ? row_end : shape[0];
                shard.input_begin = output_axis ? 0 : column_begin;
                shard.input_end = output_axis ? shape[1] : column_end;
                shard.weight = std::make_shared<tyloi::encoding::GgmlQuantizedTensor>(std::move(part));
                shards.push_back(std::move(shard));
            }
        }
        if (placement.drop_cache)
            mfq.drop_file_cache();
    } else if (dtype == "BF16" || dtype == "F16" || dtype == "F32") {
        auto cpu = host_value(name);
        if (!(cpu.dim() == 2))
            throw std::runtime_error(std::string("dense linear tensor must be rank 2: ") + name);
        logical_out = cpu.size(0);
        logical_neuron_len = cpu.size(1);
        // Keep native floating-point linears whole on the primary TP rank.
        // Splitting these matrices changes the cuBLAS GEMM geometry and causes
        // materially larger drift than the weight formats under test. They
        // are a small fraction of the model; routed experts and quantized
        // weights remain sharded.
        const bool shard_native_float = options.shard_dense;
        if (shard_native_float && placement.tensor.enabled() && axis != tyloi::weights::TensorParallelAxis::Mirrored) {
            const int64_t extent = axis == tyloi::weights::TensorParallelAxis::Output ? cpu.size(0) : cpu.size(1);
            for (const auto& slice : select_slices(extent, 128)) {
                tyloi::weights::ShardedTensor::Shard shard;
                shard.device = slice.device;
                shard.output_begin = axis == tyloi::weights::TensorParallelAxis::Output ? slice.begin : 0;
                shard.output_end = axis == tyloi::weights::TensorParallelAxis::Output ? slice.end : cpu.size(0);
                shard.input_begin = axis == tyloi::weights::TensorParallelAxis::Input ? slice.begin : 0;
                shard.input_end = axis == tyloi::weights::TensorParallelAxis::Input ? slice.end : cpu.size(1);
                const int64_t dimension = axis == tyloi::weights::TensorParallelAxis::Output ? 0 : 1;
                MfqCudaGuard guard(slice.device);
                shard.weight = std::make_shared<tyloi::tensor::DenseTensor>(
                    cpu.narrow(dimension, slice.begin, slice.end - slice.begin)
                        .to(tyloi::tensor::Device(tyloi::tensor::kCUDA, slice.device))
                        .contiguous());
                shards.push_back(std::move(shard));
            }
        } else if (cpu_layer) {
            weight = std::make_shared<tyloi::tensor::DenseTensor>(cpu.contiguous());
        } else {
            MfqCudaGuard guard(cuda_device(placement));
            weight = std::make_shared<tyloi::tensor::DenseTensor>(
                cpu.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, cuda_device(placement))).contiguous());
        }
    } else {
        throw std::runtime_error("unsupported linear tensor format: " + name + " dtype=" + dtype);
    }
    if (shards.empty())
        return weight;
    const auto shard_dtype = shards.front().weight.scalar_type();
    return std::make_shared<tyloi::weights::ShardedTensor>(logical_out, logical_neuron_len, shard_dtype, axis,
                                                           std::move(shards));
}

static std::vector<tyloi::weights::TensorParallelSlice>
tensor_parallel_output_slices_for_input(const tyloi::tensor::Tensor& input_parallel) {
    const auto* sharded = input_parallel.representation<tyloi::weights::ShardedTensor>();
    if (!sharded || sharded->axis != tyloi::weights::TensorParallelAxis::Input) {
        return {};
    }
    std::vector<tyloi::weights::TensorParallelSlice> result;
    result.reserve(sharded->shards.size());
    for (const auto& shard : sharded->shards) {
        result.push_back({
            shard.device,
            shard.input_begin,
            shard.input_end,
        });
    }
    tyloi::weights::validate_tensor_parallel_slices(result, input_parallel.size(1), 1);
    return result;
}

namespace tyloi::weights {
std::vector<tensor::Tensor> Loader::group(const std::vector<std::string>& names, size_t prefix,
                                          const std::vector<tyloi::weights::TensorParallelSlice>* slices, bool) const {
    std::vector<tensor::Tensor> layers;
    layers.reserve(names.size());
    for (const auto& name : names)
        layers.push_back(weight(
            name,
            slices ? std::optional<tyloi::weights::TensorParallelAxis>(tyloi::weights::TensorParallelAxis::Output)
                   : std::nullopt,
            slices));
    if (prefix > layers.size())
        throw std::runtime_error("invalid required quantized-group prefix length");
    if (layers.empty())
        throw std::runtime_error("empty quantized linear group");
    std::vector<::tyloi::encoding::TqTensor> tq_weights;
    for (const auto& layer : layers) {
        const auto* tq = layer.representation<::tyloi::encoding::TqTensor>();
        if (!tq || !tq->is_cuda()) {
            tq_weights.clear();
            break;
        }
        tq_weights.push_back(*tq);
    }
    if (!tq_weights.empty())
        tyloi::cuda::tq::validate_group(tq_weights);
    return layers;
}
std::vector<tensor::Tensor> Loader::gate_up(const std::vector<std::string>& names, const tensor::Tensor& down,
                                            size_t prefix, bool preserve_boundaries) const {
    auto slices = tensor_parallel_output_slices_for_input(down);
    return group(names, std::min(prefix, names.size()), slices.empty() ? nullptr : &slices, preserve_boundaries);
}
namespace {
std::optional<tensor::ScalarType> floating_expert_type(std::string_view dtype) {
    if (dtype == "BF16")
        return tensor::kBFloat16;
    if (dtype == "F16")
        return tensor::kFloat16;
    if (dtype == "F32")
        return tensor::kFloat32;
    return std::nullopt;
}

tyloi::weights::Source::TensorReader floating_expert_reader(const Loader& loader, const TensorMetadata& record) {
    if (!loader.placement.target.is_cuda())
        return {};
    if (loader.placement.experts.enabled())
        throw std::invalid_argument("floating expert banks require unsharded CUDA execution: " + record.name);
    try {
        return loader.source.tensor_reader(record.name);
    } catch (const TensorReaderUnsupported&) {
        return {};
    }
}
} // namespace

std::size_t Loader::routed_resident_bytes(const std::string& name) const {
    const auto& record = require_tensor(source, name);
    if (floating_expert_type(record.dtype)) {
        if (floating_expert_reader(*this, record))
            return 0;
    } else if (placement.target.is_cuda()) {
        // Packed routed sources register their images lazily.
        if (record.dtype == "TQ" || record.dtype == "NATIVE-EXPERTS" || encoding::ggml::is_quantized(record.dtype))
            return 0;
    }
    if (record.nbytes > SIZE_MAX)
        throw std::overflow_error("routed tensor storage is too large: " + name);
    return static_cast<std::size_t>(record.nbytes);
}

tensor::Tensor Loader::experts(const std::string& name, bool cacheable, int, const std::string&,
                               bool cpu_offloaded) const {
    if (cpu_offloaded && (!placement.target.is_cuda() || placement.experts.enabled()))
        throw std::invalid_argument("CPU-offloaded routed experts require unsharded CUDA execution: " + name);
    if (const auto* record = source.find_tensor(name); record && encoding::ggml::is_quantized(record->dtype)) {
        if (placement.experts.enabled())
            throw std::invalid_argument("GGUF experts require unsharded CUDA execution: " + name);
        return residency.routed_gguf(source, name, placement.target, false, cpu_offloaded);
    }
    if (tyloi::weights::is_tq_table(source, name)) {
        MfqCudaGuard guard(cuda_device(placement));
        return residency.routed_tq(source, name, placement.experts, false, cpu_offloaded);
    }
    const auto& record = tyloi::weights::require_tensor(source, name);
    if (record.dtype == "NATIVE-EXPERTS") {
        if (placement.experts.enabled())
            throw std::invalid_argument("native expert images require unsharded CUDA execution: " + name);
        return residency.routed_matrix(source, record, placement.target, cpu_offloaded);
    }
    if (auto dtype = floating_expert_type(record.dtype)) {
        if (cacheable || cpu_offloaded) {
            if (auto read = floating_expert_reader(*this, record))
                return residency.routed_float(source, record, std::move(read), *dtype, placement.target, cpu_offloaded);
        }
        if (cpu_offloaded)
            throw std::invalid_argument("CPU-offloaded dense expert banks are unsupported: " + name);
        auto bank = native(name);
        if (bank.dim() != 3)
            throw std::runtime_error("dense routed expert tensor must be [experts,out,in]: " + name);
        return bank;
    }
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}
tensor::Tensor Loader::dense(const std::string& name) const {
    const auto& file = source;
    const tyloi::weights::AllocationScope weight_memory;
    const auto& dtype = tyloi::weights::require_tensor(file, name).dtype;
    const bool dense_storage = dtype == "F32" || dtype == "F16" || dtype == "BF16";
    if (!dense_storage)
        throw std::runtime_error(std::string("expected a dense parameter: ") + name);
    return native(name);
}

tensor::Tensor Loader::routed(const std::string& name, int layer, int64_t experts, int64_t output, int64_t input,
                              const std::string& role) const {
    const auto& file = source;
    const auto& record = tyloi::weights::require_tensor(file, name);
    const auto& dtype = record.dtype;
    if (dtype == "NATIVE-EXPERTS") {
        if (placement.experts.enabled())
            throw std::invalid_argument("native expert images require unsharded CUDA execution: " + name);
        const std::array shape{experts, output, input};
        return residency.routed_matrix(source, record, placement.target, false, shape);
    }
    if (dtype == "TQ") {
        MfqCudaGuard guard(cuda_device(placement));
        return residency.routed_tq(file, name, placement.experts, experts, output, input, false);
    }
    if (encoding::ggml::is_quantized(dtype)) {
        auto bank = this->experts(name, true, layer, role);
        if (bank.size(0) != experts || bank.size(1) != output || bank.size(2) != input)
            throw std::invalid_argument("GGUF expert bank shape differs: " + name);
        return bank;
    }
    if (const auto scalar = floating_expert_type(dtype)) {
        if (!(!placement.experts.enabled()))
            throw std::runtime_error(std::string("expert parallelism requires packed routed tensors: ") + name);
        if (auto read = floating_expert_reader(*this, record)) {
            const std::array shape{experts, output, input};
            return residency.routed_float(source, record, std::move(read), *scalar, placement.target, false, shape);
        }
        auto w = dense(name);
        if (!(w.dim() == 3 && w.size(0) == experts && w.size(1) == output && w.size(2) == input))
            throw std::runtime_error(std::string("dense expert tensor shape mismatch: ") + name);
        return w;
    }

    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

std::vector<tensor::Tensor> Loader::routed_gate_up(const std::string& mlp_prefix, int layer, int64_t experts,
                                                   int64_t width, int64_t input, const std::string& role) const {
    const auto& file = source;
    const auto base = mlp_prefix + ".experts";
    const auto gate_name = base + ".gate.weight", up_name = base + ".up.weight";
    const bool has_gate = tyloi::weights::has_tensor(file, gate_name),
               has_up = tyloi::weights::has_tensor(file, up_name);
    if (!(has_gate == has_up))
        throw std::runtime_error(std::string("incomplete routed Gate/Up pair under ") + base);
    if (!has_gate)
        return {routed(base + ".gate_up.weight", layer, experts, 2 * width, input, role)};
    return {routed(gate_name, layer, experts, width, input, "gate"),
            routed(up_name, layer, experts, width, input, "up")};
}

} // namespace tyloi::weights

namespace {

tyloi::tensor::ScalarType native_dense_dtype(const tyloi::weights::TensorMetadata& record) {
    if (record.dtype == "BF16")
        return tyloi::tensor::kBFloat16;
    if (record.dtype == "F16")
        return tyloi::tensor::kFloat16;
    if (record.dtype == "F32")
        return tyloi::tensor::kFloat32;
    if (record.dtype == "I64")
        return tyloi::tensor::kInt64;
    if (record.dtype == "I32")
        return tyloi::tensor::kInt32;
    throw std::runtime_error("unsupported dense dtype: " + record.dtype + " tensor " + record.name);
}

tyloi::tensor::DenseTensor read_native_host(const tyloi::weights::Source& source,
                                            const tyloi::weights::TensorMetadata& record,
                                            const tyloi::encoding::dense::Layout& layout,
                                            tyloi::tensor::ScalarType dtype) {
    auto value = tyloi::cuda::empty(layout.shape, tyloi::tensor::TensorOptions{}.dtype(dtype));
    if (value.nbytes())
        source.read_range_into(record.name, layout.offset, value.data_ptr<std::byte>(), value.nbytes());
    return value;
}

} // namespace

tyloi::tensor::DenseTensor tyloi::weights::Loader::host_value(const std::string& name) const {
    const auto& record = tyloi::weights::require_tensor(source, name);
    const auto dtype = native_dense_dtype(record);
    const auto layout = tyloi::weights::read_dense_layout(source, record, tyloi::tensor::scalar_size(dtype));
    if (layer_files_ && placement.target.is_cpu()) {
        const auto bytes = static_cast<std::size_t>(record.nbytes) - layout.offset;
        if (const auto range = source.tensor_file_range_at(name, layout.offset, bytes)) {
            auto mapped = tyloi::weights::mapped_tensor_data(range->path, range->offset, range->nbytes);
            auto* address = const_cast<std::byte*>(mapped.get());
            auto storage = std::make_shared<tyloi::tensor::TensorStorage>();
            storage->owner = std::shared_ptr<void>(std::move(mapped), address);
            storage->base = address;
            storage->bytes = bytes;
            layer_files_->emplace(address, *range);
            return tyloi::tensor::DenseTensor(
                storage, tyloi::tensor::make_contiguous_view(address, layout.shape, dtype, storage->device));
        }
    }
    auto result = read_native_host(source, record, layout, dtype);
    if (placement.drop_cache)
        source.drop_file_cache();
    return result;
}

tyloi::tensor::Tensor tyloi::weights::Loader::host(const std::string& name) const {
    return std::make_shared<tyloi::tensor::DenseTensor>(host_value(name));
}

tyloi::tensor::Tensor tyloi::weights::Loader::native(const std::string& name) const {
    const tyloi::weights::AllocationScope weight_memory;
    const auto& record = tyloi::weights::require_tensor(source, name);
    const auto dtype = native_dense_dtype(record);
    const auto layout = tyloi::weights::read_dense_layout(source, record, tyloi::tensor::scalar_size(dtype));
    const auto bytes = static_cast<std::size_t>(record.nbytes) - layout.offset;
    auto value = [&] {
        if (placement.target.is_cpu() || bytes <= tyloi::cuda::WeightUploadStaging::chunk_bytes) {
            auto host = read_native_host(source, record, layout, dtype);
            return placement.target.is_cpu() ? std::move(host) : host.to(placement.target).contiguous();
        }
        const auto device = cuda_device(placement);
        const MfqCudaGuard guard(device);
        auto result =
            tyloi::cuda::empty(layout.shape, tyloi::tensor::TensorOptions{}.device(placement.target).dtype(dtype));
        tyloi::cuda::WeightUploadStaging staging(device);
        staging.prepare(bytes);
        const auto stream = tyloi::cuda::current_stream(device);
        staging.upload(result.data_ptr<std::byte>(), bytes, stream.stream(),
                       [&](std::size_t offset, std::byte* destination, std::size_t count) {
                           source.read_range_into(record.name, layout.offset + offset, destination, count);
                       });
        staging.finish();
        return result;
    }();
    if (placement.drop_cache)
        source.drop_file_cache();
    return std::make_shared<tyloi::tensor::DenseTensor>(std::move(value));
}

tyloi::tensor::Tensor tyloi::weights::Loader::embedding(const std::string& name, bool independent_output,
                                                        std::size_t* host_bytes, EmbeddingMode mode) const {
    if (host_bytes)
        *host_bytes = 0;
    const bool streamed = mode == EmbeddingMode::streamed;
    if (mode == EmbeddingMode::device || (!independent_output && !streamed) || placement.tensor.enabled() ||
        !placement.target.is_cuda())
        return weight(name);
    const int device = cuda_device(placement);
    if (!tyloi::cuda::separate_memory(device))
        return weight(name);
    const auto& tensors = source.tensors();
    const bool routed = std::any_of(tensors.begin(), tensors.end(), [](const TensorMetadata& tensor) {
        return tensor.name.starts_with("model.block.") && tensor.name.find(".mlp.experts.") != std::string::npos;
    });
    if (!streamed && !routed)
        return weight(name);
    const bool table = !source.find_tensor(name) && tyloi::weights::is_tq_table(source, name);
    const auto dtype = table ? std::string("TQ") : tyloi::weights::require_tensor(source, name).dtype;
    const bool tq = dtype == "TQ";
    const bool gguf = tyloi::encoding::ggml::is_quantized(dtype);
    if (dtype == "BF16" || dtype == "F16" || dtype == "F32" || tq || gguf) {
        MfqCudaGuard guard(device);
        const auto report_fallback = [](const std::exception& error) {
            (void)cudaGetLastError();
            std::cerr << "mapped_token_embedding unavailable; using device table: " << error.what() << '\n';
        };
        try {
            const tyloi::weights::AllocationScope weight_memory;
            if (tq || gguf) {
                auto cpu = for_layer(tyloi::tensor::Device(tyloi::tensor::kCPU)).weight(name);
                tyloi::tensor::Tensor result;
                std::size_t bytes = 0;
                if (const auto* packed = cpu.representation<tyloi::encoding::GgmlQuantizedTensor>()) {
                    if (packed->rotation || packed->correction)
                        return weight(name);
                    auto mapped_weight = std::make_shared<tyloi::encoding::GgmlQuantizedTensor>(*packed);
                    bytes = packed->packed.nbytes();
                    mapped_weight->packed = map_embedding_storage(packed->packed, device, false);
                    result = std::move(mapped_weight);
                } else if (const auto* packed = cpu.representation<tyloi::encoding::TqTensor>()) {
                    bytes = packed->image().nbytes();
                    auto image = map_embedding_storage(packed->image(), device, false);
                    result = std::make_shared<tyloi::encoding::TqTensor>(image, packed->size(0), packed->size(1),
                                                                         packed->layout());
                } else {
                    throw std::logic_error("mapped weight changed encoding");
                }
                if (host_bytes)
                    *host_bytes = bytes;
                std::cerr << "mapped_token_embedding rows=" << result.size(0) << " width=" << result.size(1)
                          << " dtype=" << dtype << " read=mapped_host" << std::endl;
                return result;
            }
            auto cpu = host_value(name);
            auto result = map_dense_embedding(cpu, device, false);
            if (host_bytes)
                *host_bytes = cpu.nbytes();
            std::cerr << "mapped_token_embedding bytes=" << cpu.numel() * cpu.element_size() << " rows=" << cpu.size(0)
                      << " width=" << cpu.size(1) << " dtype=" << dtype << " read=mapped_host" << std::endl;
            return result;
        } catch (const engine::ResourceExhausted& error) {
            report_fallback(error);
        } catch (const tyloi::cuda::Error& error) {
            // Strata keeps the original GPU table when mapped pinning is
            // unavailable. Explicit diagnostic controls must report failure.
            report_fallback(error);
        }
    }
    return weight(name);
}

namespace tyloi::weights {

BiasWeight bias_rows(const BiasWeight& value, int64_t begin, int64_t count) {
    const auto& weight = value.weight;
    const auto& bias = value.bias;

    const auto* dense = weight.representation<tensor::DenseTensor>();
    if (dense == nullptr) {
        throw std::runtime_error("fused vision projection must stay dense to be split");
    }
    if (begin < 0 || count <= 0 || begin + count > dense->size(0)) {
        throw std::runtime_error("fused vision projection row range is invalid");
    }
    BiasWeight result;
    result.weight = std::make_shared<tensor::DenseTensor>(dense->narrow(0, begin, count).contiguous());
    if (bias) {
        const auto& dense_bias = bias.dense();
        if (dense_bias.defined())
            result.bias = std::make_shared<tensor::DenseTensor>(dense_bias.narrow(0, begin, count).contiguous());
    }
    return result;
}

} // namespace tyloi::weights

namespace tyloi::weights {

BiasWeight Loader::biased(const std::string& weight_name, const std::string& bias_name) const {
    BiasWeight result;
    result.weight = weight(weight_name);
    if (!bias_name.empty() && has(bias_name))
        result.bias = tensor(bias_name);
    return result;
}

BiasWeight Loader::affine(const std::string& weight_name, const std::string& bias_name) const {
    BiasWeight result{weight(weight_name), {}};
    if (has(bias_name)) {
        auto bias = tensor(bias_name);
        if (bias.dim() != 1 || bias.size(0) != result.weight.size(0)) {
            throw std::runtime_error("vision affine bias shape mismatch: " + bias_name);
        }
        result.bias = std::move(bias);
    }
    return result;
}

tensor::Tensor Loader::norm(const std::string& name, std::int64_t width) const {
    auto value = tensor(name);
    std::optional<MfqCudaGuard> guard;
    if (value.device().is_cuda())
        guard.emplace(cuda_device(placement));
    auto weight = value.dense().to(tensor::kFloat32).contiguous();
    if (weight.dim() != 1 || weight.size(0) != width) {
        throw std::runtime_error("normalization width mismatch: " + name);
    }
    return std::make_shared<tensor::DenseTensor>(std::move(weight));
}

} // namespace tyloi::weights

tyloi::tensor::DenseTensor tyloi::weights::Loader::map_embedding_storage(const tyloi::tensor::DenseTensor& cpu,
                                                                         int device, bool device_read_control) {
    if (!(cpu.is_cpu() && cpu.is_contiguous()))
        throw std::runtime_error("mapped embedding requires contiguous CPU storage");
    const auto bytes = std::size_t(cpu.numel()) * cpu.element_size();
    if (!(bytes > 0))
        throw std::runtime_error("mapped embedding table is empty");
    struct Owner {
        tyloi::cuda::HostBuffer host;
        tyloi::tensor::DenseTensor device_copy;
        std::size_t bytes;
        explicit Owner(std::size_t count) : host(count, true), bytes(count) {
            tyloi::cuda::charge_tensor_host_bytes(bytes);
            tyloi::cuda::mapped_embedding_host_bytes.fetch_add(bytes, std::memory_order_relaxed);
        }
        ~Owner() {
            tyloi::cuda::tensor_host_bytes.fetch_sub(bytes);
            tyloi::cuda::mapped_embedding_host_bytes.fetch_sub(bytes, std::memory_order_relaxed);
        }
    };
    MfqCudaGuard guard(device);
    auto owner = std::make_shared<Owner>(bytes);
    std::memcpy(owner->host.data(), cpu.data_ptr(), bytes);
    void* alias = nullptr;
    TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&alias, owner->host.data(), 0));
    if (!alias)
        throw std::runtime_error("mapped embedding has no device alias");
    const auto gpu_device = tyloi::tensor::Device(tyloi::tensor::kCUDA, device);
    // Diagnostic control: retain the identical mapped allocation, but gather
    // from a GPU copy. This separates pinning/placement from remote GPU reads.
    if (device_read_control) {
        owner->device_copy = cpu.to(gpu_device);
        alias = owner->device_copy.data_ptr();
    }
    auto storage = std::make_shared<tyloi::tensor::TensorStorage>();
    storage->owner = std::move(owner);
    storage->base = alias;
    storage->bytes = bytes;
    storage->device = gpu_device;
    return tyloi::tensor::DenseTensor(
        storage, tyloi::tensor::make_contiguous_view(alias, cpu.sizes(), cpu.scalar_type(), gpu_device));
}
