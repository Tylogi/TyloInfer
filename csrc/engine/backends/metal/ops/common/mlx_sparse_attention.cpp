#include "mlx_sparse_attention.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include "engine/backends/metal/native/kernel.h"
#include "engine/backends/metal/kernels/source.h"

#include "mfq_mfe_prefill_embedded.h"
#include "engine/backends/metal/native/device.h"
#include "engine/backends/metal/native/env.h"

#include <mlx/backend/metal/device.h>
#include <mlx/backend/metal/utils.h>
#include <mlx/backend/metal/kernels/steel/gemm/params.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::metal {
namespace {

using mlx::core::array;
using mlx::core::CompileOptions;
using mlx::core::Dtype;
using mlx::core::MathMode;
using mlx::core::Shape;
using Kernel = mlx::core::fast::CustomKernelFunction;
using TemplateArgs = std::vector<std::pair<std::string, mlx::core::fast::TemplateArg>>;

#include "../../kernels/common/mfq_sparse_attention_kernels.inc"
#include "../../kernels/common/mfq_sparse_block_nax.inc"

class QsaPrefillScoresPrimitive final : public mlx::core::Primitive, public tyloi::metal::PreparableKernel {
  public:
    QsaPrefillScoresPrimitive(mlx::core::Stream stream, int offset) : Primitive(stream), offset_(offset) {}

    std::string preparation_key() const override { return "mfq_qsa_prefill_scores"; }
    void prepare_gpu() override {
        auto& device = tyloi::metal::kernel_device(stream().device);
        auto* library = prepared_library();
        (void)device.get_kernel("mfq_qsa_prefill_scores_f16", library);
        (void)device.get_kernel("mfq_qsa_prefill_scores_bf16", library);
    }

    MTL::Library* prepared_library() {
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        return tyloi::metal::kernel_device(stream().device)
            .get_library("mfq_qsa_prefill_indexer_v1", options, qsa_prefill_indexer_source);
    }

    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("QSA prefill scores require Metal");
    }

    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        const auto& query = inputs.at(0);
        const auto& key = inputs.at(1);
        auto& output = outputs.front();
        output.set_data(mlx::core::allocator::malloc(output.nbytes()));
        auto& device = tyloi::metal::kernel_device(stream().device);
        auto* library = prepared_library();
        const char* name =
            query.dtype() == mlx::core::float16 ? "mfq_qsa_prefill_scores_f16" : "mfq_qsa_prefill_scores_bf16";
        const int rows = query.shape(2);
        const int keys = key.shape(1);
        const int tiles_m = (rows + 63) / 64;
        const int tiles_n = (keys + 63) / 64;
        const mlx::steel::GEMMParams params{rows,
                                            keys,
                                            128,
                                            128,
                                            128,
                                            keys,
                                            tiles_n,
                                            tiles_m,
                                            std::int64_t(4) * rows * 128,
                                            std::int64_t(keys) * 128,
                                            std::int64_t(rows) * keys,
                                            0,
                                            8,
                                            1};
        const int ratio = 4;
        const float divisor = std::sqrt(128.0f);
        auto& encoder = mlx::core::metal::get_command_encoder(stream());
        encoder.set_compute_pipeline_state(device.get_kernel(name, library));
        encoder.set_input_array(query, 0);
        encoder.set_input_array(key, 1);
        encoder.set_output_array(output, 2);
        encoder.set_bytes(params, 3);
        encoder.set_bytes(ratio, 4);
        encoder.set_bytes(offset_, 5);
        encoder.set_bytes(divisor, 6);
        encoder.dispatch_threadgroups(MTL::Size(tiles_n, tiles_m, 1), MTL::Size(128, 1, 1));
    }

    const char* name() const override { return "QsaPrefillScores"; }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* rhs = dynamic_cast<const QsaPrefillScoresPrimitive*>(&other);
        return rhs && rhs->offset_ == offset_;
    }

    std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
        return {Shape{1, inputs.at(0).shape(2), inputs.at(1).shape(1)}};
    }

  private:
    int offset_;
};

struct QsaPrefillTopKParams {
    int rows;
    int L;
    int K;
    int topk;
    bool causal_valid_prefix;
};

class QsaPrefillTopKPrimitive final : public mlx::core::Primitive, public tyloi::metal::PreparableKernel {
  public:
    explicit QsaPrefillTopKPrimitive(mlx::core::Stream stream) : Primitive(stream) {}

    std::string preparation_key() const override { return "mfq_qsa_prefill_topk512"; }
    void prepare_gpu() override { (void)prepared_kernel(); }

    MTL::ComputePipelineState* prepared_kernel() {
        auto& device = tyloi::metal::kernel_device(stream().device);
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        auto* library = device.get_library("mfq_qsa_prefill_indexer_v1", options, qsa_prefill_indexer_source);
        return device.get_kernel("mfq_qsa_prefill_topk512", library);
    }

    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("QSA prefill top-k requires Metal");
    }

    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        const auto& scores = inputs.front();
        auto& output = outputs.front();
        output.set_data(mlx::core::allocator::malloc(output.nbytes()));
        auto* kernel = prepared_kernel();
        const int rows = scores.shape(1);
        const QsaPrefillTopKParams params{rows, rows, scores.shape(2), 512, false};
        auto& encoder = mlx::core::metal::get_command_encoder(stream());
        encoder.set_compute_pipeline_state(kernel);
        encoder.set_input_array(scores, 0);
        encoder.set_output_array(output, 1);
        encoder.set_bytes(params, 2);
        encoder.dispatch_threadgroups(MTL::Size(rows, 1, 1), MTL::Size(256, 1, 1));
    }

    const char* name() const override { return "QsaPrefillTopK512"; }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        return dynamic_cast<const QsaPrefillTopKPrimitive*>(&other) != nullptr;
    }

    std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
        return {Shape{1, inputs.front().shape(1), 512}};
    }
};

array qsa_prefill_scores(const array& query, const array& keys, int offset) {
    const int rows = query.shape(1);
    const int count = keys.shape(1);
    if (rows >= 32 && query.dtype() != mlx::core::float32) {
        auto q = mlx::core::contiguous(mlx::core::transpose(query, {0, 2, 1, 3}));
        return array(
            Shape{1, rows, count}, mlx::core::float32,
            std::make_shared<QsaPrefillScoresPrimitive>(mlx::core::default_stream(mlx::core::default_device()), offset),
            {std::move(q), keys});
    }
    auto products =
        mlx::core::matmul(mlx::core::reshape(mlx::core::astype(query, mlx::core::float32), Shape{1, rows * 4, 128}),
                          mlx::core::transpose(mlx::core::astype(keys, mlx::core::float32), {0, 2, 1}));
    auto scores =
        mlx::core::sum(mlx::core::maximum(mlx::core::reshape(products, Shape{1, rows, 4, count}), array(0.0f)), -2) /
        std::sqrt(128.0f);
    auto complete = mlx::core::floor_divide(mlx::core::arange(offset + 1, offset + rows + 1, 1, mlx::core::int32),
                                            array(4, mlx::core::int32));
    return mlx::core::where(
        mlx::core::less(mlx::core::reshape(mlx::core::arange(count, mlx::core::int32), Shape{1, 1, count}),
                        mlx::core::reshape(complete, Shape{1, rows, 1})),
        scores, array(std::numeric_limits<float>::lowest()));
}

array qsa_prefill_blocks(const array& scores, int offset) {
    const int rows = scores.shape(1);
    const int keys = scores.shape(2);
    auto ranked = [&]() {
        if (rows >= 8) {
            return mlx::core::astype(
                array(Shape{1, rows, 512}, mlx::core::uint32,
                      std::make_shared<QsaPrefillTopKPrimitive>(mlx::core::default_stream(mlx::core::default_device())),
                      {mlx::core::contiguous(scores)}),
                mlx::core::int32);
        }
        return mlx::core::sort(mlx::core::astype(mlx::core::slice(mlx::core::argpartition(scores, keys - 512, -1),
                                                                  Shape{0, 0, keys - 512}, Shape{1, rows, keys}),
                                                 mlx::core::int32),
                               -1);
    }();
    auto complete = mlx::core::floor_divide(mlx::core::arange(offset + 1, offset + rows + 1, 1, mlx::core::int32),
                                            array(4, mlx::core::int32));
    auto canonical = mlx::core::broadcast_to(
        mlx::core::reshape(mlx::core::arange(512, mlx::core::int32), Shape{1, 1, 512}), Shape{1, rows, 512});
    return mlx::core::where(
        mlx::core::reshape(mlx::core::less_equal(complete, array(512, mlx::core::int32)), Shape{1, rows, 1}), canonical,
        ranked);
}

Kernel make_sparse_kernel(const char* name, std::vector<std::string> inputs, std::vector<std::string> outputs,
                          const char* source, const char* header = "") {
    CompileOptions options;
    options.math_mode = MathMode::Fast;
    return mlx::core::fast::metal_kernel(name, std::move(inputs), std::move(outputs), source, header, true, false,
                                         options);
}

class SparseIndexerTopkPrimitive final : public mlx::core::Primitive, public tyloi::metal::PreparableKernel {
  public:
    SparseIndexerTopkPrimitive(mlx::core::Stream stream, int heads, int items, std::array<int, 20> params)
        : Primitive(stream), heads_(heads), items_(items), params_(params),
          kernel_name_("mfq_sparse_indexer_topk512_" + std::to_string(heads) + "_" + std::to_string(items)) {}

    std::string preparation_key() const override { return kernel_name_; }
    void prepare_gpu() override { (void)prepared_kernel(); }

    MTL::ComputePipelineState* prepared_kernel() {
        auto& device = tyloi::metal::kernel_device(stream().device);
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        auto* library = device.get_library(kernel_name_, options, [this] { return source(); });
        return device.get_kernel(kernel_name_, library);
    }

    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("sparse indexer selection requires Metal");
    }

    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        auto& output = outputs.front();
        output.set_data(mlx::core::allocator::malloc(output.nbytes()));
        auto* kernel = prepared_kernel();
        auto& encoder = mlx::core::metal::get_command_encoder(stream());
        encoder.set_compute_pipeline_state(kernel);
        encoder.set_input_array(inputs.front(), 0);
        encoder.set_bytes(params_, 1);
        encoder.set_output_array(output, 2);
        encoder.dispatch_threadgroups(MTL::Size(output.shape(0) * output.shape(1), 1, 1), MTL::Size(256, 1, 1));
    }

    const char* name() const override { return "SparseIndexerTopk512"; }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* primitive = dynamic_cast<const SparseIndexerTopkPrimitive*>(&other);
        return primitive && primitive->heads_ == heads_ && primitive->items_ == items_ && primitive->params_ == params_;
    }

  private:
    std::string source() const {
        std::string code = "#include <metal_stdlib>\nusing namespace metal;\n";
        code += "#define HEADS " + std::to_string(heads_) + "\n#define ITEMS " + std::to_string(items_) + "\n";
        code += "kernel void " + kernel_name_ +
                "("
                "device const float* scores [[buffer(0)]], "
                "constant int* params [[buffer(1)]], "
                "device int* out [[buffer(2)]], "
                "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
                "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
                "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], "
                "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {\n";
        code += kSparseIndexerTopkSource;
        code += "}\n";
        return code;
    }

    int heads_;
    int items_;
    std::array<int, 20> params_;
    std::string kernel_name_;
};

const Kernel& deepselect_topk512_kernel() {
    static const auto kernel = make_sparse_kernel("mfq_cpp_deepselect_topk512", {"x", "valid_keys", "topk_params"},
                                                  {"out"}, kDeepSelectTopkSource, kDeepSelectTopkHeader);
    return kernel;
}

const Kernel& sparse_block_nax_kernel() {
    CompileOptions options;
    options.math_mode = MathMode::Fast;
    static const auto kernel = mlx::core::fast::metal_kernel(
        "mfq_cpp_sparse_block_gqa_nax", {"q", "k", "v", "sel", "params", "scale"}, {"out"}, kSparseBlockNaxSource,
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "#define UNROLL _Pragma(\"clang loop unroll(full)\")\n",
        false, false, options);
    return kernel;
}

const Kernel& sparse_block_nax_prefill_kernel() {
    CompileOptions options;
    options.math_mode = MathMode::Fast;
    static const auto kernel =
        mlx::core::fast::metal_kernel("mfq_cpp_sparse_block_gqa_prefill_nax", {"q", "k", "v", "sel", "params", "scale"},
                                      {"out"}, kSparseBlockNaxSource,
                                      "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                                      "#define UNROLL _Pragma(\"clang loop unroll(full)\")\n"
                                      "#define TYLOINFER_QSA_PREFILL 1\n",
                                      false, false, options);
    return kernel;
}

bool sparse_block_nax_available() { return !mlx_metal_nax_disabled() && metal_supports_nax(); }

const Kernel& sparse_selected_mla_short_kernel() {
    static const auto kernel =
        make_sparse_kernel("mfq_cpp_sparse_selected_mla_short", {"q", "kv", "indices", "mask", "sinks", "params"},
                           {"out"}, kSparseAttentionSource);
    return kernel;
}

const Kernel& sparse_selected_mla_decode_kernel() {
    static const auto kernel =
        make_sparse_kernel("mfq_cpp_sparse_selected_mla_decode", {"q", "kv", "indices", "mask", "sinks", "params"},
                           {"out"}, kSparseAttentionDecodeSource);
    return kernel;
}

constexpr const char* kSparseBlockGatherSource = R"METAL(
            uint index = thread_position_in_grid.x;
            uint key_count = uint(params[0]);
            uint selected = uint(params[1]);
            uint valid_blocks = uint(params[2]);
            uint queries = uint(params[3]);
            uint row = thread_position_in_grid.y;
            uint batch = row / queries;
            uint visible = uint(params[4]) + row % queries + 1;
            uint complete = visible / uint(BLOCK_SIZE);
            uint row_blocks = min(uint(params[5]), complete);
            if (index >= uint(KV_HEADS) * selected * uint(DIM)) return;
            uint dim = index % uint(DIM);
            uint token = (index / uint(DIM)) % selected;
            uint head = index / (selected * uint(DIM));
            long source = token < valid_blocks * uint(BLOCK_SIZE)
                ? (token < row_blocks * uint(BLOCK_SIZE)
                    ? long(blocks[ulong(row) * uint(params[5]) + token / uint(BLOCK_SIZE)]) * long(BLOCK_SIZE) +
                        long(token % uint(BLOCK_SIZE))
                    : -1)
                : long(complete * uint(BLOCK_SIZE)) +
                    long(token - valid_blocks * uint(BLOCK_SIZE));
            bool present = source >= 0 && source < long(key_count) && source < long(visible);
            ulong key_offset = ulong(batch) * ulong(kv_strides[0]) +
                ulong(head) * ulong(kv_strides[1]) +
                ulong(present ? source : 0) * ulong(kv_strides[2]) +
                ulong(dim) * ulong(kv_strides[3]);
            ulong value_offset = ulong(batch) * ulong(kv_strides[4]) +
                ulong(head) * ulong(kv_strides[5]) +
                ulong(present ? source : 0) * ulong(kv_strides[6]) +
                ulong(dim) * ulong(kv_strides[7]);
            ulong output = ulong(row) * uint(KV_HEADS) * selected * uint(DIM) + index;
            selected_keys[output] = present ? keys[key_offset] : 0;
            selected_values[output] = present ? values[value_offset] : 0;
            if (head == 0 && dim == 0) valid[row * selected + token] = present;
        )METAL";

class SparseBlockGatherPrimitive final : public mlx::core::Primitive, public tyloi::metal::PreparableKernel {
  public:
    SparseBlockGatherPrimitive(mlx::core::Stream stream, Dtype dtype, int kv_heads, int block_size,
                               std::array<int, 6> params)
        : Primitive(stream), dtype_(dtype), kv_heads_(kv_heads), block_size_(block_size), params_(params),
          kernel_name_("mfq_sparse_block_gqa_gather") {
        kernel_name_ += dtype_ == mlx::core::bfloat16 ? "_bf16" : "_f16";
        kernel_name_ += "_" + std::to_string(kv_heads_) + "_" + std::to_string(block_size_);
    }

    std::string preparation_key() const override { return kernel_name_; }
    void prepare_gpu() override { (void)prepared_kernel(); }

    MTL::ComputePipelineState* prepared_kernel() {
        auto& device = tyloi::metal::kernel_device(stream().device);
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        auto* library = device.get_library(kernel_name_, options, [this] { return source(); });
        return device.get_kernel(kernel_name_, library);
    }

    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("sparse KV gather requires Metal");
    }

    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        for (auto& output : outputs) {
            output.set_data(mlx::core::allocator::malloc(output.nbytes()));
        }
        auto* kernel = prepared_kernel();
        auto& encoder = mlx::core::metal::get_command_encoder(stream());
        encoder.set_compute_pipeline_state(kernel);
        for (int index = 0; index < 3; ++index) {
            encoder.set_input_array(inputs[index], index);
        }
        encoder.set_bytes(params_, 3);
        std::array<std::int64_t, 8> kv_strides{};
        for (int input = 0; input < 2; ++input) {
            for (int axis = 0; axis < 4; ++axis) {
                kv_strides[input * 4 + axis] = inputs[input].strides(axis);
            }
        }
        encoder.set_bytes(kv_strides, 7);
        for (int index = 0; index < 3; ++index) {
            encoder.set_output_array(outputs[index], index + 4);
        }
        encoder.dispatch_threads(MTL::Size(kv_heads_ * params_[1] * 256, inputs[2].shape(0) * params_[3], 1),
                                 MTL::Size(256, 1, 1));
    }

    const char* name() const override { return "SparseBlockKvGather"; }

  private:
    std::string source() const {
        std::string code = "#include <metal_stdlib>\nusing namespace metal;\n";
        code += dtype_ == mlx::core::bfloat16 ? "using T = bfloat;\n" : "using T = half;\n";
        code += "#define KV_HEADS " + std::to_string(kv_heads_) + "\n#define DIM 256\n#define BLOCK_SIZE " +
                std::to_string(block_size_) + "\n";
        code += "kernel void " + kernel_name_ +
                "("
                "device const T* keys [[buffer(0)]], "
                "device const T* values [[buffer(1)]], "
                "device const int* blocks [[buffer(2)]], "
                "constant int* params [[buffer(3)]], "
                "device T* selected_keys [[buffer(4)]], "
                "device T* selected_values [[buffer(5)]], "
                "device bool* valid [[buffer(6)]], "
                "constant long* kv_strides [[buffer(7)]], "
                "uint3 thread_position_in_grid [[thread_position_in_grid]]) {\n";
        code += kSparseBlockGatherSource;
        code += "}\n";
        return code;
    }

    Dtype dtype_;
    int kv_heads_;
    int block_size_;
    std::array<int, 6> params_;
    std::string kernel_name_;
};

const Kernel& sparse_circular_mla_decode_kernel() {
    static const auto kernel = make_sparse_kernel("mfq_cpp_sparse_circular_mla_decode",
                                                  {
                                                      "q",
                                                      "local_kv",
                                                      "pooled_kv",
                                                      "topk",
                                                      "sinks",
                                                      "params",
                                                      "decode_params",
                                                  },
                                                  {"out"}, kSparseAttentionDirectDecodeSource);
    return kernel;
}

array typed_contiguous(const array& input, Dtype dtype) {
    auto result = input;
    if (result.dtype() != dtype) {
        result = mlx::core::astype(result, dtype);
    }
    return mlx::core::contiguous(result);
}

int checked_grid_product(std::initializer_list<int> factors, const char* label) {
    std::int64_t product = 1;
    for (const int factor : factors) {
        if (factor < 0 || (factor != 0 && product > std::numeric_limits<int>::max() / factor)) {
            throw std::invalid_argument(std::string(label) + " exceeds MLX grid limits");
        }
        product *= factor;
    }
    return static_cast<int>(product);
}

struct SparseBlockGqaParams {
    std::int32_t batch = 0;
    std::int32_t query_heads = 0;
    std::int32_t kv_heads = 0;
    std::int32_t queries = 0;
    std::int32_t keys = 0;
    std::int32_t selected_blocks = 0;
    std::int32_t gqa_factor = 0;
    std::int32_t query_offset = 0;
    std::int32_t block_size = 0;
    float scale = 0.0f;
    std::int64_t query_strides[3]{};
    std::int64_t key_strides[3]{};
    std::int64_t value_strides[3]{};
    std::int64_t block_strides[3]{};
};

struct SparseSelectedMlaParams {
    std::int32_t batch = 0;
    std::int32_t queries = 0;
    std::int32_t keys = 0;
    std::int32_t selected = 0;
    float scale = 0.0f;
};

struct SparseCircularMlaParams {
    std::int32_t batch = 0;
    std::int32_t queries = 0;
    std::int32_t local_length = 0;
    std::int32_t pool_capacity = 0;
    std::int32_t pool_length = 0;
    std::int32_t topk = 0;
    std::int32_t local_window = 0;
    std::int32_t pool_ratio = 0;
    std::int32_t query_offset = 0;
    float scale = 0.0f;
};

int sdpa_decode_partitions(mlx::core::Stream stream, int keys, int gqa) {
    const auto& architecture = tyloi::metal::kernel_device(stream.device).get_architecture();
    if (architecture.empty())
        return 0;
    const char family = architecture.back();
    const bool two_pass = family == 'd' ? keys >= 1024 : (family == 's' && keys >= 1024) || (gqa > 1 && keys >= 4096);
    if (!two_pass)
        return 0;
    if (family == 's') {
        if (keys > 1024 && gqa > 4)
            return keys <= 8192 ? 128 : keys <= 32768 ? 256 : keys <= 65536 ? 512 : 1024;
        return 64;
    }
    if (family == 'd') {
        const int scaled = ((keys + 255) / 256 + 31) / 32 * 32;
        return std::min(256, std::max(keys >= 4096 ? 64 : 32, scaled));
    }
    return gqa >= 4 ? 64 : 32;
}

class SparseBlockGqaPrimitive final : public mlx::core::UnaryPrimitive, public tyloi::metal::PreparableKernel {
  public:
    SparseBlockGqaPrimitive(mlx::core::Stream stream, SparseBlockGqaParams params, mlx::core::Dtype dtype,
                            bool vector_decode = false, bool tree = false)
        : UnaryPrimitive(stream), params_(params), tree_(tree), dtype_(dtype), vector_decode_(vector_decode) {
        if (vector_decode_) {
            nax_decode_ = params.block_size == 4 && sparse_block_nax_available();
            decode_keys_ =
                params.selected_blocks * params.block_size +
                (params.queries == 1 ? (params.query_offset + 1) % params.block_size : params.block_size - 1);
            partitions_ = nax_decode_ ? 64 : sdpa_decode_partitions(stream, decode_keys_, params.gqa_factor);
        }
    }

    std::string preparation_key() const override {
        return "mfq_sparse_block_gqa_" + mlx::core::type_to_name(dtype_) + "_" + std::to_string(vector_decode_) + "_" +
               std::to_string(partitions_) + "_bs" + std::to_string(params_.block_size) + "_nax" +
               std::to_string(nax_decode_) + "_gqa" + std::to_string(params_.gqa_factor) + (tree_ ? "_tree" : "");
    }
    void prepare_gpu() override { (void)prepared_kernel(); }

    MTL::ComputePipelineState* prepared_kernel() {
        auto& device = tyloi::metal::kernel_device(stream().device);
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        if (vector_decode_) {
            auto* library = device.get_library("mfq_sdpa_decode_v1", options, sdpa_decode_source);
            if (nax_decode_) {
                (void)device.get_kernel(reduction_name(), library);
                return prepared_nax_kernel();
            }
            const bool yes = true, no = false;
            mlx::core::metal::MTLFCList constants{
                {&no, MTL::DataType::DataTypeBool, 20},
                {&no, MTL::DataType::DataTypeBool, 21},
                {&no, MTL::DataType::DataTypeBool, 22},
                {&no, MTL::DataType::DataTypeBool, 23},
                {&no, MTL::DataType::DataTypeBool, 24},
                {&no, MTL::DataType::DataTypeBool, 25},
                {&partitions_, MTL::DataType::DataTypeInt, 26},
                {&yes, MTL::DataType::DataTypeBool, 27},
                {&params_.block_size, MTL::DataType::DataTypeInt, 28},
            };
            const std::string type = dtype_ == mlx::core::float16 ? "f16" : "bf16";
            (void)device.get_kernel("mfq_sdpa_decode_2pass_2_" + type + "_256", library);
            const std::string name = "mfq_sdpa_decode_sparse_" + type + "_256";
            return mlx::core::metal::device(stream().device)
                .get_kernel(name, library,
                            name + "_sparse_" + std::to_string(partitions_) + "_bs" +
                                std::to_string(params_.block_size),
                            constants);
        }
        auto* library = device.get_library("mfq_sparse_attention_v1", options, sparse_attention_source);
        const char* kernel_name = dtype_ == mlx::core::float16 ? "mfq_sparse_block_gqa_f16_bk64_dc64_gqa12_d256_wm2"
                                                               : "mfq_sparse_block_gqa_bf16_bk64_dc64_gqa12_d256_wm2";
        return device.get_kernel(kernel_name, library);
    }

    void eval_cpu(const std::vector<array>&, array&) override {
        throw std::runtime_error("selected-block sparse GQA has no CPU path");
    }

    void eval_gpu(const std::vector<array>& inputs, array& output) override {
        if (inputs.size() != (tree_ ? 7 : 4)) {
            throw std::logic_error("selected-block sparse GQA input count mismatch");
        }
        output.set_data(mlx::core::allocator::malloc(output.nbytes()));
        auto& selected_stream = stream();
        auto& device = tyloi::metal::kernel_device(selected_stream.device);
        auto* kernel = prepared_kernel();
        auto& encoder = mlx::core::metal::get_command_encoder(selected_stream);
        encoder.set_compute_pipeline_state(kernel);
        for (int index = 0; index < 4; ++index) {
            encoder.set_input_array(inputs[static_cast<std::size_t>(index)], index);
        }
        auto params = params_;
        for (int axis = 0; axis < 3; ++axis) {
            params.query_strides[axis] = inputs[0].strides(axis);
            params.key_strides[axis] = inputs[1].strides(axis);
            params.value_strides[axis] = inputs[2].strides(axis);
            params.block_strides[axis] = inputs[3].strides(axis);
        }
        encoder.set_bytes(params, 5);
        if (vector_decode_) {
            const int partitions = partitions_;
            const int rows = params.batch * params.queries * params.query_heads;
            array partial(Shape{rows, partitions, 256}, mlx::core::float32, nullptr, {});
            array maximum(Shape{rows, partitions}, mlx::core::float32, nullptr, {});
            array denominator(Shape{rows, partitions}, mlx::core::float32, nullptr, {});
            for (auto* temporary : {&partial, &maximum, &denominator}) {
                temporary->set_data(mlx::core::allocator::malloc(temporary->nbytes()));
                encoder.add_temporary(*temporary);
            }
            if (nax_decode_) {
                encoder.set_output_array(partial, 4);
                encoder.set_output_array(maximum, 6);
                encoder.set_output_array(denominator, 7);
                if (tree_)
                    for (int i = 0; i < 3; ++i)
                        encoder.set_input_array(inputs[4 + i], 8 + i);
                encoder.dispatch_threadgroups(MTL::Size(params.queries * partitions, params.kv_heads, params.batch),
                                              MTL::Size(32, 2, 1));
            } else {
                encoder.set_output_array(partial, 3);
                encoder.set_output_array(denominator, 4);
                encoder.set_output_array(maximum, 5);
                encoder.set_input_array(inputs[3], 6);
                encoder.set_bytes(decode_keys_, 7);
                const std::size_t strides[]{std::size_t(params.key_strides[1]), std::size_t(params.key_strides[2]),
                                            std::size_t(params.value_strides[1]), std::size_t(params.value_strides[2])};
                for (int index = 0; index < 4; ++index)
                    encoder.set_bytes(strides[index], 8 + index);
                encoder.set_bytes(params.scale, 12);
                encoder.set_bytes(params, 19);
                encoder.dispatch_threadgroups(MTL::Size(params.kv_heads, params.batch * params.queries, partitions),
                                              MTL::Size(32, 12, 1));
            }
            CompileOptions options;
            options.math_mode = MathMode::Fast;
            auto* library = device.get_library("mfq_sdpa_decode_v1", options, sdpa_decode_source);
            encoder.set_compute_pipeline_state(device.get_kernel(reduction_name(), library));
            encoder.set_input_array(partial, 0);
            encoder.set_input_array(denominator, 1);
            encoder.set_input_array(maximum, 2);
            encoder.set_output_array(output, 3);
            encoder.set_bytes(partitions, 4);
            if (simd_tree_reduction())
                encoder.dispatch_threadgroups(MTL::Size(rows * 32, 1, 1), MTL::Size(32, 1, 1));
            else
                encoder.dispatch_threadgroups(MTL::Size(rows, 1, 1), MTL::Size(1024, 1, 1));
            return;
        }
        encoder.set_output_array(output, 4);
        encoder.dispatch_threadgroups(MTL::Size(params_.queries, params_.kv_heads, params_.batch), MTL::Size(32, 2, 1));
    }

    const char* name() const override { return "SparseBlockGqaPrimitive"; }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* primitive = dynamic_cast<const SparseBlockGqaPrimitive*>(&other);
        return primitive != nullptr && primitive->dtype_ == dtype_ && primitive->vector_decode_ == vector_decode_ &&
               primitive->tree_ == tree_ && primitive->nax_decode_ == nax_decode_ &&
               primitive->params_.batch == params_.batch && primitive->params_.query_heads == params_.query_heads &&
               primitive->params_.kv_heads == params_.kv_heads && primitive->params_.queries == params_.queries &&
               primitive->params_.keys == params_.keys &&
               primitive->params_.selected_blocks == params_.selected_blocks &&
               primitive->params_.query_offset == params_.query_offset &&
               primitive->params_.block_size == params_.block_size && primitive->params_.scale == params_.scale;
    }

    std::vector<Shape> output_shapes(const std::vector<array>&) override {
        return {Shape{
            params_.batch,
            params_.queries,
            params_.query_heads,
            256,
        }};
    }

  private:
    bool simd_tree_reduction() const {
        return tree_ && nax_decode_ && partitions_ == 64 && params_.gqa_factor == 8 && dtype_ == mlx::core::float16 &&
               metal_apple_gpu_core_count() >= 32;
    }
    const char* reduction_name() const {
        if (simd_tree_reduction())
            return "mfq_qsa_tree_reduce_f16_64";
        return dtype_ == mlx::core::float16 ? "mfq_sdpa_decode_2pass_2_f16_256" : "mfq_sdpa_decode_2pass_2_bf16_256";
    }
    MTL::ComputePipelineState* prepared_nax_kernel() {
        auto& device = tyloi::metal::kernel_device(stream().device);
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        const std::string name = "mfq_sparse_block_gqa_split_nax_f32_" + mlx::core::type_to_name(dtype_) + "_gqa" +
                                 std::to_string(params_.gqa_factor) + (tree_ ? "_tree" : "");
        auto* library = device.get_library(name, options, [this, name] {
            std::string source = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
            source += sparse_attention_source();
            source += "\n#define UNROLL _Pragma(\"clang loop unroll(full)\")\n"
                      "#define TYLOINFER_QSA_SPLIT_PARTITIONS 64\n#define GQA " +
                      std::to_string(params_.gqa_factor) +
                      "\n"
                      "#define TOPK configuration.selected_blocks\n";
            if (tree_)
                source += "#define TYLOINFER_QSA_TREE 1\n";
            source += "template<typename T> [[kernel, max_total_threads_per_threadgroup(64)]] void " + name +
                      "(const device T* q_data [[buffer(0)]], const device T* k_data [[buffer(1)]], "
                      "const device T* v_data [[buffer(2)]], const device int* sel [[buffer(3)]], "
                      "device float* out [[buffer(4)]], constant MfqSparseBlockGqaParams& configuration [[buffer(5)]], "
                      "device float* partial_maximum [[buffer(6)]], device float* partial_denominator [[buffer(7)]], " +
                      (tree_ ? "const device T* tree_k [[buffer(8)]], const device T* tree_v [[buffer(9)]], "
                               "const device int* paths [[buffer(10)]], "
                             : "") +
                      "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
                      "ushort simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
                      "ushort thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {\n";
            source += R"MSL(
                const device T* q = q_data;
                const device T* k = k_data;
                const device T* v = v_data;
                const long q_strides[] = {configuration.query_strides[0], configuration.query_strides[1], configuration.query_strides[2]};
                const long k_strides[] = {configuration.key_strides[0], configuration.key_strides[1], configuration.key_strides[2]};
                const long v_strides[] = {configuration.value_strides[0], configuration.value_strides[1], configuration.value_strides[2]};
                const int params[] = {configuration.query_offset, configuration.keys, configuration.queries};
                const float scale[] = {configuration.scale};
            )MSL";
            if (simd_tree_reduction())
                source += "\n#define TYLOINFER_QSA_HALF_TILE 1\n";
            source += kSparseBlockNaxSource;
            source += "\n}\ntemplate [[host_name(\"" + name + "\")]] [[kernel]] decltype(" + name + "<" +
                      (dtype_ == mlx::core::float16 ? "half" : "bfloat") + ">) " + name + "<" +
                      (dtype_ == mlx::core::float16 ? "half" : "bfloat") + ">;\n";
            return source;
        });
        return device.get_kernel(name, library);
    }

    SparseBlockGqaParams params_;
    bool tree_;
    mlx::core::Dtype dtype_;
    bool vector_decode_;
    bool nax_decode_ = false;
    int partitions_ = 0;
    int decode_keys_ = 0;
};

class SparseSelectedMlaPrimitive final : public mlx::core::UnaryPrimitive, public tyloi::metal::PreparableKernel {
  public:
    SparseSelectedMlaPrimitive(mlx::core::Stream stream, SparseSelectedMlaParams params, Dtype dtype)
        : UnaryPrimitive(stream), params_(params), dtype_(dtype) {}

    std::string preparation_key() const override {
        return "mfq_sparse_selected_mla_" + mlx::core::type_to_name(dtype_);
    }
    void prepare_gpu() override { (void)prepared_kernel(); }

    MTL::ComputePipelineState* prepared_kernel() {
        auto& device = tyloi::metal::kernel_device(stream().device);
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        auto* library = device.get_library("mfq_sparse_attention_v1", options, sparse_attention_source);
        const char* kernel_name = dtype_ == mlx::core::bfloat16 ? "mfq_dsa_sparse_prefill_bf16_bk256_dc32"
                                                                : "mfq_dsa_sparse_prefill_f16_bk256_dc32";

        return device.get_kernel(kernel_name, library);
    }

    void eval_cpu(const std::vector<array>&, array&) override {
        throw std::runtime_error("selected-token sparse MLA has no CPU path");
    }

    void eval_gpu(const std::vector<array>& inputs, array& output) override {
        if (inputs.size() != 5) {
            throw std::logic_error("selected-token sparse MLA input count mismatch");
        }
        output.set_data(mlx::core::allocator::malloc(output.nbytes()));
        auto& selected_stream = stream();
        auto& device = tyloi::metal::kernel_device(selected_stream.device);
        auto* kernel = prepared_kernel();
        auto& encoder = mlx::core::metal::get_command_encoder(selected_stream);
        encoder.set_compute_pipeline_state(kernel);
        for (int index = 0; index < 5; ++index) {
            encoder.set_input_array(inputs[static_cast<std::size_t>(index)], index);
        }
        encoder.set_output_array(output, 5);
        encoder.set_bytes(params_, 6);
        encoder.dispatch_threadgroups(MTL::Size(params_.queries, params_.batch, 1), MTL::Size(32, 8, 1));
    }

    const char* name() const override { return "SparseSelectedMlaPrimitive"; }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* primitive = dynamic_cast<const SparseSelectedMlaPrimitive*>(&other);
        return primitive != nullptr && primitive->dtype_ == dtype_ && primitive->params_.batch == params_.batch &&
               primitive->params_.queries == params_.queries && primitive->params_.keys == params_.keys &&
               primitive->params_.selected == params_.selected && primitive->params_.scale == params_.scale;
    }

    std::vector<Shape> output_shapes(const std::vector<array>&) override {
        return {Shape{
            params_.batch,
            params_.queries,
            64,
            512,
        }};
    }

  private:
    SparseSelectedMlaParams params_;
    Dtype dtype_;
};

class SparseCircularMlaPrimitive final : public mlx::core::UnaryPrimitive, public tyloi::metal::PreparableKernel {
  public:
    SparseCircularMlaPrimitive(mlx::core::Stream stream, SparseCircularMlaParams params, Dtype dtype)
        : UnaryPrimitive(stream), params_(params), dtype_(dtype) {}

    std::string preparation_key() const override {
        return "mfq_sparse_circular_mla_" + mlx::core::type_to_name(dtype_);
    }
    void prepare_gpu() override { (void)prepared_kernel(); }

    MTL::ComputePipelineState* prepared_kernel() {
        auto& device = tyloi::metal::kernel_device(stream().device);
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        auto* library = device.get_library("mfq_sparse_attention_v1", options, sparse_attention_source);
        const char* kernel_name = dtype_ == mlx::core::bfloat16 ? "mfq_dsa_sparse_circular_bf16_bk256_dc32"
                                                                : "mfq_dsa_sparse_circular_f16_bk256_dc32";

        return device.get_kernel(kernel_name, library);
    }

    void eval_cpu(const std::vector<array>&, array&) override {
        throw std::runtime_error("circular sparse MLA has no CPU path");
    }

    void eval_gpu(const std::vector<array>& inputs, array& output) override {
        if (inputs.size() != 5) {
            throw std::logic_error("circular sparse MLA input count mismatch");
        }
        output.set_data(mlx::core::allocator::malloc(output.nbytes()));
        auto& selected_stream = stream();
        auto& device = tyloi::metal::kernel_device(selected_stream.device);
        auto* kernel = prepared_kernel();
        auto& encoder = mlx::core::metal::get_command_encoder(selected_stream);
        encoder.set_compute_pipeline_state(kernel);
        for (int index = 0; index < 5; ++index) {
            encoder.set_input_array(inputs[static_cast<std::size_t>(index)], index);
        }
        encoder.set_output_array(output, 5);
        encoder.set_bytes(params_, 6);
        encoder.dispatch_threadgroups(MTL::Size(params_.queries, params_.batch, 1), MTL::Size(32, 8, 1));
    }

    const char* name() const override { return "SparseCircularMlaPrimitive"; }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* primitive = dynamic_cast<const SparseCircularMlaPrimitive*>(&other);
        return primitive != nullptr && primitive->dtype_ == dtype_ && primitive->params_.batch == params_.batch &&
               primitive->params_.queries == params_.queries &&
               primitive->params_.local_length == params_.local_length &&
               primitive->params_.pool_capacity == params_.pool_capacity &&
               primitive->params_.pool_length == params_.pool_length && primitive->params_.topk == params_.topk &&
               primitive->params_.local_window == params_.local_window &&
               primitive->params_.pool_ratio == params_.pool_ratio &&
               primitive->params_.query_offset == params_.query_offset && primitive->params_.scale == params_.scale;
    }

    std::vector<Shape> output_shapes(const std::vector<array>&) override {
        return {Shape{
            params_.batch,
            params_.queries,
            64,
            512,
        }};
    }

  private:
    SparseCircularMlaParams params_;
    Dtype dtype_;
};

} // namespace

bool mlx_deepselect_topk512_preferred(int width, int rows) noexcept {
    const bool favorable_shape = (width >= 16384 && rows >= 64) || (width >= 8192 && rows >= 128);
    if (!favorable_shape) {
        return false;
    }
    if (const auto* requested = std::getenv("TYLOINFER_METAL_DEEPSELECT")) {
        return std::strcmp(requested, "0") != 0 && std::strcmp(requested, "false") != 0 &&
               std::strcmp(requested, "off") != 0;
    }
    return mlx_apple_chip_is("Apple M3 Ultra");
}

array mlx_sparse_indexer_topk512(const array& head_scores, int query_offset, int block_size) {
    if (head_scores.ndim() != 4 || head_scores.dtype() != mlx::core::float32 || head_scores.shape(0) <= 0 ||
        head_scores.shape(1) <= 0 || head_scores.shape(2) <= 0 || head_scores.shape(3) < 512 ||
        head_scores.shape(3) > 32768 || query_offset < 0 || block_size <= 0 ||
        query_offset > std::numeric_limits<int>::max() - head_scores.shape(1)) {
        throw std::invalid_argument("sparse indexer expects f32 [B,M,H,512<=K<=32768]");
    }
    const int width = head_scores.shape(3);
    int items = 4;
    while (items * 256 < width)
        items *= 2;
    const std::array<int, 20> params{query_offset, block_size, width, head_scores.shape(1)};
    checked_grid_product({head_scores.shape(0), head_scores.shape(1)}, "sparse indexer row count");
    return array(Shape{head_scores.shape(0), head_scores.shape(1), 512}, mlx::core::int32,
                 std::make_shared<SparseIndexerTopkPrimitive>(mlx::core::default_stream(mlx::core::default_device()),
                                                              head_scores.shape(2), items, params),
                 {mlx::core::contiguous(head_scores)});
}

array mlx_deepselect_topk512(const array& scores, const std::optional<array>& valid_keys) {
    auto source = typed_contiguous(scores, mlx::core::float32);
    if (source.ndim() != 3 || source.shape(0) <= 0 || source.shape(1) <= 0 || source.shape(2) < 512) {
        throw std::invalid_argument("DeepSelect top-k expects f32 [B,M,K>=512]");
    }
    const int batch = source.shape(0);
    const int queries = source.shape(1);
    const int keys = source.shape(2);
    array counts = valid_keys.has_value() ? typed_contiguous(*valid_keys, mlx::core::int32)
                                          : mlx::core::full(Shape{batch, queries}, keys, mlx::core::int32);
    if (counts.shape() != Shape{batch, queries}) {
        throw std::invalid_argument("DeepSelect valid-key counts must be [B,M]");
    }
    const int rows = checked_grid_product({batch, queries}, "DeepSelect top-k row count");
    const int grid = checked_grid_product({rows, 1024}, "DeepSelect top-k grid");
    const array topk_params({keys}, mlx::core::int32);
    auto outputs =
        deepselect_topk512_kernel()({source, counts, topk_params}, {Shape{batch, queries, 512}}, {mlx::core::int32},
                                    {grid, 1, 1}, {1024, 1, 1}, {}, std::nullopt, false, {});
    return std::move(outputs.front());
}

static bool sparse_gqa_aligned(const array& value) {
    if (value.ndim() != 4 || value.strides(3) != 1 || value.offset() % 16 != 0)
        return false;
    for (int axis = 0; axis < 3; ++axis)
        if (value.strides(axis) % 8 != 0)
            return false;
    return true;
}

bool mlx_sparse_block_gqa_supported(const array& query, const array& key, const array& value, int block_size) {
    if (query.ndim() != 4 || key.ndim() != 4 || value.shape() != key.shape() || key.shape(1) != 2 ||
        query.shape(3) != 256 || key.shape(3) != 256)
        return false;
    // The legacy non-NAX kernel is specialized for twelve query heads per KV head.
    return query.shape(1) == 24 || (query.shape(1) == 16 && block_size == 4 && sparse_block_nax_available() &&
                                    sparse_gqa_aligned(query) && sparse_gqa_aligned(key) && sparse_gqa_aligned(value));
}

array mlx_sparse_tree_attention(const array& query, const array& history_keys, const array& history_values,
                                const array& keys, const array& values, const array& scores,
                                std::span<const int> paths) {
    if (!mlx_sparse_block_gqa_supported(query, history_keys, history_values, 4) || !sparse_block_nax_available() ||
        query.shape(0) != 1 || query.shape(2) < 1 || query.shape(2) > 16 ||
        keys.shape() != Shape{1, 2, query.shape(2), 256} || values.shape() != keys.shape() ||
        history_keys.shape(0) != 1 || history_keys.dtype() != mlx::core::float16 ||
        history_values.dtype() != mlx::core::float16 || scores.ndim() != 4 || scores.dtype() != mlx::core::float32 ||
        scores.shape(0) != 1 || scores.shape(1) != query.shape(2) || scores.shape(3) < 512 || scores.shape(3) > 32768 ||
        paths.size() != 9 * query.shape(2))
        throw std::invalid_argument("invalid sparse tree attention geometry");
    const int count = query.shape(2), history = history_keys.shape(2), width = scores.shape(3);
    std::array<int, 20> params{history, 0, width, count};
    for (int i = 0; i < count; ++i) {
        const auto path = paths.subspan(i * 9, 9);
        if (path[0] < 1 || path[0] > 8 || path[path[0]] != i || (history + path[0]) / 4 > width ||
            std::ranges::any_of(path.subspan(1, path[0]), [i](int node) { return node < 0 || node > i; }))
            throw std::invalid_argument("invalid sparse tree path");
        params[4 + i] = (history + path[0]) / 4;
    }
    auto stream = mlx::core::default_stream(mlx::core::default_device());
    int items = 4;
    while (items * 256 < width)
        items *= 2;
    auto blocks = array(Shape{1, count, 512}, mlx::core::int32,
                        std::make_shared<SparseIndexerTopkPrimitive>(stream, scores.shape(2), items, params),
                        {mlx::core::contiguous(scores)});
    SparseBlockGqaParams config{.batch = 1,
                                .query_heads = query.shape(1),
                                .kv_heads = 2,
                                .queries = count,
                                .keys = history + count,
                                .selected_blocks = 512,
                                .gqa_factor = query.shape(1) / 2,
                                .query_offset = history,
                                .block_size = 4,
                                .scale = 1.f / 16};
    const auto dtype = mlx::core::float16;
    return array(Shape{1, count, config.query_heads, 256}, dtype,
                 std::make_shared<SparseBlockGqaPrimitive>(stream, config, dtype, true, true),
                 {typed_contiguous(query, dtype), history_keys, history_values, blocks, typed_contiguous(keys, dtype),
                  typed_contiguous(values, dtype), array(paths.data(), {count, 9}, mlx::core::int32)});
}

static array sparse_block_gqa_attention_impl(const array& query, const array& key, const array& value,
                                             const array& selected_blocks, int query_offset, int block_size,
                                             std::optional<float> scale, bool prefill) {
    const auto aligned = sparse_gqa_aligned;
    const Dtype attention_dtype = query.dtype() == mlx::core::bfloat16 && key.dtype() == mlx::core::bfloat16 &&
                                          value.dtype() == mlx::core::bfloat16
                                      ? mlx::core::bfloat16
                                      : mlx::core::float16;
    auto selected_query = typed_contiguous(query, attention_dtype);
    auto selected_key = key.dtype() == attention_dtype ? key : mlx::core::astype(key, attention_dtype);
    auto selected_value = value.dtype() == attention_dtype ? value : mlx::core::astype(value, attention_dtype);
    auto blocks = typed_contiguous(selected_blocks, mlx::core::int32);
    if (selected_query.ndim() != 4 || selected_key.ndim() != 4 || selected_value.shape() != selected_key.shape() ||
        blocks.ndim() != 3 || selected_query.shape(0) != selected_key.shape(0) ||
        selected_query.shape(0) != blocks.shape(0) || selected_query.shape(2) != blocks.shape(1) ||
        !mlx_sparse_block_gqa_supported(selected_query, selected_key, selected_value, block_size) ||
        blocks.shape(2) <= 0 || query_offset < 0 || query_offset + selected_query.shape(2) > selected_key.shape(2) ||
        block_size <= 0) {
        throw std::invalid_argument("unsupported selected-block sparse GQA geometry");
    }
    const float selected_scale = scale.value_or(1.0f / std::sqrt(256.0f));
    if (!std::isfinite(selected_scale)) {
        throw std::invalid_argument("selected-block sparse GQA scale must be finite");
    }
    SparseBlockGqaParams params{
        .batch = selected_query.shape(0),
        .query_heads = selected_query.shape(1),
        .kv_heads = selected_key.shape(1),
        .queries = selected_query.shape(2),
        .keys = selected_key.shape(2),
        .selected_blocks = blocks.shape(2),
        .gqa_factor = selected_query.shape(1) / selected_key.shape(1),
        .query_offset = query_offset,
        .block_size = block_size,
        .scale = selected_scale,
    };
    auto stream = mlx::core::default_stream(mlx::core::default_device());
    if (stream.device != mlx::core::Device::gpu) {
        throw std::invalid_argument("selected-block sparse GQA requires Metal");
    }

    const char* gather_setting = std::getenv("TYLOINFER_METAL_SPARSE_GQA_DECODE_GATHER");
    if (selected_query.shape(0) > 0 && selected_query.shape(2) > 0 && selected_query.shape(2) < (prefill ? 24 : 9) &&
        (prefill || gather_setting == nullptr || std::string(gather_setting) != "0")) {
        const int queries = selected_query.shape(2);
        const int rows = selected_query.shape(0) * queries;
        const int visible = query_offset + queries;
        const int complete = visible / block_size;
        const int valid_blocks = std::min(blocks.shape(2), complete);
        const int selected = valid_blocks * block_size + (queries == 1 ? visible % block_size : block_size - 1);
        const int decode_keys =
            params.selected_blocks * block_size + (queries == 1 ? visible % block_size : block_size - 1);
        if (!prefill && selected >= 1024 && sdpa_decode_partitions(stream, decode_keys, params.gqa_factor) > 0 &&
            aligned(selected_query) && aligned(selected_key) && aligned(selected_value)) {
            return array(Shape{params.batch, queries, params.query_heads, 256}, attention_dtype,
                         std::make_shared<SparseBlockGqaPrimitive>(stream, params, attention_dtype, true),
                         {selected_query, selected_key, selected_value, blocks});
        }
        if (selected > 0) {
            const Shape gathered_shape{rows, selected_key.shape(1), selected, 256};
            auto gathered = array::make_arrays({gathered_shape, gathered_shape, Shape{rows, 1, 1, selected}},
                                               {attention_dtype, attention_dtype, mlx::core::bool_},
                                               std::make_shared<SparseBlockGatherPrimitive>(
                                                   mlx::core::default_stream(mlx::core::default_device()),
                                                   attention_dtype, selected_key.shape(1), block_size,
                                                   std::array<int, 6>{selected_key.shape(2), selected, valid_blocks,
                                                                      queries, query_offset, blocks.shape(2)}),
                                               {selected_key, selected_value, blocks});
            auto query_rows = queries == 1 ? selected_query
                                           : mlx::core::reshape(mlx::core::transpose(selected_query, {0, 2, 1, 3}),
                                                                Shape{rows, selected_query.shape(1), 1, 256});
            auto output = mlx::core::fast::scaled_dot_product_attention(query_rows, gathered[0], gathered[1],
                                                                        selected_scale, "", gathered[2]);
            return mlx::core::reshape(output, Shape{selected_query.shape(0), queries, selected_query.shape(1), 256});
        }
    }

    if (params.gqa_factor == 8 ||
        (params.batch > 0 && params.queries >= (prefill ? 24 : 32) && block_size == 4 && sparse_block_nax_available() &&
         aligned(selected_query) && aligned(selected_key) && aligned(selected_value))) {
        if (params.gqa_factor == 12 && prefill && params.batch == 1 && params.queries >= 256 &&
            params.selected_blocks == 512 && attention_dtype == mlx::core::float16)
            return mlx_sparse_block_gqa_prefill_tiles(selected_query, selected_key, selected_value, blocks,
                                                      query_offset, selected_scale, attention_dtype);
        const int grid = checked_grid_product({params.queries, 64}, "sparse NAX query grid");
        const bool native_prefill = prefill && params.selected_blocks == 512 && query_offset >= 2047;
        return (native_prefill ? sparse_block_nax_prefill_kernel() : sparse_block_nax_kernel())(
                   {selected_query, selected_key, selected_value, blocks,
                    array({query_offset, params.keys, params.queries}, mlx::core::int32),
                    array({selected_scale}, mlx::core::float32)},
                   {Shape{params.batch, params.queries, params.query_heads, 256}}, {attention_dtype},
                   {grid, params.kv_heads, params.batch}, {64, 1, 1},
                   {{"T", attention_dtype}, {"GQA", params.gqa_factor}, {"TOPK", params.selected_blocks}}, std::nullopt,
                   false, {})
            .front();
    }

    selected_key = mlx::core::contiguous(selected_key);
    selected_value = mlx::core::contiguous(selected_value);
    return array(
        Shape{
            params.batch,
            params.queries,
            params.query_heads,
            256,
        },
        attention_dtype, std::make_shared<SparseBlockGqaPrimitive>(stream, params, attention_dtype),
        std::vector<array>{
            std::move(selected_query),
            std::move(selected_key),
            std::move(selected_value),
            std::move(blocks),
        });
}

array mlx_sparse_block_gqa_attention(const array& query, const array& key, const array& value,
                                     const array& selected_blocks, int query_offset, int block_size,
                                     std::optional<float> scale) {
    return sparse_block_gqa_attention_impl(query, key, value, selected_blocks, query_offset, block_size, scale, false);
}

array mlx_sparse_indexer_dot_scores(const array& query, const array& pooled_keys) {
    if (query.ndim() != 4 || pooled_keys.ndim() != 3 || query.shape(0) != pooled_keys.shape(0) ||
        query.shape(3) != pooled_keys.shape(2) || query.shape(1) < 1 || query.shape(1) > 8 || query.shape(2) < 1 ||
        query.shape(2) > 8 || query.shape(3) < 4 || query.shape(3) % 4 || query.shape(3) > 1024 ||
        pooled_keys.dtype() != mlx::core::float32 ||
        (query.dtype() != mlx::core::float16 && query.dtype() != mlx::core::bfloat16 &&
         query.dtype() != mlx::core::float32))
        throw std::invalid_argument("invalid small-row sparse indexer geometry");
    const Shape shape{query.shape(0), query.shape(1), query.shape(2), pooled_keys.shape(1)};
    if (!pooled_keys.shape(1))
        return mlx::core::zeros(shape, mlx::core::float32);
    static const auto kernel =
        mlx::core::fast::metal_kernel("tinfer_sparse_indexer_dot_scores", {"query", "keys"}, {"scores"}, R"METAL(
        const uint lane = thread_index_in_simdgroup;
        const uint key = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint rows = uint(query_shape[1]), count = uint(keys_shape[1]);
        if (key >= count) return;
        const uint batch = threadgroup_position_in_grid.y / rows;
        const uint row = threadgroup_position_in_grid.y % rows;
        const auto source = keys + (ulong(batch) * count + key) * DIM;
        float sums[HEADS] = {0.0f};
        for (uint column = lane * 4u; column < uint(DIM); column += 128u) {
            const float4 value(source[column], source[column + 1u], source[column + 2u], source[column + 3u]);
            for (uint head = 0; head < uint(HEADS); ++head) {
                const auto q = query + ((ulong(batch) * rows + row) * HEADS + head) * DIM + column;
                sums[head] += dot(value, float4(q[0], q[1], q[2], q[3]));
            }
        }
        for (uint head = 0; head < uint(HEADS); ++head) {
            const float sum = simd_sum(sums[head]);
            if (lane == 0u) scores[((ulong(batch) * rows + row) * HEADS + head) * count + key] = sum;
        }
        )METAL");
    return kernel({mlx::core::contiguous(query), mlx::core::contiguous(pooled_keys)}, {shape}, {mlx::core::float32},
                  {((pooled_keys.shape(1) + 3) / 4) * 128, query.shape(0) * query.shape(1), 1}, {128, 1, 1},
                  {{"T", query.dtype()}, {"HEADS", query.shape(2)}, {"DIM", query.shape(3)}}, std::nullopt, false, {})
        .front();
}

array mlx_sparse_indexer_head_scores(const array& query, const array& pooled_keys) {
    if (query.ndim() != 4 || pooled_keys.ndim() != 3 || query.shape(0) != pooled_keys.shape(0) ||
        query.shape(3) != pooled_keys.shape(2)) {
        throw std::invalid_argument("sparse index query and key dimensions disagree");
    }
    if (query.shape(1) >= 1 && query.shape(1) <= 8 && query.shape(2) <= 8 && query.shape(3) >= 4 &&
        query.shape(3) <= 1024 && query.shape(3) % 4 == 0 && pooled_keys.dtype() == mlx::core::float32)
        return mlx_sparse_indexer_dot_scores(query, pooled_keys);
    auto keys = mlx::core::transpose(mlx::core::astype(pooled_keys, mlx::core::float32), {0, 2, 1});
    return mlx::core::reshape(
        mlx::core::matmul(mlx::core::reshape(mlx::core::astype(query, mlx::core::float32),
                                             Shape{query.shape(0), query.shape(1) * query.shape(2), query.shape(3)}),
                          keys),
        Shape{query.shape(0), query.shape(1), query.shape(2), pooled_keys.shape(1)});
}

array mlx_sparse_indexer_weighted_scores(const array& query, const array& pooled_keys, const array& weights) {
    using namespace mlx::core;
    if (query.ndim() != 4 || pooled_keys.ndim() != 3 || query.shape(0) != pooled_keys.shape(0) ||
        query.shape(3) != pooled_keys.shape(2) ||
        weights.shape() != Shape{query.shape(0), query.shape(1), query.shape(2)})
        throw std::invalid_argument("sparse index weights do not match query heads");
    return sum(maximum(mlx_sparse_indexer_head_scores(query, pooled_keys), array(0.0f)) *
                   expand_dims(astype(weights, float32), -1),
               -2);
}

array mlx_qsa_prefill_attention(const array& query, const array& key, const array& value, const array& index_query,
                                const array& pooled_index_keys, int query_offset) {
    if (query.ndim() != 4 || key.ndim() != 4 || value.shape() != key.shape() || query.shape(0) != 1 ||
        query.shape(1) != 24 || query.shape(2) < 32 || query.shape(3) != 256 || key.shape(0) != 1 ||
        key.shape(1) != 2 || key.shape(3) != 256 ||
        (query.dtype() != mlx::core::float16 && query.dtype() != mlx::core::bfloat16 &&
         query.dtype() != mlx::core::float32) ||
        (key.dtype() != mlx::core::float16 && key.dtype() != mlx::core::bfloat16 &&
         key.dtype() != mlx::core::float32) ||
        value.dtype() != key.dtype() || index_query.shape() != Shape{1, query.shape(2), 4, 128} ||
        (index_query.dtype() != mlx::core::float16 && index_query.dtype() != mlx::core::bfloat16 &&
         index_query.dtype() != mlx::core::float32) ||
        pooled_index_keys.shape() != Shape{1, key.shape(2) / 4, 128} ||
        (pooled_index_keys.dtype() != mlx::core::float16 && pooled_index_keys.dtype() != mlx::core::bfloat16 &&
         pooled_index_keys.dtype() != mlx::core::float32) ||
        query_offset < 0 || query.shape(2) > key.shape(2) || query_offset != key.shape(2) - query.shape(2)) {
        throw std::invalid_argument("unsupported QSA prefill geometry or cache position");
    }
    const int tokens = query.shape(2);
    const int keys = key.shape(2);
    int dense_rows = std::min(tokens, std::max(0, 2048 - query_offset));
    if (tokens - dense_rows == 1)
        --dense_rows;
    std::vector<array> outputs;
    if (dense_rows > 0) {
        const int end = query_offset + dense_rows;
        auto queries = mlx::core::slice(query, Shape{0, 0, 0, 0}, Shape{1, 24, dense_rows, 256});
        auto keys = mlx::core::slice(key, Shape{0, 0, 0, 0}, Shape{1, 2, end, 256});
        auto values = mlx::core::slice(value, Shape{0, 0, 0, 0}, Shape{1, 2, end, 256});
        const auto aligned = [](const array& x) {
            return x.strides(3) == 1 && x.offset() % 16 == 0 && x.strides(1) % 8 == 0 && x.strides(2) % 8 == 0;
        };
        if (dense_rows >= 256 && sparse_block_nax_available() &&
            !(query.dtype() == mlx::core::bfloat16 && key.dtype() == mlx::core::bfloat16) && aligned(keys) &&
            aligned(values)) {
            outputs.push_back(mlx_sparse_block_gqa_prefill_tiles(
                mlx::core::astype(queries, mlx::core::float16), mlx::core::astype(keys, mlx::core::float16),
                mlx::core::astype(values, mlx::core::float16), std::nullopt, query_offset, 1.0f / std::sqrt(256.0f),
                mlx::core::promote_types(query.dtype(), key.dtype())));
        } else {
            auto dense = mlx::core::fast::scaled_dot_product_attention(queries, keys, values, 1.0f / std::sqrt(256.0f),
                                                                       "causal");
            outputs.push_back(mlx::core::transpose(dense, {0, 2, 1, 3}));
        }
        if (dense_rows == tokens)
            return outputs.front();
    }
    auto pooled = typed_contiguous(pooled_index_keys, index_query.dtype());
    const int chunk = keys <= 32768 ? 4096 : (keys <= 65536 ? 2048 : 1024);
    for (int start = dense_rows; start < tokens; start += chunk) {
        const int stop = std::min(tokens, start + chunk);
        const int offset = query_offset + start;
        auto index = mlx::core::slice(index_query, Shape{0, start, 0, 0}, Shape{1, stop, 4, 128});
        auto blocks = qsa_prefill_blocks(qsa_prefill_scores(index, pooled, offset), offset);
        auto queries = mlx::core::slice(query, Shape{0, 0, start, 0}, Shape{1, 24, stop, 256});
        outputs.push_back(sparse_block_gqa_attention_impl(queries, key, value, blocks, offset, 4, std::nullopt, true));
    }
    return outputs.size() == 1 ? outputs.front() : mlx::core::concatenate(outputs, 1);
}

array mlx_gather_selected_mla_rows(const array& cache, const array& indices) {
    using namespace mlx::core;
    if (cache.ndim() != 3 || indices.ndim() != 3 || cache.shape(0) != indices.shape(0))
        throw std::invalid_argument("invalid selected MLA rows");
    const int batch = cache.shape(0), tokens = indices.shape(1), dimension = cache.shape(2);
    if (batch == 1 && dimension == 576 && cache.dtype() == float16 && cache.shape(1) > 0 &&
        cache.strides(1) == dimension && cache.strides(2) == 1 && cache.offset() % 16 == 0 &&
        indices.dtype() == int32 && indices.size() > 0 &&
        indices.size() <= (std::numeric_limits<int>::max() - 127) / 32 && default_device() == Device::gpu) {
        // A SIMD group copies one latent row without broadcasting IDs across its channels.
        static const auto gather =
            fast::metal_kernel("tyloinfer_gather_mla_fp16_rows", {"cache", "indices"}, {"rows"}, R"METAL(
            const uint task = thread_position_in_grid.x / 32u;
            if (task >= uint(indices_shape[1]) * uint(indices_shape[2])) return;
            const uint lane = thread_index_in_simdgroup;
            const int key = clamp(indices[task], 0, int(cache_shape[1]) - 1);
            const auto source = reinterpret_cast<device const uint4*>(cache + ulong(key) * 576u);
            auto output = reinterpret_cast<device uint4*>(rows + ulong(task) * 576u);
            for (uint word = lane; word < 72u; word += 32u) output[word] = source[word];
            )METAL",
                               "", false, false);
        const int groups = (static_cast<int>(indices.size()) + 3) / 4;
        return gather({cache, contiguous(indices)}, {{1, tokens, indices.shape(2), dimension}}, {float16},
                      {groups * 128, 1, 1}, {128, 1, 1}, {}, std::nullopt, false, {})
            .front();
    }
    const auto safe_indices = maximum(indices, array(0, int32));
    const auto expanded_cache = broadcast_to(expand_dims(cache, 1), Shape{batch, tokens, cache.shape(1), dimension});
    const auto expanded_indices =
        broadcast_to(expand_dims(safe_indices, -1), Shape{batch, tokens, indices.shape(2), dimension});
    return take_along_axis(expanded_cache, expanded_indices, 2);
}

namespace {
array gathered_mla_sink_softmax(const array& scores, const array& mask, const array& sinks) {
    using namespace mlx::core;
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Safe;
        return fast::metal_kernel("tyloinfer_gathered_mla_sink_softmax", {"scores", "mask", "sinks"}, {"probabilities"},
                                  R"MSL(
            constexpr uint THREADS = 256;
            const uint task = threadgroup_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;
            const uint subgroup = simdgroup_index_in_threadgroup;
            const uint tid = thread_index_in_threadgroup;
            const uint heads = scores_shape[2];
            const uint keys = scores_shape[3];
            const float sink = float(sinks[task % heads]);
            const auto row = scores + ulong(task) * keys;
            const auto allowed = mask + ulong(task / heads) * keys;
            float values[TILES];
            float peak = -INFINITY;
            for (uint i = tid; i < keys; i += THREADS) {
                const float value = BOOLEAN_MASK ? (allowed[i] ? float(row[i]) : -INFINITY)
                    : float(row[i]) + float(allowed[i]);
                values[i / THREADS] = value;
                peak = max(peak, value);
            }
            threadgroup float maxima[8], sums[8];
            peak = simd_max(peak);
            if (lane == 0) maxima[subgroup] = peak;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            peak = sink;
            for (uint i = 0; i < 8; ++i) peak = max(peak, maxima[i]);
            float total = 0.f;
            for (uint i = tid; i < keys; i += THREADS) {
                const float exp_value = metal::exp(values[i / THREADS] - peak);
                values[i / THREADS] = exp_value;
                total += exp_value;
            }
            total = simd_sum(total);
            if (lane == 0) sums[subgroup] = total;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            total = metal::exp(sink - peak);
            for (uint i = 0; i < 8; ++i) total += sums[i];
            auto out = probabilities + ulong(task) * keys;
            for (uint i = tid; i < keys; i += THREADS) out[i] = half(values[i / THREADS] / total);
            )MSL",
                                  "", true, false, options);
    }();
    const int keys = scores.shape(-1), rows = static_cast<int>(scores.size() / keys);
    return kernel({scores, mask, sinks}, {scores.shape()}, {float16}, {rows * 256, 1, 1}, {256, 1, 1},
                  {{"TILES", (keys + 255) / 256}, {"BOOLEAN_MASK", mask.dtype() == bool_}}, std::nullopt, false, {})
        .front();
}

array mla_sink_probabilities(const array& scores, const array& mask, const array& sinks) {
    using namespace mlx::core;
    const auto logits = mask.dtype() == bool_
                            ? where(expand_dims(mask, 2), scores, array(-std::numeric_limits<float>::infinity()))
                            : scores + expand_dims(astype(mask, float32), 2);
    const auto sink_values = reshape(astype(sinks, float32), {1, 1, scores.shape(2)});
    const auto maximum = mlx::core::maximum(max(logits, -1), sink_values);
    const auto exponentials = exp(logits - expand_dims(maximum, -1));
    const auto denominator = sum(exponentials, -1) + exp(sink_values - maximum);
    return exponentials / expand_dims(denominator, -1);
}

array resident_mla_indexed_dot(const array& x, const array& kv, const array& ids, bool project_values) {
    using namespace mlx::core;
    static const auto kernel = fast::metal_kernel("tyloinfer_mla_indexed_nax", {"x", "kv", "ids"}, {"y"}, R"METAL(
        constexpr ushort heads = 32, tile_size = 32;
        constexpr ushort inner = PROJECT_VALUES ? 2048 : 576;
        constexpr ushort columns = PROJECT_VALUES ? 512 : 2048;
        const uint query = threadgroup_position_in_grid.y;
        const uint column = threadgroup_position_in_grid.x * tile_size;
        const uint lane = thread_index_in_simdgroup;
        const auto selection = ids + ulong(query) * 2048u;
        const auto lhs = x + ulong(query) * heads * inner;
        constexpr auto description = matmul2d_descriptor(heads, tile_size, tile_size, false, !PROJECT_VALUES, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<description, execution_simdgroup> op;
        threadgroup half tile[tile_size * tile_size];
        tensor<device half, dextents<int, 2>, tensor_inline> a(const_cast<device half*>(lhs),
            dextents<int, 2>(inner, heads));
        tensor<threadgroup half, dextents<int, 2>, tensor_inline> b(tile, dextents<int, 2>(tile_size, tile_size));
        auto right = b.template slice<tile_size, tile_size>(0, 0);
        auto left = a.template slice<tile_size, heads>(0, 0);
        auto accum = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
        for (ushort i = 0; i < accum.get_capacity(); ++i) accum[i] = 0.f;
        int key = 0;
        if constexpr (!PROJECT_VALUES)
            key = clamp(selection[column + lane], 0, kv_shape[1] - 1);
        for (uint offset = 0; offset < inner; offset += tile_size) {
            if constexpr (PROJECT_VALUES)
                key = clamp(selection[offset + lane], 0, kv_shape[1] - 1);
            const auto from = reinterpret_cast<device const half4*>(kv + ulong(key) * 576u +
                (PROJECT_VALUES ? column : offset));
            auto to = reinterpret_cast<threadgroup half4*>(tile + lane * tile_size);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < tile_size / 4u; ++i) to[i] = from[i];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            left = a.template slice<tile_size, heads>(offset, 0);
            op.run(left, right, accum);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (ushort i = 0; i < accum.get_capacity(); ++i) if (accum.is_valid_element(i)) {
            auto at = accum.get_multidimensional_index(i);
            y[(ulong(query) * heads + at[1]) * columns + column + at[0]] = half(accum[i]);
        }
        )METAL",
                                                  R"METAL(
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
        )METAL");
    const int columns = project_values ? 512 : 2048, queries = ids.shape(1);
    return kernel({contiguous(x), kv, ids}, {{1, queries, 32, columns}}, {float16}, {columns, queries, 1}, {32, 1, 1},
                  {{"PROJECT_VALUES", project_values}}, std::nullopt, false, {})
        .front();
}
} // namespace

void mlx_prepare_indexed_mla_prefill() {
    using namespace mlx::core;
    if (auto* preparation = MlxKernelPreparation::current();
        preparation && default_device() == Device::gpu && sparse_block_nax_available()) {
        preparation->collect([&] {
            const auto query = zeros({1, 16, 32, 576}, float16);
            const auto cache = zeros({1, 2048, 576}, float16);
            const auto indices = zeros({1, 16, 2048}, int32);
            const auto probabilities = zeros({1, 16, 32, 2048}, float16);
            preparation->add(resident_mla_indexed_dot(query, cache, indices, false));
            preparation->add(resident_mla_indexed_dot(probabilities, cache, indices, true));
        });
    }
}

array mlx_masked_dense_mla_attention(const array& query, const array& rows, const array& mask, const array& sinks,
                                     float scale, int value_dimension, const std::optional<array>& kv_lanes) {
    using namespace mlx::core;
    if (query.ndim() != 4 || rows.ndim() != 3 || rows.dtype() != float16 || rows.shape(1) <= 0 ||
        (kv_lanes ? kv_lanes->shape() != Shape{query.shape(0)} : query.shape(0) != rows.shape(0)) ||
        query.shape(3) != rows.shape(2) || mask.shape() != Shape{query.shape(0), query.shape(2), rows.shape(1)} ||
        mask.dtype() != bool_ || sinks.size() != static_cast<std::size_t>(query.shape(1)) || value_dimension <= 0 ||
        value_dimension > rows.shape(2))
        throw std::invalid_argument("invalid masked dense MLA geometry");
    const int batch = query.shape(0), heads = query.shape(1), tokens = query.shape(2);
    const int keys = rows.shape(1), dimension = rows.shape(2);
    const auto scaled = astype(transpose(query, {0, 2, 1, 3}), float32) * scale;
    const auto q = reshape(astype(scaled, float16), {batch, tokens * heads, dimension});
    const auto dot = [&](const array& a, const array& b) {
        return kv_lanes ? gather_mm(a, b, std::nullopt, kv_lanes) : matmul(a, b);
    };
    const auto scores = reshape(dot(q, transpose(rows, {0, 2, 1})), {batch, tokens, heads, keys});
    const auto probabilities = reshape(gathered_mla_sink_softmax(scores, mask, sinks), {batch, tokens * heads, keys});
    const auto values = slice(rows, {0, 0, 0}, {rows.shape(0), keys, value_dimension});
    return reshape(dot(probabilities, values), {batch, tokens, heads, value_dimension});
}

array mlx_gathered_mla_attention(const array& query, const array& rows, const array& mask, const array& sinks,
                                 float scale, int value_dimension, bool packed_queries) {
    if (query.ndim() != 4 || rows.ndim() != 4 || rows.shape(0) != query.shape(0) || rows.shape(1) != query.shape(2) ||
        rows.shape(3) != query.shape(3) || mask.shape() != Shape{rows.shape(0), rows.shape(1), rows.shape(2)} ||
        sinks.size() != static_cast<std::size_t>(query.shape(1)) || value_dimension <= 0 ||
        value_dimension > rows.shape(3) || !std::isfinite(scale) || scale <= 0)
        throw std::invalid_argument("invalid gathered sparse MLA geometry");
    const int batch = query.shape(0), heads = query.shape(1), tokens = query.shape(2);
    const int selected = rows.shape(2), dimension = rows.shape(3);
    const bool use_half = rows.dtype() == mlx::core::float16 && value_dimension < dimension &&
                          mlx::core::default_device() == mlx::core::Device::gpu;
    const auto dtype = use_half ? mlx::core::float16 : mlx::core::float32;
    auto gathered = mlx::core::astype(rows, dtype);
    auto query_values = mlx::core::astype(mlx::core::transpose(query, {0, 2, 1, 3}), mlx::core::float32);
    if (use_half && (batch == 2 || packed_queries) && tokens == 1 && selected == 2048 && dimension == 576 &&
        value_dimension == 512 && (heads == 32 || heads == 64)) {
        const auto scores = mlx::core::matmul(mlx::core::astype(query_values * scale, dtype),
                                              mlx::core::transpose(gathered, {0, 1, 3, 2}));
        const auto probabilities = gathered_mla_sink_softmax(scores, mask, sinks);
        const auto value = mlx::core::slice(gathered, {0, 0, 0, 0}, {batch, tokens, selected, value_dimension});
        return mlx::core::astype(mlx::core::matmul(probabilities, value), mlx::core::float32);
    }
    auto scores = use_half ? mlx::core::astype(mlx::core::matmul(mlx::core::astype(query_values * scale, dtype),
                                                                 mlx::core::transpose(gathered, {0, 1, 3, 2})),
                                               mlx::core::float32)
                           : mlx::core::matmul(query_values, mlx::core::transpose(gathered, {0, 1, 3, 2})) * scale;
    const auto probabilities = mla_sink_probabilities(scores, mask, sinks);
    const auto value = value_dimension == dimension
                           ? gathered
                           : mlx::core::slice(gathered, {0, 0, 0, 0}, {batch, tokens, selected, value_dimension});
    return mlx::core::astype(mlx::core::matmul(mlx::core::astype(probabilities, dtype), value), mlx::core::float32);
}

array mlx_sparse_selected_mla_attention(const array& query, const array& kv_cache, const array& selected_indices,
                                        const array& selected_mask, const array& sinks, std::optional<float> scale,
                                        int value_dimension) {
    const Dtype cache_dtype = kv_cache.dtype() == mlx::core::bfloat16 ? mlx::core::bfloat16 : mlx::core::float16;
    auto selected_query = typed_contiguous(query, mlx::core::float32);
    auto selected_cache = mlx::core::astype(kv_cache, cache_dtype);
    auto indices = typed_contiguous(selected_indices, mlx::core::int32);
    auto mask = typed_contiguous(selected_mask, mlx::core::float16);
    auto sink_logits = typed_contiguous(sinks, mlx::core::float32);
    if (selected_query.ndim() != 4 || selected_query.shape(0) <= 0 || selected_query.shape(1) <= 0 ||
        selected_query.shape(2) <= 0 || selected_query.shape(3) <= 0 || selected_cache.ndim() != 3 ||
        selected_cache.shape(0) != selected_query.shape(0) || selected_cache.shape(1) <= 0 ||
        selected_cache.shape(2) != selected_query.shape(3) || indices.ndim() != 3 ||
        indices.shape(0) != selected_query.shape(0) || indices.shape(1) != selected_query.shape(2) ||
        indices.shape(2) <= 0 || indices.shape(2) % 32 != 0 || mask.shape() != indices.shape() ||
        sink_logits.size() != static_cast<std::size_t>(selected_query.shape(1))) {
        throw std::invalid_argument("unsupported selected-token sparse MLA geometry");
    }
    const int heads = selected_query.shape(1);
    const int dimension = selected_query.shape(3);
    if (!value_dimension)
        value_dimension = dimension;
    if (value_dimension < 1 || value_dimension > dimension)
        throw std::invalid_argument("selected-token sparse MLA value width exceeds the key width");
    const float selected_scale = scale.value_or(1.0f / std::sqrt(static_cast<float>(dimension)));
    if (!std::isfinite(selected_scale) || selected_scale <= 0.0f) {
        throw std::invalid_argument("selected-token sparse MLA scale must be finite and positive");
    }
    const int queries = selected_query.shape(2);
    if (selected_query.shape(0) == 1 && heads == 32 && dimension == 576 && value_dimension == 512 && queries >= 16 &&
        queries <= 64 && indices.shape(2) == 2048 && selected_cache.dtype() == mlx::core::float16 &&
        selected_cache.strides(1) == dimension && selected_cache.strides(2) == 1 && selected_cache.offset() % 16 == 0 &&
        mlx::core::default_device() == mlx::core::Device::gpu && sparse_block_nax_available()) {
        using namespace mlx::core;
        // Stage only the selected tile inside each matrix product.
        const auto q = astype(transpose(selected_query, {0, 2, 1, 3}) * selected_scale, float16);
        const auto scores = astype(resident_mla_indexed_dot(q, selected_cache, indices, false), float32);
        const auto probabilities = astype(mla_sink_probabilities(scores, mask, sink_logits), float16);
        return astype(resident_mla_indexed_dot(probabilities, selected_cache, indices, true), float32);
    }
    if (heads != 64 || dimension != 512 || value_dimension != dimension) {
        // The gather accepts strides. Materializing a cache view here would copy all
        // historical rows before reading only the selected ones.
        return mlx_gathered_mla_attention(selected_query, mlx_gather_selected_mla_rows(selected_cache, indices), mask,
                                          sink_logits, selected_scale, value_dimension);
    }
    selected_cache = mlx::core::contiguous(selected_cache);
    constexpr int kHeads = 64;
    constexpr int kDimension = 512;
    SparseSelectedMlaParams params{
        .batch = selected_query.shape(0),
        .queries = selected_query.shape(2),
        .keys = selected_cache.shape(1),
        .selected = indices.shape(2),
        .scale = selected_scale,
    };
    if (params.queries < 32) {
        const array scale_parameter({selected_scale}, mlx::core::float32);
        const Shape output_shape{
            params.batch,
            params.queries,
            kHeads,
            kDimension,
        };
        const TemplateArgs templates{};
        // The decode kernel already maps query rows independently and keeps
        // the same 32-lane dot/softmax/value reduction as M=1. Use it for
        // DSpark's M=2..6 verifier blocks as well; the former short-prefill
        // kernel used eight times as many threads and changed reduction order.
        const bool decode_consistent = params.queries <= 6;
        const int grid = decode_consistent ? checked_grid_product({params.batch, params.queries, 16, 128},
                                                                  "selected-token sparse MLA decode grid")
                                           : checked_grid_product({params.batch, params.queries, kHeads, 256},
                                                                  "selected-token sparse MLA short-query grid");
        auto outputs = (decode_consistent ? sparse_selected_mla_decode_kernel() : sparse_selected_mla_short_kernel())(
            {
                selected_query,
                selected_cache,
                indices,
                mask,
                sink_logits,
                scale_parameter,
            },
            {output_shape}, {mlx::core::float32}, {grid, 1, 1}, {decode_consistent ? 128 : 256, 1, 1}, templates,
            std::nullopt, false, {});
        return std::move(outputs.front());
    }
    auto attention_query = typed_contiguous(selected_query, cache_dtype);
    auto attention_sinks = typed_contiguous(sink_logits, cache_dtype);
    auto stream = mlx::core::default_stream(mlx::core::default_device());
    if (stream.device != mlx::core::Device::gpu) {
        throw std::invalid_argument("selected-token sparse MLA requires Metal");
    }
    return array(Shape{params.batch, params.queries, kHeads, kDimension}, cache_dtype,
                 std::make_shared<SparseSelectedMlaPrimitive>(stream, params, cache_dtype),
                 std::vector<array>{
                     std::move(attention_query),
                     std::move(selected_cache),
                     std::move(indices),
                     std::move(mask),
                     std::move(attention_sinks),
                 });
}

array mlx_sparse_circular_mla_attention(const array& query, const array& local_kv,
                                        const std::optional<array>& pooled_kv, int pool_len, const array& topk,
                                        const array& sinks, int query_offset, int pool_ratio, int local_window,
                                        std::optional<float> scale) {
    constexpr int kHeads = 64;
    constexpr int kDimension = 512;
    const Dtype cache_dtype =
        local_kv.dtype() == mlx::core::bfloat16 && (!pooled_kv || pooled_kv->dtype() == mlx::core::bfloat16)
            ? mlx::core::bfloat16
            : mlx::core::float16;
    auto selected_query = typed_contiguous(query, cache_dtype);
    auto local = typed_contiguous(local_kv, cache_dtype);
    auto pool = pooled_kv ? typed_contiguous(*pooled_kv, cache_dtype) : local;
    auto selected_topk = typed_contiguous(topk, mlx::core::int32);
    auto sink_logits = typed_contiguous(sinks, cache_dtype);
    if (selected_query.ndim() != 4 || selected_query.shape(0) <= 0 || selected_query.shape(1) != kHeads ||
        selected_query.shape(2) < 2 || selected_query.shape(3) != kDimension || local.ndim() != 3 ||
        local.shape(0) != selected_query.shape(0) || local.shape(1) < selected_query.shape(2) ||
        local.shape(2) != kDimension || pool.ndim() != 3 || pool.shape(0) != selected_query.shape(0) ||
        pool.shape(2) != kDimension || pool_len < 0 || pool_len > pool.shape(1) || selected_topk.ndim() != 3 ||
        selected_topk.shape(0) != selected_query.shape(0) || selected_topk.shape(1) != selected_query.shape(2) ||
        (pool_len > 0 && selected_topk.shape(2) <= 0) || sink_logits.size() != kHeads || query_offset < 0 ||
        pool_ratio <= 0 || local_window <= 0) {
        throw std::invalid_argument("unsupported circular multi-query sparse MLA geometry");
    }
    const float selected_scale = scale.value_or(1.0f / std::sqrt(static_cast<float>(kDimension)));
    if (!std::isfinite(selected_scale) || selected_scale <= 0.0f) {
        throw std::invalid_argument("circular multi-query sparse MLA scale must be finite and positive");
    }
    SparseCircularMlaParams params{
        .batch = selected_query.shape(0),
        .queries = selected_query.shape(2),
        .local_length = local.shape(1),
        .pool_capacity = pool.shape(1),
        .pool_length = pool_len,
        .topk = selected_topk.shape(2),
        .local_window = local_window,
        .pool_ratio = pool_ratio,
        .query_offset = query_offset,
        .scale = selected_scale,
    };
    auto stream = mlx::core::default_stream(mlx::core::default_device());
    if (stream.device != mlx::core::Device::gpu) {
        throw std::invalid_argument("circular multi-query sparse MLA requires Metal");
    }
    return array(Shape{params.batch, params.queries, kHeads, kDimension}, cache_dtype,
                 std::make_shared<SparseCircularMlaPrimitive>(stream, params, cache_dtype),
                 std::vector<array>{
                     std::move(selected_query),
                     std::move(local),
                     std::move(pool),
                     std::move(selected_topk),
                     std::move(sink_logits),
                 });
}

array mlx_sparse_circular_mla_decode_attention(const array& query, const array& local_kv,
                                               const std::optional<array>& pooled_kv, int pool_len, const array& topk,
                                               const array& sinks, int sequence_length, int pool_ratio,
                                               int local_window, std::optional<float> scale) {
    constexpr int kHeads = 64;
    constexpr int kDimension = 512;
    const Dtype cache_dtype =
        local_kv.dtype() == mlx::core::bfloat16 && (!pooled_kv || pooled_kv->dtype() == mlx::core::bfloat16)
            ? mlx::core::bfloat16
            : mlx::core::float16;
    auto selected_query = typed_contiguous(query, mlx::core::float32);
    auto local = typed_contiguous(local_kv, cache_dtype);
    auto selected_topk = typed_contiguous(topk, mlx::core::int32);
    auto sink_logits = typed_contiguous(sinks, mlx::core::float32);
    auto pool = pooled_kv ? typed_contiguous(*pooled_kv, cache_dtype) : local;
    if (selected_query.ndim() != 4 || selected_query.shape(0) <= 0 || selected_query.shape(1) != kHeads ||
        selected_query.shape(2) != 1 || selected_query.shape(3) != kDimension ||
        local.shape() != Shape{selected_query.shape(0), local_window, kDimension} || pool.ndim() != 3 ||
        pool.shape(0) != selected_query.shape(0) || pool.shape(2) != kDimension || pool_len < 0 ||
        pool_len > pool.shape(1) || selected_topk.ndim() != 3 || selected_topk.shape(0) != selected_query.shape(0) ||
        selected_topk.shape(1) != 1 || sink_logits.size() != kHeads || sequence_length <= 0 || pool_ratio <= 0 ||
        local_window <= 0) {
        throw std::invalid_argument("unsupported circular sparse MLA decode geometry");
    }
    const float selected_scale = scale.value_or(1.0f / std::sqrt(static_cast<float>(kDimension)));
    if (!std::isfinite(selected_scale) || selected_scale <= 0.0f) {
        throw std::invalid_argument("circular sparse MLA decode scale must be finite and positive");
    }
    const int batch = selected_query.shape(0);
    const int topk_count = selected_topk.shape(2);
    const int grid = checked_grid_product({batch, 16, 128}, "circular sparse MLA decode grid");
    const array scale_parameter({selected_scale}, mlx::core::float32);
    const array decode_parameters({sequence_length, pool_len, topk_count}, mlx::core::int32);
    auto outputs = sparse_circular_mla_decode_kernel()(
        {
            selected_query,
            local,
            pool,
            selected_topk,
            sink_logits,
            scale_parameter,
            decode_parameters,
        },
        {Shape{batch, 1, kHeads, kDimension}}, {mlx::core::float32}, {grid, 1, 1}, {128, 1, 1},
        {
            {"RATIO", pool_ratio},
            {"WINDOW", local_window},
        },
        std::nullopt, false, {});
    return std::move(outputs.front());
}

} // namespace tyloi::metal
