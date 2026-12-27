#pragma once

#include "engine/models/source/model.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4_exp/factory.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include <cuda_runtime_api.h>
#include <optional>
#include <string>

namespace model_optimization {
using namespace tyloi;

struct PackageSource final : ModelSource {
    std::vector<std::filesystem::path> paths;
    std::unordered_map<std::string, std::string> properties;
    std::vector<TensorMetadata> records;
    std::vector<std::string> blobs;
    std::string_view architecture() const noexcept override;
    std::optional<ModelGraph> model_graph() const override;
    const std::vector<std::filesystem::path>& source_paths() const noexcept override;
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override;
    const std::vector<TensorMetadata>& tensors() const noexcept override;
    const TensorMetadata* find_tensor(std::string_view) const noexcept override;
    void read_range_into(std::string_view, std::uint64_t, std::byte*, std::size_t) const override;
    const std::vector<std::string>& assets() const noexcept override;
    bool has_asset(std::string_view) const noexcept override;
    std::vector<std::byte> read_asset(std::string_view) const override;
};

struct PackageEnvironment {
    std::string name;
    std::optional<std::string> saved;
    explicit PackageEnvironment(const char* key);
    void set(const char* value) const;
    ~PackageEnvironment();
};

struct SelectionEnvironment {
    std::optional<std::string> saved;
    SelectionEnvironment();
    static void set(const char* value);
    ~SelectionEnvironment();
};

void require(bool condition, const char* message);
Tensor values(std::vector<int64_t> shape, ScalarType dtype);
void same(const Tensor& actual, const Tensor& expected);
void reference_routed_q8(ggml_type type, const uint64_t* addresses, uint64_t stride, int experts, int rows, int columns,
                         const DenseTensor& ids, const DenseTensor& groups, int tokens, int routes,
                         const DenseTensor& input, bool routed_input, DenseTensor& output, cudaStream_t stream,
                         bool preserve_missing = false);
Tensor random_values(std::vector<int64_t> shape, ScalarType dtype, unsigned seed);
void close(const Tensor& actual, const Tensor& expected);
Tensor quantized_residual_weight(int rows, int columns, ggml_type type, unsigned seed = 0);
void close_affine_projection(const Tensor& actual, const Tensor& expected);
void close_gate_hidden(const Tensor& actual, const Tensor& expected);

void test_gguf_mmq_preparation();
void test_gguf_dense_direct();
void test_residual_admission();
void test_moe_hc_chain(const models::qwen4::Layer& layer);
void test_residual_operator(const models::qwen4::Layer& layer);
void test_verification_residual(const models::qwen4::Layer& layer);
void test_residual_dense_up(const models::qwen4::Layer& layer);
void test_down(const models::qwen4::Layer& layer);
void test_gate_up(const models::qwen4::Layer& layer);
void test_residual_input();
void test_residual_mix();
void test_router_projection(const models::qwen4::Layer& optimized_layer);
void test_tq_residual(models::qwen4::Model& model);
void test_tq_prefill(models::qwen4::Model& model);
void test_tq_decode();
void test_tq_wide();
void test_tq_fixed(ops::ExpertFixed override);
void test_tq_shared_scale(ops::SharedExpertScale function);

} // namespace model_optimization
