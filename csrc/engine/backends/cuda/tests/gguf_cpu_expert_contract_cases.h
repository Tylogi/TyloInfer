#pragma once

#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include <array>
#include <optional>
#include <vector>

namespace tyloi::cuda {
struct RoutedReplayProfile;
namespace test {

void verify_gguf_cpu_expert_contract();
void verify_gguf_cpu_auto_balance_contract();

namespace gguf_cpu_expert_contract_detail {
constexpr int width = 256, routes = 3;
struct Environment {
    static constexpr std::array names{"TYLOINFER_ROUTED_RESIDENT_OVERLAP", "TYLOINFER_MOE_RAM_PCIE_FRACTION",
                                      "TYLOINFER_TRACE_MOE_SERVE", "TYLOINFER_ROUTED_GRAPH_DMA"};
    std::array<std::optional<std::string>, names.size()> saved;

    Environment();
    ~Environment();
    void fraction(const char* value) const;
    void native_dma(bool enable) const;
};

struct ProfileScope {
    RoutedReplayProfile* previous;
    explicit ProfileScope(RoutedReplayProfile& profile);
    ~ProfileScope();
};

struct Fixture {
    Device device;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::array<std::shared_ptr<GgmlExpertBank>, 3> banks;
    std::array<std::shared_ptr<std::vector<std::byte>>, 3> images;
    std::array<Tensor, 2> gate_up, shared_gate_up;
    Tensor down, shared_down, shared_gate;

    Fixture(Device target, ggml_type down_type, ggml_type gate_type = GGML_TYPE_IQ2_XS,
            ggml_type up_type = GGML_TYPE_IQ3_XXS);
    std::array<const GgmlExpertBank*, 3> views() const;
    void resident_expert_zero();
    DenseTensor forward(const DenseTensor& input, const DenseTensor& ids, const DenseTensor& scores);
};

using Values = std::vector<float>;
DenseTensor input_for(int rows, Device device);
std::vector<std::int32_t> pattern_ids(int rows, int pattern);
void write_ids(DenseTensor& target, const std::vector<std::int32_t>& ids);
Values cpu_pairs(const Fixture& fixture, const DenseTensor& input, const std::vector<std::int32_t>& ids);

} // namespace gguf_cpu_expert_contract_detail
} // namespace test
} // namespace tyloi::cuda
