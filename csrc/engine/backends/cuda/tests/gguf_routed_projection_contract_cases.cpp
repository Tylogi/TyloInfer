#include "engine/weights/loader.h"
#include "tq_projection_cases.h"

#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "memory_tensor_source.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/residency.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"

#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::cuda::test {
namespace gguf_routed_projection_contract_detail {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct HostBudget {
    std::optional<std::string> previous = env_value("TYLOINFER_MOE_HOST_CACHE_BYTES");
    HostBudget() { env_set("TYLOINFER_MOE_HOST_CACHE_BYTES", "65536"); }
    ~HostBudget() {
        if (previous)
            env_set("TYLOINFER_MOE_HOST_CACHE_BYTES", previous->c_str());
        else
            env_clear("TYLOINFER_MOE_HOST_CACHE_BYTES");
    }
};

struct Bank {
    static constexpr std::int64_t experts = 3, output = 7, width = 256, routes = 3;
    MemoryTensorSource source;
    std::vector<float> decoded;

    Bank() : decoded(experts * output * width) {
        const auto stride = ggml_row_size(GGML_TYPE_Q4_0, width);
        source.bytes.resize(experts * output * stride);
        source.records[0] = {"bank", "GGUF_Q4_0", "GGUF_Q4_0", std::vector<std::int64_t>{experts, output, width},
                             source.bytes.size()};
        // Retain the original aggregate fixture's wire bytes and CPU oracle.
        for (std::size_t i = 0; i < source.bytes.size(); ++i)
            source.bytes[i] = static_cast<std::uint8_t>((i * 29 + i / 11 + 7) & 63);
        for (std::int64_t row = 0; row < experts * output; ++row)
            dequantize_row_q4_0(reinterpret_cast<const block_q4_0*>(source.bytes.data() + row * stride),
                                decoded.data() + row * width, width);
    }
};

DenseTensor input(std::int64_t tokens, bool routed, Device device) {
    const auto shape = routed ? std::vector<std::int64_t>{tokens, Bank::routes, Bank::width}
                              : std::vector<std::int64_t>{tokens, Bank::width};
    auto host = cuda::empty(shape, TensorOptions{}.device(kCPU).dtype(kFloat32));
    for (std::int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = std::sin(float(i) * .17f) * .1f;
    return host.to(device);
}

DenseTensor ids(std::int64_t tokens, int rotation, Device device) {
    auto host = cuda::empty({tokens, Bank::routes}, TensorOptions{}.device(kCPU).dtype(kInt64));
    for (std::int64_t slot = 0; slot < host.numel(); ++slot)
        host.data_ptr<std::int64_t>()[slot] = (slot + rotation) % Bank::experts;
    return host.to(device);
}

void check(const DenseTensor& result, const DenseTensor& input, const DenseTensor& ids, const Bank& bank) {
    require(result.sizes().vec() == std::vector<std::int64_t>{input.size(0), Bank::routes, Bank::output},
            "public routed projection changed its token/route/output dimensions");
    const auto actual = result.to(kCPU, kFloat32).contiguous();
    const auto activation = input.to(kCPU).contiguous();
    const auto selected = ids.to(kCPU).contiguous();
    for (std::int64_t slot = 0; slot < selected.numel(); ++slot) {
        const auto expert = selected.data_ptr<std::int64_t>()[slot];
        const auto* x = activation.data_ptr<float>() + (input.dim() == 3 ? slot : slot / Bank::routes) * Bank::width;
        for (std::int64_t row = 0; row < Bank::output; ++row) {
            const auto* weight = bank.decoded.data() + (expert * Bank::output + row) * Bank::width;
            double expected = 0., magnitude = 0.;
            for (std::int64_t column = 0; column < Bank::width; ++column) {
                const auto value = double(weight[column]) * x[column];
                expected += value;
                magnitude += std::abs(value);
            }
            const auto value = actual.data_ptr<float>()[slot * Bank::output + row];
            // Keep the legacy independent FP64 accumulation and its bound.
            require(std::isfinite(value) && std::abs(double(value) - expected) < magnitude * .008 + 1e-6,
                    "public routed projection changed selected expert arithmetic");
        }
    }
}

} // namespace gguf_routed_projection_contract_detail

void verify_gguf_routed_projection_contract(Executor& executor) {
    using namespace gguf_routed_projection_contract_detail;
    const HostBudget host_budget;
    const Device device(kCUDA, mfq_current_cuda_device());
    const Bank fixture;
    Residency owner;
    owner.begin_load();
    owner.configure(8192, {}, false, {});
    const auto loaded = tyloi::weights::Loader(fixture.source, owner, {}, {.target = device})
                            .routed("bank", 0, Bank::experts, Bank::output, Bank::width, "gate");
    const auto* images = weights::expert_images(loaded, device);
    require(images && images->cache && !images->resident_addresses.defined(),
            "routed projection fixture bypassed the shared streamed image provider");
    const auto project = executor.projector(Executor::current_ffn());
    for (const std::size_t budget : {std::size_t{8192}, std::size_t{0}}) {
        executor.drain();
        owner.resize(budget);
        for (const int tokens : {1, 2, 4, 5, 8, 64})
            for (const bool routed : {false, true}) {
                const auto x = input(tokens, routed, device);
                const auto selected = ids(tokens, 0, device);
                check(project.run(loaded, x, selected), x, selected, fixture);
            }
        for (const int rotation : {1, 2}) {
            const auto x = input(2, false, device);
            const auto selected = ids(2, rotation, device);
            check(project.run(loaded, x, selected), x, selected, fixture);
        }
        require(images->cache->budget() == budget, "public routed projection ignored its resized device cache budget");
        if (!budget)
            require(images->cache->resident_bytes() == 0,
                    "zero-budget routed projection retained temporary images as resident weights");
    }
    std::cout << "Public GGUF routed projection: seven-row tail, M1/2/4/5/8/64, token/route-major, FP64 oracle and "
                 "zero-budget rotation PASS\n";
}

} // namespace tyloi::cuda::test
