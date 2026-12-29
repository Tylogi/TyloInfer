#include "routed_expert_cases.h"

#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/ops/host_experts.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/ffn/experts/gguf_cpu.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace tyloi::cuda::test {
namespace routed_host_execution_detail {

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

void workers() {
    // rows() is synchronous in the shared runtime: a failed call must join
    // every worker before propagating the exception and accepting more work.
    cpu::ExpertPool pool(2, false);
    std::atomic<int> active{0};
    HostParallelProfile failed;
    bool propagated = false;
    try {
        pool.rows(
            256,
            [&](std::int64_t, std::int64_t) {
                struct Running {
                    std::atomic<int>& count;
                    explicit Running(std::atomic<int>& value) : count(value) { ++count; }
                    ~Running() { --count; }
                } running(active);
                throw std::invalid_argument("injected expert worker failure");
            },
            &failed, false);
    } catch (const std::invalid_argument& error) {
        propagated = std::string_view(error.what()) == "injected expert worker failure";
    }
    require(propagated && failed.failed && active == 0, "shared CPU workers did not join and propagate a failed batch");
    std::array<std::atomic<int>, 256> completed{};
    for (int batch = 0; batch < 32; ++batch) {
        auto owner = std::make_shared<int>(batch);
        const std::weak_ptr<int> lifetime = owner;
        HostParallelProfile profile;
        pool.rows(
            completed.size(),
            [owner, &completed](std::int64_t begin, std::int64_t end) {
                for (auto row = begin; row < end; ++row)
                    ++completed[row];
            },
            &profile, false);
        owner.reset();
        require(profile.rows == completed.size() && !profile.failed && lifetime.expired(),
                "shared CPU workers retained a completed callback or failed to recover");
    }
    for (const auto& count : completed)
        require(count == 32, "shared CPU workers lost or repeated rows after an exception");
}

} // namespace routed_host_execution_detail

void verify_routed_host_execution(int device) {
    using namespace routed_host_execution_detail;
    workers();
    constexpr int width = 256, experts = 2, tokens = 2, routes = 2;
    std::weak_ptr<weights::RoutedExpertCache> cache_lifetime;
    {
        auto cache = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
        cache_lifetime = cache;
        std::array<std::shared_ptr<GgmlExpertBank>, 3> banks;
        std::array<std::shared_ptr<std::vector<std::byte>>, 3> sources;
        for (int role = 0; role < 3; ++role) {
            auto bank = std::make_shared<GgmlExpertBank>();
            bank->cache = cache;
            bank->target = Device(kCUDA, device);
            bank->experts = experts;
            bank->name = role == 0 ? "host.gate" : role == 1 ? "host.up" : "host.down";
            bank->placement = weights::RoutedSourcePlacement::host_only;
            bank->image.type = role == 2 ? GGML_TYPE_IQ4_NL : GGML_TYPE_IQ3_XXS;
            bank->image.out = bank->image.neuron_len = width;
            bank->image.row_bytes = ggml_row_size(bank->image.type, width);
            bank->expert_bytes = width * bank->image.row_bytes;
            auto source = std::make_shared<std::vector<std::byte>>(bank->total_bytes());
            for (std::size_t i = 0; i < source->size(); ++i)
                (*source)[i] = std::byte((i * 29 + i / 11 + 7) & 63);
            bank->source_id =
                cache->register_source(bank,
                                       [source](std::uint64_t offset, std::byte* target, std::size_t bytes) {
                                           if (offset > source->size() || bytes > source->size() - offset)
                                               throw std::out_of_range("host expert fixture read");
                                           std::memcpy(target, source->data() + offset, bytes);
                                       },
                                       {});
            sources[role] = std::move(source);
            banks[role] = std::move(bank);
        }
        const std::array<const GgmlExpertBank*, 3> views{banks[0].get(), banks[1].get(), banks[2].get()};
        require(gguf::HostExpertMath::supports(views, tokens),
                "host expert fixture requires the public IQ3/IQ4 CPU arithmetic capability");
        RoutedHostBuffers buffers(tokens, routes, width, width);
        for (int i = 0; i < tokens * width; ++i)
            buffers.input.data_ptr<float>()[i] = .1f * std::sin(i * .173f);
        const std::array<std::int64_t, 4> ids{0, 1, 0, 1};
        std::array<float, std::size_t{tokens} * routes * width> expected{};
        const auto dispatch = cpu::gguf::projection_dispatch();
        for (int pair = 0; pair < tokens * routes; ++pair) {
            std::vector<std::byte> packed(cpu::gguf::input_bytes(width));
            std::vector<std::byte> packed_hidden(cpu::gguf::hidden_bytes(width, banks[2]->image.type));
            std::array<float, width> gate{}, up{}, hidden{};
            cpu::gguf::quantize_input(buffers.input.data_ptr<float>() + pair / routes * width, packed.data(), width);
            const auto project = [&](int role, const void* input, float* output) {
                const auto& bank = *banks[role];
                const cpu::gguf::Projection projection{
                    reinterpret_cast<const std::uint8_t*>(sources[role]->data() + bank.offset(ids[pair])),
                    bank.image.row_bytes, bank.image.type, width, width};
                cpu::gguf::project(projection, &input, 1, &output, 0, width, dispatch);
            };
            project(0, packed.data(), gate.data());
            project(1, packed.data(), up.data());
            cpu::gguf::swiglu(gate.data(), up.data(), hidden.data(), width, true, 0);
            cpu::gguf::quantize_hidden(hidden.data(), packed_hidden.data(), width, banks[2]->image.type);
            project(2, packed_hidden.data(), expected.data() + pair * width);
        }
        const auto baseline = tensor_host_bytes.load();
        {
            gguf::HostExpertMath math(buffers, views);
            std::array<float, expected.size()> first{};
            for (int batch = 0; batch < 32; ++batch) {
                std::fill_n(buffers.values.data_ptr<float>(), expected.size(), -13.f);
                std::vector<std::int64_t> missing{0, 1};
                require(math.select(ids, missing, experts) == experts && missing.empty(),
                        "host expert selection lost complete images or repeated route slots");
                math.run();
                for (int row = 0; row < tokens; ++row)
                    require(buffers.masks.data_ptr<std::uint32_t>()[row] == 3,
                            "host expert completion omitted a duplicate router slot");
                for (std::size_t i = 0; i < expected.size(); ++i) {
                    const auto value = buffers.values.data_ptr<float>()[i];
                    require(std::isfinite(value) && std::isfinite(expected[i]) &&
                                std::abs(value - expected[i]) <= std::max(1e-6f, std::abs(expected[i]) * 4e-6f),
                            "host expert worker output differs from serial IQ3/IQ4 arithmetic");
                    if (!batch)
                        first[i] = value;
                    else
                        require(value == first[i], "host expert repeated batches changed output");
                }
            }
            std::vector<std::int64_t> missing{0, 1};
            require(math.select(ids, missing, 0) == 0 && missing.size() == experts,
                    "zero CPU quota consumed expert routes");
            math.run();
            for (int row = 0; row < tokens; ++row)
                require(buffers.masks.data_ptr<std::uint32_t>()[row] == 0, "zero CPU quota retained completion masks");
        }
        require(tensor_host_bytes.load() == baseline, "host expert math retained charged scratch after destruction");
        const auto before = cache->timings();
        cache->record_cpu_execution(1, 1234567);
        cache->record_cpu_observation(true, 7654321);
        const auto after = cache->timings();
        require(after.cpu_math_ns - before.cpu_math_ns == 1234567 && after.cpu_wait_ns - before.cpu_wait_ns == 7654321,
                "lightweight routed timings lost execution costs");
        for (const auto& [name, value] : cache->metrics()) {
            if (name == "expert_cpu_math_ms")
                require(std::abs(value - double(after.cpu_math_ns) / 1e6) < 1e-8,
                        "routed CPU time differs between diagnostic and resource counters");
            if (name == "expert_cpu_extra_wait_ms")
                require(std::abs(value - double(after.cpu_wait_ns) / 1e6) < 1e-8,
                        "routed wait time differs between diagnostic and resource counters");
        }
    }
    require(cache_lifetime.expired(), "host expert jobs retained their cache after completion");
    std::cout << "public CPU expert workers: exception recovery, 32 IQ3/IQ4 batches, duplicate slots, scratch/owner "
                 "release PASS\n";
}

} // namespace tyloi::cuda::test
