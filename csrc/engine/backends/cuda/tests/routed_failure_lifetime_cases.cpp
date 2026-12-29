#include "engine/ops/ffn.h"
#include "routed_expert_cases.h"

#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/admission_support.h"
#include "engine/backends/cuda/executor/residency/admission_exchange.h"
#include "engine/backends/cuda/executor/residency/admission_plan.h"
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
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "routed_resident_overlap_cases.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/residency.h"
#include "engine/weights/loader.h"
#include "engine/weights/layout/prefetch.h"

#include <atomic>
#include <future>
#include <thread>

namespace tyloi::cuda::test {
namespace routed_failure_detail {
using resident_overlap_detail::require;

struct Environment {
    const std::array<const char*, 3> names{"TYLOINFER_MOE_HOST_CACHE_BYTES", "TYLOINFER_MOE_DIRECT_RAM",
                                           "TYLOINFER_MOE_RAM_PCIE_FRACTION"};
    std::array<std::optional<std::string>, 3> prior;
    Environment() {
        for (std::size_t i = 0; i < names.size(); ++i)
            prior[i] = env_value(names[i]);
        env_set(names[0], "1048576");
        env_set(names[1], "0");
        env_set(names[2], "1");
    }
    ~Environment() {
        for (std::size_t i = 0; i < names.size(); ++i)
            if (prior[i])
                env_set(names[i], prior[i]->c_str());
            else
                env_clear(names[i]);
    }
};

struct SourceState {
    static constexpr int width = 256, experts = 4;
    std::array<std::vector<std::byte>, 3> bytes;
    std::array<std::atomic<std::size_t>, 3> reads{};
    std::atomic<int> fail_role{-1};
    std::atomic<int> failures{0};
    SourceState() {
        const auto stride = ggml_row_size(GGML_TYPE_Q4_0, width);
        std::array<float, width> values;
        for (int role = 0; role < 3; ++role) {
            bytes[role].resize(experts * width * stride);
            for (int row = 0; row < experts * width; ++row) {
                for (int column = 0; column < width; ++column)
                    values[column] = float((column * 7 + row * 3 + role * 11) % 19 - 9) / 256.f;
                quantize_row_q4_0_ref(values.data(), reinterpret_cast<block_q4_0*>(bytes[role].data() + row * stride),
                                      width);
            }
        }
    }
    void read(int role, std::uint64_t offset, std::byte* destination, std::size_t size) {
        if (offset > bytes[role].size() || size > bytes[role].size() - offset)
            throw std::out_of_range("routed failure fixture source range");
        int expected = role;
        if (fail_role.compare_exchange_strong(expected, -1)) {
            ++failures;
            throw std::runtime_error("routed graph source failure");
        }
        std::memcpy(destination, bytes[role].data() + offset, size);
        ++reads[role];
    }
    std::array<std::size_t, 3> read_counts() const { return {reads[0].load(), reads[1].load(), reads[2].load()}; }
};

class Source final : public source::Source {
  public:
    std::shared_ptr<SourceState> state = std::make_shared<SourceState>();
    std::vector<TensorMetadata> records;
    Source() {
        for (int role = 0; role < 3; ++role)
            records.push_back({std::array{"gate", "up", "down"}[role], "GGUF_Q4_0", "GGUF_Q4_0",
                               std::vector<std::int64_t>{SourceState::experts, SourceState::width, SourceState::width},
                               state->bytes[role].size()});
    }
    const std::vector<std::filesystem::path>& source_paths() const noexcept override {
        static const std::vector<std::filesystem::path> empty;
        return empty;
    }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override {
        static const std::unordered_map<std::string, std::string> empty;
        return empty;
    }
    const std::vector<TensorMetadata>& tensors() const noexcept override { return records; }
    const TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        for (const auto& record : records)
            if (record.name == name)
                return &record;
        return nullptr;
    }
    TensorReader tensor_reader(std::string_view name) const override {
        for (std::size_t role = 0; role < records.size(); ++role)
            if (records[role].name == name)
                return [state = state, role](std::uint64_t offset, std::byte* output, std::size_t size) {
                    state->read(int(role), offset, output, size);
                };
        throw std::out_of_range("routed failure fixture tensor");
    }
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* output,
                         std::size_t size) const override {
        tensor_reader(name)(offset, output, size);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> empty;
        return empty;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override {
        throw std::out_of_range("routed failure fixture asset");
    }
};

std::array<Tensor, 3> load(Residency& owner, Source& source, Device device) {
    owner.begin_load();
    const auto loader = tyloi::weights::Loader(source, owner, {}, {.target = device});
    std::array<Tensor, 3> result;
    for (int role = 0; role < 3; ++role)
        result[role] = loader.routed(source.records[role].name, 0, SourceState::experts, SourceState::width,
                                     SourceState::width, source.records[role].name);
    return result;
}

void graph_source_retry(Executor& executor, Device device) {
    std::weak_ptr<weights::RoutedExpertCache> pool_lifetime;
    std::weak_ptr<SourceState> source_lifetime;
    {
        Source source;
        source_lifetime = source.state;
        Residency owner;
        const auto banks = load(owner, source, device);
        const auto pool = weights::expert_images(banks[0], device)->cache;
        pool_lifetime = pool;
        owner.resize(0);
        // RAM pressure may fill unused GPU slots. This source-failure fixture
        // deliberately removes that capacity before forcing storage reads.
        require(pool->budget() == 0 && pool->resident_bytes() == 0,
                "source-failure fixture retained GPU capacity before RAM eviction");
        owner.share_host(SIZE_MAX);
        const std::array gate_up{banks[0], banks[1]};
        constexpr int tokens = 3;
        const auto options = TensorOptions{}.device(device).dtype(kFloat16);
        auto input = cuda::full({tokens, SourceState::width}, .0125, options);
        auto ids = cuda::zeros({tokens, 1}, options.dtype(kInt32));
        auto scores = cuda::full({tokens, 1}, 1., options.dtype(kFloat32));
        auto output = cuda::empty_like(input);
        const auto run = [&] {
            weights::ExpertBatch batch(gate_up, banks[2], Tensor(ids), 0, tokens);
            return ::tyloi::ops::Ffn::combine(::tyloi::ops::Ffn::routed(Tensor(input), Tensor(scores), batch, {}),
                                              Tensor(scores), {})
                .dense();
        };
        const auto capture = [&] {
            auto window = std::make_unique<DecodeWindow>(mfq_current_cuda_stream());
            auto recording = window->begin_capture();
            while (recording->next()) {
                bool warm;
                try {
                    output.copy_(run());
                    warm = recording->finish();
                } catch (...) {
                    if (!recording->retry(std::current_exception()))
                        throw;
                    warm = true;
                }
                if (warm) {
                    recording->pause();
                    recording->resume();
                }
            }
            recording->complete();
            return window;
        };
        auto failed = capture();
        ids.fill_(2);
        source.state->fail_role = 2;
        bool propagated = false;
        try {
            failed->run();
        } catch (const std::runtime_error& error) {
            propagated = std::string(error.what()) == "routed graph source failure";
        }
        require(propagated && source.state->failures == 1, "Graph host task swallowed a selected-source exception");
        const auto reads = source.state->read_counts();
        bool unavailable = false;
        try {
            failed->run();
        } catch (const std::runtime_error& error) {
            unavailable = std::string(error.what()).find("unavailable after a failed execution") != std::string::npos;
        }
        require(unavailable && source.state->read_counts() == reads,
                "failed Graph was reused or performed more source reads before reconstruction");
        failed.reset();
        executor.drain();

        // Failed windows are deliberately terminal. Rebuild with the same
        // source and cache, then demand a different uncached expert.
        auto recovered = capture();
        ids.fill_(3);
        input.fill_(.015625);
        const auto expected = run().clone();
        executor.drain();
        recovered->run();
        resident_overlap_detail::close(output, expected);
        require(source.state->failures == 1, "Graph reconstruction did not consume the one-shot source failure");
    }
    executor.drain();
    require(pool_lifetime.expired() && source_lifetime.expired(),
            "failed/reconstructed Graph retained its cache or bounded source reader");
}

void outstanding_cache(Executor& executor, Device device) {
    for (int round = 0; round < 4; ++round) {
        std::weak_ptr<weights::RoutedExpertCache> pool_lifetime;
        std::weak_ptr<SourceState> source_lifetime;
        {
            Source source;
            source_lifetime = source.state;
            auto owner = std::make_unique<Residency>();
            const auto banks = load(*owner, source, device);
            std::array<const weights::RoutedExpertBank*, 3> images;
            std::size_t charge = 0;
            for (int role = 0; role < 3; ++role) {
                images[role] = weights::expert_images(banks[role], device);
                charge += weights::routed_upload_stride(images[role]->bytes(0));
            }
            const auto pool = images[0]->cache;
            pool_lifetime = pool;
            owner->resize(charge);
            const std::int64_t expert = round % SourceState::experts;
            for (const auto* image : images) {
                auto prepared = pool->prepare(*image, {&expert, 1}, nullptr, false);
                prepared.wait();
                prepared.retire();
            }
            const auto ids = cuda::full({16, 1}, double(expert), TensorOptions{}.device(kCPU).dtype(kInt32));
            {
                Residency::Routes routes;
                routes.begin(*owner, 16);
                pool->observe_routes(images, ids, 0, 16, false, 0, 1);
                routes.resolve(16, false);
            }
            require(pool->resident_bytes() == 0 && pool->admission_due(),
                    "outstanding admission fixture did not prepare a RAM-ready retained expert");
            const auto reads = source.state->read_counts();
            owner->schedule_route_admission(device);
            // Do not consume the scheduled future. Cache destruction owns its
            // join; the worker may already be running or have just completed.
            owner.reset();
            require(pool->resident_bytes() == charge && source.state->read_counts() == reads,
                    "Cache destruction lost scheduled admission or fetched a source from its worker");
            for (const auto* image : images) {
                auto ready = pool->prepare(*image, {&expert, 1}, nullptr, false);
                ready.wait();
                ready.retire();
            }
        }
        executor.drain();
        require(pool_lifetime.expired() && source_lifetime.expired(),
                "unconsumed admission future retained its Cache or source reader");
    }
}

void admission_callback_failure(Device device) {
    using Admission = weights::RoutedAdmission;
    for (const bool fail_publish : {false, true}) {
        Admission admission;
        auto host = std::make_shared<DenseTensor>(cuda::full({256}, 73, TensorOptions{}.device(kCPU).dtype(kUInt8)));
        const auto producer = current_stream(device.index);
        ContextSet contexts{{device.index, default_context(device.index)}};
        const auto caller = std::this_thread::get_id();
        bool on_worker = false;
        int rollbacks = 0, publications = 0;
        std::vector<Admission::Change> published;
        const auto submit = [&](bool fail) {
            std::packaged_task<void()> job([&, fail] {
                const DeviceGuard guard(device.index);
                const ContextGuard context(contexts);
                const StreamGuard stream(producer);
                on_worker = std::this_thread::get_id() != caller;
                Admission::Candidate candidate{0, 0, 1.f, true, {}};
                candidate.images.push_back({std::uint64_t(1) << 32, 256, 256, true, false});
                const auto retain = [&](const Admission::Image&) {
                    if (fail && !fail_publish)
                        throw std::runtime_error("admission retain callback failure");
                    return Admission::Source{host->data_ptr<std::byte>(), nullptr, host};
                };
                const auto publish = [&](std::span<const Admission::Change> changes) {
                    ++publications;
                    if (fail && fail_publish)
                        throw std::runtime_error("admission publish callback failure");
                    published.assign(changes.begin(), changes.end());
                };
                const auto bytes = admission.admit(
                    std::span{&candidate, 1}, device, 256, 256, 0, 4096, retain,
                    [](const Admission::Image&) { return DenseTensor{}; },
                    [](const Admission::Image&) { return Admission::Backup{}; }, publish, [&](auto) { ++rollbacks; },
                    SIZE_MAX, false, 0, 4096, [](auto, const auto&) { return std::array<std::size_t, 3>{0, 4096, 0}; },
                    [](auto&) {});
                require(bytes == 256, "admission callback retry did not submit its complete image");
            });
            auto result = job.get_future();
            weights::submit_weight_prefetch(std::move(job));
            return result;
        };
        auto failed = submit(true);
        bool propagated = false;
        try {
            failed.get();
        } catch (const std::runtime_error& error) {
            propagated = std::string(error.what()) ==
                         (fail_publish ? "admission publish callback failure" : "admission retain callback failure");
        }
        require(propagated && on_worker && published.empty() && rollbacks == int(fail_publish),
                "public admission callback/future failure changed publication, rollback or exception semantics");
        auto retried = submit(false);
        retried.get();
        require(published.size() == 1 && publications == 1 + int(fail_publish),
                "admission callback retry retained a failed publication");
        published[0].ready->wait();
        const auto actual = published[0].target.cpu();
        require(std::all_of(actual.data_ptr<std::uint8_t>(), actual.data_ptr<std::uint8_t>() + actual.nbytes(),
                            [](auto value) { return value == 73; }),
                "admission retry copied incomplete payload bytes");
    }
}
} // namespace routed_failure_detail

void verify_routed_failure_lifetimes(Executor& executor) {
    routed_failure_detail::Environment restore;
    const Device device(kCUDA, mfq_current_cuda_device());
    routed_failure_detail::graph_source_retry(executor, device);
    routed_failure_detail::outstanding_cache(executor, device);
    routed_failure_detail::admission_callback_failure(device);
    std::cout << "Public Graph source failure/rebuild, Cache unconsumed admission future teardown and worker callback "
                 "failure/retry PASS\n";
}
} // namespace tyloi::cuda::test
