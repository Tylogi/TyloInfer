#include "engine/ops/ffn.h"
#include "routed_expert_cases.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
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
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "routed_resident_overlap_cases.h"
#include "engine/backends/cuda/executor/graph/registry.h"


namespace tyloi::cuda::test {
namespace routed_event_retirement_detail {

void deferred_events() {
    using resident_overlap_detail::require;
    struct Released {
        std::atomic<int>* count;
        ~Released() { ++*count; }
    };
    struct Resource {
        // The event is destroyed before publishing the release count.
        Released released;
        Event event;
        explicit Resource(std::atomic<int>& count) : released{&count} {}
    };
    std::atomic<int> released{0};
    std::vector<std::shared_ptr<Resource>> events;
    for (int i = 0; i < 32; ++i) {
        auto event = make_graph_resource<Resource>(released);
        event->event.record(mfq_current_cuda_stream());
        events.push_back(std::move(event));
    }
    events.back()->event.synchronize();
    {
        HostRegistrationBlock active;
        {
            HostRegistrationBlock nested;
            // A replay service may retire an event on a different CPU thread.
            std::thread worker([events = std::move(events)]() mutable { events.clear(); });
            worker.join();
            require(released == 0, "event destruction entered the driver during active graph work");
        }
        require(released == 0, "nested graph scope released events before the outer replay completed");
    }
    require(released == 32, "completed graph scopes retained deferred events");
    auto immediate = make_graph_resource<Resource>(released);
    immediate.reset();
    require(released == 33, "idle event retirement failed to release its owner");
}

void read_failure(Executor& executor, tensor::Device device) {
    using resident_overlap_detail::require;
    std::weak_ptr<weights::RoutedExpertCache> lifetime;
    {
        auto cache = std::make_shared<weights::RoutedExpertCache>(4096, 4096, 0);
        lifetime = cache;
        auto bank = std::make_shared<weights::RoutedExpertBank>();
        bank->cache = cache;
        bank->target = device;
        bank->name = "retirement.read_failure";
        bank->experts = 2;
        bank->expert_bytes = 1024;
        auto fail = std::make_shared<std::atomic<bool>>(true);
        bank->source_id = cache->register_source(bank,
                                                 [fail](std::uint64_t offset, std::byte* target, std::size_t bytes) {
                                                     if (fail->exchange(false))
                                                         throw std::runtime_error("injected expert source failure");
                                                     std::fill_n(target, bytes, std::byte(offset / 1024 + 1));
                                                 },
                                                 {});
        const std::array<std::int64_t, 2> ids{0, 1};
        bool propagated = false;
        try {
            auto rejected = cache->prepare(*bank, ids);
            rejected.wait();
        } catch (const std::runtime_error& error) {
            propagated = std::string_view(error.what()) == "injected expert source failure";
        }
        require(propagated, "routed source preparation swallowed a source failure");
        auto retry = cache->prepare(*bank, ids);
        retry.wait();
        for (std::size_t expert = 0; expert < ids.size(); ++expert) {
            const auto actual = retry.images[expert].cpu();
            require(std::all_of(actual.data_ptr<std::byte>(), actual.data_ptr<std::byte>() + actual.numel(),
                                [expert](std::byte value) { return value == std::byte(expert + 1); }),
                    "routed source retry published a partial or stale image");
        }
        retry.retire();
        retry.clear();
        // Leave the successfully uploaded cache entries owned by the cache;
        // its destruction must release completion events and reader captures.
    }
    executor.drain();
    require(lifetime.expired(), "failed/retried uploads retained their destroyed cache");
}

} // namespace routed_event_retirement_detail

void verify_routed_event_retirement(Executor& executor) {
    using namespace resident_overlap_detail;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    routed_event_retirement_detail::deferred_events();
    routed_event_retirement_detail::read_failure(executor, device);
    std::weak_ptr<weights::RoutedExpertCache> lifetime;
    {
        constexpr int tokens = 3;
        const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
        auto storage = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
        lifetime = storage;
        const std::array gate_up{bank(storage, {}, {}, device, 0, width, false, "gate"),
                                 bank(storage, {}, {}, device, 0, width, false, "up")};
        const auto down = bank(storage, {}, {}, device, 0, width, false, "down");
        const std::array<const weights::RoutedExpertBank*, 3> banks{weights::expert_images(gate_up[0], device),
                                                                    weights::expert_images(gate_up[1], device),
                                                                    weights::expert_images(down, device)};
        std::size_t budget = 0;
        for (const auto* image : banks)
            budget += 2 * weights::routed_upload_stride(image->bytes(0));
        auto input = cuda::full({tokens, width}, .0125, options);
        auto scores = cuda::full({tokens, routes}, 1.0 / routes, options.dtype(tensor::kFloat32));
        auto ids = cuda::zeros({tokens, routes}, options.dtype(tensor::kInt32));
        auto output = cuda::empty_like(input);
        const auto run = [&] {
            weights::ExpertBatch batch(gate_up, down, tensor::Tensor(ids), 0, tokens);
            return ::tyloi::ops::Ffn::combine(
                       ::tyloi::ops::Ffn::routed(tensor::Tensor(input), tensor::Tensor(scores), batch, {}),
                       tensor::Tensor(scores), {})
                .dense();
        };
        DecodeWindow window(mfq_current_cuda_stream());
        auto capture = window.begin_capture();
        while (capture->next()) {
            bool warm;
            try {
                output.copy_(run());
                warm = capture->finish();
            } catch (...) {
                if (!capture->retry(std::current_exception()))
                    throw;
                warm = true;
            }
            if (warm) {
                capture->pause();
                capture->resume();
            }
        }
        capture->complete();
        capture.reset();
        require(window.valid() && window.nodes(), "retirement fixture did not capture a routed graph");
        for (int step = 0; step < 32; ++step) {
            std::array<std::int32_t, tokens * routes> selected;
            for (std::size_t i = 0; i < selected.size(); ++i)
                selected[i] = (i + step) % experts;
            ids.copy_(
                cuda::tensor(std::vector<std::int32_t>(selected.begin(), selected.end()), options.dtype(tensor::kInt32))
                    .reshape({tokens, routes}));
            input.fill_(.0125 + .0001 * step);
            storage->resize(budget);
            const auto expected = run().clone();
            executor.drain();
            storage->resize(0);
            storage->resize(budget);
            // Seed a different complete expert group on each replay. All other
            // selected groups upload through the same shared image/event path.
            const std::array<std::int64_t, 1> resident{step % experts};
            for (const auto* image : banks) {
                auto prepared = storage->prepare(*image, resident);
                prepared.wait();
                prepared.retire();
            }
            storage->begin_routes(tokens);
            window.run();
            const std::array<std::uint8_t, tokens> accepted{1, 0, 0};
            storage->commit_routes(accepted, false);
            executor.drain();
            close(output, expected);
        }
    }
    executor.drain();
    require(lifetime.expired(), "routed graph/event owners retained a destroyed cache");
    std::cout << "public event retirement: deferred/cross-thread release, 32 routed Graph swaps, source failure/retry, "
                 "cache lifetime PASS\n";
}

} // namespace tyloi::cuda::test
