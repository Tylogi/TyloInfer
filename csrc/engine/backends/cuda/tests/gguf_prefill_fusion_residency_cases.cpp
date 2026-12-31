#include "engine/weights/moe/lru.h"
#include "engine/weights/loader.h"
#include "gguf_prefill_fusion_cases.h"
#include "engine/weights/moe/profile.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/workspace_scan.h"
#include "engine/backends/cuda/executor/residency/workspace_transfer.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/executor/working_set.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/generation/sequence.h"
#include "engine/weights/tables/rows.h"
#include "engine/residency.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/native/vmm.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

using tyloi::tensor::DenseTensor;
using tyloi::tensor::Tensor;

namespace gguf_prefill {
class RowTableSource final : public tyloi::weights::Source {
  public:
    static constexpr int rows = 8, width = 512;
    static constexpr int experts = 2, expert_rows = 128, expert_width = 256;
    explicit RowTableSource(float base, bool quantized = false)
        : tensors_{{"rows", quantized ? "GGUF_Q6_K" : "F16", quantized ? "GGUF_Q6_K" : "F16",
                    std::vector<std::int64_t>{rows, width},
                    rows * ggml_row_size(quantized ? GGML_TYPE_Q6_K : GGML_TYPE_F16, width)}},
          data_(std::make_shared<std::vector<ggml_fp16_t>>(tensors_.front().nbytes / sizeof(ggml_fp16_t))) {
        const auto stride = data_->size() / rows;
        for (int row = 0; row < rows; ++row) {
            auto* target = data_->data() + row * stride;
            if (quantized) {
                std::array<float, width> values;
                for (int col = 0; col < width; ++col)
                    values[col] = base + row + (col % 19 - 9) * .25f;
                quantize_row_q6_K_ref(values.data(), reinterpret_cast<block_q6_K*>(target), width);
            } else
                std::fill_n(target, width, ggml_fp32_to_fp16(base + row));
        }
    }
    RowTableSource(std::string name = "rows", std::string dtype = "GGUF_Q4_K", ggml_type type = GGML_TYPE_Q4_K)
        : tensors_{{std::move(name), dtype, dtype, std::vector<std::int64_t>{experts, expert_rows, expert_width},
                    experts * expert_rows * ggml_row_size(type, expert_width)}},
          data_(std::make_shared<std::vector<ggml_fp16_t>>(tensors_.front().nbytes / sizeof(ggml_fp16_t))) {}
    const std::vector<std::filesystem::path>& source_paths() const noexcept override {
        static const std::vector<std::filesystem::path> empty;
        return empty;
    }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override {
        static const std::unordered_map<std::string, std::string> empty;
        return empty;
    }
    const std::vector<tyloi::weights::TensorMetadata>& tensors() const noexcept override { return tensors_; }
    const tyloi::weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        return name == tensors_.front().name ? &tensors_.front() : nullptr;
    }
    bool supports_parallel_tensor_reads() const noexcept override { return true; }
    TensorReader tensor_reader(std::string_view) const override {
        return [data = data_](std::uint64_t offset, std::byte* output, std::size_t size) {
            const auto bytes = data->size() * sizeof(ggml_fp16_t);
            if (offset > bytes || size > bytes - offset)
                throw std::out_of_range("row fixture range");
            std::memcpy(output, reinterpret_cast<const std::byte*>(data->data()) + offset, size);
        };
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
        throw std::out_of_range("row fixture has no asset");
    }

  private:
    const std::vector<tyloi::weights::TensorMetadata> tensors_;
    std::shared_ptr<std::vector<ggml_fp16_t>> data_;
};

void test_admitted_decode_residency() {
    using namespace tyloi;
    using Stage = Residency::Stage;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, 0);
    RowTableSource source;
    Residency cache;
    cache.begin_load();
    auto loader = tyloi::weights::Loader(source, cache, {}, {.target = device});
    auto expert = loader.routed("rows", 0, source.experts, source.expert_rows, source.expert_width);
    require(expert.defined(), "decode admission fixture did not load routed weights");
    cache.finalize(SIZE_MAX);
    require(cache.budget() == 0, "startup reserve did not shrink the automatic expert budget");
    cache.prepare(Stage::decode, device, nullptr);
    require(cache.budget() == 0, "unknown decode admission changed the startup expert budget");
    cache.prepare(Stage::decode, device, nullptr, SIZE_MAX);
    require(cache.budget() == 0, "unmaterialized workspace was counted as cache capacity");
    cache.prepare(Stage::decode, device, nullptr, 0);
    require(cache.budget() == source.tensors().front().nbytes,
            "admitted decode did not return spare capacity to the expert cache");
    cache.resize(0);
    cache.prepare(Stage::decode, device, nullptr, 0);
    require(cache.budget() == 0, "decode admission overrode the explicit expert budget");
}

void test_resident_compact_expert_bank() {
    using namespace tyloi;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, 0);
    const std::string name = "predictor.experts.weight";
    RowTableSource source(name, "GGUF_TQK6", GGML_TYPE_TQK6);
    Residency cache;
    cache.begin_load();
    auto loader = tyloi::weights::Loader(source, cache, {}, {.target = device});
    const auto loaded = loader.routed(name, 0, source.experts, source.expert_rows, source.expert_width);
    const auto paired = loader.routed(name, 0, source.experts, source.expert_rows, source.expert_width);
    const auto& bank = *loaded.representation<GgmlExpertBank>();
    const std::array<const weights::RoutedExpertBank*, 2> banks{&bank, paired.representation<GgmlExpertBank>()};
    require(!bank.resident.defined(), "predictor bank bypassed the shared expert cache");
    cache.resize(bank.cache->cache_demand());
    bank.cache->prime_sources(device, 0, {});
    cuda::Executor::current().drain();
    const auto views = bank.cache->pin_resident_views(banks);
    require(views.residency != nullptr && views.images[0].size() == std::size_t(source.experts),
            "automatic compact expert images do not support stable device views");
    const auto table = views.addresses[0].to(tyloi::tensor::kCPU);
    for (std::int64_t expert = 0; expert < source.experts; ++expert)
        require(table.data_ptr<std::uint64_t>()[expert] ==
                    reinterpret_cast<std::uintptr_t>(views.images[0][expert].data_ptr()),
                "resident compact expert table does not address its pinned image");

    const auto ids =
        cuda::empty({2, 1}, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt64));
    ids.data_ptr<std::int64_t>()[0] = 1;
    ids.data_ptr<std::int64_t>()[1] = 0;
    const auto rows = weights::group_expert_rows(ids.to(device), source.experts, true);
    const auto input = cuda::zeros({2, source.expert_width},
                                   tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kFloat16));
    const auto output = cuda::gguf::project_indexed(bank.image, views.addresses[0], rows, input)
                            .to(tyloi::tensor::kFloat32)
                            .to(tyloi::tensor::kCPU);
    require(output.numel() == 2 * source.expert_rows, "resident compact projection geometry differs");
    require(std::all_of(output.data_ptr<float>(), output.data_ptr<float>() + output.numel(),
                        [](float value) { return value == 0.f; }),
            "resident compact projection produced a nonzero value");
}

void test_workspace_loan_lifetime() {
    using namespace tyloi;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, 0);
    RowTableSource source;
    Residency cache;
    cache.begin_load();
    auto loader = tyloi::weights::Loader(source, cache, {}, {.target = device});
    const auto loaded = loader.routed("rows", 0, source.experts, source.expert_rows, source.expert_width);
    const auto& bank = *loaded.representation<GgmlExpertBank>();
    cache.finalize(static_cast<std::size_t>(source.tensors().front().nbytes));
    cache.resize(static_cast<std::size_t>(source.tensors().front().nbytes));
    for (std::int64_t expert = 0; expert < source.experts; ++expert) {
        auto prepared = bank.cache->prepare(bank, {&expert, 1});
        prepared.wait();
        prepared.retire();
    }
    const auto context = cuda::default_context(device.index);
    tyloi::tensor::DenseTensor live;
    {
        const auto previous_limit = context->memory_stats().limit;
        context->reclaim_idle_memory();
        const auto resident = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
        constexpr std::size_t pressure = 256;
        weights::Loan loan(cache);
        std::size_t borrowed = 0;
        try {
            context->set_memory_limit(resident + pressure);
            const auto available = context->available_memory();
            borrowed = loan.begin(available + pressure);
            context->set_memory_limit(previous_limit);
        } catch (...) {
            context->set_memory_limit(previous_limit);
            throw;
        }
        require(borrowed >= pressure, "common workspace loan did not borrow a resident image");
        loan.suspend();
        require(!context->workspace_available() && loan.resume() && context->workspace_available() >= 256,
                "common workspace loan did not reuse its backing after suspension");
        live = cuda::empty({256}, tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kUInt8));
        require(!context->workspace_touched_regions().empty(), "test allocation did not use the borrowed backing");
        loan.suspend();
        require(!loan.resume(), "common workspace loan resumed while a workspace tensor was live");
    }
    require(context->workspace_loan_active() && bank.cache->lendable_bytes(device) == 0,
            "the retiring loan released its capacity while a workspace tensor was live");
    live = {};
    require(!context->workspace_loan_active() && bank.cache->lendable_bytes(device) > 0,
            "the final workspace tensor did not restore expert admission");

    using Image = weights::RoutedWorkspaceImage<int, tyloi::tensor::DenseTensor>;
    const auto options = tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kUInt8);
    weights::Lru<int, tyloi::tensor::DenseTensor> loan_choices(512);
    loan_choices.put(1, cuda::empty({256}, options), 256);
    loan_choices.put(2, cuda::empty({256}, options), 256);
    {
        const auto pinned_owner = *loan_choices.find(1);
        std::size_t capacity = 0;
        weights::find_routed_workspace(
            loan_choices, device, 0, 1, [](const auto& image) -> const auto& { return image.storage(); },
            [](const auto&) { return true; }, [](int) { return false; }, [](int) { return true; }, &capacity);
        require(capacity == (loan_choices.find(2)->storage()->bytes & ~std::size_t(255)),
                "workspace sizing counted an externally retained backing");
    }
    const auto choice = weights::find_routed_workspace(
        loan_choices, device, 256, 1, [](const auto& image) -> const auto& { return image.storage(); },
        [](const auto&) { return true; }, [](int) { return false; }, [](int key) { return key == 2; });
    require(choice.size() == 1 && choice.front().images.front() == 2,
            "workspace loan selected an unbacked image when a recoverable image was available");
    require(weights::reclaim_routed_backing(
                loan_choices, device, 256, 1,
                [](const tyloi::tensor::DenseTensor& tensor) -> const auto& { return tensor.storage(); },
                [](int) { return false; }, [](int key) { return key == 2; },
                [&](int key) { loan_choices.evict(key); }) &&
                loan_choices.find(1) && !loan_choices.find(2),
            "workspace pressure discarded an SSD-only image before a RAM-backed image");
    auto changed = cuda::full({256}, 12, options);
    auto untouched = cuda::full({256}, 34, options);
    auto original = std::make_shared<tyloi::tensor::DenseTensor>(changed.cpu());
    const std::array<std::pair<void*, std::size_t>, 2> writes{
        {{changed.data_ptr<std::byte>() + 7, 41}, {changed.data_ptr<std::byte>() + 129, 27}}};
    changed.narrow(0, 7, 41).fill_(99);
    changed.narrow(0, 129, 27).fill_(99);
    std::vector<Image> images{{1, changed, changed, 256, 0, true, {original, original->data_ptr<std::byte>(), nullptr}},
                              {2, untouched, untouched, 256, 1, true, {}}};
    weights::Lru<int, tyloi::tensor::DenseTensor> slots(0);
    std::size_t copied_bytes = 0;
    weights::return_routed_workspace(
        slots, 512, std::move(images), weights::WorkspaceRegions{writes}, [](int) {},
        [&](std::size_t bytes) { copied_bytes = bytes; });
    require(slots.at(1).data_ptr() == changed.data_ptr() && slots.at(2).data_ptr() == untouched.data_ptr(),
            "working-set return changed a stable allocation");
    require(copied_bytes == 68, "working-set return recopied unchanged bytes");
    const auto restored = slots.at(1).cpu(), retained = slots.at(2).cpu();
    require(std::ranges::all_of(std::span{restored.data_ptr<std::uint8_t>(), restored.nbytes()},
                                [](auto value) { return value == 12; }) &&
                retained.data_ptr<std::uint8_t>()[0] == 34,
            "working-set return lost a touched or untouched expert image");

    {
        const auto key = [](std::uint64_t source, std::uint32_t expert) { return (source << 32) | expert; };
        const auto backup = [](const tyloi::tensor::DenseTensor& tensor, bool pinned) {
            void* alias = nullptr;
            auto host = std::make_shared<tyloi::tensor::DenseTensor>(
                pinned ? cuda::empty({256}, tyloi::tensor::TensorOptions{}
                                                .device(tyloi::tensor::kCPU)
                                                .dtype(tyloi::tensor::kUInt8)
                                                .pinned_memory(true))
                       : tensor.cpu());
            if (pinned) {
                cuda::copy_into(*host, tensor, false);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&alias, host->data_ptr(), 0));
            }
            return weights::RoutedWorkspaceSource{host, host->data_ptr<std::byte>(),
                                                  static_cast<const std::byte*>(alias)};
        };
        std::vector<weights::RoutedWorkspaceImage<std::uint64_t, tyloi::tensor::DenseTensor>> borrowed;
        std::vector<std::pair<void*, std::size_t>> touched;
        for (std::uint32_t expert = 0; expert < 2; ++expert) {
            const auto group = borrowed.size();
            for (std::uint64_t role = 1; role <= 3; ++role) {
                auto image = cuda::full({256}, 21 + expert, options);
                borrowed.push_back({key(role, expert), image, image, 256, group, true, backup(image, role == 1)});
                if (!expert || role == 1) {
                    image.fill_(0);
                    touched.emplace_back(image.data_ptr(), 256);
                }
            }
        }
        std::ranges::sort(touched, {},
                          [](const auto& region) { return reinterpret_cast<std::uintptr_t>(region.first); });
        weights::Lru<std::uint64_t, tyloi::tensor::DenseTensor> placed(0);
        const std::array layers{weights::RoutedWorkspaceLayerHeat{{1, 2, 3}, {1.f, 0.f, 10.f, 5.f}, .5f}};
        const auto source = backup(cuda::full({256}, 91, options), true);
        const auto slower = backup(cuda::full({256}, 34, options), false);
        const auto identity = [](auto image) { return image; };
        const auto replaced = weights::refine_routed_workspace(
            placed, borrowed, touched, layers, identity, identity,
            [&](std::uint64_t incoming,
                const auto& old) -> std::optional<weights::RoutedWorkspaceReplacement<tyloi::tensor::DenseTensor>> {
                return weights::RoutedWorkspaceReplacement<tyloi::tensor::DenseTensor>{
                    old.image, old.view, std::uint32_t(incoming) == 3 ? source : slower};
            });
        require(replaced.size() == 3, "workspace return replaced an incomplete expert or skipped a compatible group");
        std::size_t bytes = 0;
        weights::return_routed_workspace(
            placed, 1536, std::move(borrowed), weights::WorkspaceRegions{touched}, [](auto) {},
            [&](auto copied) { bytes = copied; });
        require(bytes == 1024, "workspace replacement increased the number of bytes copied");
        for (std::uint64_t role = 1; role <= 3; ++role) {
            auto incoming = placed.at(key(role, 3)).cpu();
            auto partial = placed.at(key(role, 1)).cpu();
            require(!placed.find(key(role, 0)) && incoming.data_ptr<std::uint8_t>()[0] == 91 &&
                        partial.data_ptr<std::uint8_t>()[0] == 22,
                    "workspace return published wrong expert contents");
        }
    }

    const auto page = cuda::vmm::vmm_granularity();
    if (!page)
        return;
    {
        weights::Lru<int, tyloi::tensor::DenseTensor> mapped_choices(2 * page + 256);
        mapped_choices.put(1, cuda::empty({256}, options), 256);
        mapped_choices.put(2, cuda::allocate_routed_segment(device, page), page);
        mapped_choices.put(3, cuda::allocate_routed_segment(device, page), page);
        if (context->routed_segment_bytes(mapped_choices.at(2).storage()->base) == page &&
            context->routed_segment_bytes(mapped_choices.at(3).storage()->base) == page) {
            const auto chosen = weights::find_routed_workspace(
                mapped_choices, device, page + 256, 1, [](const auto& image) -> const auto& { return image.storage(); },
                [](const auto&) { return true; }, [](int key) { return key != 1; }, [](int) { return true; });
            require(chosen.size() == 2 && std::ranges::all_of(chosen,
                                                              [page](const auto& backing) {
                                                                  return backing.bytes == page &&
                                                                         backing.images.front() != 1;
                                                              }),
                    "workspace loan did not prioritize joinable mappings over a smaller allocation");
            const auto with_backup = weights::find_routed_workspace(
                mapped_choices, device, page + 256, 1, [](const auto& image) -> const auto& { return image.storage(); },
                [](const auto&) { return true; }, [](int) { return false; }, [](int key) { return key != 3; }, nullptr,
                nullptr, true);
            require(with_backup.size() == 2 && std::ranges::all_of(with_backup,
                                                                   [page](const auto& backing) {
                                                                       return backing.bytes == page &&
                                                                              backing.images.front() != 1;
                                                                   }),
                    "workspace loan skipped a joinable mapping that could be backed up");
            const auto borrowed = mapped_choices.at(2);
            require(weights::reclaim_routed_backing(
                        mapped_choices, device, 256, 1,
                        [](const auto& image) -> const auto& { return image.storage(); },
                        [](int key) { return key != 1; }, [](int) { return true; },
                        [&](int key) { mapped_choices.evict(key); }) &&
                        mapped_choices.find(1) && mapped_choices.find(2) && !mapped_choices.find(3),
                    "workspace reclaim evicted an image without releasing its physical backing");
        }
    }
    auto segments = std::make_shared<std::array<tyloi::tensor::DenseTensor, 2>>();
    for (auto& segment : *segments) {
        segment = cuda::allocate_routed_segment(device, page);
        segment.fill_(11);
    }
    const auto stream = cuda::current_stream(device.index).stream();
    std::vector<std::pair<void*, std::size_t>> regions;
    for (const auto& segment : *segments)
        regions.emplace_back(segment.data_ptr(), segment.nbytes());
    std::ranges::sort(regions, {}, [](const auto& region) { return reinterpret_cast<std::uintptr_t>(region.first); });
    const auto owned = context->memory_stats().allocated;
    context->begin_workspace_loan(regions, stream, segments);
    if (context->workspace_largest_available(stream) != 2 * page) {
        require(context->workspace_largest_available(stream) <= page,
                "workspace joined independent non-VMM allocations");
        context->end_workspace_loan();
        return;
    }
    auto cross_page = cuda::empty({static_cast<std::int64_t>(page + 256)}, options);
    require(context->owns_workspace_allocation(cross_page.storage()->base) &&
                context->memory_stats().allocated == owned,
            "contiguous loan allocated new physical backing");
    cross_page.fill_(73);
    context->suspend_workspace_loan();
    const auto touched = context->workspace_touched_regions();
    const auto covers = [&](void* base, std::size_t count) {
        const auto address = reinterpret_cast<std::uintptr_t>(base);
        return std::ranges::any_of(touched, [&](const auto& range) {
            const auto begin = reinterpret_cast<std::uintptr_t>(range.first);
            return address >= begin && address - begin < range.second && count <= range.second - (address - begin);
        });
    };
    require(covers(regions[0].first, page) && covers(regions[1].first, 256) && !covers(regions[1].first, 257),
            "workspace alias reported incorrect original write ranges");
    cross_page = {};
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
    context->end_workspace_loan();
    for (const auto& segment : *segments) {
        const auto host = segment.cpu();
        const auto* bytes = host.data_ptr<std::uint8_t>();
        const auto limit = segment.data_ptr() == regions[0].first ? page : 256;
        require(bytes[0] == 73 && bytes[limit - 1] == 73 && (limit == page || bytes[limit] == 11),
                "workspace alias lost original mapping or wrote outside the loan");
    }
}

void test_tq_prefill_plan_lifetime() {
    using namespace tyloi;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, 0);
    const auto context = cuda::default_context(device.index);
    const auto stream = cuda::current_stream(device.index).stream();
    auto backing = cuda::empty({16384}, tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kUInt8));
    TqGemmResources resources(device.index);
    context->begin_workspace_loan({{backing.data_ptr(), backing.nbytes()}}, stream);
    void* address = nullptr;
    {
        TqPrefillPlanLease lease{resources.prefill_plan(4096), stream};
        address = lease.plan->device.data_ptr();
        require(!context->owns_workspace_allocation(lease.plan->device.storage()->base),
                "the reusable TQ prefill plan allocated from the workspace loan");
    }
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
    context->end_workspace_loan();
    TqPrefillPlanLease reused{resources.prefill_plan(4096), stream};
    require(reused.plan->device.data_ptr() == address, "returning the loan discarded the TQ prefill plan");
}

void test_batch_graph_inputs() {
    using namespace tyloi;
    const auto consumer = cuda::current_stream();
    for (const bool host_served : {false, true}) {
        cuda::DecodeStream producer;
        const auto scope = producer.enter();
        cuda::DecodeWindow window(false);
        cuda::BatchDecodeInputs inputs;
        inputs.allocate(window, tyloi::tensor::Device(tyloi::tensor::kCUDA, 0), 2);
        auto output = cuda::empty({3, 2}, inputs.tensor().dense().options());
        inputs.set(0, 1, 2, 3);
        inputs.set(1, 4, 5, 6);
        inputs.upload();
        auto recording = window.begin_capture();
        while (recording->next()) {
            if (host_served)
                window.enroll({&inputs, [] {}, [] {}, {}, {}});
            cuda::copy_into(output, inputs.tensor().dense(), true);
            if (recording->finish()) {
                recording->pause();
                recording->resume();
            }
        }
        recording->complete();
        for (const std::int64_t revision : {10, 20, 50}) {
            inputs.set(0, revision, revision + 1, revision + 2);
            inputs.set(1, revision + 3, revision + 4, revision + 5);
            inputs.upload();
            window.replay_to(producer, consumer);
            const auto host = output.to(tyloi::tensor::kCPU);
            const std::array expected{revision, revision + 3, revision + 1, revision + 4, revision + 2, revision + 5};
            require(std::equal(expected.begin(), expected.end(), host.data_ptr<std::int64_t>()),
                    "graph replay read a stale batch input packet");
        }
    }
}

void test_row_graph_upload() {
    using namespace tyloi;
    const auto stream = cuda::stream_from_pool(false, 0);
    const cuda::StreamGuard guard(stream);
    RowTableSource source(1.f, true);
    auto table = std::make_shared<weights::GgufRows>(source, "rows");
    weights::RowReader reader(weights::RowReader::source(
        {tyloi::tensor::Tensor(std::make_shared<weights::Rows>(table))}, RowTableSource::rows));
    for (const auto [count, preload] : {std::pair{4, false}, {4, true}, {64, false}}) {
        const std::vector<std::int64_t> shape{count};
        auto stage = reader.stage(shape, tyloi::tensor::Device(tyloi::tensor::kCUDA, 0));
        require(stage->mapped_rows() == (count == 4), "row fixture did not cover both upload types");
        std::vector<std::int64_t> ids(count);
        auto* address = stage->output().dense().data_ptr();
        const auto verify = [&] {
            const auto host = stage->output().dense().to(tyloi::tensor::kCPU);
            const auto expected = reader.collect(ids, shape, tyloi::tensor::Device(tyloi::tensor::kCPU))
                                      .dense()
                                      .to(tyloi::tensor::kFloat16);
            require(host.nbytes() == expected.nbytes() &&
                        std::memcmp(host.data_ptr(), expected.data_ptr(), host.nbytes()) == 0,
                    "graph row upload changed the input order or values");
            require(stage->output().dense().data_ptr() == address, "graph row output moved");
        };
        stage->upload(ids, shape);
        stage->decode();
        verify();
        {
            cuda::DecodeWindow window(stream.stream());
            std::shared_ptr<cuda::DecodeWindow::Signal> ready = window.signal();
            window.prepare_pool();
            auto recording = window.begin_capture();
            while (recording->next()) {
                window.enroll({stage.get(),
                               [&, ready] {
                                   ready->reset();
                                   if (preload)
                                       stage->upload_graph(ids, shape);
                               },
                               [&, ready] {
                                   if (preload)
                                       return;
                                   ready->wait_route();
                                   auto transfer = window.transfer_scope();
                                   stage->upload_graph(ids, shape);
                                   ready->publish(stage->mapped_rows());
                               },
                               {},
                               [ready] { ready->cancel(); }});
                if (!preload)
                    ready->wait_device();
                stage->decode();
                if (recording->finish()) {
                    recording->pause();
                    recording->resume();
                }
            }
            recording->complete();
            for (int revision = 1; revision <= 6; ++revision) {
                for (int row = 0; row < count; ++row)
                    ids[row] = (5 * row + revision) % source.rows;
                window.run();
                verify();
            }
            ids[0] = -1;
            bool rejected = false;
            try {
                window.run();
            } catch (const std::out_of_range&) {
                rejected = true;
            }
            require(rejected, "invalid graph row was accepted");
        }
        ids[0] = source.rows - 1;
        stage->upload(ids, shape);
        stage->decode();
        verify();
    }
}
void test_routed_ssd_policy() {
    RowTableSource source;
    tyloi::cuda::test::verify_routed_ssd_policy(tyloi::tensor::Device(tyloi::tensor::kCUDA, 0), source);
    std::cout << "Shared SSD expert policy and initial reads PASS\n";
}
} // namespace gguf_prefill
