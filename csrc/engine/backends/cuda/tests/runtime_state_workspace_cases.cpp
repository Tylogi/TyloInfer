#include "execution_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/native/copy_batch.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/state/kv/offload.h"
#include "engine/residency.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "runtime_state_cases.h"

namespace tyloi::cuda::test::runtime_state {
void capture_window(tyloi::cuda::DecodeWindow& window, const std::function<void()>& body) {
    auto capture = window.begin_capture();
    while (capture->next()) {
        bool repeat;
        try {
            body();
            repeat = capture->finish();
        } catch (...) {
            if (!capture->retry(std::current_exception()))
                throw;
            repeat = true;
        }
        if (repeat) {
            capture->pause();
            capture->resume();
        }
    }
    capture->complete();
}

using namespace tyloi;
using namespace tyloi::cuda;

void check_workspace_loan() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    const auto context = tyloi::cuda::default_context();
    const auto stream = mfq_current_cuda_stream();
    auto arena = full({4096}, 7, tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kUInt8));
    const auto address = arena.data_ptr();
    context->begin_workspace_loan({{arena.data_ptr(), arena.nbytes()}}, stream);
    const auto charged = context->memory_stats().allocated;
    auto a = empty({1024}, arena.options()), b = empty({1024}, arena.options());
    check(a.data_ptr() == address && b.data_ptr() == static_cast<uint8_t*>(address) + 1024,
          "prefill did not borrow expert storage");
    check(context->memory_stats().allocated == charged, "loaned bytes were charged twice");
    a.zero_();
    b.zero_();
    a = {};
    b = {};
    const auto touched = context->workspace_touched_regions();
    check(touched.size() == 1 && touched[0].first == address && touched[0].second == 2048,
          "prefill restore included unused expert storage or lost a freed slice");
    auto whole = empty({4096}, arena.options());
    check(whole.data_ptr() == address, "workspace slices did not coalesce for the next phase");
    bool rejected = false;
    try {
        context->end_workspace_loan();
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "expert storage was returned with a live workspace tensor");
    whole = {};
    {
        tyloi::cuda::ResidentAllocationScope resident;
        auto state = empty({4096}, arena.options());
        check(state.data_ptr() != address, "persistent request state borrowed expert storage");
    }
    context->suspend_workspace_loan();
    auto detached = empty({4096}, arena.options());
    check(detached.data_ptr() != address, "escaped prefill output still aliases experts");
    context->end_workspace_loan();
    arena.copy_(full({4096}, 7, arena.options()));
    check(arena.data_ptr() == address && arena.cpu().data_ptr<uint8_t>()[2048] == 7,
          "restoring expert bytes changed its address or contents");
}

void check_residency_workspace_policy() {
    Residency cache;
    cache.begin_load();
    weights::CachePolicy defaults;
    cache.configure(0, defaults, false, {});
    check(cache.storage_workspace_reserve() == memory::managed_kv_bytes,
          "initial routed storage must leave the managed KV headroom");

    weights::CachePolicy explicit_budget;
    explicit_budget.workspace_bytes = std::size_t(3) << 30;
    cache.configure(0, explicit_budget, false, {});
    check(cache.storage_workspace_reserve() == *explicit_budget.workspace_bytes,
          "explicit routed residency workspace was not retained");
}

void check_graph_workspace_reuse() {
    namespace tb = tyloi::cuda;
    auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto before = context->memory_stats().allocated;
    auto pool = GraphPoolLease::acquire(context, stream);
    tensor::DenseTensor retained;
    {
        GraphWarmupScope warmup(context, stream);
        auto large = tb::empty({65536}, tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kUInt8));
        const auto* address = large.data_ptr();
        large = {};
        retained = tb::empty({49152}, tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kUInt8));
        check(retained.data_ptr() == address, "smaller graph shape did not reuse available scratch");
        retained.fill_(7);
    }
    pool.reset();
    check(context->memory_stats().allocated == before + 65536, "retained graph block lost its allocation capacity");
    check(retained.cpu().data_ptr<uint8_t>()[49151] == 7, "retired graph pool invalidated a live tensor");
    retained = {};
    context->reclaim_idle_memory();
    check(context->memory_stats().allocated == before, "oversized graph block was not fully released");
}

void check_gelu_approximations() {
    namespace tb = tyloi::cuda;
    std::vector<float> values(289);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = float(i - 144.0) / 32;
    for (auto dtype : {tensor::kFloat32, tensor::kFloat16})
        for (bool strided : {false, true}) {
            auto input = tb::tensor(values, tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kFloat32))
                             .reshape({17, 17})
                             .to(tensor::kCUDA)
                             .to(dtype);
            if (strided)
                input = input.transpose(0, 1);
            auto source = input.contiguous().to(tensor::kFloat32).to(tensor::kCPU);
            for (const std::string mode : {"none", "tanh"}) {
                auto output = tb::gelu(input, mode).to(tensor::kFloat32).to(tensor::kCPU);
                for (int i = 0; i < 289; ++i) {
                    const double x = source.data_ptr<float>()[i];
                    const auto reference = mode == "tanh"
                                               ? .5 * x * (1 + std::tanh(.7978845608028654 * (x + .044715 * x * x * x)))
                                               : .5 * x * (1 + std::erf(x / std::sqrt(2.0)));
                    const auto tolerance = dtype == tensor::kFloat32 ? 2e-6 : 5e-4;
                    check(std::abs(output.data_ptr<float>()[i] - reference) <= tolerance * std::max(1.0, std::abs(x)),
                          "GELU approximation differs from its scalar reference");
                }
            }
        }
}

void check_dma_copy_buckets() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    namespace tb = tyloi::cuda;
    constexpr int rows = 129, width = 32;
    auto host = tb::empty({rows, width},
                          tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kUInt8).pinned_memory(true));
    auto device = tb::empty({rows, width}, tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kUInt8));
    auto* source = host.data_ptr<uint8_t>();
    for (int i = 0; i < rows * width; ++i)
        source[i] = uint8_t(i % 251);
    DmaCopyBatch batch(mfq_current_cuda_stream());
    batch.prepare(128, device.data_ptr(), source);
    for (int count : {1, 17, 65, 128, 3, 73, 2, 0, 129}) {
        device.fill_(255);
        std::vector<DmaCopy> copies;
        for (int i = 0; i < count; ++i)
            copies.push_back({device.data_ptr<uint8_t>() + i * width, source + i * width, width});
        check(batch.submit(copies) == (count > 0 && count <= 128), "DMA capacity dispatch mismatch");
        auto actual = device.cpu().contiguous();
        for (int i = 0; i < rows * width; ++i)
            check(actual.data_ptr<uint8_t>()[i] == (i < count * width ? source[i] : 255),
                  "DMA capacity reused an inactive copy or lost an active copy");
    }
}

void check_streamed_graph_segments() {
    auto input = cuda::ones({16}, tensor::TensorOptions{}.device(tensor::kCUDA).dtype(tensor::kFloat32));
    auto first = cuda::empty_like(input), second = cuda::empty_like(input), output = cuda::empty_like(input);
    int calls = 0;
    bool fail = false;
    DecodeWindow window(mfq_current_cuda_stream());
    capture_window(window, [&] {
        first.copy_(input * 2);
        window.host_barrier([&] {
            ++calls;
            check(first.cpu().data_ptr<float>()[0] == input.cpu().data_ptr<float>()[0] * 2,
                  "host I/O ran before its GPU producer");
            if (fail)
                throw std::runtime_error("injected KV read failure");
            first.copy_(first + 3);
        });
        second.copy_(first * 4);
        window.host_barrier([&] {
            ++calls;
            second.copy_(second + 5);
        });
        output.copy_(second * 6);
    });
    check(calls == 0 && window.segments() == 3, "capture executed host I/O or lost a boundary");
    for (int value : {1, 2, 3}) {
        input.fill_(value);
        window.run();
        const auto host = output.cpu();
        for (int j = 0; j < 16; ++j)
            check(host.data_ptr<float>()[j] == ((value * 2 + 3) * 4 + 5) * 6,
                  "segmented graph replay changed its data dependency");
    }
    check(calls == 6, "host I/O was duplicated during replay");
    fail = true;
    bool caught = false;
    try {
        window.run();
    } catch (const std::runtime_error& error) {
        caught = std::string_view(error.what()) == "injected KV read failure";
    }
    check(caught && calls == 7, "failed I/O ran a dependent segment");
}

void check_streamed_kv_gather(TestExecution& execution) {
    namespace tb = tyloi::cuda;
    using namespace tyloi::state;
    for (const auto dtype : {tensor::kFloat16, tensor::kInt32})
        for (bool preallocate_ram : {false, true}) {
            memory::KvOffloadConfig config;
            config.preallocate = true;
            config.ram_preallocated = preallocate_ram;
            config.buffer_bytes = 4096;
            config.gpu_budget_bytes = 6144;
            config.ram_budget_bytes = 1024;
            config.directory = (std::filesystem::current_path() / "streamed-kv-test").string();
            auto store = std::make_shared<KvOffloadStore>(config, &execution.executor);
            check(store->config().preallocate && store->config().ram_preallocated == preallocate_ram &&
                      store->config().gpu_budget_bytes == 6144 && store->config().ram_budget_bytes == 1024,
                  "KV preallocation did not keep RAM and VRAM policies independent");
            KvOffloadSequence sequence(store, 128, 2, dtype);
            auto source = tb::arange(64 * 128, tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kInt64))
                              .remainder(997)
                              .to(dtype)
                              .reshape({64, 128});
            sequence.append(source);
            for (int planar : {0, 32}) {
                auto workspace = sequence.gather_workspace(16, 2, planar);
                for (int pass = 0; pass < 2; ++pass) {
                    std::vector<int64_t> selected{63, 0, 7, 62, 12, 0, 61};
                    if (pass)
                        std::reverse(selected.begin(), selected.end());
                    sequence.gather_into(selected, *workspace);
                    tensor::DenseTensor actual;
                    if (planar) {
                        auto flat = workspace->rows.dense().reshape({-1});
                        auto keys =
                            flat.narrow(0, 0, 16 * 64).reshape({2, 16, 32}).permute({1, 0, 2}).reshape({16, 64});
                        auto values =
                            flat.narrow(0, 16 * 64, 16 * 64).reshape({2, 16, 32}).permute({1, 0, 2}).reshape({16, 64});
                        actual = tb::cat({keys, values}, 1).narrow(0, 0, selected.size());
                    } else
                        actual = workspace->rows.dense().narrow(0, 0, selected.size());
                    auto expected = source.index_select(0, tb::tensor(selected).to(tensor::kCUDA)).cpu().contiguous();
                    auto host = actual.cpu().contiguous();
                    check(host.nbytes() == expected.nbytes() &&
                              !std::memcmp(host.data_ptr(), expected.data_ptr(), host.nbytes()),
                          "fixed KV gather changed RAM/SSD/GPU rows");
                }
            }
            double reads = 0, hits = 0;
            for (const auto& [name, value] : store->metrics()) {
                if (name == "qsa_kv_ssd_reads")
                    reads = value;
                if (name == "qsa_kv_gpu_hits")
                    hits = value;
            }
            check(reads > 0 && hits > 0, "streamed gather test missed cold or hot rows");
        }
}
} // namespace tyloi::cuda::test::runtime_state
