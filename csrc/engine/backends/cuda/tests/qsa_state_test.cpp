#include "qsa_ram_runtime_cases.h"
#include "qsa_capture_fixture.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace qsa_ram_runtime;
namespace {
bool reject_pinning = false;
unsigned rejected_pinning = 0;
} // namespace
extern "C" cudaError_t __real_cudaHostAlloc(void**, size_t, unsigned);
extern "C" cudaError_t __wrap_cudaHostAlloc(void** p, size_t bytes, unsigned flags) {
    if (reject_pinning && bytes >= 512 * 37 * 2) {
        ++rejected_pinning;
        return cudaErrorMemoryAllocation;
    }
    return __real_cudaHostAlloc(p, bytes, flags);
}
void canonical_failure_and_readers() {
    namespace tq = tyloinfer::qsa;
    using namespace tyloi;
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    auto live = cuda::qsa_descriptor_table(32, sizeof(tq::TqBlockView), options, false);
    cuda::QsaRamCache cache(
        32, 37, 4, 16, options, live, false, "",
        [](const auto&, const auto&) -> std::vector<tyloi::encoding::qsa::MicroblockImage> {
            throw std::runtime_error("unexpected encoding");
        },
        false);
    std::vector<uint8_t> payload(2 * 512 * 37, 0x21);
    tyloi::encoding::qsa::RamKvImage view;
    view.key = payload.data();
    view.value = payload.data() + 512 * 37;
    view.key_bytes = view.value_bytes = 512 * 37;
    const auto before = cache.memory();
    reject_pinning = true;
    bool failed = false;
    try {
        cache.append_canonical_views(std::span(&view, 1), 0);
    } catch (const std::exception&) {
        failed = true;
    }
    reject_pinning = false;
    if (!failed || !rejected_pinning || cache.stats().blocks || cache.memory().payload != before.payload)
        throw std::runtime_error("pinned allocation failure published an image or was not injected");
    cache.append_canonical_views(std::span(&view, 1), 0);
    cache.wait();
    auto reader = cache.snapshot(1);
    // Retain the source image while its mapped descriptors are consumed by a
    // different stream. Truncate/publish replacement on the model stream.
    auto output = cuda::empty({int64_t(payload.size())}, options.dtype(tyloi::tensor::kUInt8));
    auto source = reader->blocks[0].image;
    cudaStream_t stream;
    TYLOINFER_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    TYLOINFER_CUDA_CHECK(
        cudaMemcpyAsync(output.data_ptr(), source->key, source->key_bytes, cudaMemcpyHostToDevice, stream));
    TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(output.data_ptr<uint8_t>() + source->key_bytes, source->value,
                                         source->value_bytes, cudaMemcpyHostToDevice, stream));
    cache.truncate(0);
    std::fill(payload.begin(), payload.end(), 0x32);
    cache.append_canonical_views(std::span(&view, 1), 4);
    std::fill(payload.begin(), payload.end(), 0x43); // archive reused immediately
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    TYLOINFER_CUDA_CHECK(cudaStreamDestroy(stream));
    const auto copied = output.cpu();
    for (size_t i = 0; i < copied.nbytes(); ++i)
        if (copied.data_ptr<uint8_t>()[i] != 0x21)
            throw std::runtime_error("active DMA source changed");
    const auto old = reader->blocks[0].read(), current = cache.reconstruction_image(0);
    for (auto* v : {&old.key, &old.value})
        for (auto x : *v)
            if (x != 0x21)
                throw std::runtime_error("snapshot reader changed");
    for (auto* v : {&current.key, &current.value})
        for (auto x : *v)
            if (x != 0x32)
                throw std::runtime_error("RAM retained the borrowed archive");
    std::cout << "Pinned allocation rejection/rollback/retry; canonical archive reuse; retained snapshot and "
                 "asynchronous DMA reader PASS\n";
}
void history_flag_replay() {
    using namespace tyloi;
    namespace tq = tyloinfer::qsa;
    const auto f = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    unsigned cases = 0;
    for (int phase = 0; phase < 4; ++phase) {
        cuda::QsaTqCache cache(128, 6, 2, 64, 3, 13, 128, f, false, 16, {}, true);
        const int n = 8 + phase;
        auto q = cuda::zeros({1, 6, n, 64}, f), kv = cuda::full({1, n, 2, 64}, .03125, f);
        auto iq = cuda::zeros({1, n, 3, 13}, f), raw = cuda::zeros({1, n, 13}, f), gate = cuda::zeros({1, n, 6, 64}, f);
        auto positions = cuda::arange(n, f.dtype(tyloi::tensor::kInt64)).reshape({1, n});
        const auto pool = [&](const auto& x, const auto&) { return cuda::zeros({1, x.size(1) / 4, 13}, f); };
        cache.forward(q, kv, kv, iq, raw, positions, pool, false, gate);
        cache.wait();
        cache.prepare_decode_tokens(1, true);
        std::vector<const tyloi::tensor::DenseTensor*> tensors;
        cache.append_graph_tensors(1, tensors);
        const tyloi::tensor::DenseTensor* table = nullptr;
        for (auto* t : tensors)
            if (t->dim() == 1 && t->numel() == 4 && t->scalar_type() == tyloi::tensor::kInt64) {
                if (table)
                    throw std::runtime_error("ambiguous flag table");
                table = t;
            }
        if (!table)
            throw std::runtime_error("missing flag table");
        auto output = cuda::empty_like(*table);
        cuda::DecodeWindow window(mfq_current_cuda_stream());
        qsa_test::capture(window, [&] { output.copy_(*table); });
        int expected = 0;
        for (int round = 0; round < 2; ++round)
            for (int width : {1, 2, 4, 8, 1})
                for (int layout : {1, 1, 2, 3, 0, 0, 3, 1}) {
                    tyloi::tensor::DenseTensor history;
                    if (layout) {
                        auto base = cuda::arange(3 * 128, f.dtype(tyloi::tensor::kInt64)).reshape({3, 128});
                        base = base + round * 1000;
                        history = layout == 3 ? base.slice(1, 0, 128, 2) : base.select(0, 0);
                        if (layout == 2)
                            history = history.to(tyloi::tensor::kInt32);
                    }
                    cache.prepare_decode_tokens(width, true, 0, history);
                    if (phase + width >= 4 || width > 1)
                        expected = layout && phase ? 1 : 0;
                    window.run();
                    auto actual = output.cpu();
                    if (actual.data_ptr<int64_t>()[3] != expected)
                        throw std::runtime_error("retained graph read a stale history-present flag");
                    if (expected && (phase + width >= 4 || width > 1)) {
                        auto first = history.narrow(-1, n - phase, 1).to(tyloi::tensor::kInt64).contiguous().cpu();
                        for (int axis = 0; axis < (layout == 3 ? 3 : 1); ++axis)
                            if (actual.data_ptr<int64_t>()[axis] != first.data_ptr<int64_t>()[axis])
                                throw std::runtime_error("history offset or axes changed");
                    }
                    ++cases;
                }
        cache.truncate(4);
        cache.prepare_decode_tokens(4, true);
        window.run();
        if (output.cpu().data_ptr<int64_t>()[3])
            throw std::runtime_error("rewind retained history flag");
    }
    std::cout << "History flag/position retained graph cases=" << cases
              << " phases=4 M=1,2,4,8 scalar/int32/strided-three-axis/empty/repeated/rewind PASS\n";
}
int main(int argc, char** argv) try {
    tyloi::cuda::Executor executor({}, 0);
    auto scope = executor.enter();
    canonical_failure_and_readers();
    history_flag_replay();
    for (int bits : {16, 8, 4}) {
        run(bits, 6, 63, 1 << 20);
        snapshot_roundtrip(bits);
    }
    graph_source_transaction();
    ram_pressure_retained_graph();
    const auto root = std::string(argc > 1 ? argv[1] : "state-test");
    shared_stage_admission_lifetime(root + "/shared-stage");
    std::cout << "QSA state lifecycle checks PASS\n";
    return 0;
} catch (const std::exception& e) {
    reject_pinning = false;
    std::cerr << e.what() << '\n';
    return 1;
}
