#include "tq_projection_cases.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/ops/ops.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"
#include "engine/backends/cuda/executor/residency/cache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/ops/ffn.h"
#include "engine/residency.h"
#include "engine/weights/loader.h"

#include <cstdint>
#include <memory>
#include <span>

namespace tyloi::cuda::test {

namespace tq_rebinding_detail {
struct Layer {
    tensor::Tensor weight;

    template <class Visit> void visit_tensors(const Visit& visit) { visit(weight); }
};
} // namespace tq_rebinding_detail

void verify_tq_weight_rebinding(const encoding::TqTable& table, Executor& executor) {
    const auto require = [](bool condition, const char* message) {
        if (!condition)
            throw std::runtime_error(message);
    };
    const auto get_tq = [](const tensor::Tensor& tensor) -> const encoding::TqTensor& {
        const auto* weight = tensor.representation<encoding::TqTensor>();
        if (!weight)
            throw std::runtime_error("rebound projection lost its TQ geometry");
        return *weight;
    };
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    constexpr std::int64_t rows = 256;
    const auto width = table.width();
    const auto host_weight = [&](std::int64_t offset) {
        return tensor::Tensor(std::make_shared<encoding::TqTensor>(
            to_device_tq(table.slice_rows(offset, offset + rows), width, device.index, false)));
    };
    const auto host = host_weight(0);
    const auto original = host.relocated(device);
    executor.drain();
    const auto& source_weight = get_tq(original);
    require(get_tq(host).storage()->device.is_cpu() && source_weight.device() == device &&
                source_weight.storage()->device == device &&
                source_weight.storage() == source_weight.image().storage() &&
                source_weight.storage().use_count() == 1 &&
                source_weight.image().data_ptr() != get_tq(host).image().data_ptr(),
            "TQ relocation retained the wrong physical storage");

    auto replacement = source_weight.image().clone();
    const auto* encoded = original.representation<encoding::EncodedTensor>();
    require(encoded != nullptr, "TQ storage is unavailable to the ordinary encoded projection");
    auto projections = std::make_shared<weights::DenseProjections>();
    projections->down = tensor::Tensor(encoded->with_buffers(std::span(&replacement, 1)));
    require(get_tq(projections->down).storage() == replacement.storage() &&
                get_tq(projections->down).storage() != source_weight.storage() &&
                get_tq(projections->down).byte_offset() == 0 && projections->down.size(0) == rows &&
                projections->down.size(1) == width && projections->down.scalar_type() == tensor::kFloat16 &&
                get_tq(projections->down).layout().words == source_weight.layout().words,
            "TQ buffer replacement changed the layout or retained the old address");
    bool rejected = false;
    try {
        const auto short_image = replacement.narrow(0, 1, replacement.numel() - 1);
        (void)encoded->with_buffers(std::span(&short_image, 1));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "TQ rebinding skipped the original image validation");

    const auto gpu = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
    const auto input = cuda::full({1, width}, .25f, gpu);
    const auto output = [&](const tensor::Tensor& weight) { return tyloi::ops::linear(input, weight).dense(); };
    const auto expected = output(original).to(tensor::kCPU, tensor::kFloat32);
    const auto compare = [&](const tensor::DenseTensor& value, const tensor::DenseTensor& reference) {
        const auto actual = value.to(tensor::kCPU, tensor::kFloat32);
        require(std::equal(actual.data_ptr<float>(), actual.data_ptr<float>() + rows, reference.data_ptr<float>()),
                "TQ projection changed output after its image was replaced");
    };
    compare(output(projections->down), expected);

    int can_map = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device.index));
    if (can_map) {
        Residency cache;
        cache.register_dense(projections);
        const auto context = cuda::default_context(device.index);
        const auto old_limit = context->memory_stats().limit;
        const auto bytes = replacement.nbytes();
        try {
            context->reclaim_idle_memory();
            const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
            context->set_memory_limit(live + bytes);
            const auto borrow = [&] {
                cache.borrow_dense(device, context->available_memory() + bytes, 0, [](std::size_t) {});
            };
            borrow();
            require(!cache.has_borrowed_dense(), "TQ loan moved a backing retained by a separate view");
            replacement = {};
            borrow();
            require(cache.borrowed_dense_bytes(device) == bytes &&
                        get_tq(projections->down).storage()->device.is_cpu() && projections->down.device() == device,
                    "unaliased TQ backing could not be loaned as an ordinary encoded projection");
            context->set_memory_limit(old_limit);
            compare(output(projections->down), expected);
            cache.restore_dense(device, 0);
            require(!cache.has_borrowed_dense() && get_tq(projections->down).storage()->device == device,
                    "TQ loan did not restore a device backing");
        } catch (...) {
            context->set_memory_limit(old_limit);
            throw;
        }
    }
    {
        auto output_mailbox = cuda::empty({1, rows}, gpu.dtype(expected.scalar_type()));
        DecodeWindow window(mfq_current_cuda_stream());
        auto capture = window.begin_capture();
        while (capture->next()) {
            bool warm;
            try {
                output_mailbox.copy_(output(projections->down));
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
        require(window.valid() && window.can_enqueue_device_only(),
                "ordinary TQ projection could not replay full device Graph");
        window.run();
        compare(output_mailbox, expected);
    }

    if (can_map) {
        // An actual dense FFN must populate the reusable grouped projection
        // plan before testing the borrowed Gate/Up pages.
        auto group = std::make_shared<weights::DenseProjections>();
        group->gate_up = {host_weight(2 * rows).relocated(device), host_weight(3 * rows).relocated(device)};
        group->down = host_weight(4 * rows).relocated(device);
        Residency cache;
        cache.register_dense(group);
        std::size_t bytes = group->down.backing_nbytes();
        for (const auto& weight : group->gate_up)
            bytes += weight.backing_nbytes();
        const auto input = cuda::full({3, width}, .125, gpu);
        const auto run = [&] {
            return tyloi::ops::Ffn::dense(tensor::Tensor(input), group->gate_up, group->down,
                                          tyloi::ops::MlpActivation::silu_gated, 0)
                .dense();
        };
        const auto oracle = run().cpu();
        const auto require_same = [&](const tensor::DenseTensor& value, const char* message) {
            const auto actual = value.cpu().contiguous();
            require(actual.sizes() == oracle.sizes() && actual.scalar_type() == oracle.scalar_type() &&
                        std::memcmp(actual.data_ptr(), oracle.data_ptr(), oracle.nbytes()) == 0,
                    message);
        };
        require_same(run(), "reused TQ group changed its eager result");
        const auto context = cuda::default_context(device.index);
        const auto limit = context->memory_stats().limit;
        const auto borrow = [&] {
            context->reclaim_idle_memory();
            const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
            context->set_memory_limit(live + bytes);
            cache.borrow_dense(device, context->available_memory() + bytes, 0, [](std::size_t) {});
            context->set_memory_limit(limit);
        };
        const auto capture_and_compare = [&](bool check_loan) {
            // In a complete model Graph, the model retains its ordinary Down
            // projection directly. This fixture isolates the grouped owners.
            const auto down_owner = group->down;
            auto mailbox = cuda::empty_like(input);
            DecodeWindow window(mfq_current_cuda_stream());
            auto capture = window.begin_capture();
            while (capture->next()) {
                bool repeat;
                try {
                    mailbox.copy_(run());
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
            capture.reset();
            if (check_loan) {
                borrow();
                require(!cache.has_borrowed_dense(), "live TQ group Graph lost its two weight owners");
            }
            window.run();
            require_same(mailbox, check_loan ? "live TQ group Graph changed before loan"
                                             : "TQ FFN Graph changed after loan restoration");
        };
        try {
            capture_and_compare(true);
            executor.drain();
            borrow();
            require(cache.borrowed_dense_bytes(device) == bytes && get_tq(group->down).storage()->device.is_cpu() &&
                        get_tq(group->gate_up[0]).storage()->device.is_cpu() &&
                        get_tq(group->gate_up[1]).storage()->device.is_cpu(),
                    "idle TQ group plan retained one or more borrowable FFN images");
            require_same(run(), "mapped TQ group used stale device descriptors");
            cache.restore_dense(device, 0);
            require(!cache.has_borrowed_dense(), "grouped TQ FFN weights were not restored");
            capture_and_compare(false);
        } catch (...) {
            context->set_memory_limit(limit);
            throw;
        }
    }

    const auto second = host_weight(rows);
    const auto second_expected = output(second.relocated(device)).to(tensor::kCPU, tensor::kFloat32);
    std::array<tq_rebinding_detail::Layer, 2> layers{{{host}, {second}}};
    const auto stream = weights::LayerStream::prepare(device, true, layers, {});
    require(stream->host_bytes() >= host.backing_nbytes() && get_tq(layers[0].weight).storage()->device == device,
            "TQ streaming did not install device views of the host images");
    for (const auto index : {0, 1, 0}) {
        executor.stage_layer(index);
        compare(output(layers[index].weight), index == 0 ? expected : second_expected);
    }
}

} // namespace tyloi::cuda::test
