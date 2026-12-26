#include "engine/backends/cuda/ops/attention/kv/storage.h"

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/state/kv/offload.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>

namespace tyloi::ops {

struct KvGatherUploadFence {
    cuda::Event ready;
    bool pending = false;

    ~KvGatherUploadFence() {
        if (pending)
            (void)cudaEventSynchronize(ready.get());
    }
};

} // namespace tyloi::ops

namespace tyloi::cuda::ops {
namespace {

std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("CUDA KV gather size overflow");
    return a * b;
}

std::size_t add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::overflow_error("CUDA KV gather size overflow");
    return a + b;
}

const DenseTensor& dense(const Tensor& value) {
    const auto* tensor = value.representation<DenseTensor>();
    if (!tensor || !value.defined() || value.is_encoded() || !value.is_contiguous())
        throw std::invalid_argument("CUDA KV gather requires contiguous dense tensors");
    return *tensor;
}

} // namespace

std::size_t gather_kv(std::span<const tyloi::ops::KvGatherRow> selected, const tyloi::ops::KvGatherWorkspace& work,
                      const void* mapped_host) {
    const auto& output = dense(work.rows);
    const auto& host = dense(work.host);
    const auto& upload = dense(work.upload);
    const auto& descriptors = dense(work.descriptors);
    const auto& device_descriptors = dense(work.device_descriptors);
    if (!output.is_cuda() || output.device().index < 0 || output.dim() != 2 || output.size(0) <= 0 ||
        output.size(1) <= 0 || !output.element_size() || selected.empty() ||
        selected.size() > static_cast<std::size_t>(output.size(0)) || !output.data_ptr() || !upload.data_ptr() ||
        !host.data_ptr() || !descriptors.data_ptr() || !device_descriptors.data_ptr() ||
        upload.device() != output.device() || upload.dim() != 2 || upload.sizes() != output.sizes() ||
        upload.scalar_type() != output.scalar_type() || !host.is_cpu() || host.device().index != 0 ||
        !host.is_pinned() || host.dim() != 2 || host.sizes() != output.sizes() ||
        host.scalar_type() != output.scalar_type() || !descriptors.is_cpu() || descriptors.device().index != 0 ||
        !descriptors.is_pinned() || descriptors.dim() != 1 || descriptors.scalar_type() != kInt64 ||
        device_descriptors.device() != output.device() || device_descriptors.dim() != 1 ||
        device_descriptors.scalar_type() != kInt64 || work.heads <= 0 || work.key_width < 0 ||
        output.size(1) % work.heads != 0 || (work.key_width && work.key_width >= output.size(1) / work.heads))
        throw std::invalid_argument("invalid fixed CUDA KV gather workspace");

    const auto capacity = static_cast<std::size_t>(output.size(0));
    const auto width = static_cast<std::size_t>(output.size(1));
    const auto element = output.element_size();
    const auto row_bytes = multiply(width, element);
    const auto heads = static_cast<std::size_t>(work.heads);
    const auto parts = work.key_width ? multiply(heads, 2) : std::size_t(1);
    const auto copy_count = multiply(selected.size(), parts);
    const auto descriptor_bytes = add(4 * sizeof(std::int64_t), multiply(copy_count, sizeof(MoeMappedCopyDescriptor)));
    if (descriptor_bytes > descriptors.nbytes() || descriptor_bytes > device_descriptors.nbytes() ||
        copy_count > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
        throw std::invalid_argument("CUDA KV gather descriptor workspace is too small");

    std::size_t cold_bytes = 0;
    for (const auto& selected_row : selected) {
        const auto& source = dense(selected_row.source);
        if (!source.data_ptr() || (!source.is_cpu() && source.device() != output.device()) ||
            (source.is_cpu() && source.device().index != 0) || source.dim() != 2 || source.size(0) <= 0 ||
            source.size(1) != output.size(1) || source.scalar_type() != output.scalar_type() || selected_row.row < 0 ||
            selected_row.row >= source.size(0) || selected_row.output < 0 ||
            static_cast<std::uint64_t>(selected_row.output) >= capacity)
            throw std::invalid_argument("invalid CUDA KV gather row");
        if (source.is_cpu())
            cold_bytes = add(cold_bytes, row_bytes);
    }
    if (cold_bytes > host.nbytes() || cold_bytes > upload.nbytes())
        throw std::invalid_argument("CUDA KV gather staging workspace is too small");

    // A graph request follows the previous use of the shared mapped buffer.
    // Eager copies still fence both the descriptors and pinned upload data.
    std::optional<MfqCudaGuard> guard;
    if (!mapped_host) {
        guard.emplace(output.device().index);
        if (!work.upload_fence)
            work.upload_fence = std::make_shared<tyloi::ops::KvGatherUploadFence>();
        auto& fence = *work.upload_fence;
        if (fence.pending) {
            fence.ready.synchronize();
            fence.pending = false;
        }
    }

    auto* host_data = static_cast<std::uint8_t*>(host.data_ptr());
    auto* upload_data = static_cast<std::uint8_t*>(upload.data_ptr());
    const auto* gpu_source = mapped_host ? static_cast<const std::uint8_t*>(mapped_host) : upload_data;
    auto* destination = static_cast<std::uint8_t*>(output.data_ptr());
    auto* header = descriptors.data_ptr<std::int64_t>();
    auto* copies = reinterpret_cast<MoeMappedCopyDescriptor*>(header + 4);
    std::size_t cold_offset = 0, count = 0, total = 0;
    const auto append = [&](std::uint8_t* target, const std::uint8_t* source, std::size_t bytes) {
        if (count && mapped_host) {
            auto& previous = copies[count - 1];
            if (previous.destination + previous.bytes == reinterpret_cast<std::uintptr_t>(target) &&
                previous.source + previous.bytes == reinterpret_cast<std::uintptr_t>(source)) {
                previous.bytes = add(previous.bytes, bytes);
                total = add(previous.offset, add(previous.bytes, 15) & ~std::size_t(15));
                return;
            }
        }
        const auto padded = add(bytes, 15) & ~std::size_t(15);
        copies[count++] = {reinterpret_cast<std::uint64_t>(target), reinterpret_cast<std::uint64_t>(source), total,
                           bytes};
        total = add(total, padded);
    };
    for (const auto& selected_row : selected) {
        const auto& source = selected_row.source.dense();
        const auto* input = static_cast<const std::uint8_t*>(source.data_ptr()) +
                            multiply(static_cast<std::size_t>(selected_row.row), row_bytes);
        if (source.is_cpu()) {
            std::memcpy(host_data + cold_offset, input, row_bytes);
            input = gpu_source + cold_offset;
            cold_offset += row_bytes;
        }
        const auto row = static_cast<std::size_t>(selected_row.output);
        if (!work.key_width) {
            append(destination + row * row_bytes, input, row_bytes);
        } else {
            const auto keys = multiply(static_cast<std::size_t>(work.key_width), element);
            const auto values = row_bytes / heads - keys;
            for (std::size_t head = 0; head < heads; ++head) {
                append(destination + (head * capacity + row) * keys, input + head * keys, keys);
                append(destination + capacity * heads * keys + (head * capacity + row) * values,
                       input + heads * keys + head * values, values);
            }
        }
    }
    if (total > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
        throw std::overflow_error("CUDA KV gather copy range overflow");
    header[0] = static_cast<std::int64_t>(count);
    header[1] = static_cast<std::int64_t>(total);
    header[2] = header[3] = 0;

    if (mapped_host)
        return cold_bytes;
    const auto stream = current_stream().stream();
    auto& fence = *work.upload_fence;
    try {
        if (cold_bytes)
            TYLOINFER_NATIVE_CUDA_CHECK(
                cudaMemcpyAsync(upload_data, host_data, cold_bytes, cudaMemcpyHostToDevice, stream));
        TYLOINFER_NATIVE_CUDA_CHECK(
            cudaMemcpyAsync(device_descriptors.data_ptr(), header, descriptor_bytes, cudaMemcpyHostToDevice, stream));
        fence.ready.record(stream);
        fence.pending = true;
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        throw;
    }
    const auto blocks = std::min<std::size_t>(256, total / 4096 + (total % 4096 != 0));
    moe_copy_mapped(device_descriptors.data_ptr(),
                    reinterpret_cast<const std::uint32_t*>(device_descriptors.data_ptr<std::int64_t>() + 2),
                    static_cast<int>(blocks), 256, stream);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return cold_bytes;
}

SelectedKvRows stage_selected_kv(state::KvOffloadSequence& sequence, const DenseTensor& encoded,
                                 const DenseTensor& selection, std::int64_t capacity, std::int64_t heads,
                                 std::int64_t key_width, const DenseTensor& positions) {
    auto* lane = &sequence;
    auto batch = stage_selected_kv({&lane, 1}, encoded.unsqueeze(0), selection, capacity, heads, key_width,
                                   positions.defined() ? positions.unsqueeze(0) : DenseTensor{});
    return {batch.rows.select(0, 0), std::move(batch.indices), std::move(batch.lengths)};
}

SelectedKvRows stage_selected_kv(std::span<state::KvOffloadSequence* const> sequences, const DenseTensor& encoded,
                                 const DenseTensor& selection, std::int64_t capacity, std::int64_t heads,
                                 std::int64_t key_width, const DenseTensor& positions) {
    if (sequences.empty() || std::ranges::any_of(sequences, [](auto* sequence) { return !sequence; }) ||
        !encoded.is_cuda() || encoded.dim() != 3 || encoded.size(0) != std::ssize(sequences) || encoded.size(1) <= 0 ||
        (encoded.size(0) > 1 && key_width) || selection.dim() != 3 || selection.size(2) <= 0 ||
        selection.size(0) != encoded.size(0) || selection.size(1) != encoded.size(1) ||
        selection.scalar_type() != kInt32 || selection.device() != encoded.device() || !selection.is_contiguous() ||
        capacity <= 0 || selection.numel() > std::numeric_limits<std::int64_t>::max() - encoded.size(0) - 1 ||
        capacity > std::numeric_limits<std::int32_t>::max() ||
        capacity > std::numeric_limits<std::int64_t>::max() / encoded.size(0) ||
        (positions.defined() &&
         (positions.dim() != 2 || positions.size(0) != encoded.size(0) || positions.size(1) != encoded.size(1) ||
          positions.scalar_type() != kInt64 || positions.device() != encoded.device() || !positions.is_contiguous())))
        throw std::invalid_argument("invalid staged KV selection");
    struct Stage {
        struct Selection {
            std::int32_t token = -1, slot = 0;
        };
        DenseTensor raw, host_raw, host_metadata, metadata, ids, lengths, host_positions;
        std::shared_ptr<tyloi::ops::KvGatherWorkspace> gather;
        std::vector<state::KvOffloadSequence*> sequences;
        std::vector<std::vector<std::int64_t>> selected;
        std::vector<Selection> remap;
        std::vector<state::KvOffloadSequence::GatherSlice> slices;
        std::vector<std::int64_t> starts;
        std::optional<MappedHostExchange> exchange;
        const void* mapped_payload = nullptr;
        const void* mapped_descriptors = nullptr;
        const void* mapped_metadata = nullptr;
    };
    const auto batch = encoded.size(0), tokens = encoded.size(1);
    const bool stage_on_host = std::ranges::all_of(
        sequences, [&](const auto* sequence) { return sequence->supports_staged_host_append(encoded.scalar_type()); });
    auto* window = DecodeWindow::recording();
    const auto allocate = [&] {
        auto result = std::make_shared<Stage>();
        const auto host = TensorOptions{}.device(kCPU).pinned_memory(true);
        result->raw = cuda::empty(encoded.sizes(), encoded.options());
        if (stage_on_host)
            result->host_raw = cuda::empty(encoded.sizes(), host.dtype(encoded.scalar_type()));
        const auto entries = selection.numel() + batch;
        const auto metadata_words = entries + entries % 2;
        result->host_metadata = cuda::zeros({metadata_words}, host.dtype(kInt32));
        result->metadata = cuda::full({metadata_words}, -1, selection.options());
        result->ids = result->metadata.narrow(0, 0, selection.numel()).reshape(selection.sizes());
        result->lengths = result->metadata.narrow(0, selection.numel(), batch);
        if (positions.defined())
            result->host_positions = cuda::empty(positions.sizes(), host.dtype(kInt64));
        result->gather = sequences.front()->gather_workspace(batch * capacity, heads, key_width);
        if (window && stage_on_host && MappedHostExchange::supported(encoded.get_device())) {
            const auto mapped = [](const DenseTensor& tensor) -> const void* {
                void* pointer = nullptr;
                const auto status = cudaHostGetDevicePointer(&pointer, tensor.data_ptr(), 0);
                if (status == cudaErrorInvalidValue || status == cudaErrorNotSupported ||
                    status == cudaErrorMemoryAllocation) {
                    (void)cudaGetLastError();
                    return nullptr;
                }
                TYLOINFER_NATIVE_CUDA_CHECK(status);
                return pointer;
            };
            result->mapped_payload = mapped(result->gather->host.dense());
            result->mapped_descriptors = mapped(result->gather->descriptors.dense());
            result->mapped_metadata = mapped(result->host_metadata);
            if (result->mapped_payload && result->mapped_descriptors && result->mapped_metadata)
                result->exchange.emplace(encoded.options());
            else
                result->mapped_payload = nullptr;
        }
        result->sequences.assign(sequences.begin(), sequences.end());
        result->selected.resize(batch);
        const auto unique_rows = std::min(capacity, selection.numel() / batch);
        for (auto& lane : result->selected)
            lane.reserve(unique_rows);
        if (tokens > 1)
            result->remap.resize(std::bit_ceil(std::size_t(2) * unique_rows));
        result->slices.reserve(batch);
        result->starts.resize(batch);
        return result;
    };
    const auto stage = window ? window->workspace<Stage>(sequences.front(),
                                                         [&] {
                                                             const ResidentAllocationScope resident;
                                                             return allocate();
                                                         })
                              : allocate();
    if (!std::ranges::equal(stage->sequences, sequences) || stage->raw.sizes() != encoded.sizes() ||
        stage->raw.scalar_type() != encoded.scalar_type() || stage->raw.device() != encoded.device() ||
        stage->ids.sizes() != selection.sizes() || stage->host_raw.defined() != stage_on_host ||
        stage->host_positions.defined() != positions.defined() ||
        (positions.defined() && stage->host_positions.sizes() != positions.sizes()) ||
        stage->gather->rows.size(0) != batch * capacity || stage->gather->heads != heads ||
        stage->gather->key_width != key_width)
        throw std::logic_error("staged KV gather geometry changed");
    stage->raw.copy_(encoded);
    const auto stream = current_stream(encoded.get_device()).stream();
    const auto copy_to_host = [&] {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(stage->host_metadata.data_ptr(), selection.data_ptr(),
                                                    selection.nbytes(), cudaMemcpyDeviceToHost, stream));
        if (positions.defined())
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(stage->host_positions.data_ptr(), positions.data_ptr(),
                                                        positions.nbytes(), cudaMemcpyDeviceToHost, stream));
        if (stage_on_host)
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(stage->host_raw.data_ptr(), stage->raw.data_ptr(),
                                                        stage->raw.nbytes(), cudaMemcpyDeviceToHost, stream));
    };
    const auto gather = [stage, stage_on_host, stream, capacity, batch, tokens] {
        for (std::int64_t lane = 0; lane < batch; ++lane) {
            const auto start = stage->sequences[lane]->position();
            if (stage->host_positions.defined() &&
                stage->host_positions.data_ptr<std::int64_t>()[lane * tokens] != start)
                throw std::logic_error("staged KV append is not contiguous");
            stage->starts[lane] = start;
        }
        std::int64_t appended = 0;
        try {
            stage->slices.clear();
            const auto slots = stage->ids.numel() / batch;
            auto* first = stage->host_metadata.data_ptr<std::int32_t>();
            auto* lengths = first + stage->ids.numel();
            for (std::int64_t lane = 0; lane < batch; ++lane) {
                auto& sequence = *stage->sequences[lane];
                ++appended;
                if (stage_on_host)
                    sequence.append_host(stage->host_raw.select(0, lane), true);
                else
                    sequence.append(stage->raw.select(0, lane));
                auto* ids = first + lane * slots;
                auto& selected = stage->selected[lane];
                selected.clear();
                auto& remap = stage->remap;
                if (tokens > 1)
                    std::fill(remap.begin(), remap.end(), Stage::Selection{});
                const auto mask = remap.empty() ? 0 : remap.size() - 1;
                for (std::int64_t i = 0; i < slots; ++i) {
                    if (ids[i] < 0)
                        continue;
                    if (tokens == 1) {
                        selected.push_back(ids[i]);
                        ids[i] = static_cast<std::int32_t>(selected.size() - 1);
                    } else {
                        // Hash on the token, preserving the order of the first
                        // occurrence. The table holds at most half its slots.
                        const auto token = std::uint32_t(ids[i]);
                        const auto hash = (token ^ (token >> 16)) * std::uint32_t{0x9e3779b9};
                        auto slot = std::size_t(hash ^ (hash >> 16)) & mask;
                        while (remap[slot].token >= 0 && remap[slot].token != ids[i])
                            slot = (slot + 1) & mask;
                        auto& entry = remap[slot];
                        if (entry.token < 0) {
                            if (std::ssize(selected) == capacity)
                                throw std::logic_error("selected KV exceeds the staging capacity");
                            entry = {ids[i], static_cast<std::int32_t>(selected.size())};
                            selected.push_back(ids[i]);
                        }
                        ids[i] = entry.slot;
                    }
                }
                if (std::ssize(selected) > capacity)
                    throw std::logic_error("selected KV exceeds the staging capacity");
                lengths[lane] = static_cast<std::int32_t>(selected.size());
                stage->slices.push_back({&sequence, selected, lane * capacity});
            }
            if (stage->exchange) {
                auto* header = stage->gather->descriptors.dense().data_ptr<std::int64_t>();
                std::fill_n(header, 4, 0);
            }
            stage->sequences.front()->gather_into(stage->slices, *stage->gather, stage->mapped_payload);
            if (!stage->exchange)
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(stage->metadata.data_ptr(), first, stage->metadata.nbytes(),
                                                            cudaMemcpyHostToDevice, stream));
        } catch (...) {
            while (appended) {
                --appended;
                auto& sequence = *stage->sequences[appended];
                if (sequence.position() != stage->starts[appended])
                    sequence.truncate(stage->starts[appended]);
            }
            throw;
        }
    };
    if (stage->exchange) {
        const auto& exchange = *stage->exchange;
        window->enroll({stage.get(),
                        [stage] { stage->exchange->reset(); },
                        [stage, gather, stream] {
                            stage->exchange->wait_request(stream);
                            gather();
                            stage->exchange->publish();
                        },
                        {},
                        [stage] { stage->exchange->cancel(); }});
        cudaStreamCaptureStatus capture;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture == cudaStreamCaptureStatusActive) {
            if (env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
                std::fprintf(stderr, "native_mapped_kv_gather actual_match=1 rows=%lld tokens=%lld\n",
                             static_cast<long long>(batch), static_cast<long long>(tokens));
            }
            copy_to_host();
            exchange.request(stream);
            // The next layer cannot publish its request until this consumer
            // has finished with the shared payload and descriptor buffers.
            auto& packet = stage->gather->device_descriptors.dense();
            const auto packet_capacity =
                (packet.nbytes() - 4 * sizeof(std::uint64_t)) / sizeof(MoeMappedCopyDescriptor);
            moe_snapshot_mapped(stage->mapped_descriptors, exchange.ready(), packet.data_ptr(), packet_capacity, stream,
                                true);
            snapshot_mapped_payload(exchange.ready(), stage->mapped_metadata, stage->metadata.data_ptr(),
                                    stage->metadata.nbytes(), stream);
            const auto blocks = std::min<std::size_t>(256, (stage->gather->rows.nbytes() - 1) / 4096 + 1);
            moe_copy_mapped(packet.data_ptr(), packet.data_ptr<std::uint32_t>() + 4, int(blocks), 256, stream);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
        }
    } else if (window) {
        copy_to_host();
        window->host_barrier(gather);
    } else {
        // Without a graph owner, this call owns the pinned transfer buffers.
        try {
            copy_to_host();
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
            gather();
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
        } catch (...) {
            (void)cudaStreamSynchronize(stream);
            throw;
        }
    }
    return {stage->gather->rows.dense().reshape({batch, capacity, encoded.size(2)}), stage->ids, stage->lengths};
}

} // namespace tyloi::cuda::ops
