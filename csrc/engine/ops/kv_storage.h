#pragma once

#include "engine/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>

namespace tyloi::ops {

// Dense CPU/CUDA arena view; retains the original backing without copying.
tensor::Tensor storage_view(const tensor::Tensor& arena, std::size_t offset, std::span<const std::int64_t> shape,
                            tensor::ScalarType dtype);
inline tensor::Tensor storage_view(const tensor::Tensor& arena, std::size_t offset,
                                   std::initializer_list<std::int64_t> shape, tensor::ScalarType dtype) {
    return storage_view(arena, offset, std::span<const std::int64_t>(shape.begin(), shape.size()), dtype);
}

// CUDA pointer tables retain their addresses; the upload completes before return.
void bind_kv_chunk(tensor::Tensor keys, tensor::Tensor values, std::size_t index, const tensor::Tensor& key_chunk,
                   const tensor::Tensor& value_chunk);

struct KvGatherUploadFence;

struct KvGatherWorkspace {
    tensor::Tensor rows, upload, host, descriptors, device_descriptors;
    std::int64_t heads = 1, key_width = 0;
    mutable std::shared_ptr<KvGatherUploadFence> upload_fence;
};

struct KvGatherRow {
    tensor::Tensor source;
    std::int64_t row = 0, output = 0;
};

// Copies CPU rows into pinned staging before submission; returns uploaded bytes.
// A mapped host alias leaves the prepared descriptors for a graph consumer.
// The caller orders GPU consumers before reuse, and the backend protects eager uploads.
std::size_t gather_kv(std::span<const KvGatherRow> rows, const KvGatherWorkspace& workspace,
                      const void* mapped_host = nullptr);

} // namespace tyloi::ops
