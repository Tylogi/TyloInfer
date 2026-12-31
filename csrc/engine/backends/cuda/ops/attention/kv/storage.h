#pragma once

#include "engine/ops/kv_storage.h"

namespace tyloi::state {
class KvOffloadSequence;
}

namespace tyloi::cuda::ops {

void bind_kv_chunk(tensor::Tensor keys, tensor::Tensor values, std::size_t index, const tensor::Tensor& key_chunk,
                   const tensor::Tensor& value_chunk);
std::size_t gather_kv(std::span<const tyloi::ops::KvGatherRow> rows, const tyloi::ops::KvGatherWorkspace& workspace,
                      const void* mapped_host);

struct SelectedKvRows {
    tensor::DenseTensor rows, indices, lengths;
};

SelectedKvRows stage_selected_kv(state::KvOffloadSequence& sequence, const tensor::DenseTensor& encoded,
                                 const tensor::DenseTensor& selection, std::int64_t capacity, std::int64_t heads = 1,
                                 std::int64_t key_width = 0, const tensor::DenseTensor& positions = {});
SelectedKvRows stage_selected_kv(std::span<state::KvOffloadSequence* const> sequences,
                                 const tensor::DenseTensor& encoded, const tensor::DenseTensor& selection,
                                 std::int64_t capacity, std::int64_t heads = 1, std::int64_t key_width = 0,
                                 const tensor::DenseTensor& positions = {});

} // namespace tyloi::cuda::ops
