#pragma once

#include "engine/ops/kv_storage.h"

namespace tyloi::state {
class KvOffloadSequence;
}

namespace tyloi::cuda::ops {

void bind_kv_chunk(Tensor keys, Tensor values, std::size_t index, const Tensor& key_chunk, const Tensor& value_chunk);
std::size_t gather_kv(std::span<const tyloi::ops::KvGatherRow> rows, const tyloi::ops::KvGatherWorkspace& workspace,
                      const void* mapped_host);

struct SelectedKvRows {
    DenseTensor rows, indices, lengths;
};

SelectedKvRows stage_selected_kv(state::KvOffloadSequence& sequence, const DenseTensor& encoded,
                                 const DenseTensor& selection, std::int64_t capacity, std::int64_t heads = 1,
                                 std::int64_t key_width = 0, const DenseTensor& positions = {});
SelectedKvRows stage_selected_kv(std::span<state::KvOffloadSequence* const> sequences, const DenseTensor& encoded,
                                 const DenseTensor& selection, std::int64_t capacity, std::int64_t heads = 1,
                                 std::int64_t key_width = 0, const DenseTensor& positions = {});

} // namespace tyloi::cuda::ops
