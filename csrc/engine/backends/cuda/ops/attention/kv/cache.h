#pragma once

#include "../attention.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>
#include <utility>

namespace tyloi::cuda {

namespace ops {

// One layer of pinned KV transfers runs beside the preceding layer's compute.
// Both slots are retired by the compute stream that consumes them.
class KvReadAhead {
public:
    KvReadAhead(Device device, std::size_t slot_bytes);
    ~KvReadAhead();
    explicit operator bool() const noexcept { return bool(impl_); }
    void submit(std::span<const DenseTensor> sources);
    std::vector<DenseTensor> take(int layer);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::pair<tyloi::DenseTensor, tyloi::DenseTensor> append_kv(tyloi::state::KvView, tyloi::DenseTensor, tyloi::DenseTensor,
                                               tyloi::DenseTensor, int64_t, bool);
}

} // namespace tyloi::cuda
