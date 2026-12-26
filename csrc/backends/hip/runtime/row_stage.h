#pragma once
#include "backend.h"
#include <cstdint>
#include <vector>

// A prepared table-row transfer. Encodings stay in their own loader; graph
// consumers use stable output storage and never allocate inside upload/decode.
class RowStage {
  public:
    virtual ~RowStage() = default;
    virtual mfq_tensor_backend::Tensor output() const = 0;
    virtual bool mapped_rows() const = 0;
    // Return true only when the host packet is reusable and its device-side
    // consumers remain ordered before the next upload on the current stream.
    virtual bool wait_upload_reuse() { return false; }
    virtual void upload(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) = 0;
    virtual void decode() = 0;
};

#include "nint_row_pipeline.h"
