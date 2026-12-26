#include "engine/weights/rows/source.h"
#include "engine/weights/source/read.h"
#include "engine/weights/memory.h"
#include "engine/weights/encoding/rows.h"
#include "engine/weights/rows/gguf.h"
#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/native/env.h"
#else
#include <cstdlib>
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

std::shared_ptr<tyloi::weights::Rows> tyloi::weights::load_gguf_rows(const source::Source& source,
                                                                     const std::string& name, bool prefer_mapping) {
    auto table = std::make_shared<GgufRows>(source, name, prefer_mapping);
    observe_streamed_ple(table, static_cast<std::size_t>(require_tensor(source, name).nbytes));
    return std::make_shared<Rows>(std::move(table));
}

tyloi::weights::RetainedRowReader tyloi::weights::retain_row_reader(const source::Source& source,
                                                                    const std::string& name, bool prefer_mapping) {
    auto batch = source.tensor_batch_reader(name);
    bool parallel = source.supports_parallel_tensor_reads();
    if (prefer_mapping || !parallel || !batch) {
        if (auto mapped = source.mapped_tensor_batch_reader(name)) {
            batch = std::move(mapped);
            parallel = true;
        } else if (auto mapped = source.mapped_tensor_reader(name)) {
            batch = [mapped = std::move(mapped)](const std::vector<ReadSpan>& ranges) {
                for (const auto& range : ranges)
                    mapped(range.offset, range.destination, range.size);
            };
            parallel = true;
        }
    }
    if (!batch) {
        auto read = source.tensor_reader(name);
        if (!read)
            throw std::invalid_argument("row table has no retained reader: " + name);
        batch = [read = std::move(read)](const std::vector<ReadSpan>& ranges) {
            for (const auto& range : ranges)
                read(range.offset, range.destination, range.size);
        };
    }
    return {std::move(batch), parallel};
}

std::shared_ptr<tyloi::weights::Rows> tyloi::weights::load_dense_rows(const source::Source& source,
                                                                      const std::string& name) {
    const auto& record = tyloi::require_tensor(source, name);
    ScalarType dtype;
    if (record.dtype == "BF16")
        dtype = kBFloat16;
    else if (record.dtype == "F16")
        dtype = kFloat16;
    else if (record.dtype == "F32")
        dtype = kFloat32;
    else
        throw std::invalid_argument("dense row table requires floating storage: " + name);
    const auto layout = read_dense_layout(source, record, scalar_size(dtype), 2);
    auto [batch, parallel] = retain_row_reader(source, name);
    auto table = std::make_shared<Rows>(
        layout.shape[0], layout.shape[1], dtype,
        [batch = std::move(batch), offset = layout.offset](const std::vector<ReadSpan>& ranges) {
            auto source_ranges = ranges;
            for (auto& range : source_ranges)
                range.offset += offset;
            batch(source_ranges);
        },
        parallel);
    observe_streamed_ple(table, table->nbytes());
    return table;
}

namespace {
const char* row_option(const char* name) {
#if TYLOINFER_HAS_CUDA
    return tyloi::cuda::env_lookup(name);
#else
    return std::getenv(name);
#endif
}
} // namespace

std::shared_ptr<tyloi::NintRows> tyloi::weights::load_nint_rows(const tyloi::source::Source& source,
                                                                const std::string& name, bool prefer_mapping) {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}
