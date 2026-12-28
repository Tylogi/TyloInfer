#pragma once

#include "engine/memory/host.h"
#include "engine/tensor/encoding/ggml/include/ggml.h"
#include "engine/tensor/encoding/readers/span.h"
#include "engine/tensor/encoding/readers/tq_rows.h"
#include "engine/tensor/tensor.h"
#include "engine/weights/source/source.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tyloi {
class NintRows;
class NintRowBatch;
class TqTable;
} // namespace tyloi
namespace tyloi::weights {
void append_nint_rows(const NintRows& table, const std::int64_t* rows, std::size_t count, NintRowBatch& batch,
                      int threads = 1);

class GgufRows;
/** Own immutable selected-row readers without materializing the table. */
class Rows final : public TensorImpl {
  public:
    /** Retain a streamed TQ table and its segment readers. */
    explicit Rows(std::shared_ptr<TqTable> table);
    /** Retain a streamed NINT table and its row selectors. */
    explicit Rows(std::shared_ptr<NintRows> table);
    explicit Rows(std::shared_ptr<GgufRows> table);
    using Read = std::function<void(const std::vector<ReadSpan>&)>;
    using Row = std::pair<std::int64_t, std::byte*>;
    /** Retain a dense matrix's payload reader without loading the table. */
    Rows(std::int64_t rows, std::int64_t width, ScalarType dtype, Read read, bool parallel = false);
    bool defined() const noexcept override;
    std::int64_t dim() const noexcept override { return 2; }
    std::int64_t numel() const override;
    std::size_t nbytes() const override;
    std::size_t backing_nbytes() const override;
    std::int64_t size(std::int64_t dimension) const override;
    ScalarType scalar_type() const noexcept override { return dtype_; }
    const Device& device() const noexcept override { return device_; }
    bool is_contiguous() const noexcept override { return false; }
    bool is_encoded() const noexcept override { return true; }
    std::vector<const DenseTensor*> buffers() const override { return {}; }
    void record_stream(std::uintptr_t, std::shared_ptr<void> = {}) const override {}
    /** Retain the source on CPU; reject relocating an unread table to a device. */
    std::shared_ptr<TensorImpl> relocated(Device device) const override;
    /** Borrow the TQ reader, if this table uses TQ encoding. */
    const std::shared_ptr<TqTable>& tq() const noexcept { return tq_; }
    /** Borrow the NINT reader, if this table uses NINT encoding. */
    const std::shared_ptr<NintRows>& nint() const noexcept { return nint_; }
    const std::shared_ptr<GgufRows>& gguf() const noexcept { return gguf_; }
    bool dense_source() const noexcept { return bool(read_); }
    bool parallel_reads() const noexcept { return parallel_; }
    /** Read selected rows into caller-owned storage, preserving source precision. */
    void read_rows(const std::vector<Row>& rows) const;

  private:
    std::shared_ptr<TqTable> tq_;
    std::shared_ptr<NintRows> nint_;
    std::shared_ptr<GgufRows> gguf_;
    std::vector<std::int64_t> shape_;
    ScalarType dtype_ = kFloat16;
    Read read_;
    // Copies and CPU relocation retain the same serial callback owner.
    std::shared_ptr<std::mutex> read_mutex_;
    bool parallel_ = false;
    Device device_{kCPU, 0};
};

class RowCache final : public HostCache {
  public:
    ~RowCache();
    std::size_t copy(std::uint64_t key, std::byte* out, std::size_t capacity);
    void insert(std::uint64_t key, const std::byte* source, std::size_t bytes);

  private:
    explicit RowCache(std::optional<std::size_t> maximum_rows);
    std::size_t reclaim(std::size_t bytes) override;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend std::shared_ptr<RowCache> make_row_cache(std::optional<std::size_t>);
};

// Fixed-width tables can specify their cache capacity in rows.
std::shared_ptr<RowCache> make_row_cache(std::optional<std::size_t> maximum_rows = std::nullopt);

} // namespace tyloi::weights

namespace tyloi::source {
class Source;
}

namespace tyloi::weights {

class GgufRows {
  public:
    GgufRows(const source::Source& source, const std::string& name, bool prefer_mapping = false);
    ~GgufRows();

    std::int64_t rows() const noexcept { return rows_; }
    std::int64_t width() const noexcept { return width_; }
    std::uint64_t row_bytes() const noexcept { return row_bytes_; }
    ggml_type type() const noexcept { return type_; }
    std::uint64_t staged_row_bytes() const noexcept { return staged_row_bytes_; }
    ggml_type staged_type() const noexcept { return staged_type_; }
    bool parallel_reads() const noexcept { return parallel_; }

    void read_rows(const std::vector<ReadSpan>& rows) const;
    void read_staged_rows(const std::vector<ReadSpan>& rows) const;
    void decode_row(std::int64_t row, float* output) const;

  private:
    struct Cache;
    std::unique_ptr<Cache> cache_;
    std::int64_t rows_ = 0;
    std::int64_t width_ = 0;
    std::uint64_t row_bytes_ = 0;
    std::uint64_t staged_row_bytes_ = 0;
    ggml_type type_ = GGML_TYPE_F32;
    ggml_type staged_type_ = GGML_TYPE_F32;
    bool parallel_ = false;
};

class RowCache;
class RowPrefetchGroup;

// Fixed-width selected rows share validation, request ownership and async reads.
class RowPacketRead {
  public:
    using Row = std::pair<std::int64_t, std::byte*>;
    struct Shard {
        std::int64_t rows;
        std::size_t row_bytes;
        bool parallel;
        std::function<void(const std::vector<Row>&)> read;
        std::shared_ptr<RowCache> cache;
    };
    struct Source;
    static std::shared_ptr<const Source> source(std::vector<Shard> shards, std::int64_t rows_per_shard,
                                                std::size_t stride);
    explicit RowPacketRead(std::shared_ptr<const Source> source);
    ~RowPacketRead();
    bool issue(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
               RowPrefetchGroup* group = nullptr);
    DenseTensor collect(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape);
    void clear();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::shared_ptr<const RowPacketRead::Source> dense_row_packet_source(const std::vector<Tensor>& tables,
                                                                     std::int64_t rows_per_shard);

struct PackedRowRead {
    std::vector<std::byte> packed;
    std::vector<std::size_t> source_rows;
};

struct RetainedRowReader {
    source::Source::TensorBatchReader read;
    bool parallel = false;
};

RetainedRowReader retain_row_reader(const source::Source& source, const std::string& name, bool prefer_mapping = false);

// Read distinct rows from a contiguous table. Negative IDs denote zero rows.
PackedRowRead read_packed_rows(const source::Source::TensorBatchReader& read, std::span<const std::int64_t> ids,
                               std::size_t width);
std::future<PackedRowRead> prefetch_packed_rows(const source::Source::TensorBatchReader& read,
                                                std::span<const std::int64_t> ids, std::size_t width);

/** Open a dense matrix as retained, bounded row reads. */
std::shared_ptr<Rows> load_dense_rows(const source::Source& source, const std::string& name);
std::shared_ptr<Rows> load_gguf_rows(const source::Source& source, const std::string& name,
                                     bool prefer_mapping = false);
} // namespace tyloi::weights

namespace tyloi::source {
class Source;
}

namespace tyloi::weights {

/** Read a bounded matrix row range as owned CPU storage, preserving F16, BF16 or F32 source precision. */
Tensor read_rows(const source::Source& source, std::string_view name, std::int64_t first, std::int64_t count);

class GgufRows;
class RowPrefetchGroup;

class GgufRead final {
  public:
    GgufRead(std::vector<std::shared_ptr<GgufRows>> tables, std::int64_t rows_per_shard);
    ~GgufRead();
    bool issue(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
               RowPrefetchGroup* group = nullptr);
    DenseTensor collect(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape);
    void clear();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tyloi::weights

struct RowStageResources {
    const char* role = "table_rows";
    std::uint64_t rows = 0, width = 0;
    std::size_t host_bytes = 0, pinned_bytes = 0, gpu_bytes = 0;
};

// A prepared table-row transfer. Encodings stay in their own loader; graph
// consumers use stable output storage and never allocate inside upload/decode.
class RowStage {
  public:
    virtual ~RowStage() = default;
    virtual const ::tyloi::Tensor& output() const = 0;
    virtual bool mapped_rows() const = 0;
    virtual void upload(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) = 0;
    virtual void decode() = 0;
    // Prepare immutable source rows on a CPU worker. GPU-visible packets are
    // published only by upload(), after their preceding consumers are fenced.
    virtual bool prefetch(const std::vector<std::int64_t>&, const std::vector<std::int64_t>&) { return false; }
    // The owning decode window has completed earlier consumers before this
    // upload; this window's consumer remains behind its publication flag.
    // Providers needing DMA retain their normal upload synchronization.
    virtual void upload_graph(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) {
        upload(ids, shape);
    }
};

namespace tyloi::weights {
class RowPrefetchGroup;

class RowReader {
  public:
    struct Source;
    static std::shared_ptr<const Source> source(std::vector<Tensor> tables, std::int64_t rows_per_shard);
    // pinned_bytes reports the locked subset of host growth, already included in the CPU entry.
    static std::vector<std::pair<Device, std::size_t>> stage_growth(const std::shared_ptr<const Source>&,
                                                                    const std::vector<std::int64_t>& shape,
                                                                    const Device& device,
                                                                    std::size_t* pinned_bytes = nullptr);
    explicit RowReader(std::shared_ptr<const Source> source);
    ~RowReader();
    bool prefetch(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape, bool early_prefix,
                  RowPrefetchGroup* group = nullptr);
    Tensor collect(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape, const Device& device);
    std::shared_ptr<RowStage> stage(const std::vector<std::int64_t>& shape, const Device& device);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tyloi::weights

namespace tyloi::source {
class Source;
}

namespace tyloi::weights {

/** Own a streamed, row-cached embedding table shared by request states. */
class Table {
    struct Shared;
    struct Impl;

  public:
    /** Own an independent row cache, worker, and device staging for one request. */
    class State {
      public:
        ~State();
        State(State&&) noexcept;
        State& operator=(State&&) noexcept;
        State(const State&) = delete;
        State& operator=(const State&) = delete;
        /** Return the currently staged device tensor, if one exists. */
        Tensor storage() const;

      private:
        friend class Table;
        explicit State(std::unique_ptr<Impl>);
        std::unique_ptr<Impl> impl_;
    };

    /** Open a table with the expected geometry; source must outlive this table and all its states. */
    static std::shared_ptr<Table> load(const source::Source& source, const std::string& name,
                                       std::int64_t expected_rows, int expected_width, std::size_t cache_capacity_rows);
    ~Table();
    /** Create independently owned mutable request resources. */
    std::unique_ptr<State> make_state() const;
    /** Start or reuse a pending lookup for the given host row IDs. */
    void prefetch(State&, const std::int64_t* rows, std::size_t count) const;
    /** Gather selected rows into a device tensor with shape [batch, tokens, columns * width]. */
    Tensor gather(State&, const std::int64_t* rows, int batch, int tokens, int hash_columns,
                  const Device& device) const;

  private:
    explicit Table(std::shared_ptr<const Shared>);
    std::shared_ptr<const Shared> shared_;
};

} // namespace tyloi::weights

namespace tyloi {
class TqTable;
}

namespace tyloi::weights {

class RowPrefetchGroup;

struct TqRow {
    TqRowImageLayout image;
    std::uint32_t width, group;
    bool column_scales;
    std::uint32_t column_offset = 0;
};

struct TqSelection {
    std::vector<TqRow> rows;
    std::vector<std::uint32_t> inverse;
};

class TqRead final {
  public:
    struct Source;
    static std::shared_ptr<const Source> source(std::vector<std::shared_ptr<TqTable>> tables,
                                                std::int64_t rows_per_shard);
    explicit TqRead(std::shared_ptr<const Source> source);
    ~TqRead();
    bool issue(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
               RowPrefetchGroup* group = nullptr);
    bool matches(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) const;
    TqSelection collect(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
                        std::uint8_t* target, std::size_t capacity);
    std::size_t stride() const;
    void clear();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::weights
