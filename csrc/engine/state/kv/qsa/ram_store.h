#pragma once
#include "engine/tensor/encoding/qsa/image.h"
#include "engine/state/kv/qsa_blocks.h"
#include "engine/state/kv/qsa/ram_policy.h"
#include "engine/tensor/encoding/readers/span.h"
#include "engine/io/reader.h"
#include <functional>
#include <memory>
#include <vector>

namespace tyloinfer::qsa {
// One retained file reader serves many immutable block slices. Keep callbacks
// with that source instead of embedding two std::functions in every block.
struct RamKvReadSource {
    std::size_t bytes = 0;
    std::function<std::vector<std::uint8_t>(std::size_t, std::size_t)> read_range;
    std::function<void(std::size_t, std::uint8_t*, std::size_t)> read_range_into;
    bool valid() const { return bool(read_range) || bool(read_range_into) || bool(file_reader); }
    void validate(std::size_t offset, std::size_t count) const;
    std::vector<std::uint8_t> read(std::size_t offset, std::size_t count) const;
    void read_into(std::size_t offset, std::uint8_t* destination, std::size_t count) const;
    void read_into_batch(const std::vector<tyloi::encoding::ReadSpan>& spans) const;
    std::function<void(const std::vector<tyloi::encoding::ReadSpan>&)> read_ranges_into;
    std::shared_ptr<const tyloi::io::FileRangeReader> file_reader;
    std::uint64_t file_offset = 0;
};
struct RamKvBacking {
    // Keeping both references retains a borrowed prefix's file and extent.
    // A session spill never overwrites or takes ownership of a prefix file.
    std::shared_ptr<tyloi::cache::QsaKvStore> store;
    tyloi::cache::QsaKvStore::BlockPtr block;
    // An existing paged prefix supplies a retained byte-range reader. Its
    // callback owns the file lease; no session SSD copy is needed.
    std::shared_ptr<const RamKvReadSource> source;
    std::size_t offset = 0;
    std::size_t key_bytes = 0, value_bytes = 0;
    std::uint8_t key_bits = 0, value_bits = 0, key_state_bits = 16, value_state_bits = 16;
    RamKvTier tier = RamKvTier::Tq4;
};
struct RamKvChange {
    std::size_t id = 0;
    std::uint64_t generation = 0;
    tyloi::encoding::qsa::RamKvImagePtr image, previous;
    RamKvTier tier = RamKvTier::Fp16;
    // SSD descriptors have null payload pointers, but GPU cache hits still
    // need this exact version's byte lengths and precision flags.
    std::shared_ptr<const RamKvBacking> backing;
};
struct RamKvStoreConfig {
    RamPressureConfig pressure;
    bool prefix_enabled = false;
    std::shared_ptr<tyloi::cache::QsaKvStore> session_ssd;
};
struct RamKvStoreStats {
    std::size_t blocks = 0, ram_bytes = 0;
    std::size_t shared_prefix_ram_bytes = 0;
    // Capacity for this context's nominal precision mix, before SSD eviction.
    std::size_t resident_target_bytes = 0;
    std::size_t session_disk_bytes = 0;
    std::array<std::uint64_t, 4> tokens{};
    std::uint64_t quantized_blocks = 0, spilled_blocks = 0, promoted_blocks = 0;
    std::uint64_t ssd_written_bytes = 0, ssd_read_bytes = 0, prefix_reused_bytes = 0;
};
struct RamKvSnapshotBlock {
    tyloi::encoding::qsa::RamKvImagePtr image;
    std::shared_ptr<const RamKvBacking> backing;
    std::array<std::size_t, 3> bytes{};
    std::uint64_t generation = 0, access = 0;
    RamKvTier tier = RamKvTier::Fp16;
    tyloi::encoding::qsa::MicroblockImage read() const;
};
struct RamKvReadInto {
    const RamKvSnapshotBlock* source = nullptr;
    std::uint8_t* destination = nullptr;
    std::size_t capacity = 0;
};
struct RamKvRelocation {
    std::size_t index = 0;
    tyloi::encoding::qsa::RamKvImagePtr image;
};
struct RamKvSnapshot {
    std::vector<RamKvSnapshotBlock> blocks;
    // Binding is an explicit opt-in from an enabled durable prefix cache.
    // It releases snapshot RAM readers and lends that file to matching live
    // KV versions too. An expired source store is harmless.
    std::function<void(std::size_t, std::uint64_t, std::shared_ptr<const RamKvBacking>)> bind_live;
    void bind_prefix(std::size_t id, std::shared_ptr<const RamKvBacking> backing);
};
// Weak entries lend immutable prefix images without extending their lifetime.
// Backend owners share this index only when they share physical accounting.
class RamKvPrefixImages {
  public:
    RamKvPrefixImages();
    ~RamKvPrefixImages();
    RamKvPrefixImages(const RamKvPrefixImages&) = delete;
    RamKvPrefixImages& operator=(const RamKvPrefixImages&) = delete;
    tyloi::encoding::qsa::RamKvImagePtr find(const RamKvSnapshotBlock& block) const;
    void remember(const RamKvSnapshot& source, const RamKvSnapshot& resident);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
class RamKvStore {
  public:
    using Allocate = std::function<tyloi::encoding::qsa::RamKvImagePtr(const tyloi::encoding::qsa::MicroblockImage&)>;
    // Synchronously copy a borrowed encoded image directly into backend
    // storage, without constructing temporary owning K/V arrays. A null
    // result declines optional SSD-to-RAM admission.
    using AllocateView = std::function<tyloi::encoding::qsa::RamKvImagePtr(const tyloi::encoding::qsa::RamKvImage&)>;
    using RestoreAllocate =
        std::function<tyloi::encoding::qsa::RamKvImagePtr(const tyloi::encoding::qsa::MicroblockImage&, std::size_t)>;
    // Reserve writable storage for this layout, with V at align16(key_bytes).
    // The count includes this image and the remaining images of the same size
    // in the batch. Blocks kept exclusively on SSD are excluded.
    using RestoreReserve =
        std::function<tyloi::encoding::qsa::RamKvImagePtr(const tyloi::encoding::qsa::RamKvImage&, std::size_t)>;
    using Encode = std::function<std::vector<tyloi::encoding::qsa::RamKvImagePtr>(
        const std::vector<tyloi::encoding::qsa::RamKvImagePtr>&, RamKvTier)>;
    // Queue descriptors in stream order and retain each previous owner until
    // preceding GPU readers finish. Publication must have a strong exception
    // guarantee: throwing leaves its descriptor queue unchanged.
    using Publish = std::function<void(const std::vector<RamKvChange>&)>;
    RamKvStore(RamKvStoreConfig config, Allocate allocate, Encode encode, Publish publish);
    RamKvStore(RamKvStoreConfig config, Allocate allocate, Encode encode, Publish publish, AllocateView allocate_view);
    ~RamKvStore();
    RamKvStore(const RamKvStore&) = delete;
    RamKvStore& operator=(const RamKvStore&) = delete;
    std::size_t append(tyloi::encoding::qsa::RamKvImagePtr image, std::array<std::size_t, 3> tier_bytes,
                       std::uint64_t epoch, std::shared_ptr<const RamKvBacking> prefix = {});
    // A newly decoded microblock may enter at a higher tier while a full
    // background quantization batch accumulates. Its actual bytes are charged.
    std::size_t append_at_tier(tyloi::encoding::qsa::RamKvImagePtr image, std::array<std::size_t, 3> tier_bytes,
                               RamKvTier tier, std::uint64_t epoch, std::shared_ptr<const RamKvBacking> prefix = {});
    void touch(const std::vector<std::size_t>& ids, std::uint64_t epoch);
    // Touch and retain selected resident versions under one lock. SSD entries
    // are omitted; retained RAM images cannot be evicted during admission.
    std::vector<RamKvChange> lease(const std::vector<std::size_t>& ids, std::uint64_t epoch);
    // Optional format maintenance may quantize full batches without spilling
    // data to SSD merely to meet its artificial byte target.
    RamPressurePlan maintain(std::size_t budget, bool allow_ssd = true, const Encode& encode_batch = {});
    // Reclaim cold images that have a durable copy without coding or writing.
    RamPressurePlan evict_backed(std::size_t budget);
    // Under physical pressure, use SSD placement without changing the live encoding.
    RamPressurePlan spill_preserving_precision(std::size_t budget);
    // Replace immutable physical images without changing precision, LRU,
    // generation or backing. Publication retains every previous reader.
    using Relocate =
        std::function<std::vector<RamKvRelocation>(const std::vector<tyloi::encoding::qsa::RamKvImagePtr>&)>;
    std::size_t relocate(const Relocate& relocate);
    // Fetch an SSD miss even if it is too cold to displace RAM. Admission
    // retains its actual encoded precision and replaces only older TQ4
    // blocks; higher-precision floors stay protected. Recall never fits KV.
    tyloi::encoding::qsa::RamKvImagePtr read(std::size_t id, std::size_t budget, bool admit = true);
    // Immutable CPU reads do not call the backend allocator or encoder. They
    // are safe while a device graph waits for its host I/O task.
    RamKvSnapshotBlock source(std::size_t id) const;
    tyloi::encoding::qsa::MicroblockImage read_cpu(const RamKvSnapshotBlock& source);
    // Retain the encoded backing without splitting K/V into new arrays.
    // retained_bytes is the temporary allocation capacity, or zero when
    // the resident storage is already included in the backend's accounting.
    tyloi::encoding::qsa::RamKvImage read_cpu_view(const RamKvSnapshotBlock& source,
                                                   std::size_t* retained_bytes = nullptr);
    // K starts at destination and V at align16(key_bytes). The caller owns
    // this separate buffer and retains it until all readers have finished.
    void read_cpu_into(const RamKvSnapshotBlock& source, std::uint8_t* destination, std::size_t capacity);
    void read_cpu_into_batch(const std::vector<RamKvReadInto>& requests);
    // Upper bound for sequential file plans and their bounded per-worker windows.
    static std::size_t sequential_read_workspace(std::size_t requests);
    // Random recall retains exact byte ranges and skips sequential readahead.
    void read_cpu_into_batch(const std::vector<RamKvReadInto>& requests, bool sequential);
    // Read tightly packed K/V pairs for bulk transfer without image padding.
    void read_packed_cpu_into_batch(const std::vector<RamKvReadInto>& requests, bool sequential = true);
    void admit_read(std::size_t id, std::uint64_t generation, const tyloi::encoding::qsa::MicroblockImage& image,
                    std::size_t budget);
    // A borrowed view is consumed synchronously; rejected admissions do not copy it.
    void admit_read(std::size_t id, std::uint64_t generation, const tyloi::encoding::qsa::RamKvImage& image,
                    std::size_t budget, bool evict_cold = true);
    void admit_read(std::size_t id, std::uint64_t generation, tyloi::encoding::qsa::RamKvImagePtr image,
                    std::size_t budget, bool evict_cold = true);
    bool graph_reads_supported() const;
    tyloi::encoding::qsa::RamKvImagePtr resident(std::size_t id) const;
    std::uint64_t generation(std::size_t id) const;
    std::shared_ptr<const RamKvBacking> backing(std::size_t id) const;
    void truncate(std::size_t blocks);
    // Commit restoration metadata before sharing the remaining payload budget
    // across caches. Live entries, their generations and readers are preserved.
    void reserve_metadata(std::size_t blocks);
    // Reset invalidates entries but may leave a large vector capacity. An idle
    // request boundary can return it without touching retained snapshot data.
    std::size_t release_idle_metadata();
    bool has_spilled_blocks() const;
    RamKvStoreStats stats() const;
    // Per-block admission charge for live entries and immutable backing owners.
    static std::size_t metadata_bytes_per_block();
    std::shared_ptr<RamKvSnapshot> snapshot(std::size_t blocks, std::size_t first = 0) const;
    void restore(const RamKvSnapshot& state, std::size_t budget, bool borrow_prefix, bool reuse_resident = false);
    // Runs in block order after each source is read (or retained on SSD),
    // outside the entry mutex. Companion archives can share sequential I/O.
    void restore(const RamKvSnapshot& state, std::size_t budget, bool borrow_prefix, bool reuse_resident,
                 const std::function<void(std::size_t)>& block_read, const RestoreAllocate& allocate_batch = {});
    // Prefer spare space for imminent appends, while retaining the real budget
    // if that preference cannot accommodate the protected precision floors.
    void restore(const RamKvSnapshot& state, std::size_t budget, bool borrow_prefix, bool reuse_resident,
                 const std::function<void(std::size_t)>& block_read, const RestoreAllocate& allocate_batch,
                 std::size_t append_bytes);
    // The request owner has drained this store's background writer. Stage
    // bounded payload batches without store locks so the allocator can run
    // shared admission. Publication still validates and commits each batch.
    void restore_foreground(const RamKvSnapshot& state, std::size_t budget, bool borrow_prefix,
                            const std::function<void(std::size_t)>& block_read, const RestoreAllocate& allocate_batch,
                            const Encode& encode_batch, std::size_t append_bytes,
                            const RestoreReserve& reserve_batch = {},
                            const std::vector<tyloi::encoding::qsa::RamKvImagePtr>* shared_images = nullptr);
    void restore_reserved(const RamKvSnapshot& state, std::size_t budget, bool borrow_prefix,
                          const std::function<void(std::size_t)>& block_read, const RestoreReserve& reserve_batch,
                          std::size_t append_bytes = 0,
                          const std::vector<tyloi::encoding::qsa::RamKvImagePtr>* shared_images = nullptr);

  private:
    enum class PressureMode { Adaptive, Backed, ExactSpill };
    RamPressurePlan maintain(std::size_t budget, bool allow_ssd, PressureMode mode, const Encode& encode_batch);
    void read_cpu_image(const RamKvSnapshotBlock& source, std::uint8_t* destination, std::size_t capacity, bool padded);
    void read_cpu_batch(const std::vector<RamKvReadInto>& requests, bool sequential, bool padded,
                        bool count_reads = true);
    void restore_impl(const RamKvSnapshot& state, std::size_t budget, bool borrow_prefix, bool reuse_resident,
                      const std::function<void(std::size_t)>& block_read, const RestoreAllocate& allocate_batch,
                      const RestoreReserve& reserve_batch, const Encode& encode_batch, std::size_t append_bytes,
                      const std::vector<tyloi::encoding::qsa::RamKvImagePtr>* shared_images);
    struct Impl;
    std::shared_ptr<Impl> impl_;
};
} // namespace tyloinfer::qsa
