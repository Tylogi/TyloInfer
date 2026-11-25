#pragma once

#include "engine/state/kv/pages.h"
#include "engine/state/kv/view.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace tyloi::state {

class PagedKv {
    struct Identity {};

public:
    struct Layout {
        tyloi::Device device{tyloi::DeviceType::cuda, 0};
        int64_t heads = 0;
        int64_t head_dim = 0;
        ::tyloi::ScalarType dtype = ::tyloi::kFloat16;
        tyloi::state::KvQuantization quantization;
    };
    struct Sequence {
        Sequence() = default;
        Sequence(const Sequence&) = delete;
        Sequence& operator=(const Sequence&) = delete;
        Sequence(Sequence&&) noexcept = default;
        Sequence& operator=(Sequence&&) noexcept = default;

    private:
        friend class PagedKv;
        std::vector<std::int32_t> physical_pages_;
        std::vector<std::uint64_t> page_generations_;
        std::shared_ptr<const Identity> owner_;
        std::shared_ptr<std::vector<std::int32_t>> host_page_table_;
        std::vector<std::pair<Device, ::tyloi::Tensor>> page_tables_;
        std::uint64_t table_revision_ = 0;
        bool table_dirty_ = false;
    };
    class ViewBinding {
        friend class PagedKv;
        std::shared_ptr<const Identity> owner_;
        std::uint64_t table_revision_ = 0;
        size_t storage_pages_ = 0;
    };
    struct Stats {
        int64_t page_size = 0;
        int64_t live_pages = 0;
        int64_t peak_live_pages = 0;
        int64_t capacity_pages = 0;
        int64_t reserved_bytes = 0;
        int64_t allocations = 0;
        int64_t reuses = 0;
        int64_t releases = 0;
        int64_t table_updates = 0;
    };

    PagedKv(const std::vector<Layout>& layers, int64_t context, int32_t sequences,
            bool preallocate);
    PagedKv(const PagedKv&) = delete;
    PagedKv& operator=(const PagedKv&) = delete;

    using Growth = std::vector<std::pair<Device, std::size_t>>;
    using Requirements = std::vector<std::pair<const Sequence*, int64_t>>;
    static Growth construction_growth(const std::vector<Layout>& layers, int64_t context,
                                      int32_t sequences, bool preallocate);
    Growth ensure_growth(const Requirements& sequences) const;

    bool ensure_tokens(Sequence& sequence, int64_t tokens);
    void release(Sequence& sequence);
    void update(Sequence& sequence);
    // Publish new pages and return layer views when the binding needs to change.
    std::vector<KvView> prepare_views(Sequence& sequence, int64_t tokens, ViewBinding& binding);
    // Metal physical pages have shape [1,H,physical_pages*page_size,width].
    // Reacquire after growth or update; old views retain old backing and do not follow replacements.
    // Consumers must retire before pages are released/reused or this store is destroyed.
    tyloi::state::KvView view(size_t layer, const Sequence& sequence) const;
    // Read or write packed logical KV pages without dequantizing or invoking
    // an attention kernel. The tensors have shape [1, heads, tokens, width].
    std::pair<::tyloi::Tensor, ::tyloi::Tensor>
    read(const Sequence& sequence, size_t layer, int64_t tokens) const;
    void write(const Sequence& sequence, size_t layer,
               const ::tyloi::Tensor& key, const ::tyloi::Tensor& value,
               int64_t tokens) const;
    Stats stats() const noexcept;

private:
    static constexpr int64_t kPageSize = 16;
    static constexpr int64_t kPagesPerChunk = 64;

    struct Pool {
        Layout layout;
        int64_t key_width = 0, value_width = 0;
        ::tyloi::ScalarType dtype = ::tyloi::kFloat16;
        ::tyloi::Tensor k_chunk_ptrs, v_chunk_ptrs;
        std::vector<::tyloi::Tensor> k_chunks, v_chunks;
        KvView storage;
    };
    struct Chunk {
        ::tyloi::Tensor k, v;
        KvView storage;
    };

    static size_t checked_maximum_pages(int32_t sequences, int64_t pages_per_sequence);
    static Growth storage_growth(const std::vector<Layout>& layers, size_t maximum_pages,
                                 size_t current_pages, size_t required_pages);
    bool validate(const Sequence& sequence) const noexcept;
    KvView layer_view(size_t layer, const Sequence& sequence) const;
    void publish_allocator_metrics() noexcept;
    void ensure_storage(size_t required_pages);

    int32_t maximum_sequences_ = 0;
    int64_t logical_pages_per_sequence_ = 0;
    size_t maximum_physical_pages_ = 0;
    tyloi::engine::PagedKvPageAllocator allocator_;
    std::shared_ptr<const Identity> identity_ = std::make_shared<Identity>();
    std::vector<std::uint64_t> page_generations_;
    std::uint64_t generation_ = 1;
    std::uint64_t table_revision_ = 0;
    std::vector<Pool> layers_;
    size_t storage_pages_ = 0;
    size_t reserved_bytes_ = 0;
    std::atomic<size_t> live_pages_metric_{0}, peak_live_pages_metric_{0};
    std::atomic<size_t> capacity_pages_metric_{0}, reserved_bytes_metric_{0};
    std::atomic<size_t> allocation_count_metric_{0}, reuse_count_metric_{0};
    std::atomic<size_t> release_count_metric_{0}, page_table_updates_metric_{0};
};

} // namespace tyloi::state
