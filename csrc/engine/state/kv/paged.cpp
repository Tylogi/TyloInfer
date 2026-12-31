#include "engine/state/kv/paged.h"

#include "engine/ops/ops.h"
#include "engine/ops/kv_storage.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace tyloi::state {
namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("Paged KV growth overflow");
    return a * b;
}
void add_growth(PagedKv::Growth& growth, tensor::Device device, std::size_t bytes) {
    if (!bytes)
        return;
    auto found =
        std::find_if(growth.begin(), growth.end(), [device](const auto& entry) { return entry.first == device; });
    if (found == growth.end())
        growth.emplace_back(device, bytes);
    else {
        if (found->second > std::numeric_limits<std::size_t>::max() - bytes)
            throw std::overflow_error("Paged KV growth overflow");
        found->second += bytes;
    }
}
tensor::Tensor host_table(std::vector<std::int32_t>& data, std::int64_t rows, std::int64_t columns) {
    const std::array<std::int64_t, 2> shape{rows, columns};
    const tensor::Device cpu{tensor::DeviceType::cpu, 0};
    auto storage = std::make_shared<tensor::TensorStorage>();
    storage->base = data.data();
    storage->bytes = data.size() * sizeof(std::int32_t);
    storage->device = cpu;
    return tensor::Tensor{
        tensor::DenseTensor(std::move(storage), tensor::make_contiguous_view(data.data(), shape, tensor::kInt32, cpu))};
}
} // namespace

PagedKv::Growth PagedKv::storage_growth(const std::vector<Layout>& layers, size_t maximum_pages, size_t current_pages,
                                        size_t required_pages) {
    require(required_pages <= maximum_pages, "Paged KV physical storage exhausted");
    Growth growth;
    while (current_pages < required_pages) {
        const auto chunk = std::min<size_t>(kPagesPerChunk, maximum_pages - current_pages);
        for (const auto& layer : layers) {
            const auto pages = layer.device.is_metal() ? current_pages + chunk : chunk;
            const auto capacity = static_cast<int64_t>(multiply(pages, kPageSize));
            auto bytes = kv_bytes(1, layer.heads, capacity, layer.head_dim, false, layer.dtype, layer.quantization);
            // Metal grow_kv creates a new zero-filled target and functional slice updates.
            // Both can be live in its lazy graph until the replacement is submitted.
            if (layer.device.is_metal() && current_pages)
                bytes = multiply(bytes, 2);
            add_growth(growth, layer.device, bytes);
        }
        current_pages += chunk;
    }
    return growth;
}

PagedKv::Growth PagedKv::construction_growth(const std::vector<Layout>& layouts, int64_t context, int32_t sequences,
                                             bool preallocate) {
    require(context > 0 && sequences > 0, "Paged KV requires positive sequence and context limits");
    const auto pages = context / kPageSize + (context % kPageSize != 0);
    const auto maximum = checked_maximum_pages(sequences, pages);
    require(!layouts.empty(), "Paged KV requires at least one full-attention layer");
    const auto chunks = (maximum + kPagesPerChunk - 1) / kPagesPerChunk;
    Growth growth;
    for (const auto& layout : layouts) {
        const auto device = layout.device;
        require(layout.heads > 0 && layout.head_dim > 0, "Paged KV encountered invalid full-attention geometry");
        if ((!device.is_cuda() || device.index < 0) && (!device.is_metal() || device.index != 0))
            throw std::invalid_argument("Paged KV requires CUDA or Metal 0");
#if !TYLOINFER_HAS_CUDA
        if (device.is_cuda())
            throw std::invalid_argument("Paged KV CUDA support is unavailable");
#endif
        // Also validate quantization before any device allocation.
        (void)kv_layout(1, layout.heads, 1, layout.head_dim, false, layout.dtype, layout.quantization);
        if (device.is_cuda())
            add_growth(growth, device, multiply(chunks, 2 * sizeof(std::int64_t)));
    }
    if (preallocate)
        for (const auto& [device, bytes] : storage_growth(layouts, maximum, 0, static_cast<size_t>(pages)))
            add_growth(growth, device, bytes);
    return growth;
}

PagedKv::Growth PagedKv::ensure_growth(const Requirements& sequences) const {
    size_t additional = 0;
    std::unordered_set<const Sequence*> seen;
    Growth growth;
    for (const auto& [sequence, tokens] : sequences) {
        require(sequence && seen.insert(sequence).second && validate(*sequence), "Paged KV sequence handle is invalid");
        require(tokens >= 0 && tokens <= logical_pages_per_sequence_ * kPageSize,
                "Paged KV sequence length exceeds the configured context");
        const auto pages = static_cast<size_t>(tokens / kPageSize + (tokens % kPageSize != 0));
        const bool pages_changed = pages > sequence->physical_pages_.size();
        if (pages_changed) {
            const auto count = pages - sequence->physical_pages_.size();
            require(count <= maximum_physical_pages_ - allocator_.live_pages() - additional,
                    "Paged KV physical storage exhausted");
            additional += count;
        }
        if (!sequence->host_page_table_) {
            add_growth(growth, tensor::Device(tensor::DeviceType::cpu, 0),
                       multiply(static_cast<size_t>(logical_pages_per_sequence_), sizeof(std::int32_t)));
        }
        std::unordered_set<std::int64_t> table_devices;
        for (const auto& pool : layers_) {
            const auto device = pool.layout.device;
            const auto key = (static_cast<std::int64_t>(device.type) << 32) | static_cast<std::uint32_t>(device.index);
            if (!table_devices.insert(key).second)
                continue;
            const auto found = std::find_if(sequence->page_tables_.begin(), sequence->page_tables_.end(),
                                            [device](const auto& item) { return item.first == device; });
            if (found == sequence->page_tables_.end() || !found->second.defined())
                add_growth(growth, device,
                           multiply(static_cast<size_t>(logical_pages_per_sequence_), sizeof(std::int32_t)));
            else if (device.is_metal() && (pages_changed || sequence->table_dirty_ || !sequence->table_revision_))
                add_growth(growth, device,
                           multiply(static_cast<size_t>(logical_pages_per_sequence_), sizeof(std::int32_t)));
        }
    }
    if (additional)
        require(generation_ != std::numeric_limits<std::uint64_t>::max(), "Paged KV allocation generation exhausted");
    const auto required = std::max(allocator_.high_watermark(), allocator_.live_pages() + additional);
    std::vector<Layout> layouts;
    layouts.reserve(layers_.size());
    for (const auto& pool : layers_)
        layouts.push_back(pool.layout);
    auto storage = storage_growth(layouts, maximum_physical_pages_, storage_pages_, required);
    for (const auto& item : storage)
        add_growth(growth, item.first, item.second);
    return growth;
}

PagedKv::PagedKv(const std::vector<Layout>& layouts, int64_t context, int32_t sequences, bool preallocate)
    : maximum_sequences_(sequences), logical_pages_per_sequence_((context + kPageSize - 1) / kPageSize),
      maximum_physical_pages_(checked_maximum_pages(sequences, logical_pages_per_sequence_)),
      allocator_(maximum_physical_pages_) {
    require(maximum_sequences_ > 0 && logical_pages_per_sequence_ > 0,
            "Paged KV requires positive sequence and context limits");
    const int64_t maximum_chunks = (maximum_physical_pages_ + kPagesPerChunk - 1) / kPagesPerChunk;
    for (const auto& layout : layouts) {
        const auto heads = layout.heads;
        const auto head_dim = layout.head_dim;
        require(heads > 0 && head_dim > 0, "Paged KV encountered invalid full-attention geometry");
        const auto device = layout.device;
        if ((!device.is_cuda() || device.index < 0) && (!device.is_metal() || device.index != 0))
            throw std::invalid_argument("Paged KV requires CUDA or Metal 0");
#if !TYLOINFER_HAS_CUDA
        if (device.is_cuda())
            throw std::invalid_argument("Paged KV CUDA support is unavailable");
#endif
        Pool pool;
        pool.layout = layout;
        pool.key_width =
            layout.quantization.enabled() ? kv_packed_width(int(head_dim), layout.quantization.key_bits()) : head_dim;
        pool.value_width =
            layout.quantization.enabled() ? kv_packed_width(int(head_dim), layout.quantization.value_bits()) : head_dim;
        pool.dtype = layout.quantization.enabled() ? (device.is_metal() ? tensor::ScalarType::uint32 : tensor::kInt32)
                                                   : layout.dtype;
        if (device.is_cuda()) {
            auto options = tensor::TensorOptions().device(device).dtype(tensor::kInt64);
            pool.k_chunk_ptrs = ops::zeros({maximum_chunks}, options);
            pool.v_chunk_ptrs = ops::zeros({maximum_chunks}, options);
        }
        layers_.push_back(std::move(pool));
    }
    require(!layers_.empty(), "Paged KV requires at least one full-attention layer");
    if (preallocate)
        ensure_storage(static_cast<size_t>(logical_pages_per_sequence_));
}

bool PagedKv::ensure_tokens(Sequence& sequence, int64_t token_count) {
    require(token_count >= 0 && token_count <= logical_pages_per_sequence_ * kPageSize,
            "Paged KV sequence length exceeds the configured context");
    require(validate(sequence), "Paged KV sequence handle is invalid");
    const size_t required_pages = static_cast<size_t>((token_count + kPageSize - 1) / kPageSize);
    if (required_pages <= sequence.physical_pages_.size())
        return false;
    const size_t previous_size = sequence.physical_pages_.size();
    const size_t additional_pages = required_pages - previous_size;
    require(generation_ != std::numeric_limits<std::uint64_t>::max(), "Paged KV allocation generation exhausted");
    const size_t live_pages = allocator_.live_pages();
    require(additional_pages <= maximum_physical_pages_ - live_pages, "Paged KV physical storage exhausted");
    const size_t required_highwatermark = std::max(allocator_.high_watermark(), live_pages + additional_pages);
    sequence.physical_pages_.reserve(required_pages);
    sequence.page_generations_.reserve(required_pages);
    page_generations_.resize(required_highwatermark);

    auto pages = allocator_.allocate(additional_pages);
    try {
        ensure_storage(allocator_.high_watermark());
    } catch (...) {
        allocator_.release(pages);
        publish_allocator_metrics();
        throw;
    }
    const auto generation = generation_++;
    for (const auto page : pages)
        page_generations_[static_cast<size_t>(page)] = generation;
    sequence.physical_pages_.insert(sequence.physical_pages_.end(), pages.begin(), pages.end());
    sequence.page_generations_.insert(sequence.page_generations_.end(), additional_pages, generation);
    sequence.owner_ = identity_;
    sequence.table_dirty_ = true;
    publish_allocator_metrics();
    return true;
}

void PagedKv::release(Sequence& sequence) {
    require(validate(sequence), "Paged KV sequence handle is invalid");
    if (!sequence.physical_pages_.empty()) {
        allocator_.release(sequence.physical_pages_);
        sequence.physical_pages_.clear();
        sequence.page_generations_.clear();
        sequence.owner_.reset();
        publish_allocator_metrics();
    }
    sequence.page_tables_.clear();
    sequence.host_page_table_.reset();
    sequence.table_revision_ = 0;
    sequence.table_dirty_ = false;
}

void PagedKv::update(Sequence& sequence) {
    require(validate(sequence) && sequence.physical_pages_.size() <= static_cast<size_t>(logical_pages_per_sequence_),
            "Paged KV received an invalid sequence handle");
    require(table_revision_ != std::numeric_limits<std::uint64_t>::max(), "Paged KV table revision exhausted");
    sequence.table_dirty_ = true;
    if (!sequence.host_page_table_)
        sequence.host_page_table_ =
            std::make_shared<std::vector<std::int32_t>>(static_cast<size_t>(logical_pages_per_sequence_), -1);
    std::fill(sequence.host_page_table_->begin(), sequence.host_page_table_->end(), -1);
    for (size_t logical_page = 0; logical_page < sequence.physical_pages_.size(); ++logical_page)
        (*sequence.host_page_table_)[logical_page] = sequence.physical_pages_[logical_page];

    for (const auto& pool : layers_) {
        const auto device = pool.layout.device;
        const auto found = std::find_if(sequence.page_tables_.begin(), sequence.page_tables_.end(),
                                        [device](const auto& item) { return item.first == device; });
        if (found != sequence.page_tables_.end())
            continue;
        if (device.is_metal()) {
            sequence.page_tables_.emplace_back(device, tensor::Tensor{});
        } else {
            auto table = ops::empty({1, logical_pages_per_sequence_},
                                    tensor::TensorOptions().device(device).dtype(tensor::kInt32));
            sequence.page_tables_.emplace_back(device, std::move(table));
        }
    }
    for (auto& [device, table] : sequence.page_tables_) {
        if (device.is_metal()) {
            table = host_table(*sequence.host_page_table_, 1, logical_pages_per_sequence_)
                        .relocated(tensor::Device{tensor::DeviceType::metal, 0});
        } else {
            ops::copy_into(table, host_table(*sequence.host_page_table_, 1, logical_pages_per_sequence_));
        }
    }
    sequence.table_revision_ = ++table_revision_;
    sequence.table_dirty_ = false;
    page_table_updates_metric_.fetch_add(1, std::memory_order_relaxed);
}

std::vector<KvView> PagedKv::prepare_views(Sequence& sequence, int64_t tokens, ViewBinding& binding) {
    ensure_tokens(sequence, tokens);
    if (sequence.table_dirty_ || !sequence.table_revision_)
        update(sequence);
    if (binding.owner_ == identity_ && binding.table_revision_ == sequence.table_revision_ &&
        binding.storage_pages_ == storage_pages_)
        return {};
    std::vector<KvView> views;
    views.reserve(layers_.size());
    for (size_t index = 0; index < layers_.size(); ++index)
        views.push_back(layer_view(index, sequence));
    binding.owner_ = identity_;
    binding.table_revision_ = sequence.table_revision_;
    binding.storage_pages_ = storage_pages_;
    return views;
}

tyloi::state::KvView PagedKv::view(size_t index, const Sequence& sequence) const {
    require(validate(sequence) && !sequence.page_tables_.empty(), "Paged KV view sequence is unavailable");
    return layer_view(index, sequence);
}

KvView PagedKv::layer_view(size_t index, const Sequence& sequence) const {
    const auto& pool = layers_.at(index);
    tyloi::state::KvView cache;
    if (pool.layout.device.is_metal()) {
        cache.physical_key = pool.storage.physical_key;
        cache.physical_value = pool.storage.physical_value;
    } else {
        cache.key_chunk_ptrs = pool.k_chunk_ptrs;
        cache.value_chunk_ptrs = pool.v_chunk_ptrs;
    }
    const auto table = std::find_if(sequence.page_tables_.begin(), sequence.page_tables_.end(),
                                    [&pool](const auto& item) { return item.first == pool.layout.device; });
    require(table != sequence.page_tables_.end(), "Paged KV view device table is unavailable");
    cache.page_table = table->second;
    cache.batch = 1;
    cache.heads = pool.layout.heads;
    cache.head_dim = pool.layout.head_dim;
    cache.page_size = kPageSize;
    cache.pages_per_chunk = kPagesPerChunk;
    cache.dtype = pool.layout.dtype;
    cache.quantization = pool.layout.quantization;
    return cache;
}

std::pair<tensor::Tensor, tensor::Tensor> PagedKv::read(const Sequence& sequence, size_t index, int64_t tokens) const {
    require(validate(sequence) && tokens >= 0 &&
                tokens <= static_cast<int64_t>(sequence.physical_pages_.size()) * kPageSize,
            "Paged KV read sequence is invalid");
    const auto& pool = layers_.at(index);
    require(tokens == 0 || !pool.k_chunks.empty() || pool.storage.defined(), "Paged KV read storage is unavailable");
    if (tokens == 0)
        return {};
    std::vector<tensor::Tensor> keys, values;
    keys.reserve((static_cast<size_t>(tokens) + kPageSize - 1) / kPageSize);
    values.reserve(keys.capacity());
    int64_t remaining = tokens;
    for (size_t logical = 0; remaining > 0; ++logical) {
        const auto physical = sequence.physical_pages_.at(logical);
        const auto count = std::min<int64_t>(remaining, kPageSize);
        if (pool.layout.device.is_metal()) {
            const auto start = static_cast<int64_t>(physical) * kPageSize;
            keys.push_back(ops::slice(pool.storage.physical_key, 2, start, start + count));
            values.push_back(ops::slice(pool.storage.physical_value, 2, start, start + count));
        } else {
            const auto chunk = static_cast<size_t>(physical) / kPagesPerChunk;
            const auto page = static_cast<int64_t>(static_cast<size_t>(physical) % kPagesPerChunk);
            keys.push_back(ops::slice(ops::slice(pool.k_chunks.at(chunk), 0, page, page + 1), 2, 0, count));
            values.push_back(ops::slice(ops::slice(pool.v_chunks.at(chunk), 0, page, page + 1), 2, 0, count));
        }
        remaining -= count;
    }
    return {ops::clone(ops::contiguous(ops::cat(keys, 2))), ops::clone(ops::contiguous(ops::cat(values, 2)))};
}

void PagedKv::write(const Sequence& sequence, size_t index, const tensor::Tensor& key, const tensor::Tensor& value,
                    int64_t tokens) const {
    require(validate(sequence) && tokens > 0 &&
                tokens <= static_cast<int64_t>(sequence.physical_pages_.size()) * kPageSize,
            "Paged KV write sequence is invalid");
    const auto& pool = layers_.at(index);
    require(key.defined() && value.defined() && key.dim() == 4 && value.dim() == 4 && key.size(0) == 1 &&
                value.size(0) == 1 && key.size(1) == pool.layout.heads && value.size(1) == pool.layout.heads &&
                key.size(2) >= tokens && value.size(2) >= tokens && key.size(3) == pool.key_width &&
                value.size(3) == pool.value_width,
            "Paged KV write tensor geometry is invalid");
    // A strided host slice cannot be copied directly to a GPU page. Transfer
    // this layer once, then scatter the pages on the same stream.
    const auto key_rows = !pool.layout.device.is_cpu() && key.device().is_cpu()
                              ? ops::copy(ops::contiguous(key), pool.layout.device)
                              : key;
    const auto value_rows = !pool.layout.device.is_cpu() && value.device().is_cpu()
                                ? ops::copy(ops::contiguous(value), pool.layout.device)
                                : value;
    int64_t remaining = tokens;
    int64_t offset = 0;
    for (size_t logical = 0; remaining > 0; ++logical) {
        const auto physical = sequence.physical_pages_.at(logical);
        const auto count = std::min<int64_t>(remaining, kPageSize);
        const auto source_key = ops::slice(key_rows, 2, offset, offset + count);
        const auto source_value = ops::slice(value_rows, 2, offset, offset + count);
        if (pool.layout.device.is_metal()) {
            const auto start = static_cast<int64_t>(physical) * kPageSize;
            for (int64_t head = 0; head < pool.layout.heads; ++head) {
                ops::copy_into(
                    ops::slice(ops::slice(pool.storage.physical_key, 1, head, head + 1), 2, start, start + count),
                    ops::contiguous(ops::slice(source_key, 1, head, head + 1)));
                ops::copy_into(
                    ops::slice(ops::slice(pool.storage.physical_value, 1, head, head + 1), 2, start, start + count),
                    ops::contiguous(ops::slice(source_value, 1, head, head + 1)));
            }
        } else {
            const auto chunk = static_cast<size_t>(physical) / kPagesPerChunk;
            const auto page = static_cast<int64_t>(static_cast<size_t>(physical) % kPagesPerChunk);
            ops::copy_into(ops::slice(ops::slice(pool.k_chunks.at(chunk), 0, page, page + 1), 2, 0, count), source_key);
            ops::copy_into(ops::slice(ops::slice(pool.v_chunks.at(chunk), 0, page, page + 1), 2, 0, count),
                           source_value);
        }
        remaining -= count;
        offset += count;
    }
}

PagedKv::Stats PagedKv::stats() const noexcept {
    return {kPageSize,
            int64_t(live_pages_metric_.load(std::memory_order_relaxed)),
            int64_t(peak_live_pages_metric_.load(std::memory_order_relaxed)),
            int64_t(capacity_pages_metric_.load(std::memory_order_relaxed)),
            int64_t(reserved_bytes_metric_.load(std::memory_order_relaxed)),
            int64_t(allocation_count_metric_.load(std::memory_order_relaxed)),
            int64_t(reuse_count_metric_.load(std::memory_order_relaxed)),
            int64_t(release_count_metric_.load(std::memory_order_relaxed)),
            int64_t(page_table_updates_metric_.load(std::memory_order_relaxed))};
}

size_t PagedKv::checked_maximum_pages(int32_t maximum_sequences, int64_t pages_per_sequence) {
    if (maximum_sequences <= 0 || pages_per_sequence <= 0 ||
        static_cast<uint64_t>(maximum_sequences) >
            static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / static_cast<uint64_t>(pages_per_sequence)) {
        throw std::invalid_argument("Paged KV maximum physical page count exceeds int32");
    }
    return static_cast<size_t>(maximum_sequences) * static_cast<size_t>(pages_per_sequence);
}

bool PagedKv::validate(const Sequence& sequence) const noexcept {
    if (sequence.physical_pages_.empty())
        return sequence.page_generations_.empty() && !sequence.owner_;
    if (sequence.owner_.get() != identity_.get() ||
        sequence.page_generations_.size() != sequence.physical_pages_.size())
        return false;
    for (size_t index = 0; index < sequence.physical_pages_.size(); ++index) {
        const auto page = sequence.physical_pages_[index];
        if (page < 0 || static_cast<size_t>(page) >= page_generations_.size() || !allocator_.owns(page) ||
            page_generations_[static_cast<size_t>(page)] != sequence.page_generations_[index])
            return false;
    }
    return true;
}

void PagedKv::publish_allocator_metrics() noexcept {
    live_pages_metric_.store(allocator_.live_pages(), std::memory_order_relaxed);
    peak_live_pages_metric_.store(allocator_.peak_live_pages(), std::memory_order_relaxed);
    allocation_count_metric_.store(allocator_.allocation_count(), std::memory_order_relaxed);
    reuse_count_metric_.store(allocator_.reuse_count(), std::memory_order_relaxed);
    release_count_metric_.store(allocator_.release_count(), std::memory_order_relaxed);
}

void PagedKv::ensure_storage(size_t required_pages) {
    while (storage_pages_ < required_pages) {
        const size_t chunk_pages = std::min<size_t>(kPagesPerChunk, maximum_physical_pages_ - storage_pages_);
        require(chunk_pages > 0, "Paged KV physical storage exhausted");
        std::vector<Chunk> pending;
        pending.reserve(layers_.size());
        for (const auto& layer : layers_) {
            Chunk chunk;
            if (layer.layout.device.is_metal()) {
                const auto capacity = static_cast<int64_t>((storage_pages_ + chunk_pages) * kPageSize);
                if (layer.storage.defined())
                    chunk.storage = grow_kv(layer.storage, capacity, static_cast<int64_t>(storage_pages_ * kPageSize));
                else
                    chunk.storage = allocate_kv(1, layer.layout.heads, capacity, layer.layout.head_dim, false,
                                                layer.layout.device, layer.layout.dtype, layer.layout.quantization);
            } else {
                auto options = tensor::TensorOptions().device(layer.layout.device).dtype(layer.dtype);
                chunk.k = ops::empty(
                    {static_cast<int64_t>(chunk_pages), layer.layout.heads, kPageSize, layer.key_width}, options);
                chunk.v = ops::empty(
                    {static_cast<int64_t>(chunk_pages), layer.layout.heads, kPageSize, layer.value_width}, options);
            }
            pending.push_back(std::move(chunk));
        }
        const size_t chunk_index = storage_pages_ / kPagesPerChunk;
        for (auto& layer : layers_)
            if (layer.layout.device.is_cuda()) {
                for (auto* chunks : {&layer.k_chunks, &layer.v_chunks})
                    if (chunks->size() == chunks->capacity())
                        chunks->reserve(std::max<std::size_t>(1, chunks->size() * 2));
            }
        for (size_t index = 0; index < layers_.size(); ++index) {
            auto& layer = layers_[index];
            auto& chunk = pending[index];
            if (layer.layout.device.is_cuda()) {
                ops::bind_kv_chunk(layer.k_chunk_ptrs, layer.v_chunk_ptrs, chunk_index, chunk.k, chunk.v);
            }
        }
        for (size_t index = 0; index < layers_.size(); ++index) {
            auto& layer = layers_[index];
            auto& chunk = pending[index];
            if (layer.layout.device.is_metal()) {
                if (layer.storage.defined())
                    reserved_bytes_ -= layer.storage.physical_key.nbytes() + layer.storage.physical_value.nbytes();
                reserved_bytes_ += chunk.storage.physical_key.nbytes() + chunk.storage.physical_value.nbytes();
                layer.storage = std::move(chunk.storage);
            } else {
                reserved_bytes_ += chunk.k.nbytes() + chunk.v.nbytes();
                layer.k_chunks.push_back(std::move(chunk.k));
                layer.v_chunks.push_back(std::move(chunk.v));
            }
        }
        storage_pages_ += chunk_pages;
        capacity_pages_metric_.store(storage_pages_, std::memory_order_relaxed);
        reserved_bytes_metric_.store(reserved_bytes_, std::memory_order_relaxed);
    }
}

} // namespace tyloi::state
