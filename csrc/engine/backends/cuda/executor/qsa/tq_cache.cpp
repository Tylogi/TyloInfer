#include "engine/backends/cuda/kernels/attention/qsa/ram.h"
#include "components/error.h"
#include "nlohmann/json.hpp"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/executor/qsa/prefill_archive.h"
#include "engine/state/kv/qsa/session.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq_fa.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/memory/budget.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cpu/ops/attention/qsa_indexer.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq_encode.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/generation/prefill/budget.h"
#include "engine/memory/operation_timing.h"
#include "engine/weights/encoding/readers/window.h"
#include <atomic>
#include <array>
#include <bit>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <map>
#include <limits>
#include <numeric>
#include <source_location>
#include <string_view>
#include <unordered_map>

namespace tyloi::cuda {

namespace qsa_codec = tyloinfer::qsa;
namespace {
void check(int code, const std::source_location source = std::source_location::current()) {
    ::tyloi::cuda::check(cudaError_t(code), "QSA CUDA operation", source.file_name(), int(source.line()));
}
int attention_partitions(int queries, int heads, int kv_heads, int padded, int count, bool fp16, bool fp16_math,
                         bool snapshots = false) {
    int parts = 0;
    check(qsa_codec::tq_attention_partitions(queries, heads, kv_heads, padded, count, fp16, fp16_math, &parts,
                                             snapshots));
    return parts;
}
std::size_t option(const char* name, std::size_t fallback) {
    const auto* s = tyloi::cuda::env_lookup(name);
    if (!s || !*s)
        return fallback;
    std::size_t used = 0;
    const auto value = std::stoull(s, &used);
    if (used != std::strlen(s) || s[0] == '-')
        throw std::invalid_argument(std::string("invalid ") + name);
    return std::size_t(value);
}
struct TqCodecBuffer {
    void* pointer = nullptr;
    std::size_t bytes = 0;
    TqCodecBuffer() = default;
    TqCodecBuffer(const TqCodecBuffer&) = delete;
    TqCodecBuffer& operator=(const TqCodecBuffer&) = delete;
    ~TqCodecBuffer() {
        if (pointer)
            (void)cudaFree(pointer);
    }
    void reserve(std::size_t n) {
        if (n <= bytes)
            return;
        if (pointer)
            check(cudaFree(pointer));
        pointer = nullptr;
        bytes = 0;
        check(cudaMalloc(&pointer, n));
        bytes = n;
    }
    template <class T> T* as(std::size_t offset = 0) const {
        return reinterpret_cast<T*>(static_cast<std::uint8_t*>(pointer) + offset);
    }
};
struct TqCodecHostBuffer {
    void* pointer = nullptr;
    std::size_t bytes = 0;
    TqCodecHostBuffer() = default;
    TqCodecHostBuffer(const TqCodecHostBuffer&) = delete;
    TqCodecHostBuffer& operator=(const TqCodecHostBuffer&) = delete;
    ~TqCodecHostBuffer() {
        if (pointer)
            (void)cudaFreeHost(pointer);
    }
    void reserve(std::size_t n) {
        if (n <= bytes)
            return;
        void* replacement = nullptr;
        check(cudaHostAlloc(&replacement, n, cudaHostAllocDefault));
        if (pointer)
            check(cudaFreeHost(pointer));
        pointer = replacement;
        bytes = n;
    }
    template <class T> T* as(std::size_t offset = 0) const {
        return reinterpret_cast<T*>(static_cast<std::uint8_t*>(pointer) + offset);
    }
};
struct TqEncoderStream {
    cudaStream_t value = nullptr;
    ~TqEncoderStream() {
        if (value)
            (void)cudaStreamDestroy(value);
    }
};
struct TqCodecArena {
    std::mutex mutex;
    std::once_flag initialized;
    TqEncoderStream owner;
    cudaStream_t stream = nullptr;
    TqCodecBuffer source, source_views, decoded, encoded, sizes, flags, status, targets, workspace;
    TqCodecHostBuffer input, output;
    std::size_t reported_bytes = 0;
    std::size_t device_bytes() const {
        return source.bytes + source_views.bytes + decoded.bytes + encoded.bytes + sizes.bytes + flags.bytes +
               status.bytes + targets.bytes + workspace.bytes;
    }
};
std::shared_ptr<TqCodecArena> shared_codec_arena(int device, cudaStream_t stream) {
    // Foreground imports and the background worker can run on different host
    // threads. Both must find the same arena for this model execution stream.
    static std::mutex mutex;
    static std::map<std::pair<int, cudaStream_t>, std::weak_ptr<TqCodecArena>> arenas;
    std::lock_guard<std::mutex> lock(mutex);
    auto& slot = arenas[{device, stream}];
    auto arena = slot.lock();
    if (!arena) {
        arena = std::make_shared<TqCodecArena>();
        slot = arena;
    }
    return arena;
}
::tyloi::DenseTensor upload(const void* data, std::size_t bytes, const ::tyloi::TensorOptions& options) {
    auto host = ::tyloi::cuda::empty({int64_t(bytes)}, options.device(::tyloi::kCPU).dtype(::tyloi::kUInt8));
    if (bytes)
        std::memcpy(host.data_ptr(), data, bytes);
    return host.to(options.dtype(::tyloi::kUInt8));
}
::tyloi::DenseTensor signs(int width, bool value, const ::tyloi::TensorOptions& options) {
    std::uint32_t state = 0x6d2b79f5u ^ (std::uint32_t(width) * 7919u + unsigned(value));
    auto host = ::tyloi::cuda::empty({width}, options.device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
    for (int d = 0; d < width; ++d) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        host.data_ptr<float>()[d] = (state & 1) ? 1.f : -1.f;
    }
    return host.to(options.dtype(::tyloi::kFloat32));
}
} // namespace
bool qsa_cpu_indexer_requested() {
    const auto* cpu = env_lookup("TYLOINFER_QSA_CPU_INDEXER");
    return cpu && cpu[0] == '1';
}

nlohmann::json qsa_cache_layout() {
    const auto views = sizeof(qsa_codec::TqBlockView) + sizeof(qsa_codec::RamBlockView) + sizeof(float);
    const auto metadata = qsa_codec::RamKvStore::metadata_bytes_per_block() + sizeof(state::qsa::IndexArchive) +
                          sizeof(std::shared_ptr<state::qsa::IndexArchive>) +
                          sizeof(std::weak_ptr<const qsa_codec::RamKvImage>) +
                          sizeof(std::shared_ptr<const qsa_codec::RamKvBacking>);
    const auto* private_cache = env_lookup("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES");
    const auto shared =
        private_cache && *private_cache ? 0 : option("TYLOINFER_QSA_RAM_SHARED_VRAM_CACHE_BYTES", 100ULL << 20);
    return {{"tokens_per_block", 4},
            {"quantize_tokens", 2048},
            {"gpu_view_bytes", views},
            {"host_block_metadata_bytes", metadata},
            {"shared_vram_cache_bytes", shared},
            {"dense_shared_vram_cache_bytes", shared},
            {"private_vram_cache_bytes_per_layer", option("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", 0)},
            {"graph_query_capacity", 8}};
}

std::optional<int> qsa_tq_cache_bits() {
    if (const auto* value = env_lookup("TYLOINFER_QSA_CACHE_MODE"); value && *value) {
        const std::string_view mode(value);
        if (mode == "legacy")
            return {};
        if (mode == "fp16")
            return 16;
        if (mode == "affine8")
            return 8;
        if (mode == "tq4")
            return 4;
        if (mode == "adaptive" || mode == "auto")
            return 0;
        throw std::invalid_argument("invalid QSA cache mode");
    }
    const auto bits = option("TYLOINFER_QSA_RAM_KV_BITS", 0);
    if (bits == 16 || bits == 8 || bits == 4)
        return int(bits);
    if (bits)
        throw std::invalid_argument("QSA RAM KV bits must be 16, 8 or 4");
    const auto* adaptive = env_lookup("TYLOINFER_QSA_ADAPTIVE_TQ");
    return adaptive && std::string_view(adaptive) == "1" ? std::optional<int>(0) : std::nullopt;
}

bool qsa_fixed_cache_precision(std::optional<int> bits) {
    const auto* mode = env_lookup("TYLOINFER_QSA_CACHE_MODE");
    return bits.value_or(0) > 0 && mode && *mode;
}

struct QsaTqCache::Impl {
    // Adjacent layers share one pinned transfer image on their worker thread.
    // Weak pooling ties its lifetime to the live model caches. A lease also
    // serializes reuse if a cache later migrates to another worker thread.
    struct ArchiveArena {
        QsaPrefillArchive host;
        tyloi::cuda::StreamHandle stream;
        tyloi::cuda::Event ready, done;
        std::mutex mutex;
        explicit ArchiveArena(int device) : stream(tyloi::cuda::stream_from_pool(false, device)) {}
    };
    struct ArchiveLease {
        std::shared_ptr<ArchiveArena> arena;
        std::unique_lock<std::mutex> lock;
        bool submitted = false;
        explicit ArchiveLease(std::shared_ptr<ArchiveArena> a) : arena(std::move(a)), lock(arena->mutex) {}
        ~ArchiveLease() {
            if (submitted) {
                const engine::memory_timing::Scope timing(engine::memory_timing::Operation::archive_wait);
                (void)cudaStreamSynchronize(arena->stream.stream());
            }
        }
        void wait() {
            if (submitted) {
                {
                    const engine::memory_timing::Scope timing(engine::memory_timing::Operation::archive_wait);
                    arena->done.synchronize();
                }
                submitted = false;
            }
        }
    };
    std::shared_ptr<ArchiveArena> archive_arena;
    std::unique_ptr<ArchiveLease> lease_archive() {
        if (!archive_arena) {
            static thread_local std::unordered_map<int, std::weak_ptr<ArchiveArena>> arenas;
            auto& slot = arenas[device];
            archive_arena = slot.lock();
            if (!archive_arena) {
                archive_arena = std::make_shared<ArchiveArena>(device);
                slot = archive_arena;
            }
        }
        return std::make_unique<ArchiveLease>(archive_arena);
    }
    struct ImageBatch {
        ::tyloi::DenseTensor payload;
        std::vector<std::uint8_t> host;
        std::vector<qsa_codec::TqBlockView> records;
    };
    struct Retired {
        cudaEvent_t done = nullptr;
        std::vector<std::shared_ptr<ImageBatch>> images;
    };
    struct Upload {
        cudaEvent_t done = nullptr;
        std::shared_ptr<ImageBatch> image;
    };
    int64_t maximum = 0, tokens = 0;
    int heads, kv_heads, width, padded, index_heads, index_width, budget, rows, capacity, device = 0;
    std::size_t byte_budget = 0, canonical_bytes = 0;
    unsigned interval = 128;
    const ::tyloi::TensorOptions options;
    // The next use (or wait/reset) consumes this snapshot before appending
    // new blocks, preserving its observation length and token timeline.
    struct HistoryTransfer {
        ::tyloi::DenseTensor host;
        cudaEvent_t done = nullptr;
        bool pending = false;
        std::uint64_t tokens = 0;
        std::size_t budget = 0;
        int pools = 0;
        ~HistoryTransfer() {
            if (pending)
                (void)cudaEventSynchronize(done);
            if (done)
                (void)cudaEventDestroy(done);
        }
    } history_transfer;
    ::tyloi::DenseTensor ks, vs, relative, views, index_codes, index_scales, index_zero, hits, mass;
    struct IndexPointers {
        std::int16_t* codes = nullptr;
        std::uint16_t* scales = nullptr;
        std::int16_t* zero = nullptr;
    } device_index;
    bool host_indexer = false, initial_host_indexer = false;
    ::tyloi::DenseTensor tail_k, tail_v, tail_index, pending_k, pending_v;
    ::tyloi::DenseTensor tail_storage_k, tail_storage_v, tail_storage_index, pending_modes_k, pending_modes_v;
    ::tyloi::DenseTensor rotated_tail_k, rotated_tail_v;
    ::tyloi::DenseTensor append_k, append_v, append_index, archive;
    int append_capacity = 0;
    bool append_small = true, pending_graph = false, ssd_cache = false, graph_complete = false;
    int graph_queries = 1, graph_phase = 0, graph_blocks = 0;
    bool batch_prepared = false;
    ::tyloi::DenseTensor seed_k, seed_v, seed_index, seed_rotated_k, seed_rotated_v;
    ::tyloi::DenseTensor graph_destination, graph_archive, graph_archive_host;
    struct GraphPositions {
        ::tyloi::DenseTensor values;
        int valid = -1;
    };
    std::shared_ptr<GraphPositions> graph_positions = std::make_shared<GraphPositions>();
    // Only prepare_decode_tokens writes the history-present flag. Graphs
    // read it, so repeated completed blocks can retain the submitted value.
    std::uint8_t* graph_archive_mapped = nullptr;
    std::shared_ptr<ImageBatch> graph_image;
    ::tyloi::DenseTensor canonical_slab;
    int64_t canonical_cycle = -1;
    int destination_slots() const { return ram ? 2 : int(interval / 4); }
    struct AttentionWorkspace {
        int queries = 0, pools = 0, parts = 0;
        ::tyloi::DenseTensor ranked, blocks, rotated, partial, stats, logmass, norm, indexer, causal;
        float* block_mass_data() const { return logmass.defined() ? logmass.data_ptr<float>() : nullptr; }
        float* log_normalizer_data() const { return norm.defined() ? norm.data_ptr<float>() : nullptr; }
    } decode_attention, prefill_attention, pending_attention;
    std::shared_ptr<const AttentionWorkspace> shared_pending_attention;
    std::optional<GraphScratchKey> pending_attention_key;
    GraphScratchKey graph_scratch_key(int parts) const {
        return {device,
                reinterpret_cast<std::uintptr_t>(current_stream(device).stream()),
                capacity,
                parts,
                heads,
                padded,
                (budget + 6) / 4,
                index_heads,
                index_width};
    }
    static auto& graph_scratch() {
        static thread_local std::map<GraphScratchKey, std::weak_ptr<const AttentionWorkspace>> workspaces;
        return workspaces;
    }
    std::array<AttentionWorkspace, 7> batch_attention;
    struct BatchAppendWorkspace {
        ::tyloi::DenseTensor key, value, index, fp16_key, fp16_value, packed;
        ::tyloi::DenseTensor causal_key, causal_value, causal_views;
    };
    std::array<BatchAppendWorkspace, 7> batch_append;
    // The last verification window retains its uncompressed append inputs.
    // Rejected drafts must not round-trip the accepted tail through the codec.
    int64_t rollback_start = -1, rollback_end = -1;
    int rollback_graph_rows = 0;
    ::tyloi::DenseTensor graph_first(const ::tyloi::DenseTensor& positions) const {
        if (positions.dim() == 3 && positions.size(0) == 3)
            return graph_positions->values.narrow(0, 0, 3).reshape({3, 1, 1});
        if (positions.dim() == 2 && positions.size(0) == 3)
            return graph_positions->values.narrow(0, 0, 3).reshape({3, 1});
        return graph_positions->values.narrow(0, 0, 1);
    }
    AttentionWorkspace& graph_workspace(int queries) {
        return queries == 1 ? pending_attention : batch_attention.at(std::size_t(queries - 2));
    }
    qsa_codec::PendingTail committed_tail() {
        return {tail_storage_k.data_ptr<float>(), tail_storage_v.data_ptr<float>(),
                tail_storage_index.data_ptr<float>(), rotated_tail_k.data_ptr<float>(),
                rotated_tail_v.data_ptr<float>()};
    }
    qsa_codec::PendingTail seeded_tail() {
        return {seed_k.data_ptr<float>(), seed_v.data_ptr<float>(), seed_index.data_ptr<float>(),
                seed_rotated_k.data_ptr<float>(), seed_rotated_v.data_ptr<float>()};
    }
    void cancel_batch_warmup() {
        if (!batch_prepared)
            return;
        check(qsa_codec::tq_copy_pending_tail(seeded_tail(), committed_tail(), kv_heads, width, padded, index_width,
                                              mfq_current_cuda_stream()));
        batch_prepared = false;
    }
    std::unique_ptr<qsa_codec::TqPrefillGraph> prefill_graph;
    std::optional<QsaRamPrefillStage> prefill_layer_stage;
    std::int64_t prefill_layer_end = 0;
    bool prefill_layer_recall = false;
    std::unique_ptr<qsa_codec::AdaptiveCache> cache;
    std::unique_ptr<QsaRamCache> ram;
    int ram_bits = 0;
    bool fixed_precision = false;
    std::shared_ptr<tyloi::cache::QsaKvStore> raw_index_store;
    std::vector<std::shared_ptr<state::qsa::IndexArchive>> index_archive;
    std::vector<std::shared_ptr<ImageBatch>> owners;
    std::vector<Retired> retired;
    std::vector<Upload> uploads;
    qsa_codec::TqBlockView pending_view;
    std::mutex queue_mutex;
    std::vector<qsa_codec::BlockReplacement> queued;
    std::size_t resident_append_begin = 0, resident_append_end = 0;
    struct ResidentAppendScope {
        Impl& owner;
        ResidentAppendScope(Impl& value, std::size_t first, std::size_t count) : owner(value) {
            std::lock_guard<std::mutex> lock(owner.queue_mutex);
            owner.resident_append_begin = first;
            owner.resident_append_end = first + count;
        }
        ~ResidentAppendScope() {
            std::lock_guard<std::mutex> lock(owner.queue_mutex);
            owner.resident_append_begin = owner.resident_append_end = 0;
        }
    };
    std::string directory;
    StreamHandle stream;
    std::once_flag bind_encoder;
    std::shared_ptr<TqCodecArena> encoder;

    Impl(int64_t max, int h, int kh, int w, int ih, int iw, int b, const ::tyloi::TensorOptions& opts, bool ssd,
         std::optional<int> fixed_bits, std::string path, bool fixed)
        : maximum(max), heads(h), kv_heads(kh), width(w), padded(w <= 256   ? 256
                                                                 : w <= 512 ? 512
                                                                            : 1024),
          index_heads(ih), index_width(iw), budget(b), rows(0), capacity(0), options(opts), ssd_cache(ssd) {
        if (max <= 0 || max > INT_MAX - 3 || h <= 0 || kh <= 0 || h % kh || w <= 0 || w > 1024 || ih <= 0 || iw <= 0 ||
            b <= 0 || b % 4)
            throw std::invalid_argument("invalid adaptive QSA geometry");
        const auto row_count = 4LL * kh * (padded / 256);
        // Native compact images have 32-bit lengths and integer row strides.
        if (row_count > (INT_MAX - 16) / 259)
            throw std::invalid_argument("adaptive QSA image stride exceeds 32 bits");
        rows = int(row_count);
        capacity = int((max + 3) / 4);
        ram_bits = fixed_bits ? *fixed_bits : qsa_tq_cache_bits().value_or(0);
        fixed_precision = fixed;
        if (ram_bits && ram_bits != 16 && ram_bits != 8 && ram_bits != 4)
            throw std::invalid_argument("QSA RAM KV bits must be 16, 8 or 4");
        check(cudaGetDevice(&device));
        stream = current_stream(device);
        const auto update = option("TYLOINFER_QSA_TQ_UPDATE_TOKENS", 128);
        if (update != 128 && update != 256)
            throw std::invalid_argument("adaptive QSA update interval must be 128 or 256");
        interval = unsigned(update);
        byte_budget = fixed_precision && !ram_bits ? 0 : option("TYLOINFER_QSA_TQ_BUDGET_BYTES", 0);
        if (path.empty())
            if (const auto* configured = env_lookup("TYLOINFER_QSA_TQ_DIRECTORY"))
                path = configured;
        if (ssd_cache && path.empty())
            throw std::invalid_argument("SSD QSA requires a directory for its original KV cache");
        static std::atomic<std::uint64_t> next{0};
        if (ssd_cache)
            directory = (std::filesystem::path(path) / ("sequence-" + std::to_string(++next))).string();
        ks = signs(padded, false, options);
        vs = signs(padded, true, options);
        std::array<__half, 16> rel;
        for (int i = 0; i < 16; ++i)
            rel[i] = __float2half_rn(std::exp2(-2.f + 4.f * i / 15.f));
        relative = upload(rel.data(), sizeof(rel), options);
        // Small descriptor tables are read on every decode. Keep at most
        // 1 MiB of live/source metadata per layer on device; larger contexts
        // retain mapped metadata, and the explicit override still wins.
        constexpr std::size_t descriptor_budget = 1u << 20;
        const bool large_metadata = std::size_t(capacity) > descriptor_budget / (sizeof(qsa_codec::TqBlockView) +
                                                                                 sizeof(qsa_codec::RamBlockView));
        const bool mapped_metadata = ram_bits && qsa_host_metadata_enabled(device, !ssd_cache && large_metadata);
        views = qsa_descriptor_table(capacity, sizeof(qsa_codec::TqBlockView), options, mapped_metadata);
        initial_host_indexer = ram_bits && qsa_cpu_indexer_requested();
        place_indexer(initial_host_indexer);
        hits = ::tyloi::cuda::zeros({capacity}, options.dtype(::tyloi::kFloat32));
        mass = ::tyloi::cuda::zeros({capacity}, options.dtype(::tyloi::kFloat32));
        canonical_bytes = ram_bits == 16 ? std::size_t(rows) * 512 : ((3 * rows + 3) & ~3) + 256 * rows;
        tail_storage_k = ::tyloi::cuda::empty({1, 4, kv_heads, width}, options.dtype(::tyloi::kFloat32));
        tail_storage_v = ::tyloi::cuda::empty_like(tail_storage_k);
        tail_storage_index = ::tyloi::cuda::empty({1, 4, index_width}, options.dtype(::tyloi::kFloat32));
        rotated_tail_k = ::tyloi::cuda::empty({4, kv_heads, padded}, options.dtype(::tyloi::kFloat32));
        rotated_tail_v = ::tyloi::cuda::empty_like(rotated_tail_k);
        pending_modes_k = ::tyloi::cuda::empty({rows, 256}, options.dtype(::tyloi::kFloat32));
        pending_modes_v = ::tyloi::cuda::empty_like(pending_modes_k);
        pending_k = ::tyloi::cuda::empty({rows, 256}, options.dtype(::tyloi::kFloat16));
        pending_v = ::tyloi::cuda::empty_like(pending_k);
        initialize_cache();
    }
    void place_indexer(bool host) {
        if (host) {
            int mapped = 0, unified = 0;
            check(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device));
            check(cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, device));
            if (!ram_bits || !mapped || !unified)
                throw std::runtime_error("CPU QSA indexer requires RAM KV and mapped host memory");
        }
        const auto storage = host ? options.device(kCPU).pinned_memory(true) : options;
        ResidentAllocationScope resident;
        std::array next{cuda::empty({capacity, index_width}, storage.dtype(kInt16)),
                        cuda::empty({capacity}, storage.dtype(kFloat16)),
                        cuda::empty({capacity}, storage.dtype(kInt16))};
        const auto alias = [&](const DenseTensor& tensor) {
            void* pointer = tensor.data_ptr();
            if (host)
                check(cudaHostGetDevicePointer(&pointer, tensor.data_ptr(), 0));
            return pointer;
        };
        const IndexPointers pointers{static_cast<std::int16_t*>(alias(next[0])),
                                     static_cast<std::uint16_t*>(alias(next[1])),
                                     static_cast<std::int16_t*>(alias(next[2]))};
        if (host && ram)
            ram->charge_host_storage(next);
        const auto complete = std::size_t(tokens / 4);
        // The unfinished pool lives in tail_storage_index and stays on the device.
        if (complete) {
            const std::array previous{&index_codes, &index_scales, &index_zero};
            const auto direction = host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            try {
                for (std::size_t i = 0; i < next.size(); ++i)
                    check(cudaMemcpyAsync(next[i].data_ptr(), previous[i]->data_ptr(),
                                          complete * previous[i]->stride(0) * previous[i]->element_size(), direction,
                                          stream.stream()));
                check(cudaStreamSynchronize(stream.stream()));
            } catch (...) {
                (void)cudaStreamSynchronize(stream.stream());
                throw;
            }
        }
        index_codes = std::move(next[0]);
        index_scales = std::move(next[1]);
        index_zero = std::move(next[2]);
        device_index = pointers;
        host_indexer = host;
    }
    ~Impl() {
        internal::on_device_noexcept(device, [&] {
            StreamGuard guard(stream);
            if (history_transfer.pending) {
                (void)cudaEventSynchronize(history_transfer.done);
                history_transfer.pending = false;
            }
            ram.reset();
            cache.reset();
            (void)cudaStreamSynchronize(stream.stream());
            for (auto& old : retired)
                if (old.done)
                    (void)cudaEventDestroy(old.done);
            for (auto& upload : uploads)
                if (upload.done)
                    (void)cudaEventDestroy(upload.done);
        });
    }
    void initialize_cache() {
        if (ram_bits) {
            ram = std::make_unique<QsaRamCache>(
                capacity, rows, (budget + 6) / 4, ram_bits, options, views, ssd_cache, directory + "/ram-kv",
                [this](const auto& images, const auto& precision) { return reencode(images, precision); },
                !fixed_precision);
            if (host_indexer)
                ram->charge_host_storage(std::array{index_codes, index_scales, index_zero});
            tyloi::cache::QsaKvStoreConfig index;
            index.budget_bytes = index.buffer_bytes = 4ULL << 20;
            index.directory = directory + "/index-tail";
            if (ssd_cache)
                raw_index_store = std::make_shared<tyloi::cache::QsaKvStore>(index);
            return;
        }
        qsa_codec::AdaptiveCacheConfig config;
        config.directory = directory + "/kv";
        config.rows_per_kind = rows;
        config.ssd_cache = ssd_cache;
        config.tq_state_bits = 14;
        config.policy.update_tokens = interval;
        cache = std::make_unique<qsa_codec::AdaptiveCache>(
            config, qsa_codec::AdaptiveCache::ReencodeBatch([this](const auto& images, const auto& precision) {
                return reencode(images, precision);
            }),
            [this](const auto& batch) {
                std::lock_guard<std::mutex> lock(queue_mutex);
                for (const auto& change : batch) {
                    if (change.tier == 5 && change.block >= resident_append_begin && change.block < resident_append_end)
                        continue;
                    queued.push_back(change);
                }
            });
        tyloi::cache::QsaKvStoreConfig index;
        index.budget_bytes = index.buffer_bytes = 4ULL << 20;
        index.directory = directory + "/index-tail";
        if (ssd_cache)
            raw_index_store = std::make_shared<tyloi::cache::QsaKvStore>(index);
    }
    bool archive_pooled_index() const { return bool(ram) || fixed_precision; }
    std::size_t index_archive_bytes() const {
        return std::size_t(index_width) * 8 + (archive_pooled_index() ? std::size_t(index_width + 2) * 2 : 0);
    }
    static bool append_grows(const DenseTensor& buffer, std::int64_t rows) {
        return !buffer.defined() || buffer.size(1) < rows;
    }
    void save_index(std::vector<std::uint8_t> bytes) {
        auto image = std::make_shared<state::qsa::IndexArchive>();
        if (ssd_cache) {
            image->store = raw_index_store;
            image->block = raw_index_store->write(std::move(bytes));
        } else {
            struct ResidentIndex {
                std::vector<std::uint8_t> bytes;
                explicit ResidentIndex(std::vector<std::uint8_t> value) : bytes(std::move(value)) {
                    charge_tensor_host_bytes(bytes.capacity());
                }
                ~ResidentIndex() {
                    const auto capacity = bytes.capacity();
                    {
                        std::vector<std::uint8_t> released;
                        bytes.swap(released);
                    }
                    tensor_host_bytes.fetch_sub(capacity);
                }
            };
            auto resident = std::make_shared<ResidentIndex>(std::move(bytes));
            const auto* data = &resident->bytes;
            image->resident = std::shared_ptr<const std::vector<std::uint8_t>>(std::move(resident), data);
        }
        index_archive.push_back(std::move(image));
    }
    std::vector<qsa_codec::MicroblockImage> reencode(const std::vector<qsa_codec::MicroblockImage>& input,
                                                     const std::vector<qsa_codec::Precision>& precision) {
        if (input.size() != precision.size() || input.size() > std::size_t(INT_MAX / 2))
            throw std::invalid_argument("QSA encoder precision count mismatch");
        if (input.empty())
            return {};
        check(cudaSetDevice(device));
        const auto encoder_budget = option("TYLOINFER_QSA_TQ_WORKSPACE_BYTES", 32ULL << 20);
        // Keep fitting at the policy's2048-token transaction granularity.
        // Larger head counts may require smaller chunks to respect the actual
        // encoder workspace; no model geometry or device whitelist is used.
        auto batch = std::min(input.size(), std::size_t(2048 / 4));
        qsa_codec::TqEncodePlan checked_plan;
        for (;;) {
            const auto error = qsa_codec::tq_make_encode_plan(&checked_plan, int(2 * batch), rows,
                                                              qsa_codec::TqEncodeProfile::Fast, encoder_budget);
            if (error == int(cudaErrorMemoryAllocation) && batch > 1) {
                batch = (batch + 1) / 2;
                continue;
            }
            check(error);
            break;
        }
        if (batch < input.size()) {
            std::vector<qsa_codec::MicroblockImage> result;
            result.reserve(input.size());
            for (std::size_t begin = 0; begin < input.size(); begin += batch) {
                const auto end = std::min(input.size(), begin + batch);
                auto part = reencode({input.begin() + begin, input.begin() + end},
                                     {precision.begin() + begin, precision.begin() + end});
                for (auto& image : part)
                    result.push_back(std::move(image));
            }
            return result;
        }
        std::call_once(bind_encoder, [this] {
            encoder = ram_bits ? shared_codec_arena(device, stream.stream()) : std::make_shared<TqCodecArena>();
        });
        auto& arena = *encoder;
        std::lock_guard<std::mutex> encoder_guard(arena.mutex);
        auto& encoder_stream = arena.stream;
        auto& encoder_owner = arena.owner;
        auto& source = arena.source;
        auto& source_views = arena.source_views;
        auto& decoded = arena.decoded;
        auto& encoded = arena.encoded;
        auto& sizes = arena.sizes;
        auto& flags = arena.flags;
        auto& status = arena.status;
        auto& targets = arena.targets;
        auto& workspace = arena.workspace;
        auto& encoder_input = arena.input;
        auto& encoder_output = arena.output;
        check(cudaSetDevice(device));
        // Short contexts use only canonical Q8. Create an encoder stream when
        // the background worker first needs secondary quantization.
        std::call_once(arena.initialized, [&] {
            int least = 0, greatest = 0;
            check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
            check(cudaStreamCreateWithPriority(&encoder_stream, cudaStreamNonBlocking, least));
            encoder_owner.value = encoder_stream;
        });
        const int n = int(input.size()), count = 2 * n;
        const auto stride = (3 * rows + 7) / 8 + 3 * rows + 256 * rows + 16;
        std::size_t bytes = 0;
        std::vector<std::size_t> offsets;
        for (int kind = 0; kind < 2; ++kind)
            for (const auto& image : input) {
                const auto& src = kind ? image.value : image.key;
                offsets.push_back(bytes);
                bytes += src.size();
            }
        source.reserve(bytes);
        source_views.reserve(n * sizeof(qsa_codec::TqBlockView));
        decoded.reserve(std::size_t(count) * rows * 256 * sizeof(float));
        encoded.reserve(std::size_t(count) * stride);
        sizes.reserve(count * 4);
        flags.reserve(count * 4);
        status.reserve(4);
        targets.reserve(count * 4);
        const auto records_at = (bytes + 15) & ~std::size_t(15),
                   budgets_at = records_at + n * sizeof(qsa_codec::TqBlockView);
        encoder_input.reserve(budgets_at + count * 4);
        auto* records = encoder_input.as<qsa_codec::TqBlockView>(records_at);
        auto* budgets = encoder_input.as<int>(budgets_at);
        for (int kind = 0; kind < 2; ++kind)
            for (int i = 0; i < n; ++i) {
                const auto& image = kind ? input[i].value : input[i].key;
                std::memcpy(encoder_input.as<std::uint8_t>(offsets[kind * n + i]), image.data(), image.size());
            }
        for (int i = 0; i < n; ++i) {
            records[i] = {source.as<std::uint8_t>(offsets[i]), source.as<std::uint8_t>(offsets[n + i]),
                          qsa_codec::tq_precision_flags(input[i].key_bits, input[i].key_state_bits),
                          qsa_codec::tq_precision_flags(input[i].value_bits, input[i].value_state_bits)};
            budgets[i] = rows * precision[i].key_bits;
            budgets[n + i] = rows * precision[i].value_bits;
        }
        check(cudaMemcpyAsync(source.pointer, encoder_input.pointer, bytes, cudaMemcpyHostToDevice, encoder_stream));
        check(cudaMemcpyAsync(source_views.pointer, records, n * sizeof(records[0]), cudaMemcpyHostToDevice,
                              encoder_stream));
        check(cudaMemcpyAsync(targets.pointer, budgets, count * 4, cudaMemcpyHostToDevice, encoder_stream));
        check(qsa_codec::tq_decode_modes(source_views.as<qsa_codec::TqBlockView>(), decoded.as<float>(),
                                         decoded.as<float>(std::size_t(n) * rows * 256 * 4),
                                         relative.data_ptr<std::uint16_t>(), n, kv_heads, padded, encoder_stream));
        auto plan = checked_plan;
        if (ram) {
            const auto* explicit_limit = tyloi::cuda::env_lookup("TYLOINFER_QSA_BACKGROUND_ROWS");
            // The low-priority stream and actual workspace/kernel resources
            // bound asynchronous fitting. Artificially limiting it to a few
            // persistent CTAs leaves codecs queued until speculative rollback.
            const bool urgent = ram->encoding_urgent();
            const auto limit = option("TYLOINFER_QSA_BACKGROUND_ROWS", 0);
            if (limit > INT_MAX)
                throw std::invalid_argument("QSA encoder row limit exceeds 32 bits");
            if (limit)
                check(qsa_codec::tq_limit_encode_waves(&plan, int(limit)));
            if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
                static thread_local unsigned reported = 0;
                const auto category = urgent ? 1u : 2u;
                if (!(reported & category)) {
                    reported |= category;
                    std::fprintf(
                        stderr,
                        "native_qsa_ram_codec actual_match=1 urgent=%d active_row_limit=%zu explicit_limit=%d\n",
                        int(urgent), limit, int(explicit_limit && *explicit_limit));
                }
            }
        }
        workspace.reserve(plan.workspace_bytes);
        check(qsa_codec::tq_encode_modes(plan, decoded.as<float>(), targets.as<int>(), 0, 1.1f,
                                         encoded.as<std::uint8_t>(), stride, sizes.as<std::uint32_t>(),
                                         flags.as<std::uint32_t>(), status.as<int>(), workspace.pointer,
                                         workspace.bytes, encoder_stream));
        const auto packed_bytes = std::size_t(count) * stride, lengths_at = (packed_bytes + 15) & ~std::size_t(15);
        const auto tags_at = lengths_at + count * 4, error_at = tags_at + count * 4;
        encoder_output.reserve(error_at + 4);
        if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ") && arena.reported_bytes != arena.device_bytes()) {
            arena.reported_bytes = arena.device_bytes();
            std::fprintf(
                stderr,
                "native_qsa_codec_workspace actual_match=1 shared_stream_arena=%d device_bytes=%zu host_bytes=%zu\n",
                int(ram_bits != 0), arena.reported_bytes, encoder_input.bytes + encoder_output.bytes);
        }
        auto* packed = encoder_output.as<std::uint8_t>();
        auto* lengths = encoder_output.as<std::uint32_t>(lengths_at);
        auto* tags = encoder_output.as<std::uint32_t>(tags_at);
        auto* error = encoder_output.as<int>(error_at);
        // Pageable D2H may wait inside the driver's context lock. A model
        // graph can meanwhile wait for a host-served expert DMA that needs
        // that same lock. Pinned endpoints let every copy submit before the
        // encoder waits, preserving progress on both streams.
        check(cudaMemcpyAsync(packed, encoded.pointer, packed_bytes, cudaMemcpyDeviceToHost, encoder_stream));
        check(cudaMemcpyAsync(lengths, sizes.pointer, count * 4, cudaMemcpyDeviceToHost, encoder_stream));
        check(cudaMemcpyAsync(tags, flags.pointer, count * 4, cudaMemcpyDeviceToHost, encoder_stream));
        check(cudaMemcpyAsync(error, status.pointer, 4, cudaMemcpyDeviceToHost, encoder_stream));
        check(cudaStreamSynchronize(encoder_stream));
        check(*error);
        std::vector<qsa_codec::MicroblockImage> result(n);
        for (int i = 0; i < n; ++i) {
            if (lengths[i] > stride || lengths[n + i] > stride)
                throw std::runtime_error("QSA encoder returned an invalid packed length");
            auto& dst = result[i];
            dst.key.assign(packed + std::size_t(i) * stride, packed + std::size_t(i) * stride + lengths[i]);
            dst.value.assign(packed + std::size_t(n + i) * stride,
                             packed + std::size_t(n + i) * stride + lengths[n + i]);
            dst.key_bits = std::uint8_t(tags[i]);
            dst.value_bits = std::uint8_t(tags[n + i]);
            dst.key_state_bits = dst.value_state_bits = 14;
        }
        return result;
    }
    void retire(std::vector<std::shared_ptr<ImageBatch>> previous) {
        if (previous.empty())
            return;
        Retired old;
        old.images = std::move(previous);
        check(cudaEventCreateWithFlags(&old.done, cudaEventDisableTiming));
        check(cudaEventRecord(old.done, mfq_current_cuda_stream()));
        retired.push_back(std::move(old));
    }
    void ensure_owner_slots(std::size_t count) {
        if (count > std::size_t(capacity))
            throw std::out_of_range("QSA append owner range exceeds capacity");
        if (owners.size() < count)
            owners.resize(count);
    }
    void retain_images(const std::shared_ptr<ImageBatch>& group, const std::vector<std::size_t>& ids) {
        if (!ids.empty())
            ensure_owner_slots(*std::max_element(ids.begin(), ids.end()) + 1);
        std::vector<std::shared_ptr<ImageBatch>> previous;
        previous.reserve(ids.size());
        for (const auto id : ids) {
            if (owners[id])
                previous.push_back(std::move(owners[id]));
            owners[id] = group;
        }
        retire(std::move(previous));
    }
    void publish_images(const std::shared_ptr<ImageBatch>& group, const std::vector<std::size_t>& ids) {
        bool contiguous = !ids.empty();
        for (std::size_t i = 1; i < ids.size(); ++i)
            contiguous &= ids[i] == ids[0] + i;
        if (contiguous)
            check(cudaMemcpyAsync(views.data_ptr<std::uint8_t>() + ids[0] * sizeof(qsa_codec::TqBlockView),
                                  group->records.data(), ids.size() * sizeof(qsa_codec::TqBlockView),
                                  cudaMemcpyHostToDevice, mfq_current_cuda_stream()));
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto id = ids[i];
            const auto& view = group->records[i];
            if (!contiguous)
                check(cudaMemcpyAsync(views.data_ptr<std::uint8_t>() + id * sizeof(view), &view, sizeof(view),
                                      cudaMemcpyHostToDevice, mfq_current_cuda_stream()));
        }
        Upload submitted;
        submitted.image = group;
        check(cudaEventCreateWithFlags(&submitted.done, cudaEventDisableTiming));
        check(cudaEventRecord(submitted.done, mfq_current_cuda_stream()));
        uploads.push_back(std::move(submitted));
        retain_images(group, ids);
    }
    int score_pool_capacity(std::int64_t live_pools, int previous) const {
        int pools = std::max(1, previous);
        while (pools < live_pools)
            pools = std::min(capacity, pools > capacity / 2 ? capacity : pools * 2);
        return pools;
    }

    int prefill_score_pools(std::int64_t live_pools) const {
        return score_pool_capacity(live_pools, prefill_attention.pools);
    }

    static std::size_t prefill_score_budget() { return option("TYLOINFER_QSA_PREFILL_SCORE_BYTES", 64ULL << 20); }

    std::int64_t causal_row_bytes() const {
        const auto views = std::int64_t((budget + 6) / 4) * sizeof(qsa_codec::TqBlockView);
        return kv_heads * 4LL * padded * 2 * sizeof(std::uint16_t) + views;
    }

    std::int64_t prefill_query_limit(int pools) const {
        // Prefix images live for one score tile. Bound both together so a
        // wide KV head group cannot shrink the outer compute window.
        const auto bytes = sizeof(float) * std::size_t(pools) + causal_row_bytes();
        return std::max<std::int64_t>(16, prefill_score_budget() / bytes);
    }

    struct AttentionSizes {
        std::int64_t indexer, ranked, blocks, rotated, partial, stats, logmass, norm, causal;
        mfq_qwen4_exp::LiveTopkWorkspace topk{};

        std::size_t bytes() const {
            return engine::prefill_budget_add(indexer + blocks + causal +
                                                  sizeof(float) * (ranked + rotated + partial + stats + logmass + norm),
                                              topk.bytes());
        }

        bool fits(const Context& context, std::size_t ordinary, cudaStream_t stream) const {
            return context.workspace_allocations_fit(
                {std::size_t(indexer), std::size_t(ranked) * sizeof(float), std::size_t(blocks),
                 std::size_t(rotated) * sizeof(float), std::size_t(partial) * sizeof(float),
                 std::size_t(stats) * sizeof(float), std::size_t(logmass) * sizeof(float),
                 std::size_t(norm) * sizeof(float), std::size_t(causal), topk.allocations[0], topk.allocations[1],
                 topk.allocations[2], topk.allocations[3]},
                ordinary, stream);
        }
    };

    AttentionSizes attention_sizes(int queries, int pools, int parts, bool flash_prefill, bool observe_mass,
                                   bool gpu_scores, bool eager_multi) const {
        const auto count = (budget + 6) / 4;
        const auto q = std::int64_t(queries);
        auto partial = q * heads * parts * padded;
        if (flash_prefill && padded == 256) {
            const auto bytes = qsa_codec::tq_prefill_attention_scratch(queries, heads, 4 * (pools + 1 + queries));
            partial = std::max(partial, std::int64_t((bytes + 3) / 4));
        }
        const auto indexer =
            gpu_scores ? qsa_codec::indexer_affine16_score_scratch(queries, index_heads, index_width) : 0;
        return {std::int64_t(indexer),
                gpu_scores ? q * pools : 0,
                q * count * std::int64_t(sizeof(qsa_codec::SelectedBlock)),
                q * heads * padded,
                partial,
                q * heads * parts * 2,
                observe_mass ? q * heads * count : 0,
                observe_mass ? q * heads : 0,
                eager_multi ? q * causal_row_bytes() : 0};
    }

    bool reusable_workspace_buffer(const DenseTensor& buffer, std::int64_t elements, ::tyloi::ScalarType type) const {
        return buffer.defined() && buffer.scalar_type() == type && buffer.device() == options.target_device() &&
               buffer.numel() >= elements;
    }

    struct AttentionPlan {
        int queries, pools, parts;
        AttentionSizes sizes;
    };

    AttentionPlan attention_plan(const AttentionWorkspace& current, int queries, int pools, int parts, bool pending,
                                 bool decode, bool gpu_scores, bool flash_prefill) const {
        const bool small = queries <= 8;
        const int p = small && (decode || pending) ? capacity : score_pool_capacity(pools, current.pools);
        const int reusable_queries =
            pending && small ? current.queries : int(std::min<std::int64_t>(current.queries, prefill_query_limit(p)));
        const int q = std::max(queries, reusable_queries);
        return {q, p, parts,
                attention_sizes(q, p, parts, flash_prefill, !ram || decode || pending, gpu_scores,
                                !pending && (!decode || queries > 1))};
    }

    std::vector<std::size_t> attention_allocations(const AttentionWorkspace& current, const AttentionPlan& plan,
                                                   bool pending = false) const {
        std::vector<std::size_t> result;
        const auto add = [&](const DenseTensor& buffer, std::int64_t elements, ::tyloi::ScalarType type) {
            if (elements && (pending || !reusable_workspace_buffer(buffer, elements, type)))
                result.push_back(std::size_t(elements) * (type == ::tyloi::kFloat32 ? sizeof(float) : 1));
        };
        const auto& s = plan.sizes;
        add(current.indexer, s.indexer, ::tyloi::kUInt8);
        add(current.ranked, s.ranked, ::tyloi::kFloat32);
        add(current.blocks, s.blocks, ::tyloi::kUInt8);
        add(current.causal, s.causal, ::tyloi::kUInt8);
        add(current.rotated, s.rotated, ::tyloi::kFloat32);
        add(current.partial, s.partial, ::tyloi::kFloat32);
        add(current.stats, s.stats, ::tyloi::kFloat32);
        add(current.logmass, s.logmass, ::tyloi::kFloat32);
        add(current.norm, s.norm, ::tyloi::kFloat32);
        return result;
    }

    std::size_t resident_growth(std::int64_t count) const {
        if (count <= 0 || count > maximum - tokens)
            throw std::invalid_argument("invalid QSA prefill growth window");
        const auto staged = count + tokens % 4;
        const auto complete = staged / 4;
        const auto kv_fields = std::int64_t(kv_heads) * width;
        const auto fields = (int(append_grows(append_k, staged)) + int(append_grows(append_v, staged))) * kv_fields +
                            (append_grows(append_index, staged) ? index_width : 0);
        const auto append = fields ? make_contiguous_view(nullptr, std::array<std::int64_t, 2>{staged, fields},
                                                          kFloat32, options.target_device())
                                         .nbytes()
                                   : 0;
        const auto canonical = 2 * complete * canonical_bytes;
        const auto archive_bytes = engine::prefill_budget_add(canonical, complete * index_archive_bytes());
        const auto archive_growth = !archive.defined() || archive.nbytes() < archive_bytes ? archive_bytes : 0;
        return engine::prefill_budget_add(append, engine::prefill_budget_add(canonical, archive_growth));
    }

    struct PrefillPlan {
        std::size_t ordinary;
        std::vector<std::size_t> allocations;

        std::size_t loanable() const {
            std::size_t bytes = 0;
            for (const auto allocation : allocations)
                bytes = engine::prefill_budget_add(bytes, allocation);
            return bytes;
        }

        bool fits(const Context& context, const AllocationHeadroom& headroom, cudaStream_t stream) const {
            // Resident growth can reuse only its own pool. Both pools share
            // the remaining physical allowance, charged here exactly once.
            const auto growth = ordinary - std::min(ordinary, headroom.resident_reusable);
            return growth <= headroom.free &&
                   context.workspace_allocations_fit(
                       allocations, engine::prefill_budget_add(headroom.free - growth, headroom.workspace_reusable),
                       stream);
        }
    };

    // Prices one entire append window using an internal tile of `count` rows.
    // Every future ordinary growth remains reserved while optional layer staging
    // persists. No loan interval is assumed to move between temporary phases.
    PrefillPlan prefill_plan(std::int64_t count, const QsaTqCache::PrefillInputs& inputs = {},
                             std::int64_t total = 0) const {
        if (!total)
            total = count;
        if (count <= 0 || count > total || total > maximum - tokens)
            throw std::invalid_argument("invalid QSA prefill plan window");
        const auto complete_total = (total + tokens % 4) / 4;
        PrefillPlan result{std::size_t(complete_total) * 2 * canonical_bytes, {}};
        auto& allocations = result.allocations;
        const auto add = [&](std::size_t bytes) {
            if (bytes)
                allocations.push_back(bytes);
        };
        const auto full = total / count, tail = total % count;
        std::int64_t maximum_complete = 0;
        std::int64_t capacity_k = append_k.defined() ? append_k.size(1) : 0;
        std::int64_t capacity_v = append_v.defined() ? append_v.size(1) : 0;
        std::int64_t capacity_index = append_index.defined() ? append_index.size(1) : 0;
        auto archive_capacity = archive.defined() ? std::size_t(archive.nbytes()) : 0;
        const auto growth = [&](std::int64_t offset, std::int64_t rows) {
            const auto staged = rows + (tokens + offset) % 4;
            const auto complete = staged / 4;
            maximum_complete = std::max(maximum_complete, complete);
            const auto grow = [&](std::int64_t& capacity, std::int64_t fields) {
                if (capacity >= staged)
                    return;
                result.ordinary =
                    engine::prefill_budget_add(result.ordinary, std::size_t(staged) * fields * sizeof(float));
                capacity = staged;
            };
            grow(capacity_k, std::int64_t(kv_heads) * width);
            grow(capacity_v, std::int64_t(kv_heads) * width);
            grow(capacity_index, index_width);
            const auto bytes = std::size_t(complete) * (2 * canonical_bytes + index_archive_bytes());
            if (bytes > archive_capacity) {
                result.ordinary = engine::prefill_budget_add(result.ordinary, bytes);
                archive_capacity = bytes;
            }
        };
        // A constant tile repeats its modulo-four append geometry after at
        // most four chunks. Charge all actual grow allocations, including the
        // old/new overlap of replacements; later iterations cannot grow again.
        for (std::int64_t chunk = 0; chunk < std::min<std::int64_t>(full, 4); ++chunk)
            growth(chunk * count, count);
        if (tail)
            growth(full * count, tail);
        for (const auto bytes : inputs.fixed)
            add(bytes);
        for (const auto bytes : inputs.per_row)
            add(engine::prefill_budget_mul(std::size_t(count), bytes));
        for (const auto bytes : inputs.preparation_fixed)
            add(bytes);
        for (const auto bytes : inputs.preparation_per_row)
            add(engine::prefill_budget_mul(std::size_t(count), bytes));
        if (ram_bits == 16)
            add(std::size_t(maximum_complete) * 2 * rows * 256 * sizeof(float));
        // Starts construction and full-position gather may carry several axes.
        add(std::size_t(maximum_complete) * sizeof(std::int64_t));
        add(std::size_t(maximum_complete) * sizeof(std::int64_t));
        add(std::size_t(maximum_complete) * sizeof(std::int64_t));
        add(std::size_t(maximum_complete) * inputs.pool_position_axes * sizeof(std::int64_t));
        // The direct-cache callback has no projection temporary contract;
        // include its output. The ops caller describes mean/norm/rotary too.
        add(std::size_t(maximum_complete) * index_width * sizeof(float));
        for (const auto bytes : inputs.pool_fixed)
            add(bytes);
        for (const auto bytes : inputs.pool_per_block)
            add(engine::prefill_budget_mul(std::size_t(maximum_complete), bytes));
        if (inputs.history_only)
            return result;
        const int pools = int((tokens + total) / 4);
        const auto selected = (budget + 6) / 4;
        const auto partitions = [&](int queries, bool fp16) {
            return attention_partitions(queries, heads, kv_heads, padded, selected, fp16, true,
                                        bool(ram && queries <= 8));
        };
        const auto decode_growth = [&](int queries, int retained_queries) {
            auto current = decode_attention;
            current.queries = std::max(current.queries, retained_queries);
            const auto plan =
                attention_plan(current, queries, pools, std::max(partitions(queries, false), partitions(queries, true)),
                               false, true, true, false);
            // Tail buffers live in ResidentAllocationScope. Sum separate grow
            // calls conservatively rather than reusing an initial loan hole.
            for (const auto bytes : attention_allocations(decode_attention, plan))
                result.ordinary = engine::prefill_budget_add(result.ordinary, bytes);
        };
        if (count <= 8) {
            decode_growth(int(count), 0);
            if (tail)
                decode_growth(int(tail), int(count));
            if (pools) {
                const auto topk =
                    mfq_qwen4_exp::live_topk_selected_blocks_workspace(int(count), pools, std::min(budget / 4, pools));
                allocations.insert(allocations.end(), topk.allocations.begin(), topk.allocations.end());
            }
            // Small eager calls return a separate selected-block tensor rather
            // than writing into the persistent attention arena.
            add(std::size_t(count) * selected * sizeof(qsa_codec::SelectedBlock));
            add(std::size_t(count) * sizeof(std::int64_t));
            add(std::size_t(count) * index_heads * index_width * sizeof(float));
            if ((tokens + count) / 4 == 0) {
                // Before the first complete block, causal selection constructs
                // its indices from token positions rather than indexer scores.
                const auto columns = std::size_t(budget) + 3;
                const auto elements = std::size_t(count) * columns;
                add(columns * sizeof(std::int64_t));
                add(elements);
                add(elements * sizeof(std::int64_t));
                add(elements * sizeof(std::int64_t));
                add(elements * sizeof(std::int32_t));
            }
        } else {
            const int score_pools = prefill_score_pools(pools);
            const auto first_pools = prefill_score_pools((tokens + count) / 4);
            const auto limit = prefill_query_limit(first_pools);
            const auto tiles = (count + limit - 1) / limit;
            const int queries = int((count + tiles - 1) / tiles);
            // Largest query tile and final pool capacity bound every internal
            // subchunk, including capacity retained from a previous geometry.
            const auto attention = attention_plan(prefill_attention, queries, score_pools,
                                                  std::max(partitions(queries, false), partitions(queries, true)),
                                                  false, false, true, queries > 8);
            const auto scratch = attention_allocations(prefill_attention, attention);
            allocations.insert(allocations.end(), scratch.begin(), scratch.end());
            if (tail && tail <= 8)
                decode_growth(int(tail), 0);
            if (host_indexer)
                add(std::size_t(pools) * (index_width + 2) * sizeof(std::int16_t));
            if (pools) {
                const auto topk =
                    mfq_qwen4_exp::live_topk_selected_blocks_workspace(queries, pools, std::min(budget / 4, pools));
                allocations.insert(allocations.end(), topk.allocations.begin(), topk.allocations.end());
            }
            add(std::size_t(queries) * sizeof(std::int64_t));
            add(std::size_t(queries) * index_heads * index_width * sizeof(float));
        }
        return result;
    }

    AttentionWorkspace& prepare_workspace(int queries, int pools, int parts, bool pending = false,
                                          bool gpu_scores = true, bool flash_prefill = false) {
        const bool small = queries <= 8;
        const bool decode = small && append_small;
        const bool observe_mass = !ram || decode || pending;
        // Captured GPU-only calls retain these addresses across eager prefill
        // and multi-row verification, which may resize the other arenas.
        auto& current = pending ? graph_workspace(queries) : decode ? decode_attention : prefill_attention;
        std::optional<GraphScratchKey> key;
        if (pending && queries == 1) {
            key = graph_scratch_key(parts);
            if (pending_attention_key == key)
                return current;
            const auto found = graph_scratch().find(*key);
            if (found != graph_scratch().end())
                if (auto workspace = found->second.lock()) {
                    current = *workspace;
                    shared_pending_attention = std::move(workspace);
                    pending_attention_key = key;
                    return current;
                }
        } else if (pending && current.queries >= queries && current.pools >= pools && current.parts == parts &&
                   current.ranked.defined() == gpu_scores)
            return current;
        AttentionWorkspace fresh;
        auto& a = key ? fresh : current;
        // Only decode buffers outlive the prefill workspace loan.
        ResidentAllocationScope resident(pending || decode);
        const auto plan = attention_plan(a, queries, pools, parts, pending, decode, gpu_scores, flash_prefill);
        const int p = plan.pools, q = plan.queries;
        const auto f = options.dtype(::tyloi::kFloat32);
        const auto bytes = options.dtype(::tyloi::kUInt8);
        const auto ensure = [&](DenseTensor& buffer, int64_t elements, const TensorOptions& storage) {
            if (!elements) {
                buffer = {};
                return;
            }
            if (!pending) {
                if (reusable_workspace_buffer(buffer, elements, storage.scalar_type()))
                    return;
                // Eager consumers are ordered on this stream. Free a smaller
                // allocation before growing it so both do not count at peak.
                buffer = {};
            }
            buffer = ::tyloi::cuda::empty({elements}, storage);
        };
        const auto& sizes = plan.sizes;
        try {
            ensure(a.indexer, sizes.indexer, bytes);
            ensure(a.ranked, sizes.ranked, f);
            ensure(a.blocks, sizes.blocks, bytes);
            ensure(a.causal, sizes.causal, bytes);
            ensure(a.rotated, sizes.rotated, f);
            ensure(a.partial, sizes.partial, f);
            ensure(a.stats, sizes.stats, f);
            if (observe_mass) {
                ensure(a.logmass, sizes.logmass, f);
                ensure(a.norm, sizes.norm, f);
            }
        } catch (...) {
            if (!pending)
                a = {};
            throw;
        }
        a.queries = q;
        a.pools = p;
        a.parts = parts;
        if (key) {
            // QSA layers on the same stream consume these temporaries in order.
            // Existing captures retain their tensor owners if the geometry changes.
            auto workspace = std::make_shared<const AttentionWorkspace>(std::move(fresh));
            auto& workspaces = graph_scratch();
            std::erase_if(workspaces, [](const auto& entry) { return entry.second.expired(); });
            workspaces[*key] = workspace;
            current = *workspace;
            shared_pending_attention = std::move(workspace);
            pending_attention_key = key;
        }
        return current;
    }
    void indexer_scores(const ::tyloi::DenseTensor& query, const ::tyloi::DenseTensor& positions,
                        ::tyloi::DenseTensor output, int queries, int pools, AttentionWorkspace& scratch,
                        bool batched_prefill = false, const IndexPointers* staged = nullptr) {
        const auto& index = staged ? *staged : device_index;
        // Small forward calls preserve decode numerics, including eager warmup.
        // Batched prefill retains its caller-owned integer query workspace.
        if (batched_prefill) {
            check(qsa_codec::indexer_affine16_scores(query.data_ptr<float>(), index.codes, index.scales, index.zero,
                                                     positions.data_ptr<int64_t>(), output.data_ptr<float>(), queries,
                                                     index_heads, index_width, pools, mfq_current_cuda_stream(),
                                                     scratch.indexer.defined() ? scratch.indexer.data_ptr() : nullptr,
                                                     scratch.indexer.defined() ? scratch.indexer.nbytes() : 0));
            return;
        }
        check(qsa_codec::indexer_affine16_rank(query.data_ptr<float>(), index.codes, index.scales, index.zero,
                                               positions.data_ptr<int64_t>(), output.data_ptr<float>(), queries,
                                               index_heads, index_width, pools, std::min(budget / 4, pools),
                                               mfq_current_cuda_stream()));
    }

    void select_host(const DenseTensor& query, const DenseTensor& positions, int queries, int pools,
                     const DenseTensor& selected) const {
        cpu::qsa_indexer_topk(query.data_ptr<float>(), positions.data_ptr<std::int64_t>(), queries, index_heads,
                              index_width, index_codes.data_ptr<std::int16_t>(), index_scales.data_ptr<std::uint16_t>(),
                              index_zero.data_ptr<std::int16_t>(), pools, budget, mfq_get_num_threads(),
                              selected.data_ptr<std::int32_t>());
    }

    DenseTensor select_host_eager(const DenseTensor& query, const DenseTensor& positions, int queries,
                                  int pools) const {
        auto host = options.device(kCPU);
        auto q = query.to(host.dtype(kFloat32));
        auto pos = positions.to(host.dtype(kInt64));
        auto selected = cuda::empty({1, queries, (budget + 6) / 4, 2}, host.dtype(kInt32));
        select_host(q, pos, queries, pools, selected);
        return selected.to(options.dtype(kInt32));
    }

    struct IndexerPublicationLayout {
        std::int64_t query_elements, selected_blocks;
        bool mapped;
    };
    IndexerPublicationLayout indexer_publication_layout(std::int64_t queries, bool allow_mapped) const {
        const auto elements = engine::prefill_budget_mul(
            std::size_t(queries), engine::prefill_budget_mul(std::size_t(index_heads), std::size_t(index_width)));
        if (elements > INT64_MAX)
            throw std::overflow_error("QSA CPU indexer query exceeds tensor limits");
        const auto* task = env_lookup("TYLOINFER_QSA_CPU_INDEXER_GRAPH_TASK");
        return {std::int64_t(elements), (std::int64_t(budget) + 6) / 4, task && *task ? task[0] == '1' : allow_mapped};
    }

    DenseTensor select_host_graph(const DenseTensor& query, const DenseTensor& positions, int queries,
                                  AttentionWorkspace& scratch) {
        auto* window = DecodeWindow::recording();
        if (!window)
            throw std::logic_error("CPU QSA indexer requires an active decode window");
        struct Publication {
            DenseTensor query, positions, selected, control;
            std::uint32_t* mapped = nullptr;
            float* mapped_query = nullptr;
            std::int64_t* mapped_positions = nullptr;
            qsa_codec::SelectedBlock* mapped_selected = nullptr;
            bool ready = false;
            std::uint32_t* flags() const { return control.data_ptr<std::uint32_t>(); }
            void reset() {
                flags()[0] = flags()[1] = 0;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                ready = false;
            }
            void publish() noexcept {
                ready = true;
                publish_mapped_flag(flags() + 1);
            }
            void cancel() noexcept {
                if (ready)
                    return;
                std::memset(selected.data_ptr(), 0xff, selected.nbytes());
                publish();
            }
        };
        const auto stream = mfq_current_cuda_stream();
        const auto buffers = window->workspace<Publication>(&scratch, [&] {
            auto result = std::make_shared<Publication>();
            const auto host = options.device(kCPU).pinned_memory(true);
            const auto layout = indexer_publication_layout(queries, window->allows_mapped_qsa_indexer());
            if (query.numel() != layout.query_elements)
                throw std::logic_error("QSA CPU indexer query geometry changed");
            result->query = cuda::empty({layout.query_elements}, host.dtype(kFloat32));
            result->positions = cuda::empty({queries}, host.dtype(kInt64));
            result->selected = cuda::empty({1, queries, layout.selected_blocks, 2}, host.dtype(kInt32));
            if (layout.mapped) {
                result->control = cuda::empty({2}, host.dtype(kInt32));
                const auto map = [](const DenseTensor& tensor) {
                    void* address = nullptr;
                    check(cudaHostGetDevicePointer(&address, tensor.data_ptr(), 0));
                    return address;
                };
                result->mapped = static_cast<std::uint32_t*>(map(result->control));
                result->mapped_query = static_cast<float*>(map(result->query));
                result->mapped_positions = static_cast<std::int64_t*>(map(result->positions));
                result->mapped_selected = static_cast<qsa_codec::SelectedBlock*>(map(result->selected));
            }
            return result;
        });
        cudaStreamCaptureStatus capture;
        check(cudaStreamIsCapturing(stream, &capture));
        const bool warm = capture == cudaStreamCaptureStatusNone;
        auto output = scratch.blocks.narrow(0, 0, buffers->selected.nbytes());
        const auto score = [this, buffers, queries] {
            select_host(buffers->query, buffers->positions, queries, capacity, buffers->selected);
        };
        if (buffers->mapped) {
            if (warm)
                buffers->reset();
            const auto serve = [score, buffers, stream] {
                try {
                    wait_route_publication(buffers->flags(), stream);
                } catch (const std::exception& error) {
                    throw std::runtime_error(std::string("CPU QSA Indexer: ") + error.what());
                }
                score();
                buffers->publish();
            };
            window->enroll(
                {buffers.get(), [buffers] { buffers->reset(); }, serve, {}, [buffers] { buffers->cancel(); }});
            check(qsa_codec::tq_publish_indexer_request(query.data_ptr<float>(), positions.data_ptr<std::int64_t>(),
                                                        query.numel(), queries, buffers->mapped_query,
                                                        buffers->mapped_positions, buffers->mapped, stream));
            if (warm)
                serve();
            wait_mapped_flag(buffers->mapped + 1, stream);
            check(cudaGetLastError());
            check(qsa_codec::tq_import_indexer_selection(
                buffers->mapped_selected, output.data_ptr<qsa_codec::SelectedBlock>(),
                int(output.nbytes() / sizeof(qsa_codec::SelectedBlock)), stream));
            if (env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH")) {
                static std::atomic<bool> reported = false;
                if (!reported.exchange(true))
                    std::fprintf(stderr,
                                 "native_qsa_cpu_indexer_graph_task actual_match=1 queries=%d heads=%d width=%d\n",
                                 queries, index_heads, index_width);
            }
        } else {
            check(cudaMemcpyAsync(buffers->query.data_ptr(), query.data_ptr(), query.nbytes(), cudaMemcpyDeviceToHost,
                                  stream));
            check(cudaMemcpyAsync(buffers->positions.data_ptr(), positions.data_ptr(), buffers->positions.nbytes(),
                                  cudaMemcpyDeviceToHost, stream));
            window->host_barrier(score);
            if (warm) {
                check(cudaStreamSynchronize(stream));
                score();
            }
            check(cudaMemcpyAsync(output.data_ptr(), buffers->selected.data_ptr(), output.nbytes(),
                                  cudaMemcpyHostToDevice, stream));
        }
        return output;
    }

    void retire_device_images() {
        for (auto it = uploads.begin(); it != uploads.end();) {
            const auto result = cudaEventQuery(it->done);
            if (result == cudaSuccess) {
                check(cudaEventDestroy(it->done));
                std::vector<std::uint8_t>().swap(it->image->host);
                std::vector<qsa_codec::TqBlockView>().swap(it->image->records);
                it = uploads.erase(it);
            } else {
                if (result != cudaErrorNotReady)
                    check(result);
                ++it;
            }
        }
        for (auto it = retired.begin(); it != retired.end();) {
            const auto result = cudaEventQuery(it->done);
            if (result == cudaSuccess) {
                check(cudaEventDestroy(it->done));
                it = retired.erase(it);
            } else {
                if (result != cudaErrorNotReady)
                    check(result);
                ++it;
            }
        }
    }
    void drain() {
        retire_device_images();
        if (ram) {
            ram->drain();
            return;
        }
        std::vector<qsa_codec::BlockReplacement> batch;
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            batch.swap(queued);
        }
        if (batch.empty())
            return;
        auto group = std::make_shared<ImageBatch>();
        std::vector<std::size_t> key_offsets, value_offsets;
        for (const auto& entry : batch) {
            key_offsets.push_back(group->host.size());
            group->host.insert(group->host.end(), entry.image->key.begin(), entry.image->key.end());
            value_offsets.push_back(group->host.size());
            group->host.insert(group->host.end(), entry.image->value.begin(), entry.image->value.end());
        }
        {
            ResidentAllocationScope resident;
            group->payload = upload(group->host.data(), group->host.size(), options);
        }
        group->records.resize(batch.size());
        std::vector<std::size_t> ids;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto& entry = batch[i];
            const auto id = entry.block;
            ids.push_back(id);
            auto& view = group->records[i];
            view = {group->payload.data_ptr<std::uint8_t>() + key_offsets[i],
                    group->payload.data_ptr<std::uint8_t>() + value_offsets[i],
                    qsa_codec::tq_precision_flags(entry.image->key_bits, entry.image->key_state_bits),
                    qsa_codec::tq_precision_flags(entry.image->value_bits, entry.image->value_state_bits)};
        }
        // The upload owner retains every host descriptor until its event.
        publish_images(group, ids);
    }
    void publish_pending(const ::tyloi::DenseTensor& k, const ::tyloi::DenseTensor& v, int64_t id) {
        pending_k = k;
        pending_v = v;
        pending_view = {k.data_ptr<std::uint8_t>(), v.data_ptr<std::uint8_t>(), 0, 0};
        auto* destination = views.data_ptr<qsa_codec::TqBlockView>() + id;
        if (views.is_pinned()) {
            // Publish from the ordered model stream even when the table
            // resides in mapped RAM and the prior attention is in flight.
            check(qsa_codec::tq_publish_contiguous_views(pending_view, destination, 1, 1, mfq_current_cuda_stream()));
        } else {
            check(cudaMemcpyAsync(destination, &pending_view, sizeof(pending_view), cudaMemcpyHostToDevice,
                                  mfq_current_cuda_stream()));
        }
    }
    bool graph_host_boundary = false, graph_ssd_task = false;
    ::tyloi::DenseTensor stage_pending(const ::tyloi::DenseTensor& selected, int queries, int count,
                                       const ::tyloi::DenseTensor& positions, int appended) {
        if (!ram)
            return views;
        // History rows are appended together, while a predictor can query only the tail.
        // RAM publication consumes appended rows; recall consumes selected query rows.
        if (graph_ssd_task)
            return ram->stage_graph_task(selected, queries, count, views, positions, appended);
        if (!graph_host_boundary)
            return ram->stage(selected, queries, count, views, positions, tokens, appended, false, queries == 1);
        auto* window = DecodeWindow::recording();
        if (!window)
            throw std::logic_error("SSD QSA graph requires its decode window host boundary");
        cudaStreamCaptureStatus capture;
        check(cudaStreamIsCapturing(mfq_current_cuda_stream(), &capture));
        const bool selection_in_graph = ram->collect_graph_selection(selected, queries, count);
        const auto stage = ram->prepared_stage_owner();
        // Only the selected RAM/SSD images need a host boundary. Append,
        // index scoring, selection and attention keep their captured GPU work.
        // Read the live epoch when replaying, rather than retaining the epoch
        // of the first capture in LRU updates.
        window->host_barrier([this, selected, queries, count, positions, appended, selection_in_graph, stage] {
            ram->stage(selected, queries, count, views, positions, tokens, appended, selection_in_graph, false, false,
                       stage);
        });
        if (capture == cudaStreamCaptureStatusNone) {
            check(cudaStreamSynchronize(mfq_current_cuda_stream()));
            ram->stage(selected, queries, count, views, positions, tokens, appended, selection_in_graph, false, false,
                       stage);
        }
        return ram->prepared_views();
    }
    ::tyloi::DenseTensor forward_pending_batch(const ::tyloi::DenseTensor& query, const ::tyloi::DenseTensor& key,
                                               const ::tyloi::DenseTensor& value, const ::tyloi::DenseTensor& iq,
                                               const ::tyloi::DenseTensor& raw, const ::tyloi::DenseTensor& positions,
                                               const ::tyloi::DenseTensor& gate, ::tyloi::DenseTensor output,
                                               const QsaTqCache::Pool& pool,
                                               const ::tyloi::DenseTensor& absolute_positions,
                                               const SelectionReady& ready,
                                               const ::tyloi::DenseTensor& quantized_output) {
        const int n = int(key.size(1));
        if (!pending_graph || !batch_prepared || n != graph_queries || !pool)
            throw std::logic_error("QSA batch graph was not prepared");
        const auto mark = [](const char* phase) {
            if (auto* window = DecodeWindow::recording())
                window->mark_current(phase);
        };
        mark("qsa_cache_batch_begin");
        const auto convert = [](const ::tyloi::DenseTensor& x) {
            auto y = (x.scalar_type() == ::tyloi::kFloat16 || x.scalar_type() == ::tyloi::kFloat32)
                         ? x
                         : x.to(::tyloi::kFloat32);
            return y.stride(y.dim() - 1) == 1 ? y : y.contiguous();
        };
        auto k = convert(key), v = convert(value), r = convert(raw);
        ::tyloi::DenseTensor q, g, index_query, query_positions;
        int rows = 0;
        if (output.defined()) {
            if (output.dim() != 3)
                throw std::invalid_argument("QSA graph output geometry mismatch");
            if (output.size(0) == 1 && output.size(2) == int64_t(heads) * width)
                rows = int(output.size(1));
            else if (output.size(1) == heads && output.size(2) == width)
                rows = int(output.size(0));
            if (rows != 1 && rows != n)
                throw std::invalid_argument("QSA graph output geometry mismatch");
            const auto select = [&](const ::tyloi::DenseTensor& x, int axis) {
                if (!x.defined() || x.dim() != 4 || (x.size(axis) != rows && x.size(axis) != n))
                    throw std::invalid_argument("QSA graph query geometry mismatch");
                return x.size(axis) == rows ? x : x.narrow(axis, n - rows, rows);
            };
            q = convert(select(query, 2));
            g = convert(select(gate, 1));
            index_query = select(iq, 1).to(::tyloi::kFloat32).contiguous();
            query_positions = positions.reshape({-1}).narrow(0, n - rows, rows);
        }
        auto& a = graph_workspace(n);
        auto& batch = batch_append.at(std::size_t(n - 2));
        const int staged = int(batch.key.size(1)), blocks = staged / 4;
        auto absolute = absolute_positions.defined() ? absolute_positions : positions;
        if (absolute.dim() == 1)
            absolute = absolute.reshape({1, n});
        if (absolute.size(-1) != n || (absolute.numel() != n && absolute.numel() != 3 * n))
            throw std::invalid_argument("QSA batch absolute position geometry mismatch");
        const auto absolute_shape = absolute.sizes();
        std::vector<int64_t> starts_shape(absolute_shape.begin(), absolute_shape.end());
        starts_shape.back() = blocks;
        auto starts = ::tyloi::cuda::empty(starts_shape, absolute.options());
        const qsa_codec::PendingPoolPositions pool_positions{
            absolute.data_ptr<int64_t>(), graph_positions->values.data_ptr<int64_t>(),
            starts.data_ptr<int64_t>(),   absolute.stride(0),
            absolute.stride(-1),          int(absolute.numel() / n)};
        check(qsa_codec::tq_stage_graph_batch(
            k.data_ptr(), v.data_ptr(), r.data_ptr(), k.scalar_type() == ::tyloi::kFloat16,
            v.scalar_type() == ::tyloi::kFloat16, r.scalar_type() == ::tyloi::kFloat16, seeded_tail(),
            positions.data_ptr<int64_t>(), batch.key.data_ptr<float>(), batch.value.data_ptr<float>(),
            batch.index.data_ptr<float>(), n, staged, kv_heads, width, index_width, k.stride(1), k.stride(2),
            v.stride(1), v.stride(2), r.stride(1), mfq_current_cuda_stream(), pool_positions));
        auto* packed_k = ram_bits == 16 ? nullptr : batch.packed.data_ptr<std::uint8_t>();
        auto* packed_v = packed_k ? packed_k + blocks * canonical_bytes : nullptr;
        check(qsa_codec::tq_prepare_graph_images(
            batch.key.data_ptr<float>(), batch.value.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(),
            positions.data_ptr<int64_t>(), n, kv_heads, width, padded, packed_k, packed_v,
            batch.fp16_key.data_ptr<std::uint16_t>(), batch.fp16_value.data_ptr<std::uint16_t>(),
            mfq_current_cuda_stream()));
        const auto* canonical_k =
            packed_k ? packed_k : reinterpret_cast<const std::uint8_t*>(batch.fp16_key.data_ptr());
        const auto* canonical_v =
            packed_v ? packed_v : reinterpret_cast<const std::uint8_t*>(batch.fp16_value.data_ptr());
        auto pooled = pool(batch.index, starts).to(::tyloi::kFloat32).contiguous();
        mark("qsa_cache_batch_pool_end");
        check(qsa_codec::indexer_affine16_append_batch(
            pooled.data_ptr<float>(), device_index.codes, device_index.scales, device_index.zero,
            positions.data_ptr<int64_t>(), blocks, index_width, capacity, mfq_current_cuda_stream()));
        qsa_codec::PendingBatchPublication publication{positions.data_ptr<int64_t>(),
                                                       canonical_k,
                                                       canonical_v,
                                                       batch.fp16_key.data_ptr<std::uint16_t>(),
                                                       batch.fp16_value.data_ptr<std::uint16_t>(),
                                                       batch.key.data_ptr<float>(),
                                                       batch.value.data_ptr<float>(),
                                                       batch.index.data_ptr<float>(),
                                                       device_index.codes,
                                                       device_index.scales,
                                                       device_index.zero,
                                                       graph_destination.data_ptr<qsa_codec::TqBlockView>(),
                                                       views.data_ptr<qsa_codec::TqBlockView>(),
                                                       graph_archive_mapped ? graph_archive_mapped
                                                                            : graph_archive.data_ptr<std::uint8_t>(),
                                                       committed_tail(),
                                                       n,
                                                       kv_heads,
                                                       width,
                                                       padded,
                                                       index_width,
                                                       int(canonical_bytes),
                                                       destination_slots(),
                                                       archive_pooled_index()};
        check(qsa_codec::tq_publish_graph_batch(publication, mfq_current_cuda_stream()));
        if (!graph_archive_mapped)
            check(cudaMemcpyAsync(graph_archive_host.data_ptr(), graph_archive.data_ptr(), graph_archive.numel(),
                                  cudaMemcpyDeviceToHost, mfq_current_cuda_stream()));
        mark("qsa_cache_batch_publish_end");
        qsa_codec::PendingBatchCausalViews causal{};
        causal.append_position = positions.data_ptr<int64_t>();
        causal.raw_keys = batch.key.data_ptr<float>();
        causal.raw_values = batch.value.data_ptr<float>();
        causal.previous_rotated_keys = seed_rotated_k.data_ptr<float>();
        causal.previous_rotated_values = seed_rotated_v.data_ptr<float>();
        causal.committed_rotated_keys = rotated_tail_k.data_ptr<float>();
        causal.committed_rotated_values = rotated_tail_v.data_ptr<float>();
        causal.key_signs = ks.data_ptr<float>();
        causal.value_signs = vs.data_ptr<float>();
        causal.tokens = n;
        causal.heads = kv_heads;
        causal.width = width;
        causal.padded_width = padded;
        if (!output.defined()) {
            check(qsa_codec::tq_batch_causal_views(causal, mfq_current_cuda_stream()));
            return {};
        }
        const int count = (budget + 6) / 4;
        auto selected = [&] {
            if (host_indexer)
                return select_host_graph(index_query, query_positions, rows, a);
            auto ranked = a.ranked.narrow(0, 0, int64_t(rows) * capacity).reshape({1, rows, capacity});
            indexer_scores(index_query, query_positions, ranked, rows, capacity, a);
            mark("qsa_cache_batch_scores_end");
            return mfq_qwen4_exp::live_topk_selected_blocks(ranked, query_positions, 4, std::min(budget / 4, capacity),
                                                            budget);
        }();
        mark("qsa_cache_batch_topk_end");
        if (ready)
            ready({&selected, &query_positions, &q, &g, &output});
        cudaStreamCaptureStatus status;
        check(cudaStreamIsCapturing(mfq_current_cuda_stream(), &status));
        const bool observe = status != cudaStreamCaptureStatusNone;
        const auto operands = stage_pending(selected, rows, count, positions, n);
        mark("qsa_cache_batch_stage_end");
        causal.query_positions = query_positions.data_ptr<int64_t>();
        causal.source_views = operands.data_ptr<qsa_codec::TqBlockView>();
        causal.selected = selected.data_ptr<qsa_codec::SelectedBlock>();
        causal.keys = batch.causal_key.data_ptr<std::uint16_t>();
        causal.values = batch.causal_value.data_ptr<std::uint16_t>();
        causal.views = batch.causal_views.data_ptr<qsa_codec::TqBlockView>();
        causal.queries = rows;
        causal.selected_blocks = count;
        causal.source_snapshots = bool(ram);
        causal.query = {q.data_ptr(), a.rotated.data_ptr<float>(), heads, q.stride(1),
                        q.scalar_type() == ::tyloi::kFloat16};
        causal.query_stride = q.stride(2);
        check(qsa_codec::tq_batch_causal_views(causal, mfq_current_cuda_stream()));
        mark("qsa_cache_batch_views_end");
        // RAM eviction uses selection hits; attention mass is consumed only by
        // the GPU precision policy. Skip its reductions and logarithms here.
        check(qsa_codec::tq_sparse_attention(
            q.data_ptr(), ks.data_ptr<float>(), vs.data_ptr<float>(), relative.data_ptr<std::uint16_t>(),
            batch.causal_views.data_ptr<qsa_codec::TqBlockView>(), selected.data_ptr<qsa_codec::SelectedBlock>(),
            query_positions.data_ptr<int64_t>(), output.data_ptr(), a.rotated.data_ptr<float>(),
            a.partial.data_ptr<float>(), a.stats.data_ptr<float>(),
            (ram || fixed_precision) ? nullptr : a.block_mass_data(),
            (ram || fixed_precision) ? nullptr : a.log_normalizer_data(),
            observe && (ram || !fixed_precision) ? hits.data_ptr<float>() : nullptr,
            observe && !ram && !fixed_precision ? mass.data_ptr<float>() : nullptr, rows, heads, kv_heads, width,
            padded, count, a.parts, q.stride(2), q.stride(1), mfq_current_cuda_stream(), true, g.data_ptr(),
            g.scalar_type() == ::tyloi::kFloat16, output.scalar_type() == ::tyloi::kFloat16, g.stride(1), g.stride(2),
            q.scalar_type() == ::tyloi::kFloat16, true, true,
            quantized_output.defined() ? quantized_output.data_ptr() : nullptr));
        mark("qsa_cache_batch_attention_end");
        return output;
    }
    ::tyloi::DenseTensor
    forward_pending_graph(const ::tyloi::DenseTensor& query, const ::tyloi::DenseTensor& key,
                          const ::tyloi::DenseTensor& value, const ::tyloi::DenseTensor& iq,
                          const ::tyloi::DenseTensor& raw, const ::tyloi::DenseTensor& positions,
                          const ::tyloi::DenseTensor& gate, ::tyloi::DenseTensor output, const QsaTqCache::Pool& pool,
                          const ::tyloi::DenseTensor& absolute_positions, const QsaTqCache::CompletePool& complete_pool,
                          const ::tyloi::DenseTensor& quantized_output, const SelectionReady& ready) {
        if (quantized_output.defined() &&
            (!output.defined() || width % 32 || quantized_output.scalar_type() != ::tyloi::kUInt8 ||
             !quantized_output.is_contiguous() || quantized_output.device() != key.device() ||
             quantized_output.numel() < std::max(output.numel(), int64_t(heads) * width) / 32 * 36))
            throw std::invalid_argument("QSA prepared Q8 output geometry mismatch");
        if (key.size(1) > 1)
            return forward_pending_batch(query, key, value, iq, raw, positions, gate, std::move(output), pool,
                                         absolute_positions, ready, quantized_output);
        if (!pending_graph || key.size(1) != 1)
            throw std::logic_error("QSA device graph was not prepared");
        const auto mark = [](const char* phase) {
            if (auto* window = DecodeWindow::recording())
                window->mark_current(phase);
        };
        mark("qsa_cache_begin");
        const auto convert = [](const ::tyloi::DenseTensor& x) {
            auto y = (x.scalar_type() == ::tyloi::kFloat16 || x.scalar_type() == ::tyloi::kFloat32)
                         ? x
                         : x.to(::tyloi::kFloat32);
            return y.stride(y.dim() - 1) == 1 ? y : y.contiguous();
        };
        auto k = convert(key), v = convert(value), r = convert(raw);
        auto& a = pending_attention;
        ::tyloi::DenseTensor q, g;
        qsa_codec::PendingQuery prepared_query{};
        // The consumer writes the result only after reading every rotated
        // query. A full-width FP32 destination stays private to this lane
        // while the producer is already appending the next lane.
        const bool local_rotation = ready && output.defined() && width == padded &&
                                    output.scalar_type() == ::tyloi::kFloat32 && output.is_contiguous();
        const bool rotate_on_append = !ready || local_rotation;
        if (output.defined()) {
            if (output.dim() != 3 || output.numel() != int64_t(heads) * width || !query.defined() || query.dim() != 4 ||
                query.size(2) != 1 || !gate.defined() || gate.dim() != 4 || gate.size(1) != 1 || !iq.defined() ||
                iq.dim() != 4 || iq.size(1) != 1)
                throw std::invalid_argument("QSA graph query geometry mismatch");
            q = convert(query);
            g = convert(gate);
            prepared_query = {q.data_ptr(), local_rotation ? output.data_ptr<float>() : a.rotated.data_ptr<float>(),
                              heads, q.stride(1), q.scalar_type() == ::tyloi::kFloat16};
        }
        check(qsa_codec::tq_append_pending(
            k.data_ptr(), v.data_ptr(), r.data_ptr(), k.scalar_type() == ::tyloi::kFloat16,
            v.scalar_type() == ::tyloi::kFloat16, r.scalar_type() == ::tyloi::kFloat16, positions.data_ptr<int64_t>(),
            tail_storage_k.data_ptr<float>(), tail_storage_v.data_ptr<float>(), tail_storage_index.data_ptr<float>(),
            rotated_tail_k.data_ptr<float>(), rotated_tail_v.data_ptr<float>(), ks.data_ptr<float>(),
            vs.data_ptr<float>(), pending_k.data_ptr<std::uint16_t>(), pending_v.data_ptr<std::uint16_t>(),
            views.data_ptr<qsa_codec::TqBlockView>(), kv_heads, width, padded, index_width, k.stride(2), v.stride(2),
            mfq_current_cuda_stream(), pending_modes_k.data_ptr<float>(), pending_modes_v.data_ptr<float>(),
            output.defined() && rotate_on_append ? &prepared_query : nullptr,
            {graph_destination.data_ptr<qsa_codec::TqBlockView>(),
             graph_archive_mapped ? graph_archive_mapped : graph_archive.data_ptr<std::uint8_t>(),
             destination_slots()}));
        // Capture a single program. The live position gates completed blocks.
        {
            if (!pool)
                throw std::logic_error("complete QSA graph requires indexer pooling");
            auto starts = absolute_positions.defined() ? absolute_positions : positions;
            if (starts.dim() == 1)
                starts = starts.reshape({1, 1});
            auto pooled = complete_pool ? complete_pool(tail_storage_index, starts, positions, graph_positions->values)
                                        : Tensor{};
            if (pooled.defined()) {
                if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
                    static std::atomic<bool> reported{false};
                    if (!reported.exchange(true))
                        std::fprintf(stderr,
                                     "native_qsa_indexer_pool_complete actual_match=1 position_offset_in_kernel=1\n");
                }
            } else {
                starts = starts - 3;
                starts = ::tyloi::cuda::where(graph_positions->values.narrow(0, 3, 1) > 0, graph_first(starts), starts);
                pooled = pool(tail_storage_index, starts);
            }
            pooled = pooled.to(::tyloi::kFloat32).contiguous();
            if (archive_pooled_index()) {
                auto* archive = graph_archive_mapped ? graph_archive_mapped : graph_archive.data_ptr<std::uint8_t>();
                check(qsa_codec::indexer_affine16_append_archive(
                    pooled.data_ptr<float>(), device_index.codes, device_index.scales, device_index.zero,
                    positions.data_ptr<int64_t>(), index_width,
                    reinterpret_cast<std::uint16_t*>(archive + 2 * canonical_bytes + 8 * index_width),
                    mfq_current_cuda_stream()));
            } else
                check(qsa_codec::indexer_affine16_append(
                    pooled.data_ptr<float>(), device_index.codes, device_index.scales, device_index.zero,
                    positions.data_ptr<int64_t>(), index_width, mfq_current_cuda_stream(), true));
            if (!graph_archive_mapped)
                check(cudaMemcpyAsync(graph_archive_host.data_ptr(), graph_archive.data_ptr(), graph_archive.numel(),
                                      cudaMemcpyDeviceToHost, mfq_current_cuda_stream()));
        }
        if (!output.defined())
            return {};
        const int columns = budget + 3, count = (columns + 3) / 4, parts = a.parts;
        mark("qsa_cache_append_end");
        const auto index_query = iq.to(::tyloi::kFloat32).contiguous();
        auto blocks = [&] {
            if (host_indexer)
                return select_host_graph(index_query, positions, 1, a);
            auto ranked = a.ranked.narrow(0, 0, capacity).reshape({1, 1, capacity});
            indexer_scores(index_query, positions, ranked, 1, capacity, a);
            mark("qsa_cache_scores_end");
            return mfq_qwen4_exp::live_topk_selected_blocks(ranked, positions, 4, std::min(budget / 4, capacity),
                                                            budget);
        }();
        mark("qsa_cache_select_end");
        if (ready)
            ready({&blocks, &positions, &q, &g, &output});
        // Graph preparation runs this body repeatedly without committing a
        // token. Only the recorded replay may update its hit/attention history.
        cudaStreamCaptureStatus capture_status;
        check(cudaStreamIsCapturing(mfq_current_cuda_stream(), &capture_status));
        const bool observe = capture_status != cudaStreamCaptureStatusNone;
        const auto operands = stage_pending(blocks, 1, count, positions, 1);
        if (ram)
            mark("qsa_cache_ram_staging_end");
        check(qsa_codec::tq_sparse_attention(
            q.data_ptr(), ks.data_ptr<float>(), vs.data_ptr<float>(), relative.data_ptr<std::uint16_t>(),
            operands.data_ptr<qsa_codec::TqBlockView>(), blocks.data_ptr<qsa_codec::SelectedBlock>(),
            positions.data_ptr<int64_t>(), output.data_ptr(), prepared_query.output, a.partial.data_ptr<float>(),
            a.stats.data_ptr<float>(), (ram || fixed_precision) ? nullptr : a.block_mass_data(),
            (ram || fixed_precision) ? nullptr : a.log_normalizer_data(),
            observe && (ram || !fixed_precision) ? hits.data_ptr<float>() : nullptr,
            observe && !ram && !fixed_precision ? mass.data_ptr<float>() : nullptr, 1, heads, kv_heads, width, padded,
            count, parts, q.stride(2), q.stride(1), mfq_current_cuda_stream(), bool(ram), g.data_ptr(),
            g.scalar_type() == ::tyloi::kFloat16, output.scalar_type() == ::tyloi::kFloat16, g.stride(1), g.stride(2),
            q.scalar_type() == ::tyloi::kFloat16, true, rotate_on_append,
            quantized_output.defined() ? quantized_output.data_ptr() : nullptr));
        mark("qsa_cache_attention_end");
        return output;
    }
    bool append_graph_canonical(int count) {
        if (!ram || (ram_bits != 16 && ram_bits != 8))
            return false;
        // Verification accepts at most eight rows and can complete two blocks.
        // The joined window keeps the mapped archive valid until the next replay.
        std::array<qsa_codec::RamKvImage, 2> images;
        if (count < 1 || std::size_t(count) > images.size())
            throw std::logic_error("QSA graph archive block count exceeds capacity");
        const auto stride = 2 * canonical_bytes + index_archive_bytes();
        const auto* bytes = graph_archive_host.data_ptr<std::uint8_t>();
        for (int i = 0; i < count; ++i) {
            auto& image = images[std::size_t(i)];
            image.key = bytes + std::size_t(i) * stride;
            image.value = image.key + canonical_bytes;
            image.key_bytes = image.value_bytes = canonical_bytes;
            image.key_bits = image.value_bits = ram_bits == 16 ? 0 : qsa_codec::affine8_tag;
        }
        ram->append_canonical_views(std::span(images).first(std::size_t(count)), std::uint64_t(tokens / 4) * 4);
        return true;
    }
    void append_graph_image() {
        finish_history();
        const auto id = std::size_t(tokens / 4);
        // DecodeWindow has completed the entire model, including this pinned
        // archive copy. No layer boundary or additional GPU wait is required.
        if (!ram) {
            ensure_owner_slots(id + 1);
            owners[id] = std::move(graph_image);
        }
        const auto* bytes = graph_archive_host.data_ptr<std::uint8_t>();
        if (append_graph_canonical(1)) {
            graph_image.reset();
        } else {
            qsa_codec::MicroblockImage image;
            image.key.assign(bytes, bytes + canonical_bytes);
            image.value.assign(bytes + canonical_bytes, bytes + 2 * canonical_bytes);
            if (ram_bits == 16)
                image.key_bits = image.value_bits = 0;
            if (ram) {
                ram->append({std::move(image)}, std::uint64_t(id) * 4, true);
                graph_image.reset();
            } else {
                ResidentAppendScope publication(*this, id, 1);
                cache->append(std::move(image), std::uint64_t(id) * 4);
            }
        }
        const auto* raw = bytes + 2 * canonical_bytes;
        save_index(std::vector<std::uint8_t>(raw, raw + index_archive_bytes()));
    }
    void append_graph_batch() {
        finish_history();
        const auto first = std::size_t(tokens / 4), record_bytes = 2 * canonical_bytes + index_archive_bytes();
        const auto* archived = graph_archive_host.data_ptr<std::uint8_t>();
        if (append_graph_canonical(graph_blocks)) {
            for (int i = 0; i < graph_blocks; ++i) {
                const auto* raw = archived + std::size_t(i) * record_bytes + 2 * canonical_bytes;
                save_index(std::vector<std::uint8_t>(raw, raw + index_archive_bytes()));
            }
            graph_image.reset();
            return;
        }
        std::vector<qsa_codec::MicroblockImage> images;
        images.reserve(graph_blocks);
        for (int i = 0; i < graph_blocks; ++i) {
            const auto* source = archived + i * record_bytes;
            qsa_codec::MicroblockImage image;
            image.key.assign(source, source + canonical_bytes);
            image.value.assign(source + canonical_bytes, source + 2 * canonical_bytes);
            if (ram_bits == 16)
                image.key_bits = image.value_bits = 0;
            images.push_back(std::move(image));
            const auto* raw = source + 2 * canonical_bytes;
            save_index(std::vector<std::uint8_t>(raw, raw + index_archive_bytes()));
            if (!ram) {
                ensure_owner_slots(first + i + 1);
                owners[first + i] = graph_image;
            }
        }
        if (ram)
            ram->append(std::move(images), std::uint64_t(first) * 4, true);
        else {
            ResidentAppendScope publication(*this, first, images.size());
            cache->append_batch(std::move(images), std::uint64_t(first) * 4);
        }
        graph_image.reset();
    }
    void finish_history(bool wait = true) {
        auto& h = history_transfer;
        if (!h.pending)
            return;
        const auto ready = wait ? cudaEventSynchronize(h.done) : cudaEventQuery(h.done);
        if (!wait && ready == cudaErrorNotReady)
            return;
        check(ready);
        const auto* source = h.host.data_ptr<float>();
        std::vector<double> hits(source, source + h.pools);
        if (ram)
            ram->observe(hits, h.tokens);
        else
            cache->update(h.tokens, h.budget, std::move(hits),
                          std::vector<double>(source + h.pools, source + 2 * h.pools));
        h.pending = false;
    }
    void clear_observations() {
        if (ram || !fixed_precision)
            hits.zero_();
        if (!ram && !fixed_precision)
            mass.zero_();
    }
    bool update_history(int64_t start, bool prefill = false) {
        if ((byte_budget || ram) && tokens / interval != start / interval) {
            finish_history();
            auto& h = history_transfer;
            const int pools = int(tokens / 4);
            // RAM eviction consumes selection hits; only GPU precision policy
            // consumes attention mass. Keep the device observation unchanged.
            const auto elements = int64_t(pools) * (ram ? 1 : 2);
            if (!h.host.defined() || h.host.numel() < elements) {
                if (prefill && ram)
                    ram->reserve_prefill_pinning(std::size_t(elements) * sizeof(float));
                h.host = ::tyloi::cuda::empty(
                    {elements}, options.device(::tyloi::kCPU).dtype(::tyloi::kFloat32).pinned_memory(true));
            }
            if (!h.done)
                check(cudaEventCreateWithFlags(&h.done, cudaEventDisableTiming));
            auto* destination = h.host.data_ptr<float>();
            const auto bytes = std::size_t(pools) * sizeof(float);
            const auto stream = mfq_current_cuda_stream();
            check(cudaMemcpyAsync(destination, hits.data_ptr(), bytes, cudaMemcpyDeviceToHost, stream));
            if (!ram)
                check(cudaMemcpyAsync(destination + pools, mass.data_ptr(), bytes, cudaMemcpyDeviceToHost, stream));
            check(cudaEventRecord(h.done, stream));
            h.tokens = tokens;
            h.budget = byte_budget;
            h.pools = pools;
            h.pending = true;
            clear_observations();
            if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH");
                trace && trace[0] == '1') {
                static std::atomic<bool> printed{false};
                if (!printed.exchange(true))
                    std::fprintf(stderr,
                                 "native_qsa_history_transfer actual_match=1 pinned_async=1 deferred_update=1\n");
            }
            return true;
        }
        return false;
    }
    ::tyloi::DenseTensor forward(const ::tyloi::DenseTensor& query, const ::tyloi::DenseTensor& keys,
                                 const ::tyloi::DenseTensor& values, const ::tyloi::DenseTensor& iq,
                                 const ::tyloi::DenseTensor& raw, const ::tyloi::DenseTensor& positions,
                                 const QsaTqCache::Pool& pool, bool history_only, const ::tyloi::DenseTensor& gate,
                                 ::tyloi::DenseTensor output, bool fp16_math,
                                 const ::tyloi::DenseTensor& full_positions) {
        cancel_batch_warmup();
        finish_history();
        rollback_start = -1;
        const auto t = keys.size(1), start = tokens;
        struct PrefillScratchLifetime {
            AttentionWorkspace& workspace;
            bool release;
            ~PrefillScratchLifetime() {
                if (release)
                    workspace = {};
            }
        } prefill_scratch{prefill_attention, t > 8};
        pending_graph = false;
        append_small = t <= 8;
        const bool prefill = !append_small && !DecodeWindow::recording();
        // RAM pressure uses selection hits. Attention mass is consumed only by
        // the device cache's precision policy.
        auto* prefill_hits = (ram || !fixed_precision) ? hits.data_ptr<float>() : nullptr;
        auto* prefill_mass = (!ram && !fixed_precision) ? mass.data_ptr<float>() : nullptr;
        if (keys.size(0) != 1 || t <= 0 || t > maximum - tokens || keys.size(2) != kv_heads || keys.size(3) != width ||
            values.sizes() != keys.sizes() || raw.size(0) != 1 || raw.size(1) != t || raw.size(2) != index_width)
            throw std::invalid_argument("adaptive QSA input geometry mismatch");
        const auto supported = [](const ::tyloi::DenseTensor& x) {
            return x.scalar_type() == ::tyloi::kFloat16 || x.scalar_type() == ::tyloi::kFloat32;
        };
        auto input_k = supported(keys) ? keys : keys.to(::tyloi::kFloat32);
        if (input_k.stride(3) != 1)
            input_k = input_k.contiguous();
        auto input_v = supported(values) ? values : values.to(::tyloi::kFloat32);
        if (input_v.stride(3) != 1)
            input_v = input_v.contiguous();
        auto input_r = supported(raw) ? raw : raw.to(::tyloi::kFloat32);
        if (input_r.stride(2) != 1)
            input_r = input_r.contiguous();
        const int prior = int(tokens % 4), staged = int(t) + prior;
        if (append_capacity < staged) {
            ResidentAllocationScope resident;
            const auto f32 = options.dtype(::tyloi::kFloat32);
            // Each replacement still covers the old capacity. Publish the
            // larger extent only when every input buffer can hold it.
            if (append_grows(append_k, staged))
                append_k = ::tyloi::cuda::empty({1, staged, kv_heads, width}, f32);
            if (append_grows(append_v, staged))
                append_v = ::tyloi::cuda::empty({1, staged, kv_heads, width}, f32);
            if (append_grows(append_index, staged))
                append_index = ::tyloi::cuda::empty({1, staged, index_width}, f32);
            append_capacity = staged;
        }
        auto k = append_k.narrow(1, 0, staged), v = append_v.narrow(1, 0, staged),
             r = append_index.narrow(1, 0, staged);
        check(qsa_codec::tq_stage_append(
            input_k.data_ptr(), input_v.data_ptr(), input_r.data_ptr(), input_k.scalar_type() == ::tyloi::kFloat16,
            input_v.scalar_type() == ::tyloi::kFloat16, input_r.scalar_type() == ::tyloi::kFloat16,
            prior ? tail_k.data_ptr<float>() : nullptr, prior ? tail_v.data_ptr<float>() : nullptr,
            prior ? tail_index.data_ptr<float>() : nullptr, k.data_ptr<float>(), v.data_ptr<float>(),
            r.data_ptr<float>(), int(t), prior, kv_heads, width, index_width, input_k.stride(1), input_k.stride(2),
            input_v.stride(1), input_v.stride(2), input_r.stride(1), mfq_current_cuda_stream()));
        const auto base = tokens / 4, complete = k.size(1) / 4, remainder = k.size(1) % 4;
        ::tyloi::DenseTensor cpu_archive;
        std::unique_ptr<ArchiveLease> archive_lease;
        if (complete) {
            const auto span = complete * 4;
            auto group = std::make_shared<ImageBatch>();
            {
                ResidentAllocationScope resident;
                group->payload =
                    ::tyloi::cuda::empty({int64_t(2 * complete * canonical_bytes)}, options.dtype(::tyloi::kUInt8));
            }
            auto* canonical_k = group->payload.data_ptr<std::uint8_t>();
            auto* canonical_v = canonical_k + complete * canonical_bytes;
            if (ram_bits == 16) {
                auto modes = ::tyloi::cuda::empty({2 * complete * rows * 256}, options.dtype(::tyloi::kFloat32));
                check(qsa_codec::tq_prepare_modes(
                    k.data_ptr(), v.data_ptr(), false, ks.data_ptr<float>(), vs.data_ptr<float>(),
                    modes.data_ptr<float>(), modes.data_ptr<float>() + complete * rows * 256,
                    reinterpret_cast<std::uint16_t*>(canonical_k), reinterpret_cast<std::uint16_t*>(canonical_v),
                    int(span), kv_heads, width, padded, mfq_current_cuda_stream()));
            } else
                check(qsa_codec::tq_prepare_affine8(k.data_ptr(), v.data_ptr(), false, ks.data_ptr<float>(),
                                                    vs.data_ptr<float>(), canonical_k, canonical_v, int(span), kv_heads,
                                                    width, padded, mfq_current_cuda_stream()));
            const auto archive_bytes = 2 * complete * canonical_bytes + complete * index_archive_bytes();
            if (!archive.defined() || archive.numel() < archive_bytes) {
                ResidentAllocationScope resident;
                archive = ::tyloi::cuda::empty({int64_t(archive_bytes)}, options.dtype(::tyloi::kUInt8));
            }
            check(qsa_codec::tq_pack_archive(canonical_k, canonical_v, r.data_ptr<float>(),
                                             archive.data_ptr<std::uint8_t>(), int(complete), int(canonical_bytes),
                                             index_width, mfq_current_cuda_stream()));
            auto starts = ::tyloi::cuda::arange(complete, positions.options().dtype(::tyloi::kInt64)) * 4 + base * 4;
            auto active = positions.dim() == 1 ? positions.unsqueeze(0) : positions;
            auto block_positions = full_positions.defined() ? full_positions.index_select(-1, starts)
                                                            : starts + (active.narrow(-1, 0, 1) - start);
            auto pooled = pool(r.narrow(1, 0, span), block_positions).to(::tyloi::kFloat32).contiguous();
            check(qsa_codec::indexer_affine16_encode(pooled.data_ptr<float>(), device_index.codes + base * index_width,
                                                     device_index.scales + base, device_index.zero + base,
                                                     int(complete), index_width, mfq_current_cuda_stream()));
            if (archive_pooled_index())
                check(qsa_codec::tq_archive_indexer(
                    device_index.codes, device_index.scales, device_index.zero, archive.data_ptr<std::uint8_t>(),
                    2 * complete * canonical_bytes + 8 * complete * index_width, int(complete), index_width, base,
                    nullptr, mfq_current_cuda_stream()));
            {
                archive_lease = lease_archive();
                auto& arena = *archive_lease->arena;
                QsaPrefillArchive::Admit admit;
                if (prefill && ram)
                    admit = [this](std::size_t bytes) { ram->reserve_prefill_pinning(bytes); };
                cpu_archive = arena.host.acquire(archive_bytes, options, archive_lease->lock, admit);
                arena.ready.record(mfq_current_cuda_stream());
                check(cudaStreamWaitEvent(arena.stream.stream(), arena.ready.get(), 0));
                archive_lease->submitted = true;
                check(cudaMemcpyAsync(cpu_archive.data_ptr(), archive.data_ptr(), archive_bytes, cudaMemcpyDeviceToHost,
                                      arena.stream.stream()));
                arena.done.record(arena.stream.stream());
                mfq_cuda_record_stream(archive, arena.stream);
                if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH");
                    trace && trace[0] == '1') {
                    static std::atomic<unsigned> printed{0};
                    const unsigned category = t <= 8 ? 1u : 2u;
                    if (!(printed.fetch_or(category) & category))
                        std::fprintf(stderr,
                                     "native_qsa_archive_overlap actual_match=1 queries=%lld bytes=%lld "
                                     "shared_pinned_arena=1 side_stream=1 device_descriptors=1\n",
                                     static_cast<long long>(t), static_cast<long long>(archive_bytes));
                }
            }
            // Fixed-size canonical planes need no host descriptor upload.
            // Publishing on the model stream lets the pinned archive copy run
            // while selection and attention consume these same GPU images.
            const unsigned tag = ram_bits == 16 ? 0 : 254;
            check(qsa_codec::tq_publish_contiguous_views(
                {canonical_k, canonical_v, tag, tag}, views.data_ptr<qsa_codec::TqBlockView>() + base,
                int(canonical_bytes), int(complete), mfq_current_cuda_stream()));
            std::vector<std::size_t> ids;
            ids.reserve(complete);
            for (int64_t i = 0; i < complete; ++i)
                ids.push_back(std::size_t(base + i));
            retain_images(group, ids);
        }
        bool archive_committed = false;
        const auto commit_archive = [&] {
            if (archive_committed)
                return;
            archive_committed = true;
            if (archive_lease) {
                archive_lease->wait();
                // The CPU image retains its own backing while RAM append can
                // acquire additional locked pages and call the common budget.
                archive_lease->lock.unlock();
            }
            // Bound transient images when SSD storage does not retain them.
            // GPU attention and its compute chunk are independent of this batch.
            const auto batch_blocks = ssd_cache ? std::max<std::size_t>(1, (8ULL << 20) / (2 * canonical_bytes))
                                                : std::max<std::size_t>(1, std::size_t(complete));
            std::vector<qsa_codec::MicroblockImage> images;
            std::vector<qsa_codec::RamKvImage> borrowed;
            const bool borrow_archive = ram && (ram_bits == 16 || ram_bits == 8) && prefill;
            const auto batch_capacity = std::min<std::size_t>(std::size_t(complete), batch_blocks);
            if (borrow_archive)
                borrowed.reserve(batch_capacity);
            else
                images.reserve(batch_capacity);
            for (int64_t i = 0; i < complete; ++i) {
                const auto* a = cpu_archive.data_ptr<std::uint8_t>() + i * canonical_bytes;
                const auto* b = cpu_archive.data_ptr<std::uint8_t>() + (complete + i) * canonical_bytes;
                if (borrow_archive) {
                    qsa_codec::RamKvImage image;
                    image.key = a;
                    image.value = b;
                    image.key_bytes = image.value_bytes = canonical_bytes;
                    image.key_bits = image.value_bits = ram_bits == 16 ? 0 : qsa_codec::affine8_tag;
                    borrowed.push_back(std::move(image));
                } else {
                    qsa_codec::MicroblockImage image;
                    image.key.assign(a, a + canonical_bytes);
                    image.value.assign(b, b + canonical_bytes);
                    if (ram_bits == 16)
                        image.key_bits = image.value_bits = 0;
                    images.push_back(std::move(image));
                }
                const auto* index =
                    cpu_archive.data_ptr<std::uint8_t>() + 2 * complete * canonical_bytes + i * 4 * index_width * 2;
                // Allocate the complete image once. Appending pooled codes to
                // a raw-index vector previously grew every microblock's capacity.
                std::vector<std::uint8_t> bytes(index_archive_bytes());
                std::memcpy(bytes.data(), index, 8 * index_width);
                if (archive_pooled_index()) {
                    const auto* codes = cpu_archive.data_ptr<std::uint8_t>() + 2 * complete * canonical_bytes +
                                        8 * complete * index_width + i * (index_width + 2) * 2;
                    std::memcpy(bytes.data() + 8 * index_width, codes, (index_width + 2) * 2);
                }
                save_index(std::move(bytes));
                const auto n = borrow_archive ? borrowed.size() : images.size();
                if (n == batch_blocks || i + 1 == complete) {
                    const auto first = std::size_t(base + i + 1) - n;
                    if (ram) {
                        // Archive DMA has completed and cpu_archive remains
                        // alive through the synchronous slab copy. Avoid one
                        // pageable K/V allocation and copy per microblock.
                        if (borrow_archive)
                            ram->append_canonical_views(borrowed, std::uint64_t(first) * 4);
                        else
                            ram->append(std::move(images), std::uint64_t(first) * 4, t <= 8);
                        std::vector<std::shared_ptr<ImageBatch>> previous;
                        for (std::size_t id = first; id < first + n; ++id)
                            if (owners[id])
                                previous.push_back(std::move(owners[id]));
                        retire(std::move(previous));
                    } else {
                        ResidentAppendScope publication(*this, first, images.size());
                        cache->append_batch(std::move(images), std::uint64_t(first) * 4);
                    }
                    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH");
                        trace && trace[0] == '1') {
                        static std::atomic<bool> printed{false};
                        if (!printed.exchange(true))
                            std::fprintf(
                                stderr,
                                "native_qsa_cpu_archive_batch actual_match=1 blocks=%lld ssd=%d prepublished_range=1\n",
                                static_cast<long long>(complete), int(ssd_cache));
                    }
                    images.clear();
                    borrowed.clear();
                    if (!borrow_archive && i + 1 < complete)
                        images.reserve(std::min<std::size_t>(std::size_t(complete - i - 1), batch_blocks));
                }
            }
            cpu_archive = {};
        };
        tokens += t;
        drain();
        // A rejected suffix must not contribute rounding error to the
        // retained prefix. The aligned FP32 append is still available here.
        if (t > 1) {
            rollback_start = start;
            rollback_end = tokens;
            rollback_graph_rows = 0;
        }
        check(qsa_codec::tq_commit_tail(k.data_ptr<float>(), v.data_ptr<float>(), r.data_ptr<float>(),
                                        tail_storage_k.data_ptr<float>(), tail_storage_v.data_ptr<float>(),
                                        tail_storage_index.data_ptr<float>(), staged, int(remainder), kv_heads, width,
                                        index_width, mfq_current_cuda_stream()));
        tail_k = remainder ? tail_storage_k.narrow(1, 0, remainder) : ::tyloi::DenseTensor{};
        tail_v = remainder ? tail_storage_v.narrow(1, 0, remainder) : ::tyloi::DenseTensor{};
        tail_index = remainder ? tail_storage_index.narrow(1, 0, remainder) : ::tyloi::DenseTensor{};
        if (remainder) {
            check(qsa_codec::tq_prepare_modes(tail_k.data_ptr(), tail_v.data_ptr(), false, ks.data_ptr<float>(),
                                              vs.data_ptr<float>(), pending_modes_k.data_ptr<float>(),
                                              pending_modes_v.data_ptr<float>(), pending_k.data_ptr<std::uint16_t>(),
                                              pending_v.data_ptr<std::uint16_t>(), int(remainder), kv_heads, width,
                                              padded, mfq_current_cuda_stream(), rotated_tail_k.data_ptr<float>(),
                                              rotated_tail_v.data_ptr<float>()));
            publish_pending(pending_k, pending_v, tokens / 4);
        }
        if (history_only) {
            commit_archive();
            drain();
            return {};
        }
        // Bound indexer scores independently of the projection/FFN chunk.
        // A long target context must not multiply every layer's score arena
        // by the complete 8K compute tile. Query tiles preserve causal positions.
        auto query_limit = prefill_query_limit(prefill_score_pools(tokens / 4));
        // Until the first forward is complete, every canonical KV image is
        // already on the GPU. Do not publish RAM replacements between score
        // tiles: their query offsets are not evidence of pre-existing history.
        // A fixed TQ4 archive is encoded from the Affine8 transfer image.
        // All completed blocks must use the chosen precision, irrespective
        // of whether they were appended in this tile or a previous one.
        const bool fixed_tq4 = ram && ram_bits == 4 && fixed_precision;
        const bool fresh_prefill = ram && t > 8 && start == 0 && !fixed_tq4;
        if (fixed_tq4 && append_small && complete) {
            commit_archive();
            drain();
        }
        std::optional<QsaRamPrefillStage> layer_stage;
        ::tyloi::DenseTensor decoded_operands, requested_blocks;
        bool decode_staging_attempted = false;
        const auto prefill_queries = t;
        const int pools = int(tokens / 4), columns = budget + 3, count = (columns + 3) / 4;
        const auto block_count = (tokens + 3) / 4;
        const auto* staging_option = env_lookup("TYLOINFER_QSA_PREFILL_STAGING");
        bool use_staging = prefill_queries > 8 && heads / kv_heads >= 4 &&
                           (fp16_math || query.scalar_type() == ::tyloi::kFloat16) &&
                           (!staging_option || staging_option[0] != '0') &&
                           block_count + prefill_queries <= INT_MAX / 4 && block_count < prefill_queries * count / 2;
        if (use_staging)
            check(qsa_codec::tq_prefill_staging_available(heads, kv_heads, padded, &use_staging));
        const auto* fa_setting = env_lookup("TYLOINFER_QSA_PREFILL_FA");
        // Match decode's MMA reduction on fixed-precision dense prefixes and
        // in FP16 mode. Keep the sparse flash path for quantized long contexts.
        const bool match_decode = fixed_precision && (ram_bits == 16 || tokens <= budget);
        const bool use_flash_prefill =
            use_staging && padded == 256 && (fa_setting ? fa_setting[0] != '0' : !match_decode);
        const auto context = default_context(device);
        const auto stream = mfq_current_cuda_stream();
        auto* profiler = append_small ? nullptr : internal::active_profiler();
        auto profile = [profiler](const char* name) -> std::optional<CudaProfiler::Range> {
            if (profiler && profiler->enabled)
                return std::optional<CudaProfiler::Range>(std::in_place, *profiler, name);
            return {};
        };
        DenseTensor index_stage;
        IndexPointers staged_index;
        bool host_scores = host_indexer && append_small;
        if (host_indexer && !append_small && pools) {
            // Scores reread the same live keys across query tiles. Copy the
            // original affine representation once, after encoding on this stream.
            const int64_t codes = int64_t(pools) * index_width;
            const int64_t elements = codes + 2LL * pools;
            const auto bytes = std::size_t(elements) * sizeof(std::int16_t);
            if (context->workspace_allocations_fit({bytes}, context->available_memory(), stream)) {
                try {
                    index_stage = ::tyloi::cuda::empty({elements}, options.dtype(::tyloi::kInt16));
                } catch (const ResourceExhausted&) {
                    (void)cudaGetLastError();
                }
            }
            if (index_stage.defined()) {
                auto* values = index_stage.data_ptr<std::int16_t>();
                const auto scale_bytes = std::size_t(pools) * sizeof(std::int16_t);
                check(cudaMemcpyAsync(values, index_codes.data_ptr(), std::size_t(codes) * sizeof(std::int16_t),
                                      cudaMemcpyHostToDevice, stream));
                check(cudaMemcpyAsync(values + codes, index_scales.data_ptr(), scale_bytes, cudaMemcpyHostToDevice,
                                      stream));
                check(cudaMemcpyAsync(values + codes + pools, index_zero.data_ptr(), scale_bytes,
                                      cudaMemcpyHostToDevice, stream));
                staged_index = {values, reinterpret_cast<std::uint16_t*>(values + codes), values + codes + pools};
            } else {
                host_scores = true;
                query_limit = 8;
            }
        }
        const auto partitions = [&](int queries, bool half) {
            return attention_partitions(queries, heads, kv_heads, padded, count, half, fp16_math,
                                        bool(ram && queries <= 8));
        };
        if (!append_small) {
            // Score tiles can shrink without changing the model's prefill chunk.
            const auto headroom = [&] {
                const auto room = context->allocation_headroom();
                return engine::prefill_budget_add(room.free, room.workspace_reusable);
            };
            auto ordinary = headroom();
            const auto planned_pools = prefill_score_pools(pools);
            for (;;) {
                const auto tiles = (t + query_limit - 1) / query_limit;
                const int queries = int((t + tiles - 1) / tiles);
                const auto parts = partitions(queries, query.scalar_type() == ::tyloi::kFloat16);
                const auto plan = attention_plan(prefill_attention, queries, planned_pools, parts, false, false,
                                                 !host_scores, use_flash_prefill && queries > 8);
                auto allocations = attention_allocations(prefill_attention, plan);
                if (!host_scores && pools) {
                    const auto topk =
                        mfq_qwen4_exp::live_topk_selected_blocks_workspace(queries, pools, std::min(budget / 4, pools));
                    allocations.insert(allocations.end(), topk.allocations.begin(), topk.allocations.end());
                }
                const auto fits = [&] { return context->workspace_allocations_fit(allocations, ordinary, stream); };
                if (!fits() && prefill_layer_stage) {
                    prefill_layer_stage.reset();
                    prefill_layer_recall = true;
                    context->reclaim_idle_memory();
                    ordinary = headroom();
                    continue;
                }
                if (queries > 1 && !fits()) {
                    query_limit = std::max<int64_t>(1, queries / 2);
                    continue;
                }
                try {
                    prepare_workspace(queries, pools, parts, false, !host_scores, use_flash_prefill && queries > 8);
                    break;
                } catch (const ResourceExhausted&) {
                    prefill_attention = {};
                    if (index_stage.defined()) {
                        index_stage = {};
                        staged_index = {};
                        host_scores = true;
                        query_limit = 8;
                    } else {
                        if (queries <= 1)
                            throw;
                        query_limit = std::max<int64_t>(1, queries / 2);
                    }
                    (void)cudaGetLastError();
                    context->reclaim_idle_memory();
                    ordinary = headroom();
                }
            }
            if (host_indexer && index_stage.defined()) {
                if (const auto* trace = env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
                    static std::atomic<bool> reported{false};
                    if (!reported.exchange(true))
                        std::fprintf(stderr, "native_qsa_prefill_indexer_stage actual_match=1 pools=%d bytes=%zu\n",
                                     pools, index_stage.nbytes());
                }
            }
        }
        const auto select_blocks = [&](const DenseTensor& iq, const DenseTensor& absolute, int t,
                                       AttentionWorkspace& scratch, const DenseTensor& destination = DenseTensor{}) {
            DenseTensor blocks;
            if (pools) {
                const auto index_query = iq.to(::tyloi::kFloat32).contiguous();
                if (host_scores) {
                    auto timing = profile("prefill.qsa.host_indexer");
                    blocks = select_host_eager(index_query, absolute, t, pools);
                    if (destination.defined()) {
                        destination.reshape({1, t, count, 2}).copy_(blocks);
                        blocks = destination;
                    }
                    if (timing)
                        timing->finish();
                } else {
                    auto ranked = scratch.ranked.narrow(0, 0, int64_t(t) * pools).reshape({1, t, pools});
                    auto score = profile("prefill.qsa.score");
                    indexer_scores(index_query, absolute, ranked, int(t), pools, scratch, !append_small,
                                   index_stage.defined() ? &staged_index : nullptr);
                    if (score)
                        score->finish();
                    auto topk = profile("prefill.qsa.topk");
                    blocks = mfq_qwen4_exp::live_topk_selected_blocks(ranked, absolute, 4, std::min(budget / 4, pools),
                                                                      budget,
                                                                      destination.defined() ? destination
                                                                      : append_small        ? DenseTensor{}
                                                                                            : scratch.blocks);
                    if (topk)
                        topk->finish();
                }
            } else {
                auto ids =
                    ::tyloi::cuda::arange(columns, absolute.options()).reshape({1, 1, columns}).expand({1, t, columns});
                auto selected =
                    ::tyloi::cuda::where(ids <= absolute.reshape({1, t, 1}), ids, ::tyloi::cuda::full_like(ids, -1))
                        .to(::tyloi::kInt32)
                        .contiguous();
                blocks = destination.defined()
                             ? destination
                             : scratch.blocks.narrow(0, 0, int64_t(t) * count * sizeof(qsa_codec::SelectedBlock));
                check(qsa_codec::tq_group_selected(selected.data_ptr<int32_t>(),
                                                   blocks.data_ptr<qsa_codec::SelectedBlock>(), int(t), columns,
                                                   mfq_current_cuda_stream()));
            }
            return blocks;
        };
        const auto tile_count = t > 8 ? (t + query_limit - 1) / query_limit : 1;
        const auto first_rows = (t + tile_count - 1) / tile_count;
        const auto half = query.scalar_type() == ::tyloi::kFloat16;
        const bool ram_prefill = ram && !append_small && !fresh_prefill;
        std::optional<QsaRamPrefillStage> union_stage;
        DenseTensor retained_selection;
        bool layer_attempted = false, union_attempted = false;
        constexpr int recall_rows = 8;
        const auto plan_union = [&](const DenseTensor& first_selection) {
            // Keep exact per-query selections and gather the union across
            // score tiles. The score arena can be returned before staging KV.
            const auto complete_blocks = int(tokens / 4);
            const auto recall_passes = (t + recall_rows - 1) / recall_rows;
            const auto selection_bytes = std::size_t(t) * count * sizeof(qsa_codec::SelectedBlock);
            const auto bitmap_words = (std::int64_t(complete_blocks) + 31) / 32;
            const auto windows_per_tile = (first_rows + recall_rows - 1) / recall_rows;
            const auto windows = tile_count * windows_per_tile;
            const auto word_bytes = std::size_t(bitmap_words) * sizeof(std::uint32_t);
            if (recall_passes > 1 && complete_blocks && t <= INT_MAX / count &&
                context->workspace_allocations_fit(
                    {selection_bytes, std::size_t(windows) * word_bytes, 2 * word_bytes},
                    engine::prefill_budget_add(context->available_memory(), context->reusable_workspace_bytes()),
                    stream)) {
                auto timing = profile("prefill.qsa.union");
                try {
                    retained_selection = ::tyloi::cuda::empty({t, count, 2}, options.dtype(::tyloi::kInt32));
                    auto bitmaps = ::tyloi::cuda::zeros({windows, bitmap_words}, options.dtype(::tyloi::kInt32));
                    int64_t begin = 0;
                    for (int64_t tile = 0; tile < tile_count; ++tile) {
                        const auto n = (t - begin + tile_count - tile - 1) / (tile_count - tile);
                        auto selected = retained_selection.narrow(0, begin, n);
                        if (begin == 0) {
                            check(cudaMemcpyAsync(selected.data_ptr(), first_selection.data_ptr(), selected.nbytes(),
                                                  cudaMemcpyDeviceToDevice, stream));
                        } else {
                            auto absolute =
                                ::tyloi::cuda::arange(start + begin, start + begin + n, options.dtype(::tyloi::kInt64));
                            auto& score_space =
                                prepare_workspace(int(n), pools, partitions(int(n), half), false, !host_scores, false);
                            select_blocks(iq.narrow(1, begin, n), absolute, int(n), score_space, selected);
                        }
                        check(qsa_codec::tq_mark_prefill_blocks(
                            selected.data_ptr<qsa_codec::SelectedBlock>(), int(n), count, recall_rows, complete_blocks,
                            bitmaps.data_ptr<std::uint32_t>() + tile * windows_per_tile * bitmap_words, stream));
                        begin += n;
                    }
                    auto bitmap = ::tyloi::cuda::empty({2, bitmap_words}, options.dtype(::tyloi::kInt32));
                    check(qsa_codec::tq_reduce_prefill_blocks(bitmaps.data_ptr<std::uint32_t>(), int(bitmap_words),
                                                              int(windows), bitmap.data_ptr<std::uint32_t>(), stream));
                    auto host = bitmap.to(options.device(::tyloi::kCPU).dtype(::tyloi::kInt32));
                    bitmaps = {};
                    bitmap = {};
                    std::vector<std::int32_t> selected;
                    const auto* words = host.data_ptr<std::uint32_t>();
                    std::size_t batched = 0;
                    for (int64_t word = 0; word < bitmap_words; ++word) {
                        batched += words[bitmap_words + word];
                        for (auto bits = words[word]; bits; bits &= bits - 1)
                            selected.push_back(std::int32_t(word * 32 + std::countr_zero(bits)));
                    }
                    prefill_attention = {};
                    if (!selected.empty() && selected.size() < batched) {
                        // Reserve the actual attention workspace before pricing
                        // live KV bytes, including mixed precision and the tail.
                        const auto split = std::max(partitions(int(first_rows), half),
                                                    partitions(int(std::max<int64_t>(1, first_rows - 1)), half));
                        prepare_workspace(int(first_rows), pools, split, false, false, false);
                        union_stage = ram->stage_prefill(complete_blocks, 0, nullptr, 0, selected);
                    }
                    if (const auto* trace = env_lookup("TYLOINFER_TRACE_QSA_TQ"); trace && trace[0] == '1')
                        std::fprintf(
                            stderr,
                            "native_qsa_prefill_union_plan queries=%lld blocks=%zu recall_blocks=%zu staged=%d\n",
                            static_cast<long long>(t), selected.size(), batched, int(bool(union_stage)));
                } catch (const ResourceExhausted&) {
                    retained_selection = {};
                    prefill_attention = {};
                    (void)cudaGetLastError();
                    context->reclaim_idle_memory();
                }
                if (timing)
                    timing->finish();
            }
        };
        // The H4 transform mixes four token positions before rounding. Masking
        // the scores alone cannot hide a later token in the same block.
        // Build only the current block per query, reusing the graph codec.
        const auto causal_tile = [&](const AttentionWorkspace& scratch, const DenseTensor& selected,
                                     const DenseTensor& positions, const DenseTensor& source, bool snapshots,
                                     int rows) {
            qsa_codec::PendingBatchCausalViews b{};
            b.staged_begin = base * 4;
            b.raw_keys = k.data_ptr<float>();
            b.raw_values = v.data_ptr<float>();
            b.key_signs = ks.data_ptr<float>();
            b.value_signs = vs.data_ptr<float>();
            b.tokens = staged;
            b.heads = kv_heads;
            b.width = width;
            b.padded_width = padded;
            b.queries = rows;
            b.selected_blocks = count;
            b.source_views = source.data_ptr<qsa_codec::TqBlockView>();
            b.source_snapshots = snapshots;
            b.selected = selected.data_ptr<qsa_codec::SelectedBlock>();
            b.query_positions = positions.data_ptr<int64_t>();
            if (prefill_queries == 1)
                return b;
            auto* arena = scratch.causal.data_ptr<std::uint8_t>();
            const auto stride = kv_heads * 4LL * padded;
            if (decoded_operands.defined()) {
                // Staged MMA and flash attention share decoded token rows.
                b.prefix_base = int(block_count);
                b.keys = decoded_operands.data_ptr<std::uint16_t>() + block_count * stride;
                b.values = b.keys + decoded_operands.numel() / 2;
                b.staged_positions = reinterpret_cast<int64_t*>(arena);
                b.staged_selected = reinterpret_cast<qsa_codec::SelectedBlock*>(b.staged_positions + rows);
            } else {
                b.keys = reinterpret_cast<std::uint16_t*>(arena);
                b.values = b.keys + rows * stride;
                b.views = reinterpret_cast<qsa_codec::TqBlockView*>(b.values + rows * stride);
            }
            check(qsa_codec::tq_batch_causal_views(b, mfq_current_cuda_stream()));
            return b;
        };
        const auto attend = [&](const ::tyloi::DenseTensor& query, const ::tyloi::DenseTensor& iq,
                                const ::tyloi::DenseTensor& gate, ::tyloi::DenseTensor output, int64_t start,
                                DenseTensor blocks = {}) {
            const auto t = query.size(2);
            auto q = supported(query) ? query : query.to(::tyloi::kFloat32);
            if (q.stride(3) != 1)
                q = q.contiguous();
            auto absolute = ::tyloi::cuda::arange(start, start + t, options.dtype(::tyloi::kInt64));
            const int parts = partitions(int(t), q.scalar_type() == ::tyloi::kFloat16);
            auto& scratch =
                prepare_workspace(int(t), pools, parts, false, !retained_selection.defined() && !host_scores,
                                  !union_stage && use_flash_prefill && t > 8);
            if (!blocks.defined())
                blocks = select_blocks(iq, absolute, int(t), scratch);
            if (!output.defined())
                output = ::tyloi::cuda::empty({t, heads, width}, options.dtype(::tyloi::kFloat32));
            if (!supported(output) || !output.is_contiguous() || output.numel() != t * heads * width)
                throw std::invalid_argument("adaptive QSA output must be contiguous FP16 or FP32");
            auto g = gate.defined() && !supported(gate) ? gate.to(::tyloi::kFloat32) : gate;
            if (g.defined() &&
                (g.dim() != 4 || g.size(0) != 1 || g.size(1) != t || g.size(2) != heads || g.size(3) != width))
                throw std::invalid_argument("adaptive QSA gate geometry mismatch");
            if (g.defined() && g.stride(3) != 1)
                g = g.contiguous();
            if (ram_prefill) {
                auto archive_time = profile("prefill.qsa.archive");
                commit_archive();
                drain();
                if (archive_time)
                    archive_time->finish();
                if (!layer_attempted && !prefill_layer_recall) {
                    layer_attempted = true;
                    const auto blocks = std::size_t(tokens / 4);
                    const auto reserve = std::size_t(prefill_layer_end / 4);
                    const auto peak_pools = prefill_score_pools(std::max(tokens, prefill_layer_end) / 4);
                    const auto peak_queries = int(std::min(prefill_queries, prefill_query_limit(peak_pools)));
                    auto peak_plan = attention_plan(scratch, peak_queries, peak_pools, partitions(peak_queries, half),
                                                    false, false, !host_scores, use_flash_prefill && peak_queries > 8);
                    auto& peak = peak_plan.sizes;
                    if (!host_scores)
                        peak.topk = mfq_qwen4_exp::live_topk_selected_blocks_workspace(
                            peak_queries, peak_pools, std::min(budget / 4, peak_pools));
                    std::size_t required = peak.topk.bytes();
                    for (const auto bytes : attention_allocations(scratch, peak_plan))
                        required = engine::prefill_budget_add(required, bytes);
                    const auto remaining = std::max<int64_t>(0, prefill_layer_end - tokens);
                    if (remaining) {
                        const auto next = prefill_plan(std::min(prefill_queries, remaining), {}, remaining);
                        required = engine::prefill_budget_add(required, next.ordinary);
                    }
                    // Pay for staging across all remaining rows in the layer.
                    // The next score tile and cache growth still need room.
                    const auto remaining_queries = std::max(prefill_queries, prefill_layer_end - start);
                    if (peak.topk.known && (prefill_layer_stage || tokens / 4 <= remaining_queries * int64_t(count))) {
                        auto timing = profile("prefill.qsa.layer_stage");
                        try {
                            if (prefill_layer_stage) {
                                layer_stage = ram->stage_prefill(blocks, reserve, &*prefill_layer_stage, required);
                                if (!layer_stage)
                                    prefill_layer_stage.reset();
                            } else {
                                layer_stage = ram->stage_prefill(blocks, reserve, nullptr, required);
                            }
                            if (layer_stage && reserve > blocks &&
                                std::size_t(layer_stage->views.size(0)) > std::min(blocks + 1, std::size_t(capacity)))
                                prefill_layer_stage = layer_stage;
                        } catch (const ResourceExhausted&) {
                            prefill_layer_stage.reset();
                            (void)cudaGetLastError();
                        }
                        if (timing)
                            timing->finish();
                    }
                    if (prefill_layer_end && !prefill_layer_stage) {
                        // Avoid retrying the same whole-layer admission on every tile.
                        prefill_layer_recall = true;
                    }
                }
                if (!layer_stage && !union_attempted) {
                    union_attempted = true;
                    plan_union(blocks);
                    if (retained_selection.defined())
                        blocks = retained_selection.narrow(0, 0, t);
                }
            }
            if (ram_prefill && !layer_stage && !union_stage) {
                auto timing = profile("prefill.qsa.selected_attention");
                const auto grouped = blocks.reshape({t, -1});
                // Selected blocks outlive the score workspace. Recall needs
                // only its attention workspace before it can publish KV.
                prefill_attention = {};
                struct RecallStage {
                    QsaRamCache& cache;
                    ~RecallStage() { cache.release_prefill_stage(); }
                } recall_stage{*ram};
                const auto split_for = [&](int n) {
                    return attention_partitions(n, heads, kv_heads, padded, count, q.scalar_type() == ::tyloi::kFloat16,
                                                fp16_math, true);
                };
                const int wanted = int(std::min<int64_t>(recall_rows, t));
                int rows = wanted;
                for (;;) {
                    const int tail = int(t % rows);
                    const int splits = tail ? std::max(split_for(rows), split_for(tail)) : split_for(rows);
                    try {
                        ram->prepare_prefill_stage(rows);
                        prepare_workspace(rows, pools, splits, false, false);
                        break;
                    } catch (const ResourceExhausted&) {
                        if (rows == 1)
                            throw;
                        ram->release_prefill_stage();
                        prefill_attention = {};
                        (void)cudaGetLastError();
                        context->reclaim_idle_memory();
                        rows /= 2;
                    }
                }
                if (rows < wanted) {
                    if (const auto* trace = env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1')
                        std::fprintf(stderr, "native_qsa_prefill_stage_budget requested=%d actual=%d\n", wanted, rows);
                }
                const auto& tile = prefill_attention;
                for (int64_t begin = 0; begin < t; begin += rows) {
                    const int n = int(std::min<int64_t>(rows, t - begin));
                    auto selected = grouped.narrow(0, begin, n);
                    const int split = split_for(n);
                    auto operands = ram->stage(selected, n, count, views, {}, tokens - remainder, int(remainder), false,
                                               false, true);
                    auto tile_query = q.narrow(2, begin, n), tile_positions = absolute.narrow(0, begin, n);
                    auto tile_output = output.reshape({t, heads, width}).narrow(0, begin, n);
                    auto tile_gate = g.defined() ? g.narrow(1, begin, n) : ::tyloi::DenseTensor{};
                    const auto causal = causal_tile(tile, selected, tile_positions, operands, true, n);
                    check(qsa_codec::tq_sparse_attention_staged(
                        nullptr, nullptr, tile_query.data_ptr(), ks.data_ptr<float>(), vs.data_ptr<float>(),
                        relative.data_ptr<std::uint16_t>(), causal.views, selected.data_ptr<qsa_codec::SelectedBlock>(),
                        tile_positions.data_ptr<int64_t>(), tile_output.data_ptr(), tile.rotated.data_ptr<float>(),
                        tile.partial.data_ptr<float>(), tile.stats.data_ptr<float>(), tile.block_mass_data(),
                        tile.log_normalizer_data(), prefill_hits, prefill_mass, n, heads, kv_heads, width, padded,
                        count, split, tile_query.stride(2), tile_query.stride(1), mfq_current_cuda_stream(), true,
                        tile_gate.defined() ? tile_gate.data_ptr() : nullptr,
                        tile_gate.defined() && tile_gate.scalar_type() == ::tyloi::kFloat16,
                        tile_output.scalar_type() == ::tyloi::kFloat16, tile_gate.defined() ? tile_gate.stride(1) : 0,
                        tile_gate.defined() ? tile_gate.stride(2) : 0, tile_query.scalar_type() == ::tyloi::kFloat16,
                        fp16_math));
                }
                if (timing)
                    timing->finish();
                return output;
            }
            auto timing = profile("prefill.qsa.attention");
            // Decode the layer once and reuse it across every score tile.
            // Long histories must not lose tensor-core attention solely
            // because they exceed a fixed small temporary allocation.
            const auto staged_elements = 2 * (block_count + t) * kv_heads * 4LL * padded;
            if (use_staging && !union_stage && !decode_staging_attempted) {
                decode_staging_attempted = true;
                const auto context = default_context(mfq_current_cuda_device());
                const auto limit = option("TYLOINFER_QSA_PREFILL_STAGING_BYTES", SIZE_MAX);
                const auto bytes = std::size_t(staged_elements) * sizeof(std::uint16_t);
                const auto rows = std::size_t(block_count);
                const std::vector<std::size_t> allocations{bytes, rows * sizeof(std::uint32_t),
                                                           rows * 4 * sizeof(std::uint32_t),
                                                           rows * sizeof(qsa_codec::SelectedBlock)};
                if (bytes <= limit && context->workspace_allocations_fit(allocations, context->available_memory(),
                                                                         mfq_current_cuda_stream())) {
                    decoded_operands = ::tyloi::cuda::empty({staged_elements}, options.dtype(::tyloi::kFloat16));
                    requested_blocks = ::tyloi::cuda::empty({block_count}, options.dtype(::tyloi::kInt32));
                    auto ids = ::tyloi::cuda::arange(block_count * 4, options.dtype(::tyloi::kInt32));
                    auto selected = ::tyloi::cuda::empty({int64_t(block_count * sizeof(qsa_codec::SelectedBlock))},
                                                         options.dtype(::tyloi::kUInt8));
                    check(qsa_codec::tq_group_selected(ids.data_ptr<int32_t>(),
                                                       selected.data_ptr<qsa_codec::SelectedBlock>(), 1,
                                                       int(block_count * 4), mfq_current_cuda_stream()));
                    const auto& source_views = layer_stage ? layer_stage->views : views;
                    check(qsa_codec::tq_stage_attention_blocks(
                        source_views.data_ptr<qsa_codec::TqBlockView>(), relative.data_ptr<std::uint16_t>(),
                        decoded_operands.data_ptr<std::uint16_t>(),
                        decoded_operands.data_ptr<std::uint16_t>() + staged_elements / 2, int(block_count), kv_heads,
                        padded, mfq_current_cuda_stream(), selected.data_ptr<qsa_codec::SelectedBlock>(), 1,
                        int(block_count), requested_blocks.data_ptr<std::uint32_t>()));
                    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH");
                        trace && trace[0] == '1')
                        std::fprintf(stderr,
                                     "native_qsa_prefill_staging actual_match=1 queries=%lld blocks=%lld bytes=%zu "
                                     "shared_score_tiles=1\n",
                                     (long long)prefill_queries, (long long)block_count, bytes);
                }
            }
            const bool streamed_ram = ram && append_small && !layer_stage;
            // Eager append must not resize the arena retained by decode graphs.
            struct AppendRecallStage {
                QsaRamCache* cache;
                ~AppendRecallStage() {
                    if (cache)
                        cache->release_prefill_stage();
                }
            } append_recall{streamed_ram ? ram.get() : nullptr};
            if (append_recall.cache)
                append_recall.cache->prepare_prefill_stage(int(t));
            const auto operands =
                streamed_ram
                    ? ram->stage(blocks, int(t), count, views, {}, archive_committed ? tokens - remainder : start,
                                 archive_committed ? int(remainder) : int(t), false, false, true)
                : union_stage ? union_stage->views
                : layer_stage ? layer_stage->views
                              : views;
            const auto causal = causal_tile(scratch, blocks, absolute, operands, streamed_ram, int(t));
            const bool mapped = causal.staged_selected != nullptr;
            const auto* selected = mapped ? causal.staged_selected : causal.selected;
            const auto* positions = mapped ? causal.staged_positions : causal.query_positions;
            // Aliases are local to the decoded tile. History always uses
            // original IDs, including when the flash kernel declines a tile.
            auto* tile_hits = mapped ? nullptr : prefill_hits;
            auto* tile_mass = mapped ? nullptr : prefill_mass;
            bool fa_used = false;
            if (use_flash_prefill && decoded_operands.defined()) {
                qsa_codec::TqPrefillAttention a;
                a.keys = static_cast<const std::uint16_t*>(decoded_operands.data_ptr());
                a.values = a.keys + decoded_operands.numel() / 2;
                a.query = q.data_ptr();
                a.key_signs = ks.data_ptr<float>();
                a.value_signs = vs.data_ptr<float>();
                a.selected = selected;
                a.positions = positions;
                a.output = output.data_ptr();
                a.rotated = scratch.rotated.data_ptr<float>();
                a.temporary = scratch.partial.data_ptr<float>();
                a.temporary_bytes = scratch.partial.nbytes();
                a.logmass = scratch.block_mass_data();
                a.norm = scratch.log_normalizer_data();
                a.hits = tile_hits;
                a.mass = tile_mass;
                a.queries = int(t);
                a.heads = heads;
                a.kv_heads = kv_heads;
                a.width = width;
                a.kv_rows = int((block_count + t) * 4);
                a.count = count;
                a.query_token_stride = q.stride(2);
                a.query_head_stride = q.stride(1);
                a.query_half = q.scalar_type() == ::tyloi::kFloat16;
                a.gate = g.defined() ? g.data_ptr() : nullptr;
                a.gate_half = g.defined() && g.scalar_type() == ::tyloi::kFloat16;
                a.output_half = output.scalar_type() == ::tyloi::kFloat16;
                a.gate_token_stride = g.defined() ? g.stride(1) : 0;
                a.gate_head_stride = g.defined() ? g.stride(2) : 0;
                a.stream = mfq_current_cuda_stream();
                if (!prefill_graph)
                    prefill_graph = std::make_unique<qsa_codec::TqPrefillGraph>();
                const auto status = prefill_graph->run(a);
                if (status != int(cudaErrorNotSupported)) {
                    check(status);
                    fa_used = true;
                }
            }
            if (!fa_used)
                check(qsa_codec::tq_sparse_attention_staged(
                    decoded_operands.defined() ? static_cast<const std::uint16_t*>(decoded_operands.data_ptr())
                                               : nullptr,
                    decoded_operands.defined()
                        ? static_cast<const std::uint16_t*>(decoded_operands.data_ptr()) + decoded_operands.numel() / 2
                        : nullptr,
                    q.data_ptr(), ks.data_ptr<float>(), vs.data_ptr<float>(), relative.data_ptr<std::uint16_t>(),
                    causal.views ? causal.views : causal.source_views, selected, positions, output.data_ptr(),
                    scratch.rotated.data_ptr<float>(), scratch.partial.data_ptr<float>(),
                    scratch.stats.data_ptr<float>(), scratch.block_mass_data(), scratch.log_normalizer_data(),
                    tile_hits, tile_mass, int(t), heads, kv_heads, width, padded, count, parts, q.stride(2),
                    q.stride(1), mfq_current_cuda_stream(), streamed_ram || causal.views,
                    g.defined() ? g.data_ptr() : nullptr, g.defined() && g.scalar_type() == ::tyloi::kFloat16,
                    output.scalar_type() == ::tyloi::kFloat16, g.defined() ? g.stride(1) : 0,
                    g.defined() ? g.stride(2) : 0, q.scalar_type() == ::tyloi::kFloat16, fp16_math));
            if (mapped && prefill_hits) {
                if (prefill_mass)
                    check(qsa_codec::tq_observe_selection_mass(causal.selected, causal.query_positions,
                                                               scratch.block_mass_data(), scratch.log_normalizer_data(),
                                                               prefill_hits, prefill_mass, int(t), heads, count,
                                                               mfq_current_cuda_stream()));
                else
                    check(qsa_codec::tq_observe_selection_hits(causal.selected, causal.query_positions, prefill_hits,
                                                               int(t), count, mfq_current_cuda_stream()));
            }
            if (timing)
                timing->finish();
            if (!fresh_prefill) {
                auto archive_time = profile("prefill.qsa.archive");
                commit_archive();
                drain();
                if (archive_time)
                    archive_time->finish();
            }
            return output;
        };
        const auto selected_at = [&](int64_t begin, int64_t n) {
            if (retained_selection.defined())
                return retained_selection.narrow(0, begin, n);
            return DenseTensor{};
        };
        if (t > 8 && t > query_limit) {
            if (!output.defined())
                output = ::tyloi::cuda::empty({t, heads, width}, options.dtype(::tyloi::kFloat32));
            if (!supported(output) || !output.is_contiguous() || output.numel() != t * heads * width)
                throw std::invalid_argument("adaptive QSA output must be contiguous FP16 or FP32");
            int64_t begin = 0;
            for (int64_t tile = 0; tile < tile_count; ++tile) {
                const auto n = (t - begin + tile_count - tile - 1) / (tile_count - tile);
                attend(query.narrow(2, begin, n), iq.narrow(1, begin, n),
                       gate.defined() ? gate.narrow(1, begin, n) : ::tyloi::DenseTensor{},
                       output.reshape({t, heads, width}).narrow(0, begin, n), start + begin, selected_at(begin, n));
                begin += n;
            }
            if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"))
                std::fprintf(
                    stderr,
                    "native_qsa_prefill_score_tiles actual_match=1 queries=%lld limit=%lld score_budget=%zu pools=%d\n",
                    (long long)t, (long long)query_limit, prefill_score_budget(), capacity);
        } else
            output = attend(query, iq, gate, std::move(output), start, selected_at(0, t));
        commit_archive();
        drain();
        update_history(start, prefill);
        if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ");
            trace && trace[0] == '1' && (start == 0 || tokens / interval != start / interval)) {
            const auto s = ram ? ram->stats() : cache->stats();
            std::fprintf(
                stderr,
                "qsa_adaptive_tq tokens=%lld resident=%zu demotions=%llu promotions=%llu ssd_read=%llu state_bits=14 "
                "actual_match=1 workspace_reuse=1 direct_canonical=1 fused_gate=%d gqa_group=%d\n",
                static_cast<long long>(tokens), s.resident_bytes, static_cast<unsigned long long>(s.demotions),
                static_cast<unsigned long long>(s.promotions), static_cast<unsigned long long>(s.canonical_read_bytes),
                int(gate.defined()), heads / kv_heads > 4 ? 8 : 4);
        }
        return output;
    }
    void truncate(int64_t keep, bool retain_graph_storage = false) {
        prefill_layer_stage.reset();
        cancel_batch_warmup();
        if (keep < 0 || keep > tokens)
            throw std::invalid_argument("invalid adaptive QSA truncation");
        if (keep == tokens) {
            if (!keep && !retain_graph_storage) {
                canonical_slab = {};
                graph_image.reset();
            }
            return;
        }
        finish_history();
        const auto complete = keep / 4, remainder = keep % 4;
        const bool raw_tail = rollback_start >= 0 && tokens == rollback_end && keep >= rollback_start;
        const bool replay_tail = raw_tail && rollback_graph_rows > 1;
        // RAM truncation joins outstanding work before removing any records.
        // Only reconstruction from the archive needs a separate read barrier.
        if (!ram || !replay_tail) {
            if (ram)
                ram->wait();
            else
                cache->wait();
            drain();
        }
        // A completed RAM verification window retains its raw tail in batch_append.
        // Removed RAM images stay leased through the stream-ordered publication.
        if (keep && complete != tokens / 4 && !(replay_tail && ram))
            check(cudaStreamSynchronize(mfq_current_cuda_stream()));
        if (remainder && raw_tail) {
            const auto* batch = replay_tail ? &batch_append.at(std::size_t(rollback_graph_rows - 2)) : nullptr;
            const auto offset = complete * 4 - (rollback_start / 4) * 4;
            tail_k = tail_storage_k.narrow(1, 0, remainder);
            tail_v = tail_storage_v.narrow(1, 0, remainder);
            tail_index = tail_storage_index.narrow(1, 0, remainder);
            RecurrentCopyBatch tail_copies;
            copy_recurrent_state(tail_k, (batch ? batch->key : append_k).narrow(1, offset, remainder));
            copy_recurrent_state(tail_v, (batch ? batch->value : append_v).narrow(1, offset, remainder));
            copy_recurrent_state(tail_index, (batch ? batch->index : append_index).narrow(1, offset, remainder));
            tail_copies.flush();
        } else if (remainder && keep / 4 == tokens / 4 && tail_k.defined()) {
            tail_k = tail_k.narrow(1, 0, remainder).contiguous();
            tail_v = tail_v.narrow(1, 0, remainder).contiguous();
            tail_index = tail_index.narrow(1, 0, remainder).contiguous();
        } else if (remainder) {
            const auto image = ram ? ram->reconstruction_image(complete) : cache->reconstruction_image(complete);
            std::vector<std::uint8_t> data = image.key;
            data.insert(data.end(), image.value.begin(), image.value.end());
            auto bytes = upload(data.data(), data.size(), options);
            qsa_codec::TqBlockView record{bytes.data_ptr<std::uint8_t>(),
                                          bytes.data_ptr<std::uint8_t>() + image.key.size(),
                                          qsa_codec::tq_precision_flags(image.key_bits, image.key_state_bits),
                                          qsa_codec::tq_precision_flags(image.value_bits, image.value_state_bits)};
            auto view = upload(&record, sizeof(record), options);
            auto km = ::tyloi::cuda::empty({rows, 256}, options.dtype(::tyloi::kFloat32)),
                 vm = ::tyloi::cuda::empty_like(km);
            auto k = ::tyloi::cuda::empty({1, 4, kv_heads, width}, options.dtype(::tyloi::kFloat32)),
                 v = ::tyloi::cuda::empty_like(k);
            check(qsa_codec::tq_decode_modes(view.data_ptr<qsa_codec::TqBlockView>(), km.data_ptr<float>(),
                                             vm.data_ptr<float>(), relative.data_ptr<std::uint16_t>(), 1, kv_heads,
                                             padded, mfq_current_cuda_stream()));
            check(qsa_codec::tq_restore_modes(km.data_ptr<float>(), vm.data_ptr<float>(), ks.data_ptr<float>(),
                                              vs.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), 1,
                                              kv_heads, width, padded, mfq_current_cuda_stream()));
            tail_k = k.narrow(1, 0, remainder).contiguous();
            tail_v = v.narrow(1, 0, remainder).contiguous();
            auto index = index_archive.at(complete)->read();
            auto host =
                ::tyloi::cuda::empty({1, 4, index_width}, options.device(::tyloi::kCPU).dtype(::tyloi::kFloat16));
            if (index->size() != index_archive_bytes())
                throw std::runtime_error("QSA raw index archive length changed");
            std::memcpy(host.data_ptr(), index->data(), 8 * index_width);
            tail_index = host.to(options.dtype(::tyloi::kFloat32)).narrow(1, 0, remainder).contiguous();
        } else {
            tail_k = {};
            tail_v = {};
            tail_index = {};
        }
        if (ram)
            ram->truncate(complete, replay_tail);
        else
            cache->truncate(complete);
        index_archive.resize(complete);
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            queued.clear();
            resident_append_begin = resident_append_end = 0;
        }
        for (std::size_t i = std::size_t(complete); i < owners.size(); ++i)
            owners[i].reset();
        if (raw_tail && keep)
            rollback_end = keep;
        else
            rollback_start = -1;
        tokens = keep;
        clear_observations();
        if (!keep) {
            if (!retain_graph_storage)
                canonical_slab = {};
            canonical_cycle = 0;
            graph_image.reset();
        }
        if (remainder) {
            check(qsa_codec::tq_prepare_modes(tail_k.data_ptr(), tail_v.data_ptr(), false, ks.data_ptr<float>(),
                                              vs.data_ptr<float>(), pending_modes_k.data_ptr<float>(),
                                              pending_modes_v.data_ptr<float>(), pending_k.data_ptr<std::uint16_t>(),
                                              pending_v.data_ptr<std::uint16_t>(), int(remainder), kv_heads, width,
                                              padded, mfq_current_cuda_stream(), rotated_tail_k.data_ptr<float>(),
                                              rotated_tail_v.data_ptr<float>()));
            publish_pending(pending_k, pending_v, complete);
        }
    }
};
QsaTqCache::QsaTqCache(int64_t max, int heads, int kv_heads, int width, int index_heads, int index_width, int budget,
                       const ::tyloi::TensorOptions& options, bool ssd, std::optional<int> ram_bits,
                       std::string directory, bool fixed_precision)
    : impl_(std::make_unique<Impl>(max, heads, kv_heads, width, index_heads, index_width, budget, options, ssd,
                                   ram_bits, std::move(directory), fixed_precision)) {}
QsaTqCache::~QsaTqCache() = default;
void QsaTqCache::preallocate_context() {
    if (!impl_->ram)
        throw std::invalid_argument("QSA context preallocation requires canonical RAM KV");
    impl_->ram->preallocate_context();
}
int64_t QsaTqCache::position() const { return impl_->tokens; }
void QsaTqCache::reset(bool retain_graph_storage) { impl_->truncate(0, retain_graph_storage); }
void QsaTqCache::truncate(int64_t keep) { impl_->truncate(keep); }
void QsaTqCache::wait() {
    impl_->finish_history();
    if (impl_->ram)
        impl_->ram->wait();
    else
        impl_->cache->wait();
    impl_->drain();
}
void QsaTqCache::relocate_indexer(bool host) {
    auto& cache = *impl_;
    if (cache.host_indexer == host)
        return;
    StreamGuard guard(cache.stream);
    wait();
    check(cudaStreamSynchronize(cache.stream.stream()));
    cache.place_indexer(host);
}
void QsaTqCache::collect() { impl_->drain(); }
void QsaTqCache::release_idle() {
    if (impl_->tokens)
        return;
    if (impl_->ram)
        impl_->ram->release_idle();
    impl_->drain();
    // These are CPU ownership/index records. Retained CUDA graphs reference
    // their unchanged device tensors and independent immutable image leases.
    const auto bytes = impl_->index_archive.capacity() * sizeof(std::shared_ptr<state::qsa::IndexArchive>) +
                       impl_->owners.capacity() * sizeof(std::shared_ptr<Impl::ImageBatch>);
    std::vector<std::shared_ptr<state::qsa::IndexArchive>>().swap(impl_->index_archive);
    std::vector<std::shared_ptr<Impl::ImageBatch>>().swap(impl_->owners);
    if (bytes && tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"))
        std::fprintf(stderr, "native_qsa_tq_idle_metadata actual_match=1 released_bytes=%zu\n", bytes);
}
void QsaTqCache::set_budget(std::size_t bytes) {
    impl_->byte_budget = impl_->fixed_precision && !impl_->ram ? 0 : bytes;
}
std::size_t QsaTqCache::prefill_resident_growth_bytes(std::int64_t rows) const { return impl_->resident_growth(rows); }

engine::PrefillWorkspaceBytes QsaTqCache::prefill_workspace_bytes(std::int64_t rows) const {
    if (rows <= 8)
        return {};
    const auto plan = impl_->prefill_plan(rows);
    return {plan.ordinary, plan.loanable()};
}

int64_t QsaTqCache::prefill_rows(int64_t requested, const PrefillInputs& inputs) const {
    if (requested <= 8)
        return requested;
    const auto& a = *impl_;
    const auto context = tyloi::cuda::default_context(a.ks.get_device());
    const auto stream = mfq_current_cuda_stream();
    const auto headroom = context->allocation_headroom();
    const auto requested_plan = a.prefill_plan(requested, inputs);
    auto rows = requested;
    if (!requested_plan.fits(*context, headroom, stream)) {
        // Geometry changes in steps (pool rounding, retained query capacity and
        // partition counts), so inspect descending candidates without assuming
        // monotonic allocation sizes across those boundaries.
        rows = (requested - 1) / 32 * 32;
        for (; rows >= 32; rows -= 32)
            if (a.prefill_plan(rows, inputs, requested).fits(*context, headroom, stream))
                break;
        if (rows < 32) {
            rows = std::min<std::int64_t>(requested - 1, 31);
            for (; rows > 1; --rows)
                if (a.prefill_plan(rows, inputs, requested).fits(*context, headroom, stream))
                    break;
        }
    }
    if (!a.prefill_plan(rows, inputs, requested).fits(*context, headroom, stream))
        throw ResourceExhausted("QSA prefill workspace cannot fit one append row");
    const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH");
    if (trace && trace[0] == '1') {
        static std::atomic<bool> full_reported{false}, shrink_reported{false};
        auto& reported = rows < requested ? shrink_reported : full_reported;
        if (!reported.exchange(true, std::memory_order_relaxed)) {
            const auto selected = a.prefill_plan(rows, inputs, requested);
            std::fprintf(stderr,
                         "native_qsa_prefill_row_budget actual_match=1 shrink=%d tokens=%lld"
                         " requested=%lld selected=%lld free_bytes=%zu reusable_bytes=%zu largest_loan_bytes=%zu"
                         " resident_reusable_bytes=%zu"
                         " requested_ordinary_bytes=%zu requested_scratch_bytes=%zu"
                         " selected_ordinary_bytes=%zu selected_scratch_bytes=%zu allocation_fit=1\n",
                         int(rows < requested), (long long)a.tokens, (long long)requested, (long long)rows,
                         headroom.free, headroom.workspace_reusable, context->workspace_largest_available(stream),
                         headroom.resident_reusable, requested_plan.ordinary, requested_plan.loanable(),
                         selected.ordinary, selected.loanable());
        }
    }
    return rows;
}
void QsaTqCache::prepare_prefill_inputs(int64_t rows, const PrefillInputs& inputs) {
    auto& a = *impl_;
    if (!a.prefill_layer_stage)
        return;
    const auto context = default_context(a.device);
    const auto remaining = std::max(rows, a.prefill_layer_end - a.tokens);
    const auto plan = a.prefill_plan(rows, inputs, remaining);
    if (plan.fits(*context, context->allocation_headroom(), mfq_current_cuda_stream()))
        return;
    // The staged historical layer is optional. Release it before projections
    // allocate their outputs, while every canonical KV image remains in RAM.
    a.prefill_layer_stage.reset();
    a.prefill_layer_recall = true;
    context->reclaim_idle_memory();
}

QsaTqCache::PrefillScope::PrefillScope(QsaTqCache& cache, std::int64_t end) {
    auto& state = *cache.impl_;
    if (end <= state.tokens || end > state.maximum)
        throw std::invalid_argument("invalid QSA prefill layer extent");
    if (state.prefill_layer_end) {
        if (end > state.prefill_layer_end)
            throw std::logic_error("QSA prefill exceeds its layer extent");
        return;
    }
    state.prefill_layer_end = end;
    owner_ = &cache;
}

QsaTqCache::PrefillScope::~PrefillScope() {
    if (owner_)
        owner_->release_prefill_workspace();
}

void QsaTqCache::release_prefill_workspace() {
    impl_->prefill_layer_stage.reset();
    impl_->prefill_layer_end = 0;
    impl_->prefill_layer_recall = false;
    impl_->prefill_attention = Impl::AttentionWorkspace{};
    // Small query tiles of a prompt can also use the eager decode arena.
    impl_->decode_attention = Impl::AttentionWorkspace{};
    if (impl_->ram)
        impl_->ram->release_prefill_stage();
    impl_->archive = {};
    if (!impl_->append_small || impl_->append_capacity > 8 + 3) {
        if (!impl_->rollback_graph_rows)
            impl_->rollback_start = -1;
        impl_->append_k = {};
        impl_->append_v = {};
        impl_->append_index = {};
        impl_->append_capacity = 0;
        impl_->append_small = true;
    }
}

int QsaTqCache::device_graph_kind(int64_t tokens, int64_t offset) const {
    const auto available = impl_->maximum - impl_->tokens;
    if (tokens < 1 || tokens > 8 || offset < 0 || offset > available || tokens > available - offset)
        return 0;
    const int kind = tokens == 1 ? 1 : 3;
    if (!impl_->ram || impl_->ram->graph_safe())
        return kind;
    return kind | (impl_->ram->graph_task_supported() ? 8 : 4);
}
bool QsaTqCache::pending_supported() const {
    return impl_->ram ? impl_->ram->graph_safe() || impl_->ram->graph_task_supported() : !impl_->ssd_cache;
}
int QsaTqCache::pending_graph_kind(std::int64_t tokens) const {
    if (!impl_->ram && impl_->ssd_cache)
        return 0;
    const auto kind = device_graph_kind(tokens);
    return kind & 4 ? 0 : kind;
}
std::vector<std::pair<tyloi::Device, std::size_t>> QsaTqCache::graph_growth(int64_t queries, GraphScratchPlan* scratch,
                                                                            std::size_t* pinned_bytes,
                                                                            std::int64_t attention_rows) const {
    if (queries < 1 || queries > 8)
        throw std::invalid_argument("invalid QSA graph growth width");
    const auto& s = *impl_;
    const auto& a = queries == 1 ? s.pending_attention : s.batch_attention.at(std::size_t(queries - 2));
    const int parts = a.parts > 0 ? a.parts
                                  : attention_partitions(int(queries), s.heads, s.kv_heads, s.padded,
                                                         (s.budget + 6) / 4, false, true);
    const auto q = std::size_t(queries), p = std::size_t(s.capacity), count = std::size_t((s.budget + 6) / 4);
    std::size_t gpu = 0, host = 0;
    bool new_workspace = a.queries < queries || a.pools < s.capacity || a.parts != parts;
    if (queries == 1) {
        const auto key = s.graph_scratch_key(parts);
        // Planning can resume on another host thread. The cache still owns
        // its prepared workspace even when that thread's sharing table is empty.
        const bool retained = s.shared_pending_attention && s.pending_attention_key && *s.pending_attention_key == key;
        bool exists = retained;
        if (!exists) {
            const auto found = Impl::graph_scratch().find(key);
            exists = found != Impl::graph_scratch().end() && !found->second.expired();
        }
        new_workspace = !exists && (!scratch || scratch->insert(key).second);
    }
    if (new_workspace) {
        gpu += qsa_codec::indexer_affine16_score_scratch(int(queries), s.index_heads, s.index_width) + q * p * 4 +
               q * count * sizeof(qsa_codec::SelectedBlock) + q * s.heads * s.padded * 4 +
               q * s.heads * parts * s.padded * 4 + q * s.heads * parts * 2 * 4 + q * s.heads * count * 4 +
               q * s.heads * 4;
    }
    if (queries > 1) {
        const auto& b = s.batch_append.at(std::size_t(queries - 2));
        if (!b.key.defined()) {
            const auto staged = std::size_t((queries + 6) / 4 * 4), blocks = staged / 4;
            gpu += staged * (2ULL * s.kv_heads * s.width + s.index_width) * 4 + blocks * s.rows * 256 * 12ULL +
                   staged * 2ULL * s.kv_heads * s.padded * 4 + (s.ram_bits != 16 ? 2 * blocks * s.canonical_bytes : 0) +
                   16 * q * s.kv_heads * s.padded + q * count * sizeof(qsa_codec::TqBlockView);
        }
        if (!s.seed_k.defined())
            gpu += s.tail_storage_k.nbytes() + s.tail_storage_v.nbytes() + s.tail_storage_index.nbytes() +
                   s.rotated_tail_k.nbytes() + s.rotated_tail_v.nbytes();
    }
    const auto blocks = (s.tokens % 4 + queries) / 4;
    const auto slots = s.destination_slots(), slot = int(s.tokens / 4) % slots;
    if (!s.graph_positions->values.defined())
        gpu += 4 * sizeof(std::int64_t);
    if (!s.graph_destination.defined()) {
        const auto archive = 2 * (2 * s.canonical_bytes + s.index_archive_bytes());
        gpu += sizeof(qsa_codec::TqBlockView) * slots + archive;
        host += archive;
    }
    if (!s.canonical_slab.defined() || (!s.ram && (s.tokens / 4 / slots != s.canonical_cycle || slot + blocks > slots)))
        gpu += 2 * s.canonical_bytes * slots;
    const auto end = s.tokens + queries;
    const auto history_elements = (s.ram ? 1 : 2) * (end / 4);
    const auto history_start = attention_rows == 1 ? end - 1 : s.tokens;
    if (attention_rows != 0 && (s.byte_budget || s.ram) && end / s.interval != history_start / s.interval &&
        (!s.history_transfer.host.defined() || s.history_transfer.host.numel() < history_elements))
        host += history_elements * sizeof(float);
    std::vector<std::pair<tyloi::Device, std::size_t>> result;
    if (gpu && host)
        result.reserve(2);
    if (gpu)
        result.emplace_back(s.ks.device(), gpu);
    if (host)
        result.emplace_back(tyloi::Device{tyloi::DeviceType::cpu, 0}, host);
    // The archive and history transfer both use pinned tensors.
    if (pinned_bytes)
        *pinned_bytes = host;
    return result;
}
std::size_t QsaTqCache::indexer_capture_pinned_bytes(std::int64_t queries, bool allow_mapped) const {
    if (!impl_->host_indexer || !queries)
        return 0;
    if (queries < 0 || queries > 8)
        throw std::invalid_argument("invalid QSA indexer graph width");
    const auto layout = impl_->indexer_publication_layout(queries, allow_mapped);
    const auto per_row =
        engine::prefill_budget_add(sizeof(std::int64_t), engine::prefill_budget_mul(std::size_t(layout.selected_blocks),
                                                                                    2 * sizeof(std::int32_t)));
    auto bytes =
        engine::prefill_budget_add(engine::prefill_budget_mul(std::size_t(layout.query_elements), sizeof(float)),
                                   engine::prefill_budget_mul(std::size_t(queries), per_row));
    if (layout.mapped)
        bytes = engine::prefill_budget_add(bytes, 2 * sizeof(std::uint32_t));
    return bytes;
}
void QsaTqCache::append_graph_tensors(int64_t queries, std::vector<const Tensor*>& tensors) const {
    if (queries < 1 || queries > 8)
        return;
    const auto& s = *impl_;
    const auto& a = queries == 1 ? s.pending_attention : s.batch_attention.at(std::size_t(queries - 2));
    const auto add = [&](const Tensor& t) {
        if (t.defined())
            tensors.push_back(&t);
    };
    for (const auto* t : {&s.ks,
                          &s.vs,
                          &s.relative,
                          &s.views,
                          &s.index_codes,
                          &s.index_scales,
                          &s.index_zero,
                          &s.hits,
                          &s.mass,
                          &s.tail_storage_k,
                          &s.tail_storage_v,
                          &s.tail_storage_index,
                          &s.rotated_tail_k,
                          &s.rotated_tail_v,
                          &a.indexer,
                          &a.ranked,
                          &a.blocks,
                          &a.causal,
                          &a.rotated,
                          &a.partial,
                          &a.stats,
                          &a.logmass,
                          &a.norm})
        add(*t);
    if (queries == 1) {
        add(s.pending_k);
        add(s.pending_v);
        add(s.pending_modes_k);
        add(s.pending_modes_v);
    } else {
        const auto& b = s.batch_append.at(std::size_t(queries - 2));
        for (const auto* t :
             {&s.seed_k, &s.seed_v, &s.seed_index, &s.seed_rotated_k, &s.seed_rotated_v, &b.key, &b.value, &b.index,
              &b.fp16_key, &b.fp16_value, &b.packed, &b.causal_key, &b.causal_value, &b.causal_views})
            add(*t);
    }
    add(s.graph_positions->values);
    add(s.graph_destination);
    add(s.graph_archive_host);
    if (!s.graph_archive_mapped)
        add(s.graph_archive);
    if (s.ram)
        s.ram->append_graph_tensors(tensors);
}
bool QsaTqCache::pending_graph_enabled() const { return impl_->pending_graph; }
bool QsaTqCache::graph_publication_pending() const {
    return impl_->ram && impl_->pending_graph && impl_->graph_complete;
}
bool QsaTqCache::graph_history_requires_completion() const { return impl_->pending_graph && impl_->graph_complete; }
bool QsaTqCache::graph_task_supported() const {
    // All stored encodings have immutable readers. Capability does not depend
    // on finishing history, fitting KV or reclaiming its current RAM budget.
    // Actual graph preparation settles and publishes pending versions.
    return impl_->ram && impl_->ram->graph_task_supported();
}
bool QsaTqCache::graph_selection_pipeline_safe() const {
    return impl_->pending_graph && impl_->ram && !impl_->host_indexer && !impl_->graph_host_boundary &&
           !impl_->graph_ssd_task;
}
bool QsaTqCache::graph_branch_safe(bool mapped_indexer) const {
    // These arenas are prepared on the batch stream and shared by sequential
    // requests/layers. A second stream would overwrite another attention's
    // selected KV views or single-query score workspace during graph replay.
    if (impl_->ram &&
        (!impl_->ram->independent_stage(impl_->graph_queries) || impl_->graph_ssd_task || impl_->host_indexer))
        return false;
    if (impl_->graph_queries == 1 && impl_->shared_pending_attention)
        return false;
    return impl_->pending_graph && !impl_->graph_host_boundary && (!impl_->host_indexer || mapped_indexer);
}
void QsaTqCache::prepare_decode(bool allow_pending) { prepare_decode_tokens(1, allow_pending); }
void QsaTqCache::prepare_decode_tokens(int64_t queries, bool allow_pending, int host_mode, const Tensor& history) {
    prepare_decode_tokens_shared(queries, allow_pending, host_mode, history, nullptr);
}
void QsaTqCache::prepare_decode_tokens_shared(int64_t queries, bool allow_pending, int host_mode, const Tensor& history,
                                              const QsaTqCache* prepared_positions) {
    impl_->cancel_batch_warmup();
    impl_->rollback_start = -1;
    impl_->finish_history();
    const bool prefill = impl_->prefill_attention.queries > 0 || !impl_->append_small;
    if (prefill) {
        impl_->prefill_attention = Impl::AttentionWorkspace{};
        impl_->append_k = {};
        impl_->append_v = {};
        impl_->append_index = {};
        impl_->append_capacity = 0;
        impl_->append_small = true;
    }
    if (impl_->ram) {
        impl_->retire_device_images();
        // Settle source publications once, before choosing the graph path.
        impl_->ram->prepare(int(queries));
    } else
        impl_->drain();
    impl_->pending_graph = allow_pending && device_graph_kind(queries);
    impl_->graph_ssd_task = impl_->pending_graph && impl_->ram && host_mode == 8;
    impl_->graph_host_boundary =
        !impl_->graph_ssd_task && impl_->pending_graph && impl_->ram && (host_mode || !impl_->ram->graph_safe());
    impl_->graph_queries = int(queries);
    impl_->graph_phase = int(impl_->tokens % 4);
    impl_->graph_blocks = impl_->pending_graph ? int((impl_->graph_phase + queries) / 4) : 0;
    if (impl_->ram) {
        if (impl_->graph_ssd_task)
            impl_->ram->prepare_graph_task(std::uint64_t(impl_->tokens), int(queries));
    }
    impl_->graph_complete = impl_->graph_blocks != 0;
    if (impl_->pending_graph) {
        ResidentAllocationScope resident;
        const auto prior = impl_->tokens % 4;
        const bool pool_positions = impl_->graph_complete || queries > 1;
        if (prepared_positions) {
            const auto& shared = *prepared_positions->impl_;
            if (!shared.pending_graph || shared.tokens != impl_->tokens || shared.graph_queries != queries ||
                shared.ks.device() != impl_->ks.device() || !shared.graph_positions->values.defined())
                throw std::logic_error("QSA shared graph position geometry mismatch");
            impl_->graph_positions = shared.graph_positions;
        }
        if (!impl_->graph_positions->values.defined())
            impl_->graph_positions->values = ::tyloi::cuda::zeros({4}, impl_->options.dtype(::tyloi::kInt64));
        if (history.defined()) {
            const bool scalar = history.dim() == 1 || (history.dim() == 2 && history.size(0) == 1);
            const bool axes = (history.dim() == 2 && history.size(0) == 3) ||
                              (history.dim() == 3 && history.size(0) == 3 && history.size(1) == 1);
            if ((!scalar && !axes) ||
                (history.scalar_type() != ::tyloi::kInt64 && history.scalar_type() != ::tyloi::kInt32) ||
                history.size(-1) < impl_->tokens || history.device() != impl_->ks.device())
                throw std::invalid_argument("QSA graph history position geometry mismatch");
            if (!prepared_positions && pool_positions && prior)
                impl_->graph_positions->values.narrow(0, 0, axes ? 3 : 1)
                    .copy_(history.narrow(-1, impl_->tokens - prior, 1).reshape({axes ? 3 : 1}));
        }
        if (!prepared_positions && pool_positions) {
            const int valid = history.defined() && prior ? 1 : 0;
            if (valid != impl_->graph_positions->valid) {
                impl_->graph_positions->values.narrow(0, 3, 1).fill_(valid);
                impl_->graph_positions->valid = valid;
            }
        }
        // This arena belongs to one fixed cache geometry and CUDA device.
        // Keep its plan across token replays, avoiding a device query per layer.
        auto& scratch = impl_->graph_workspace(int(queries));
        const int parts = scratch.parts > 0 ? scratch.parts
                                            : attention_partitions(int(queries), impl_->heads, impl_->kv_heads,
                                                                   impl_->padded, (impl_->budget + 6) / 4, false, true);
        impl_->prepare_workspace(int(queries), impl_->capacity, parts, true);
        if (queries > 1) {
            auto& batch = impl_->batch_append.at(std::size_t(queries - 2));
            if (!batch.key.defined()) {
                const int staged = int((queries + 6) / 4 * 4), blocks = staged / 4;
                const auto f = impl_->options.dtype(::tyloi::kFloat32), h = impl_->options.dtype(::tyloi::kFloat16);
                batch.key = ::tyloi::cuda::empty({1, staged, impl_->kv_heads, impl_->width}, f);
                batch.value = ::tyloi::cuda::empty_like(batch.key);
                batch.index = ::tyloi::cuda::empty({1, staged, impl_->index_width}, f);
                batch.fp16_key = ::tyloi::cuda::empty({blocks, impl_->rows, 256}, h);
                batch.fp16_value = ::tyloi::cuda::empty_like(batch.fp16_key);
                batch.causal_key = ::tyloi::cuda::empty({queries, impl_->kv_heads, 4, impl_->padded}, h);
                batch.causal_value = ::tyloi::cuda::empty_like(batch.causal_key);
                batch.causal_views = ::tyloi::cuda::empty(
                    {queries * ((impl_->budget + 6) / 4) * int64_t(sizeof(qsa_codec::TqBlockView))},
                    impl_->options.dtype(::tyloi::kUInt8));
                if (impl_->ram_bits != 16)
                    batch.packed = ::tyloi::cuda::empty({int64_t(2 * blocks * impl_->canonical_bytes)},
                                                        impl_->options.dtype(::tyloi::kUInt8));
            }
            if (!impl_->seed_k.defined()) {
                impl_->seed_k = ::tyloi::cuda::empty_like(impl_->tail_storage_k);
                impl_->seed_v = ::tyloi::cuda::empty_like(impl_->tail_storage_v);
                impl_->seed_index = ::tyloi::cuda::empty_like(impl_->tail_storage_index);
                impl_->seed_rotated_k = ::tyloi::cuda::empty_like(impl_->rotated_tail_k);
                impl_->seed_rotated_v = ::tyloi::cuda::empty_like(impl_->rotated_tail_v);
            }
        }
        {
            const int slots = impl_->destination_slots(), slot = int(impl_->tokens / 4) % slots;
            const auto cycle = impl_->tokens / 4 / slots;
            if (!impl_->graph_destination.defined()) {
                impl_->graph_destination = ::tyloi::cuda::empty({int64_t(sizeof(qsa_codec::TqBlockView) * slots)},
                                                                impl_->options.dtype(::tyloi::kUInt8));
                // M<=8 can complete two four-token blocks. Keep addresses
                // stable when single-row and verification graphs alternate.
                const int64_t bytes = 2 * (2 * impl_->canonical_bytes + impl_->index_archive_bytes());
                impl_->graph_archive_host = ::tyloi::cuda::empty(
                    {bytes}, impl_->options.device(::tyloi::kCPU).dtype(::tyloi::kUInt8).pinned_memory(true));
                // Coalesced encoder stores avoid a tiny copy-engine transfer
                // between this layer and its attention kernels. Completion of
                // the model window makes the mapped archive readable by CPU.
                void* mapped = nullptr;
                if (cudaHostGetDevicePointer(&mapped, impl_->graph_archive_host.data_ptr(), 0) == cudaSuccess)
                    impl_->graph_archive_mapped = static_cast<std::uint8_t*>(mapped);
                else {
                    (void)cudaGetLastError();
                    impl_->graph_archive = ::tyloi::cuda::empty({bytes}, impl_->options.dtype(::tyloi::kUInt8));
                }
                if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"); trace && trace[0] == '1')
                    std::fprintf(stderr, "native_qsa_tq_archive mapped=%d bytes=%lld\n", int(mapped != nullptr),
                                 static_cast<long long>(bytes));
            }
            // Prepare a policy interval's destinations on-device, removing
            // the small pageable H2D descriptor copy from each fourth step.
            if (!impl_->canonical_slab.defined() ||
                (!impl_->ram && (cycle != impl_->canonical_cycle || slot + impl_->graph_blocks > slots))) {
                impl_->canonical_slab = ::tyloi::cuda::empty({int64_t(2 * impl_->canonical_bytes * slots)},
                                                             impl_->options.dtype(::tyloi::kUInt8));
                const auto initialize = impl_->ram_bits == 16 ? qsa_codec::tq_initialize_fp16_destinations
                                                              : qsa_codec::tq_initialize_destinations;
                check(initialize(impl_->canonical_slab.data_ptr<std::uint8_t>(),
                                 impl_->graph_destination.data_ptr<qsa_codec::TqBlockView>(),
                                 int(impl_->canonical_bytes), slots, mfq_current_cuda_stream()));
                impl_->canonical_cycle = cycle;
            }
            if (!impl_->ram && impl_->graph_complete) {
                impl_->graph_image = std::make_shared<Impl::ImageBatch>();
                impl_->graph_image->payload =
                    queries > 1 ? impl_->canonical_slab
                                : impl_->canonical_slab.narrow(0, int64_t(2 * impl_->canonical_bytes * slot),
                                                               int64_t(2 * impl_->canonical_bytes));
            }
        }
        if (prior) {
            if (impl_->tail_k.data_ptr() != impl_->tail_storage_k.data_ptr())
                impl_->tail_storage_k.narrow(1, 0, prior).copy_(impl_->tail_k);
            if (impl_->tail_v.data_ptr() != impl_->tail_storage_v.data_ptr())
                impl_->tail_storage_v.narrow(1, 0, prior).copy_(impl_->tail_v);
            if (impl_->tail_index.data_ptr() != impl_->tail_storage_index.data_ptr())
                impl_->tail_storage_index.narrow(1, 0, prior).copy_(impl_->tail_index);
        }
        if (queries > 1) {
            if (RecurrentCopyBatch::active()) {
                copy_recurrent_state(impl_->seed_k, impl_->tail_storage_k);
                copy_recurrent_state(impl_->seed_v, impl_->tail_storage_v);
                copy_recurrent_state(impl_->seed_index, impl_->tail_storage_index);
                copy_recurrent_state(impl_->seed_rotated_k, impl_->rotated_tail_k);
                copy_recurrent_state(impl_->seed_rotated_v, impl_->rotated_tail_v);
            } else {
                check(qsa_codec::tq_copy_pending_tail(impl_->committed_tail(), impl_->seeded_tail(), impl_->kv_heads,
                                                      impl_->width, impl_->padded, impl_->index_width,
                                                      mfq_current_cuda_stream()));
            }
            impl_->batch_prepared = true;
        }
    }
}
bool QsaTqCache::advance_graph(int64_t tokens, int64_t attention_rows) {
    if (!impl_->pending_graph)
        return false;
    if (attention_rows != -1 && attention_rows != 0 && attention_rows != 1)
        throw std::invalid_argument("invalid QSA graph attention row count");
    if (tokens != impl_->graph_queries ||
        (tokens == 1 ? impl_->graph_complete != (impl_->tokens % 4 == 3) : impl_->graph_phase != impl_->tokens % 4))
        throw std::logic_error("QSA graph replay changed block phase");
    const auto start = impl_->tokens;
    if (impl_->graph_complete) {
        if (tokens == 1)
            impl_->append_graph_image();
        else
            impl_->append_graph_batch();
    }
    impl_->rollback_start = tokens > 1 ? start : -1;
    impl_->rollback_end = start + tokens;
    impl_->rollback_graph_rows = int(tokens);
    impl_->batch_prepared = false;
    impl_->tokens += tokens;
    const auto remainder = impl_->tokens % 4;
    impl_->tail_k = remainder ? impl_->tail_storage_k.narrow(1, 0, remainder) : Tensor{};
    impl_->tail_v = remainder ? impl_->tail_storage_v.narrow(1, 0, remainder) : Tensor{};
    impl_->tail_index = remainder ? impl_->tail_storage_index.narrow(1, 0, remainder) : Tensor{};
    const bool history_copy =
        attention_rows != 0 && impl_->update_history(attention_rows == 1 ? start + tokens - 1 : start);
    return history_copy || (impl_->ram && impl_->graph_complete);
}
QsaTqCache::Tensor QsaTqCache::forward_pending_graph(const Tensor& q, const Tensor& k, const Tensor& v,
                                                     const Tensor& iq, const Tensor& raw, const Tensor& positions,
                                                     const Tensor& gate, Tensor output, const Pool& pool,
                                                     const Tensor& absolute, const CompletePool& complete_pool,
                                                     const Tensor& quantized_output, const SelectionReady& ready) {
    return impl_->forward_pending_graph(q, k, v, iq, raw, positions, gate, std::move(output), pool, absolute,
                                        complete_pool, quantized_output, ready);
}
QsaTqCache::Tensor QsaTqCache::forward(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& iq,
                                       const Tensor& raw, const Tensor& positions, const Pool& pool, bool history_only,
                                       const Tensor& gate, Tensor output, bool fp16_math,
                                       const Tensor& full_positions) {
    return impl_->forward(q, k, v, iq, raw, positions, pool, history_only, gate, std::move(output), fp16_math,
                          full_positions);
}
QsaRamCache* QsaTqCache::ram() noexcept { return impl_->ram.get(); }
std::size_t QsaTqCache::prefill_host_bytes(std::int64_t end, std::int64_t rows) const {
    const auto& s = *impl_;
    if (!s.ram)
        return 0;
    if (end <= 0 || end > s.maximum || rows <= 0 || rows > end)
        throw std::invalid_argument("invalid QSA host workspace window");
    const auto blocks = (end + 3) / 4;
    const auto descriptors =
        make_contiguous_view(nullptr,
                             std::array<int64_t, 3>{2, blocks, sizeof(qsa_codec::RamBlockView) + sizeof(int32_t)},
                             kUInt8, Device(kCPU))
            .nbytes();
    const auto codec =
        make_contiguous_view(nullptr, std::array<int64_t, 4>{4, rows, s.kv_heads, s.width}, kFloat32, Device(kCPU))
            .nbytes();
    return engine::prefill_budget_add(descriptors, codec);
}
std::optional<QsaRamMemory> QsaTqCache::ram_memory() const {
    if (!impl_->ram)
        return {};
    auto result = impl_->ram->memory();
    if (impl_->raw_index_store)
        result.index_disk = impl_->raw_index_store->stats().disk_bytes;
    return result;
}

std::size_t QsaTqCache::host_indexer_bytes() const {
    const auto& s = *impl_;
    return s.host_indexer ? s.index_codes.nbytes() + s.index_scales.nbytes() + s.index_zero.nbytes() : 0;
}
std::vector<QsaTqCache::Tensor> QsaTqCache::resident_tensors() const {
    const auto& s = *impl_;
    std::vector<Tensor> result{s.ks,
                               s.vs,
                               s.relative,
                               s.views.is_pinned() ? Tensor{} : s.views,
                               s.index_codes,
                               s.index_scales,
                               s.index_zero,
                               s.hits,
                               s.mass,
                               s.tail_storage_k,
                               s.tail_storage_v,
                               s.tail_storage_index,
                               s.rotated_tail_k,
                               s.rotated_tail_v,
                               s.canonical_slab};
    if (s.ram) {
        auto ram = s.ram->resident_tensors();
        result.insert(result.end(), ram.begin(), ram.end());
    } else
        for (const auto& owner : s.owners)
            if (owner)
                result.push_back(owner->payload);
    return result;
}
qsa_codec::AdaptiveCacheStats QsaTqCache::stats() const {
    impl_->finish_history(false);
    return impl_->ram ? impl_->ram->stats() : impl_->cache->stats();
}
std::uint64_t QsaTqCache::ssd_read_bytes() const {
    return (impl_->ram ? impl_->ram->stats() : impl_->cache->stats()).canonical_read_bytes;
}
bool QsaTqCache::supports_session() const { return bool(impl_->ram) || impl_->fixed_precision; }
std::shared_ptr<state::qsa::Session> QsaTqCache::capture_session(std::int64_t count) {
    auto& s = *impl_;
    if (!supports_session() || count <= 0 || count > s.tokens)
        throw std::invalid_argument("Invalid QSA session boundary");
    wait();
    const auto complete = std::size_t(count / 4);
    const auto remainder = count % 4;
    auto state = std::make_shared<state::qsa::Session>();
    state->tokens = count;
    state->heads = s.heads;
    state->kv_heads = s.kv_heads;
    state->width = s.width;
    state->padded = s.padded;
    state->index_width = s.index_width;
    state->ram_bits = s.ram ? s.ram_bits : 8;
    if (s.ram)
        state->kv = s.ram->snapshot(complete);
    else {
        state->kv = std::make_shared<qsa_codec::RamKvSnapshot>();
        state->kv->blocks.reserve(complete);
        const auto fp16 = 2 * std::size_t(s.rows) * 512, affine = 2 * s.canonical_bytes;
        const auto tq4 = 2 * qsa_codec::ram_tq4_image_bytes(std::size_t(s.rows));
        for (std::size_t id = 0; id < complete; ++id) {
            auto owner = std::make_shared<qsa_codec::MicroblockImage>(s.cache->reconstruction_image(id));
            auto image = std::make_shared<qsa_codec::RamKvImage>();
            image->owner = owner;
            image->key = owner->key.data();
            image->value = owner->value.data();
            image->key_bytes = owner->key.size();
            image->value_bytes = owner->value.size();
            image->key_bits = owner->key_bits;
            image->value_bits = owner->value_bits;
            image->key_state_bits = owner->key_state_bits;
            image->value_state_bits = owner->value_state_bits;
            state->kv->blocks.push_back(
                {std::move(image), {}, {fp16, affine, tq4}, 0, 0, qsa_codec::RamKvTier::Affine8});
        }
    }
    state->index.assign(s.index_archive.begin(), s.index_archive.begin() + complete);
    const auto host = [](const Tensor& input) { return input.to(::tyloi::kCPU).contiguous(); };
    if (!remainder)
        return state;
    if (count / 4 == s.tokens / 4 && s.tail_k.defined()) {
        state->tail_keys = host(s.tail_k.narrow(1, 0, remainder));
        state->tail_values = host(s.tail_v.narrow(1, 0, remainder));
        state->tail_index = host(s.tail_index.narrow(1, 0, remainder));
        return state;
    }
    const auto image = s.ram ? s.ram->reconstruction_image(complete) : s.cache->reconstruction_image(complete);
    std::vector<std::uint8_t> data = image.key;
    data.insert(data.end(), image.value.begin(), image.value.end());
    auto bytes = upload(data.data(), data.size(), s.options);
    qsa_codec::TqBlockView record{bytes.data_ptr<std::uint8_t>(), bytes.data_ptr<std::uint8_t>() + image.key.size(),
                                  qsa_codec::tq_precision_flags(image.key_bits, image.key_state_bits),
                                  qsa_codec::tq_precision_flags(image.value_bits, image.value_state_bits)};
    auto view = upload(&record, sizeof(record), s.options);
    auto km = ::tyloi::cuda::empty({s.rows, 256}, s.options.dtype(::tyloi::kFloat32)),
         vm = ::tyloi::cuda::empty_like(km);
    auto k = ::tyloi::cuda::empty({1, 4, s.kv_heads, s.width}, s.options.dtype(::tyloi::kFloat32)),
         v = ::tyloi::cuda::empty_like(k);
    check(qsa_codec::tq_decode_modes(view.data_ptr<qsa_codec::TqBlockView>(), km.data_ptr<float>(),
                                     vm.data_ptr<float>(), s.relative.data_ptr<std::uint16_t>(), 1, s.kv_heads,
                                     s.padded, mfq_current_cuda_stream()));
    check(qsa_codec::tq_restore_modes(km.data_ptr<float>(), vm.data_ptr<float>(), s.ks.data_ptr<float>(),
                                      s.vs.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), 1, s.kv_heads,
                                      s.width, s.padded, mfq_current_cuda_stream()));
    state->tail_keys = host(k.narrow(1, 0, remainder));
    state->tail_values = host(v.narrow(1, 0, remainder));
    const auto index = s.index_archive.at(complete)->read();
    if (index->size() != s.index_archive_bytes())
        throw std::runtime_error("QSA snapshot raw index length changed");
    auto raw = ::tyloi::cuda::empty({1, 4, s.index_width}, s.options.device(::tyloi::kCPU).dtype(::tyloi::kFloat16));
    std::memcpy(raw.data_ptr(), index->data(), 8 * s.index_width);
    state->tail_index = raw.to(::tyloi::kFloat32).narrow(1, 0, remainder).contiguous();
    return state;
}
std::size_t QsaTqCache::fresh_session_growth(std::int64_t count) const {
    const auto& s = *impl_;
    std::size_t bytes = 0;
    const auto add = [&](const Tensor& tensor, bool indexer = false) {
        if (!tensor.defined() || (indexer ? s.initial_host_indexer : tensor.is_pinned()))
            return;
        const auto size = std::size_t(tensor.numel()) * tensor.element_size();
        if (bytes > std::numeric_limits<std::size_t>::max() - size)
            throw std::overflow_error("QSA session allocation size overflow");
        bytes += size;
    };
    for (const auto* tensor : {&s.index_codes, &s.index_scales, &s.index_zero})
        add(*tensor, true);
    for (const auto* tensor : {&s.ks, &s.vs, &s.relative, &s.views, &s.hits, &s.mass, &s.tail_storage_k,
                               &s.tail_storage_v, &s.tail_storage_index, &s.rotated_tail_k, &s.rotated_tail_v,
                               &s.pending_modes_k, &s.pending_modes_v, &s.pending_k, &s.pending_v})
        add(*tensor);
    if (s.ram)
        for (const auto& tensor : s.ram->resident_tensors())
            add(tensor);
    else if (s.fixed_precision && count > 0) {
        if (count > s.maximum)
            throw std::invalid_argument("QSA restore exceeds context capacity");
        bytes = engine::prefill_budget_add(bytes,
                                           engine::prefill_budget_mul(std::size_t(count / 4), 2 * s.canonical_bytes));
    }
    return bytes;
}
std::size_t QsaTqCache::session_bytes(std::int64_t count) const {
    const auto& s = *impl_;
    if (!supports_session() || count <= 0 || count > s.tokens)
        return 0;
    const auto blocks = std::size_t(count / 4);
    const auto per_block = 2 * std::size_t(s.rows) * 512 + s.index_archive_bytes() +
                           sizeof(qsa_codec::RamKvSnapshotBlock) + sizeof(state::qsa::IndexArchive) +
                           sizeof(std::shared_ptr<state::qsa::IndexArchive>);
    if (blocks && per_block > std::numeric_limits<std::size_t>::max() / blocks)
        throw std::overflow_error("QSA session size overflow");
    const auto payload = blocks * per_block;
    if (payload > std::numeric_limits<std::size_t>::max() - sizeof(state::qsa::Session))
        throw std::overflow_error("QSA session size overflow");
    const auto bytes = payload + sizeof(state::qsa::Session);
    const auto tail = std::size_t(count % 4) * (2 * std::size_t(s.kv_heads) * s.width + s.index_width) * sizeof(float);
    if (bytes > std::numeric_limits<std::size_t>::max() - tail)
        throw std::overflow_error("QSA session size overflow");
    return bytes + tail;
}
void QsaTqCache::validate_session(const state::qsa::Session& state, std::int64_t count) const {
    const auto& s = *impl_;
    if (!supports_session() || count <= 0 || state.tokens != count || count > s.maximum || state.heads != s.heads ||
        state.kv_heads != s.kv_heads || state.width != s.width || state.padded != s.padded ||
        state.index_width != s.index_width || state.ram_bits != (s.ram ? s.ram_bits : 8) || !state.kv ||
        state.kv->blocks.size() != std::size_t(count / 4) || state.index.size() != state.kv->blocks.size())
        throw std::invalid_argument("Incompatible RAM QSA session geometry");
    for (const auto& index : state.index) {
        if (!index)
            throw std::runtime_error("Missing QSA snapshot index archive");
        if (index->resident) {
            if (index->resident->size() != s.index_archive_bytes())
                throw std::runtime_error("Incompatible QSA snapshot index archive length");
        } else if (index->source) {
            if (index->bytes != s.index_archive_bytes())
                throw std::runtime_error("Incompatible QSA snapshot index archive length");
            index->source->validate(index->offset, index->bytes);
        } else if (!index->store || !index->block ||
                   tyloi::cache::QsaKvStore::block_bytes(index->block) != s.index_archive_bytes()) {
            throw std::runtime_error("Incompatible QSA snapshot index archive backing");
        }
    }
    const auto remainder = count % 4;
    if (remainder &&
        (!state.tail_keys.defined() || !state.tail_values.defined() || !state.tail_index.defined() ||
         state.tail_keys.dim() != 4 || state.tail_values.dim() != 4 || state.tail_index.dim() != 3 ||
         state.tail_keys.size(0) != 1 || state.tail_keys.size(1) != remainder ||
         state.tail_keys.size(2) != s.kv_heads || state.tail_keys.size(3) != s.width ||
         state.tail_values.sizes() != state.tail_keys.sizes() || state.tail_index.size(0) != 1 ||
         state.tail_index.size(1) != remainder || state.tail_index.size(2) != s.index_width ||
         state.tail_keys.scalar_type() != ::tyloi::kFloat32 || state.tail_values.scalar_type() != ::tyloi::kFloat32 ||
         state.tail_index.scalar_type() != ::tyloi::kFloat32 ||
         state.tail_keys.device() != ::tyloi::Device(::tyloi::kCPU) ||
         state.tail_values.device() != ::tyloi::Device(::tyloi::kCPU) ||
         state.tail_index.device() != ::tyloi::Device(::tyloi::kCPU)))
        throw std::invalid_argument("Incompatible RAM QSA session tail");
}
std::shared_ptr<void> QsaTqCache::reserve_session_restore(const state::qsa::Session& state) {
    validate_session(state, state.tokens);
    if (!impl_->ram)
        return {};
    const bool borrow = std::any_of(state.kv->blocks.begin(), state.kv->blocks.end(),
                                    [](const auto& block) { return block.backing && block.backing->source; });
    return impl_->ram->reserve_restore(*state.kv, borrow);
}
void QsaTqCache::restore_session(const state::qsa::Session& state, bool borrow_prefix) {
    validate_session(state, state.tokens);
    auto& s = *impl_;
    std::optional<PinnedAllocationScope> required_pinned;
    if (const auto link = Executor::current().budget_link().lock(); link && link->value)
        required_pinned.emplace(
            s.device, [link](std::size_t bytes) { return link->value ? link->value->reclaim_host_pinning(bytes) : 0; });
    const auto count = state.tokens, remainder = count % 4;
    s.truncate(0);
    try {
        const auto stride = std::size_t(s.index_width + 2) * 2;
        const auto step = std::max<std::size_t>(1, std::min(state.index.size(), (2U << 20) / stride));
        auto staging = ::tyloi::cuda::empty({int64_t(step * stride)},
                                            s.options.device(::tyloi::kCPU).dtype(::tyloi::kUInt8).pinned_memory(true));
        std::size_t begin = 0, filled = 0;
        const auto flush = [&] {
            if (!filled)
                return;
            const auto* input = staging.data_ptr<std::uint8_t>();
            const auto n = filled;
            const auto code_bytes = sizeof(std::int16_t) * s.index_width;
            auto* codes = s.index_codes.data_ptr<std::int16_t>() + begin * s.index_width;
            auto* scales = s.index_scales.data_ptr<std::uint16_t>() + begin;
            auto* zero = s.index_zero.data_ptr<std::int16_t>() + begin;
            if (s.host_indexer) {
                for (std::size_t row = 0; row < n; ++row) {
                    const auto* record = input + row * stride;
                    std::memcpy(codes + row * s.index_width, record, code_bytes);
                    std::memcpy(scales + row, record + code_bytes, sizeof(*scales));
                    std::memcpy(zero + row, record + code_bytes + sizeof(*scales), sizeof(*zero));
                }
            } else {
                const auto stream = mfq_current_cuda_stream();
                check(
                    cudaMemcpy2DAsync(codes, code_bytes, input, stride, code_bytes, n, cudaMemcpyHostToDevice, stream));
                check(cudaMemcpy2DAsync(scales, sizeof(*scales), input + code_bytes, stride, sizeof(*scales), n,
                                        cudaMemcpyHostToDevice, stream));
                check(cudaMemcpy2DAsync(zero, sizeof(*zero), input + code_bytes + sizeof(*scales), stride,
                                        sizeof(*zero), n, cudaMemcpyHostToDevice, stream));
                check(cudaStreamSynchronize(stream));
            }
            begin += filled;
            filled = 0;
        };
        tyloinfer::ScopedFileReadWindow reads(borrow_prefix);
        const auto restore_index = [&](std::size_t id) {
            // KV and its index archive are adjacent on disk. Reuse that window,
            // but do not prefetch unneeded KV when the block remains SSD-only.
            tyloinfer::ScopedFileReadWindow index_reads(false);
            if (!state.index[id])
                throw std::runtime_error("Missing QSA snapshot index archive");
            auto* destination = staging.data_ptr<std::uint8_t>() + filled * stride;
            if (borrow_prefix) {
                state.index[id]->read_slice_into(8 * s.index_width, destination, stride, s.index_archive_bytes());
                s.index_archive.push_back(state.index[id]);
            } else {
                const auto bytes = state.index[id]->read();
                if (bytes->size() != s.index_archive_bytes())
                    throw std::runtime_error("Incompatible QSA snapshot index archive length");
                std::memcpy(destination, bytes->data() + 8 * s.index_width, stride);
                s.save_index(std::vector<std::uint8_t>(*bytes));
            }
            if (++filled == step)
                flush();
        };
        if (s.ram)
            s.ram->restore(*state.kv, borrow_prefix, restore_index);
        else {
            std::vector<qsa_codec::MicroblockImage> images;
            for (std::size_t id = 0; id < state.kv->blocks.size(); ++id) {
                auto image = state.kv->blocks[id].read();
                if (image.key_bits != qsa_codec::affine8_tag || image.value_bits != qsa_codec::affine8_tag ||
                    image.key.size() != s.canonical_bytes || image.value.size() != s.canonical_bytes)
                    throw std::invalid_argument("Resident INT8 prefix has a different block precision");
                images.push_back(std::move(image));
                restore_index(id);
                if (images.size() == 128 || id + 1 == state.kv->blocks.size()) {
                    const auto token_begin = (id + 1 - images.size()) * 4;
                    s.cache->append_batch(std::move(images), token_begin);
                    images.clear();
                    s.drain();
                }
            }
        }
        flush();
        s.tokens = count;
        s.pending_graph = false;
        s.graph_image.reset();
        s.clear_observations();
        if (remainder) {
            s.tail_k = s.tail_storage_k.narrow(1, 0, remainder);
            s.tail_v = s.tail_storage_v.narrow(1, 0, remainder);
            s.tail_index = s.tail_storage_index.narrow(1, 0, remainder);
            s.tail_k.copy_(state.tail_keys);
            s.tail_v.copy_(state.tail_values);
            s.tail_index.copy_(state.tail_index);
            check(qsa_codec::tq_prepare_modes(
                s.tail_k.data_ptr(), s.tail_v.data_ptr(), false, s.ks.data_ptr<float>(), s.vs.data_ptr<float>(),
                s.pending_modes_k.data_ptr<float>(), s.pending_modes_v.data_ptr<float>(),
                s.pending_k.data_ptr<std::uint16_t>(), s.pending_v.data_ptr<std::uint16_t>(), int(remainder),
                s.kv_heads, s.width, s.padded, mfq_current_cuda_stream(), s.rotated_tail_k.data_ptr<float>(),
                s.rotated_tail_v.data_ptr<float>()));
            s.publish_pending(s.pending_k, s.pending_v, count / 4);
        }
    } catch (...) {
        // A failed companion read can follow already published KV batches.
        // Keep an empty, retryable cache even though tokens was still zero.
        try {
            if (s.ram)
                s.ram->truncate(0);
            else
                s.truncate(0);
        } catch (...) {
        }
        s.index_archive.clear();
        s.tokens = 0;
        s.pending_graph = false;
        s.graph_image.reset();
        s.tail_k = {};
        s.tail_v = {};
        s.tail_index = {};
        throw;
    }
}
} // namespace tyloi::cuda
