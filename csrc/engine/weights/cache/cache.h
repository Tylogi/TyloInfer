#pragma once

#include "engine/weights/loader.h"
#include "engine/weights/moe/options.h"
#include "engine/weights/cache/workspace.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <iosfwd>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::engine { class Budget; }

namespace tyloi::weights {
struct DenseProjections;
// The owner drains consumers and enters the target device scope before workspace operations.
class Cache {
public:
    struct Routing {
        bool shared_slots = false;
        bool needs_expert_staging = false;
        bool storage_misses = false;
    };
    enum class Stage { loaded, decode, graph_installed, snapshot };
    struct PrefillBudget {
        std::size_t reserve_bytes = 0;
        std::size_t lendable_bytes = 0;
        std::size_t transfer_bytes = 0;
        bool routed_loan_enabled = false;
    };
    struct Activity {
        std::uint64_t streamed_bytes = 0;
        std::uint64_t graph_captures = 0;
    };
    struct KvMetrics {
        std::size_t bytes = 0;
        std::uint64_t hit_bytes = 0;
        double lookup_us = 0;
    };

    class Routes {
    public:
        Routes() noexcept;
        Routes(Routes&&) noexcept;
        ~Routes();
        Routes(const Routes&) = delete;
        Routes& operator=(const Routes&) = delete;
        Routes& operator=(Routes&&) = delete;
        void begin(Cache& cache, int rows);
        // Zero rows pause learning when the prefill cannot publish a complete sample.
        void begin_prefill(Cache& cache, int rows);
        bool begin_prefill(Cache& cache, std::span<const int> request_rows);
        void detach_prefill() noexcept;
        void inherit_prefill_displacements(Routes& preceding) noexcept;
        void finish_loan(Loan& loan) const;
        void finish_prefill(bool complete);
        void finish_prefill(std::span<const std::uint8_t> accepted);
        void resolve(int rows, bool cancelled);
        void resolve(std::span<const std::uint8_t> keep);
    private:
        void commit(std::span<const std::uint8_t> keep, bool single_sequence);
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class Warmup {
    public:
        Warmup(Cache& cache, bool suspend_residency);
        ~Warmup();
        Warmup(const Warmup&) = delete;
        Warmup& operator=(const Warmup&) = delete;
        Warmup(Warmup&&) = delete;
        Warmup& operator=(Warmup&&) = delete;
        void drain();
        void release(Device device, bool decode);
    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class Priority {
    public:
        Priority(Cache& cache, int first, int last);
        ~Priority();
        Priority(const Priority&) = delete;
        Priority& operator=(const Priority&) = delete;
        Priority(Priority&&) = delete;
        Priority& operator=(Priority&&) = delete;
        void finish();
    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class PrefillReservation {
    public:
        PrefillReservation(Cache& cache, Device device, std::size_t workspace);
        ~PrefillReservation();
        PrefillReservation(const PrefillReservation&) = delete;
        PrefillReservation& operator=(const PrefillReservation&) = delete;
    private:
        Cache* cache_ = nullptr;
        std::size_t previous_ = 0;
    };

    Cache();
    ~Cache();
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;

    Loader loader(const source::Source& source, Loader::Options options, Loader::Placement placement);
    void begin_load(bool adaptive_routes = true);
    void configure(std::size_t bytes, const CachePolicy& policy, bool preload,
        const std::string& profile_path);
    std::vector<std::pair<std::string, double>> metrics() const;
    /** Print the existing expert-cache statistics when that cache is configured. */
    void report(std::ostream& output) const;
    Activity activity() const;
    std::size_t budget() const;
    std::size_t minimum() const;
    bool empty() const;
    Routing routing() const;
    /** Report whether registered legacy experts completed preloading. */
    bool legacy_experts_resident() const;
    bool needs_finalize() const;
    void finalize(std::size_t reserve = 0, std::size_t kv_charge = 0);
    void resize(std::size_t bytes);
    std::size_t reserve(std::size_t bytes);
    std::size_t reclaim_host_duplicates(std::size_t bytes);
    std::size_t reserve_host_capacity(std::size_t free_bytes);
    void share_host(std::size_t free_bytes);
    void drain() const;
    void finish_exchange() const;
    /** Start admission now, or leave an already scheduled submission in flight. */
    void admit_routes(Device device, bool defer_scheduled = false);
    /** Wait for scheduled host submission; device copies publish readiness per layer. */
    void finish_route_admission() const;
    void schedule_route_admission(Device device);
    void retire_prefill();
    void discard_prefill();
    void settle();
    void trace(const char* boundary, bool wait, const source::Source* source);
    void release_workspace(std::size_t required_available =
        std::numeric_limits<std::size_t>::max(), const char* reason = nullptr);
    void clear_workspace() noexcept;
    PrefillBudget prefill_budget(bool allow_borrow) const;
    void workspace(std::size_t bytes);
    void register_dense(const std::shared_ptr<DenseProjections>& projections);
    bool has_dense_projections() const noexcept;
    bool has_borrowed_dense() const noexcept;
    std::size_t borrowed_dense_bytes(Device device) const noexcept;
    std::uint64_t dense_bytes_borrowed() const noexcept;
    void borrow_dense(Device device, std::size_t required, std::size_t reserved_ram,
        const std::function<void(std::size_t)>& reserve_ram);
    void restore_dense(Device device, std::size_t reserve);
    void request(bool retire_decode);
    std::size_t storage_workspace_reserve() const;
    bool lend_decode_storage(std::size_t workspace);
    // A decode admission may provide the still-unmaterialized workspace and
    // growth allowance. Callers without an admitted shape retain the startup allowance.
    void prepare(Stage stage, Device device, const source::Source* source,
        std::optional<std::size_t> admitted_workspace = std::nullopt);
    bool supports_graph_residency_restore(Device device) const;
    bool restore_graph_residency(Device device, std::size_t transient);
    void prepare_kv();
    KvRegion lend_kv(const Tensor& backing, std::int64_t capacity, std::size_t row_bytes,
        bool prefix, std::int64_t ratio = 1);
    KvRegion lend_kv(const Tensor& arena);
    void commit_kv();
    void protect_kv(std::int64_t end);
    KvMetrics kv_metrics() const;
    void bind(engine::Budget& budget, Device device, bool predictor);
    void unbind() noexcept;
    void retire_decode();
    void reset() noexcept;

private:
    struct Resources;
    std::unique_ptr<Resources> data_;
    friend struct Loader;
    friend class Loan;
    Tensor experts(const source::Source& source, const std::string& name,
        int layer, const std::string& role);
    /** Prepare an expert loan for the requesting owner. */
    void lend(Loan& loan);
    /** Load routed TQ weights using the cache's resources. */
    Tensor routed_tq(const source::Source& source, const std::string& name,
        const ParallelConfig& parallel);
    /** Load routed TQ weights with the caller's expected logical geometry. */
    Tensor routed_tq(const source::Source& source, const std::string& name,
        const ParallelConfig& parallel, std::int64_t experts,
        std::int64_t output, std::int64_t input);
    Tensor routed_gguf(const source::Source& source, const std::string& name, Device target);
    void restore_workspace(std::size_t reserve_bytes, const source::Source* source);
    void resize_budget(std::size_t bytes, bool preserve_fixed_capacity = false);
    bool join_route_admission() const;
    void run_route_admission(Device device, std::size_t reserve);
    std::size_t prefill_workspace_capacity() const noexcept;
    void append_workspace_metrics(std::vector<std::pair<std::string, double>>& metrics) const;
    void retire();
};
} // namespace tyloi::weights
