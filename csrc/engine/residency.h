#pragma once

#include "engine/weights/layout/placement.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/weights/moe/metrics.h"
#include "engine/weights/moe/spec.h"
#include "engine/weights/source/source.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::weights {
// A prefill miss can fill space already available to experts. Any eviction
// needed for prefill is decided by the shared workspace budget beforehand.
class PrefillExpertResidency {
  public:
    explicit PrefillExpertResidency(bool enabled = true) noexcept : previous_(active_) { active_ = enabled; }
    ~PrefillExpertResidency() { active_ = previous_; }
    PrefillExpertResidency(const PrefillExpertResidency&) = delete;
    PrefillExpertResidency& operator=(const PrefillExpertResidency&) = delete;

    static bool active() noexcept { return active_; }

  private:
    bool previous_;
    inline static thread_local bool active_ = false;
};

struct DenseProjections;
struct Loader;
class RoutedExpertCache;
} // namespace tyloi::weights
namespace tyloi {
// The owner drains consumers and enters the target device scope before workspace operations.
class Residency {
  public:
    struct Routing {
        bool shared_slots = false;
        bool needs_expert_staging = false;
        bool storage_misses = false;
    };
    enum class Stage { loaded, decode, graph_installed, snapshot, graph_warmup };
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
        void begin(Residency& cache, int rows);
        // Zero rows pause learning when the prefill cannot publish a complete sample.
        void begin_prefill(Residency& cache, int rows);
        bool begin_prefill(Residency& cache, std::span<const int> request_rows);
        void detach_prefill() noexcept;
        void inherit_prefill_displacements(Routes& preceding) noexcept;
        void finish_loan(weights::Loan& loan) const;
        void finish_prefill(bool complete);
        void finish_prefill(std::span<const std::uint8_t> accepted);
        void resolve(int rows, bool cancelled);
        void resolve(std::span<const std::uint8_t> keep);

      private:
        void commit(std::span<const std::uint8_t> keep, bool single_sequence);
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // Instantiate on the serialized request owner, around preparation/compute.
    // The cache outlives the guard. Workers do not inherit this authority.
    class PinnedRecovery {
      public:
        PinnedRecovery(Residency& cache, tensor::Device device);
        ~PinnedRecovery();
        PinnedRecovery(const PinnedRecovery&) = delete;
        PinnedRecovery& operator=(const PinnedRecovery&) = delete;

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class Warmup {
      public:
        Warmup(Residency& cache, bool suspend_residency);
        ~Warmup();
        Warmup(const Warmup&) = delete;
        Warmup& operator=(const Warmup&) = delete;
        Warmup(Warmup&&) = delete;
        Warmup& operator=(Warmup&&) = delete;
        void drain();
        void release(tensor::Device device, bool decode);

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class Priority {
      public:
        Priority(Residency& cache, int first, int last);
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
        PrefillReservation(Residency& cache, tensor::Device device, std::size_t workspace);
        ~PrefillReservation();
        PrefillReservation(const PrefillReservation&) = delete;
        PrefillReservation& operator=(const PrefillReservation&) = delete;

      private:
        Residency* cache_ = nullptr;
        std::size_t previous_ = 0;
    };

    class SourceRegistration {
      public:
        ~SourceRegistration() {
            if (cache_)
                cache_->rollback_source_registration(routed_, tq_);
        }
        SourceRegistration(const SourceRegistration&) = delete;
        SourceRegistration& operator=(const SourceRegistration&) = delete;
        void commit() {
            if (cache_)
                cache_->commit_source_registration(routed_);
            cache_ = nullptr;
        }

      private:
        friend class Residency;
        SourceRegistration(Residency& cache, std::optional<std::size_t> routed, std::optional<std::size_t> tq) noexcept
            : cache_(&cache), routed_(routed), tq_(tq) {}
        Residency* cache_;
        std::optional<std::size_t> routed_, tq_;
    };

    Residency();
    ~Residency();
    Residency(const Residency&) = delete;
    Residency& operator=(const Residency&) = delete;

    void begin_load(bool adaptive_routes = true);
    // On the serialized execution owner, stage new source registrations before
    // making the new weights available to inference. Failed loads unwind first.
    SourceRegistration begin_source_registration();
    void configure(std::size_t bytes, const weights::CachePolicy& policy, bool preload,
                   const std::string& profile_path);
    std::vector<std::pair<std::string, double>> metrics() const;
    /** Print the shared routed-weight cache statistics. */
    void report(std::ostream& output) const;
    Activity activity() const;
    weights::RoutedTimings routed_timings() const;
    weights::ExpertActivitySnapshot expert_activity() const;
    std::size_t budget() const;
    std::size_t minimum() const;
    bool empty() const;
    Routing routing() const;
    bool has_full_routed_residency() const;
    bool needs_finalize() const;
    void finalize(std::size_t reserve = 0, std::size_t kv_charge = 0);
    void resize(std::size_t bytes);
    std::size_t reserve(std::size_t bytes);
    std::size_t reclaim_host_duplicates(std::size_t bytes);
    std::size_t reserve_host_capacity(std::size_t free_bytes);
    void reserve_host_pinning(tensor::Device device, std::size_t pending_bytes);
    // Required execution storage can return idle optional pinning at its owner boundary.
    std::size_t reclaim_host_pinning(std::size_t bytes);
    void share_host(std::size_t free_bytes);
    void drain() const;
    void finish_exchange() const;
    /** Start admission now, or leave an already scheduled submission in flight. */
    void admit_routes(tensor::Device device, bool defer_scheduled = false);
    /** Wait for scheduled host submission; device copies publish readiness per layer. */
    void finish_route_admission() const;
    void schedule_route_admission(tensor::Device device);
    void retire_prefill();
    void discard_prefill();
    void settle();
    void trace(const char* boundary, bool wait, const weights::Source* source);
    void release_workspace(std::size_t required_available = std::numeric_limits<std::size_t>::max(),
                           const char* reason = nullptr);
    void clear_workspace() noexcept;
    PrefillBudget prefill_budget(bool allow_borrow) const;
    void workspace(std::size_t bytes);
    void register_dense(const std::shared_ptr<weights::DenseProjections>& projections);
    bool has_dense_projections() const noexcept;
    bool has_borrowed_dense() const noexcept;
    // A checkpoint from dense_bytes_borrowed limits rollback to new loans.
    std::size_t borrowed_dense_bytes(tensor::Device device, std::uint64_t borrowed_after = 0) const noexcept;
    std::uint64_t dense_bytes_borrowed() const noexcept;
    void borrow_dense(tensor::Device device, std::size_t required, std::size_t reserved_ram,
                      const std::function<void(std::size_t)>& reserve_ram,
                      const std::filesystem::path& paused_spill_directory = {});
    void restore_dense(tensor::Device device, std::size_t reserve, std::uint64_t borrowed_after = 0);
    void request(bool retire_decode);
    std::size_t storage_workspace_reserve() const;
    bool lend_decode_storage(std::size_t workspace);
    // A decode admission may provide the still-unmaterialized workspace and
    // growth allowance. Callers without an admitted shape retain the startup allowance.
    void prepare(Stage stage, tensor::Device device, const weights::Source* source,
                 std::optional<std::size_t> admitted_workspace = std::nullopt);
    bool supports_graph_residency_restore(tensor::Device device) const;
    // Reserve execution headroom without admitting experts or consuming route history.
    bool reserve_graph_residency(tensor::Device device, std::size_t transient, std::size_t pending = 0);
    bool restore_graph_residency(tensor::Device device, std::size_t transient);
    void prepare_kv();
    weights::KvRegion lend_kv(const tensor::Tensor& backing, std::int64_t capacity, std::size_t row_bytes, bool prefix,
                              std::int64_t ratio = 1);
    weights::KvRegion lend_kv(const tensor::Tensor& arena);
    void commit_kv();
    void protect_kv(std::int64_t end);
    KvMetrics kv_metrics() const;
    void retire_decode();
    void reset() noexcept;

  private:
    struct Resources;
    std::unique_ptr<Resources> data_;
    bool source_registration_active_ = false;
    friend struct weights::Loader;
    friend class weights::Loan;
    void commit_source_registration(std::optional<std::size_t> routed);
    void rollback_source_registration(std::optional<std::size_t> routed, std::optional<std::size_t> tq) noexcept;
    tensor::Tensor experts(const weights::Source& source, const std::string& name, int layer, const std::string& role);
    /** Prepare an expert loan for the requesting owner. */
    void lend(weights::Loan& loan);
    /** Load routed TQ weights using the cache's resources. */
    tensor::Tensor routed_tq(const weights::Source& source, const std::string& name,
                             const weights::ParallelConfig& parallel, bool permanent, bool host_only = false);
    /** Load routed TQ weights with the caller's expected logical geometry. */
    tensor::Tensor routed_tq(const weights::Source& source, const std::string& name,
                             const weights::ParallelConfig& parallel, std::int64_t experts, std::int64_t output,
                             std::int64_t input, bool permanent, bool host_only = false);
    std::shared_ptr<weights::RoutedExpertCache> routed_cache();
    tensor::Tensor routed_gguf(const weights::Source& source, const std::string& name, tensor::Device target,
                               bool permanent, bool host_only = false);
    tensor::Tensor routed_float(const weights::Source& source, const weights::TensorMetadata& record,
                                weights::Source::TensorReader read, tensor::ScalarType dtype, tensor::Device target,
                                bool host_only = false, std::span<const std::int64_t> expected = {});
    tensor::Tensor routed_matrix(const weights::Source& source, const weights::TensorMetadata& record,
                                 tensor::Device target, bool host_only = false,
                                 std::span<const std::int64_t> expected = {});
    void restore_workspace(std::size_t reserve_bytes, const weights::Source* source);
    void reclaim_graph_residency(tensor::Device device, std::size_t reserve, bool refill);
    void resize_budget(std::size_t bytes, bool preserve_fixed_capacity = false);
    bool join_route_admission() const;
    void run_route_admission(tensor::Device device, std::size_t reserve);
    std::size_t prefill_workspace_capacity() const noexcept;
    void append_workspace_metrics(std::vector<std::pair<std::string, double>>& metrics) const;
    void retire();
};
} // namespace tyloi
