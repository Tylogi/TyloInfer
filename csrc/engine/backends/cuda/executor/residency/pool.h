#pragma once

#include "engine/memory/host.h"
#include "engine/weights/moe/metrics.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tyloi {

namespace tensor {
struct Device;
}
namespace tensor {
struct TensorStorage;
}

namespace weights {

struct ExpertStartupProfile;

class PrefillRouteJournal;
// Written ranges from the workspace owner, sorted by address and coalesced.
using WorkspaceRegions = std::span<const std::pair<void*, std::size_t>>;

// Physical expert storage serves the common budget. Each pool describes its
// backing and implements the requested allocation or eviction.
class RoutedWeightPool : public memory::HostCache {
  public:
    virtual std::size_t budget() const = 0;
    virtual std::size_t resident_bytes() const = 0;
    virtual std::size_t cache_demand() const = 0;
    virtual std::size_t uncovered_bytes(tensor::Device device) const = 0;
    virtual void require_resident(tensor::Device device) = 0;
    virtual bool has_streamed_sources() const = 0;
    virtual void resize(std::size_t bytes, bool remember_displaced) = 0;
    virtual std::size_t lendable_bytes(tensor::Device device) const = 0;
    virtual std::vector<std::shared_ptr<tensor::TensorStorage>> take_workspace(tensor::Device device,
                                                                               std::size_t bytes) = 0;
    // A missing write set means the loan retired after an interrupted request.
    virtual void return_workspace(std::optional<WorkspaceRegions> writes,
                                  const PrefillRouteJournal* hint = nullptr) = 0;
    virtual void reclaim_device(tensor::Device device, std::size_t free_bytes, bool remember_displaced) = 0;
    virtual void prime_sources(tensor::Device device, std::size_t workspace, const ExpertStartupProfile&) = 0;
    virtual void restore_decode(tensor::Device device, std::size_t workspace, bool restore_displaced) = 0;
    virtual bool admission_due() = 0;
    virtual void admit_routes(tensor::Device device, std::size_t workspace) = 0;
    std::size_t reclaim_duplicates(std::size_t bytes) override = 0;
    virtual void share_host_budget(std::size_t bytes) = 0;
    virtual bool set_learning(bool enabled) = 0;
    virtual void begin_route_warmup() = 0;
    virtual void end_route_warmup() noexcept = 0;
    virtual void attach_prefill(PrefillRouteJournal&) = 0;
    virtual void detach_prefill(const PrefillRouteJournal&) noexcept = 0;
    virtual void finish_prefill(PrefillRouteJournal&, std::span<const std::uint8_t> accepted) = 0;
    virtual void begin_routes(int rows) = 0;
    virtual void commit_routes(std::span<const std::uint8_t> keep, bool single_sequence) = 0;
    virtual void discard_routes() noexcept = 0;
    virtual std::uint64_t streamed_bytes() const = 0;
    virtual RoutedTimings timings() const { return {}; }
    virtual ExpertActivitySnapshot expert_activity() const { return {}; }
    virtual std::vector<std::pair<std::string, double>> metrics() const = 0;

  protected:
    bool can_refine_startup_prefill(bool active_prompt, bool learning, bool borrowed) const noexcept {
        return active_prompt && learning && !borrowed && !observed_prefill_;
    }
    // Only a committed prompt disables refinement of startup resident groups.
    bool observed_prefill_ = false;
};

} // namespace weights
} // namespace tyloi
