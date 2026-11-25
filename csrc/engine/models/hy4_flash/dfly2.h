#pragma once

#include "engine/models/common/mtp.h"

#include <filesystem>
#include <functional>

struct RopeCache;

namespace tyloi {
class ModelSource;
namespace weights { struct Loader; }
}

namespace tyloi::models::hy4_flash {

struct Config;

struct Dfly2 : Mtp {
    using History = std::pair<DenseTensor, DenseTensor>;
    using Gather = std::function<History(std::int64_t, std::int64_t, std::int64_t, std::int64_t)>;
    virtual std::unique_ptr<MtpState> bind(Gather) const = 0;
    virtual std::span<const std::int64_t> index_layers() const = 0;
    virtual std::int64_t recent_window() const = 0;
};

std::unique_ptr<Dfly2> load_dfly2(const CausalModel& model, const Config& config, const RopeCache& rope,
    const ModelSource& source, const weights::Loader& weights, const std::filesystem::path& path);

} // namespace tyloi::models::hy4_flash
