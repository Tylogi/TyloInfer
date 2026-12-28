#include "gguf_prefill_fusion_cases.h"
#include "engine/error.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/residency.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/weights/loader.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/weights/source/source.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tyloi::cuda::test {

void verify_routed_ssd_policy(Device device, const source::Source& source) {
    struct Setting {
        const char* key;
        std::optional<std::string> previous;
        Setting(const char* name, const char* value) : key(name), previous(env_value(name)) {
            if (value)
                env_set(key, value);
            else
                env_clear(key);
        }
        ~Setting() {
            if (previous)
                env_set(key, previous->c_str());
            else
                env_clear(key);
        }
    };
    const Setting workspace("TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB", "0");
    const auto& tensor = source.tensors().front();
    const auto& shape = tensor.shape.value();
    const auto full_budget = std::to_string(tensor.nbytes);
    const auto verify = [&](const char* ssd, bool fits_in_ram) {
        const Setting stream_experts("TYLOINFER_MOE_SSD_EXPERTS", ssd);
        const Setting host_budget("TYLOINFER_MOE_HOST_CACHE_BYTES", fits_in_ram ? full_budget.c_str() : "1");
        Residency cache;
        cache.begin_load();
        cache.configure(0, {}, false, {});
        const auto loader = tyloi::weights::Loader(source, cache, {}, {.target = device});
        const auto weight = loader.routed(tensor.name, 0, shape.at(0), shape.at(1), shape.at(2));
        const auto bank = weights::expert_images(weight, device);
        if (!bank || !bank->cache || bank->resident.defined())
            throw std::runtime_error("SSD policy fixture requires checkpoint-backed expert images");
        const auto& pool = bank->cache;
        const auto reads = [&] {
            const auto metrics = pool->metrics();
            for (const auto& [name, value] : metrics)
                if (name == "ssd_expert_read_count")
                    return value;
            throw std::runtime_error("routed source read counter is missing");
        };
        cache.resize(0);
        cache.finalize(0);
        bool rejected = false;
        try {
            cache.prepare(Residency::Stage::loaded, device, nullptr);
        } catch (const ResourceExhausted& error) {
            if (std::string_view(error.what()).find("routed expert residency required") == std::string_view::npos)
                throw;
            rejected = true;
        }
        if (rejected != (ssd && !fits_in_ram))
            throw std::runtime_error("routed cache ignored the explicit SSD expert policy during startup");
        if (rejected)
            return;
        if (fits_in_ram && (!reads() || pool->uncovered_bytes(device)))
            throw std::runtime_error("disabling SSD experts prevented initial checkpoint reads");

        if (fits_in_ram)
            return;
        constexpr std::int64_t expert = 0;
        const auto before = reads();
        auto image = pool->prepare(*bank, {&expert, 1});
        image.wait();
        image.wait_for_uploads();
        image.retire();
        if (reads() != before + 1)
            throw std::runtime_error("default SSD expert policy no longer reads a missing image");
    };
    verify(nullptr, false);
    verify("0", false);
    verify("0", true);
}

} // namespace tyloi::cuda::test
