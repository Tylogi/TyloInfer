#include "inputs.h"

#include <absl/log/absl_check.h>
#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace {
using namespace tyloi;

void check_decisions() {
    DecideRequest request;
    for (const auto* instructions : {"first", "second"}) {
        auto* read = request.add_reads();
        read->set_type("choice");
        read->set_instructions(instructions);
        read->add_labels("a");
        read->add_option_texts("A");
    }
    const auto body = nlohmann::json::parse(worker::decision_request_json(request));
    ABSL_CHECK(!body.contains("instructions"));
    ABSL_CHECK(body.at("questions").at("q0").at("instructions") == "first");
    ABSL_CHECK(body.at("questions").at("q1").at("instructions") == "second");
}

void check_video_alignment() {
    MfqMultimodalInput video;
    video.processor_name = "grid_vision";
    video.video_grid = {1, 2, 3};
    video.video_grid_shape = {1, 3};
    auto cached = video;
    cached.cached_video_hashes = {"digest"};
    auto merged = video;
    worker::merge_media(merged, cached);
    worker::merge_media(merged, video);
    ABSL_CHECK(merged.video_grid_shape == std::vector<std::int64_t>({3, 3}));
    ABSL_CHECK(merged.cached_video_hashes == std::vector<std::string>({"", "digest", ""}));
}

void check_kv() {
    KvCacheSpec spec;
    spec.set_key_bits(8);
    spec.set_value_bits(8);
    spec.set_precision(KV_PRECISION_MODE_INT8);
    spec.set_preallocate(true);
    engine::KvLoadOptions relative;
    worker::apply_kv_input(spec, relative);
    ABSL_CHECK(relative.precision.raw == state::RawKvPrecision::int8);
    ABSL_CHECK(!relative.precision.turboquant_bits);
    ABSL_CHECK(relative.ram_preallocated == true);
    ABSL_CHECK(!relative.vram_preallocated.has_value());

    spec.set_precision(KV_PRECISION_MODE_TURBOQUANT);
    spec.set_vram_preallocated(false);
    engine::KvLoadOptions packed;
    worker::apply_kv_input(spec, packed);
    ABSL_CHECK(packed.precision.raw == state::RawKvPrecision::unspecified);
    ABSL_CHECK(packed.precision.turboquant_bits == 8);
    ABSL_CHECK(packed.ram_preallocated == true && packed.vram_preallocated == false);
}
} // namespace

int main() {
    check_decisions();
    check_video_alignment();
    check_kv();
}
