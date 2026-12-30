#include "engine/state/kv/precision.h"

#include <iostream>
#include <stdexcept>

namespace {
using tyloi::state::KvPrecisionCapability;
using tyloi::state::kv_precision;
using tyloi::state::RawKvPrecision;
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class Function> void rejects(Function function) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid KV precision was accepted");
}
} // namespace

int main() {
    try {
        constexpr auto packed = KvPrecisionCapability::packed;
        const auto defaults = kv_precision(RawKvPrecision::unspecified);
        require(defaults.raw == RawKvPrecision::unspecified && !defaults.turboquant_bits &&
                    !defaults.resolve(packed).enabled(),
                "unspecified precision changed the old default");
        {
            const auto q8 = kv_precision(RawKvPrecision::int8);
            require(q8.resolve(packed).bits == 8 && q8.relative_int8(),
                    "explicit INT8 did not select supported stores");
            for (const auto unsupported : {KvPrecisionCapability::unchanged, KvPrecisionCapability::compact_archive,
                                           KvPrecisionCapability::relative, KvPrecisionCapability::no_persistent_kv})
                require(!q8.resolve(unsupported).enabled(), "raw INT8 changed another attention encoding");
        }
        const auto fp16 = kv_precision(RawKvPrecision::fp16);
        require(!fp16.resolve(packed).enabled() && !fp16.relative_int8(true), "explicit FP16 was ignored");
        require(fp16.resolve(packed, {3}).bits == 3, "raw dtype overrode inherited explicit quantization");
        const auto zero = kv_precision(RawKvPrecision::int8, 0);
        require(zero.turboquant_bits.has_value() && !zero.resolve(packed, {4}).enabled(),
                "explicit TurboQuant zero was replaced by raw or inherited precision");
        require(zero.relative_int8(), "disabling TurboQuant changed existing relative INT8");
        for (const auto bits : {2., 2.5, 3., 3.5, 4., 6., 8.}) {
            const auto policy = kv_precision(RawKvPrecision::fp16, std::floor(bits), std::ceil(bits));
            if (!policy.turboquant_bits)
                throw std::runtime_error("missing explicit TurboQuant bits");
            require(policy.resolve(packed).bits == *policy.turboquant_bits, "explicit bits lost to raw dtype");
            require(policy.resolve(KvPrecisionCapability::compact_archive).bits == *policy.turboquant_bits,
                    "explicit TurboQuant changed its old archive policy");
        }
        const auto structured = kv_precision(RawKvPrecision::int8, 2, 3);
        require(structured.resolve(packed).bits == 2.5, "structured K/V bits did not override raw precision");
        require(!kv_precision(RawKvPrecision::int8, 0, 0).resolve(packed).enabled(),
                "structured zero did not override raw INT8");
        require(kv_precision(RawKvPrecision::fp16, 8, {}).resolve(packed).bits == 8 &&
                    kv_precision(RawKvPrecision::fp16, {}, 6).resolve(packed).bits == 6,
                "one-sided structured precision did not propagate to both K/V");
        const auto qsa = kv_precision(RawKvPrecision::int8).resolve(KvPrecisionCapability::compact_archive);
        require(!qsa.enabled(), "raw dtype disabled the existing compact-QSA affine8 path");
        require(tyloi::state::kv_quantization_key({}).empty() &&
                    tyloi::state::kv_quantization_key(kv_precision(RawKvPrecision::int8).resolve(packed)) == "-tq-k8v8" &&
                    tyloi::state::kv_quantization_key(structured.resolve(packed)) == "-tq-k2v3",
                "actual KV encoding is absent from session compatibility");
        for (const auto bad : {1, 5, -1})
            rejects([&] { kv_precision(RawKvPrecision::unspecified, bad); });
        rejects([] { kv_precision(RawKvPrecision::unspecified, 3, 2); });
        rejects([] { kv_precision(RawKvPrecision::unspecified, 2.5, 2.5); });
        std::cout << "KV precision: defaults, raw dtype, explicit bits, structured override, capabilities and actual "
                     "encoding keys PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
