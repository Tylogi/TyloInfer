#pragma once

#include "engine/state/kv/layout.h"

#include <optional>
#include <string>
#include <stdexcept>

namespace tyloi::state {

enum class RawKvPrecision { unspecified, fp16, int8 };

// Capabilities describe the physical attention store, independently of the
// model or weight representation. Unconnected stores retain their old policy.
enum class KvPrecisionCapability { unchanged, packed, compact_archive, relative, no_persistent_kv };

struct KvPrecisionPolicy {
    RawKvPrecision raw = RawKvPrecision::unspecified;
    // Engaged zero explicitly disables TurboQuant; absence inherits policy.
    std::optional<double> turboquant_bits;

    KvQuantization resolve(KvPrecisionCapability capability, KvQuantization inherited = {}) const {
        if (turboquant_bits)
            return {*turboquant_bits};
        if (inherited.enabled())
            return inherited;
        if (capability == KvPrecisionCapability::packed && raw == RawKvPrecision::int8)
            return {8};
        return inherited;
    }

    bool relative_int8(bool inherited = false) const noexcept {
        // Relative INT8 is a separate numerical encoding. Disabling
        // TurboQuant must not disable an explicitly selected relative store.
        return raw == RawKvPrecision::unspecified ? inherited : raw == RawKvPrecision::int8;
    }
};

inline KvPrecisionPolicy kv_precision(RawKvPrecision raw, std::optional<double> key_bits = {},
                                      std::optional<double> value_bits = {}) {
    KvPrecisionPolicy result{raw, {}};
    if (key_bits || value_bits) {
        const auto k = key_bits ? *key_bits : *value_bits;
        const auto v = value_bits.value_or(k);
        const auto bits = (k + v) / 2;
        if (!kv_bits_valid(bits) || std::floor(bits) != k || std::ceil(bits) != v)
            throw std::invalid_argument("unsupported TurboQuant K/V precision");
        result.turboquant_bits = bits;
    }
    return result;
}

inline std::string kv_quantization_key(KvQuantization quantization) {
    return quantization.enabled()
               ? "-tq-k" + std::to_string(quantization.key_bits()) + "v" + std::to_string(quantization.value_bits())
               : std::string{};
}

} // namespace tyloi::state
