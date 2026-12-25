#pragma once

#include "components/error.h"

namespace tyloi::engine {

class AdmissionError final : public ResourceExhausted {
public:
    enum class Reason { busy, too_large };

    AdmissionError(Reason reason, const char* message)
        : ResourceExhausted(message), reason(reason) {}

    const Reason reason;
};

} // namespace tyloi::engine
