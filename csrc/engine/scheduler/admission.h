#pragma once

#include "components/error.h"

namespace tyloi::engine {

class AdmissionError final : public MfqResourceExhausted {
public:
    enum class Reason { busy, too_large };

    AdmissionError(Reason reason, const char* message)
        : MfqResourceExhausted(message), reason(reason) {}

    const Reason reason;
};

} // namespace tyloi::engine
