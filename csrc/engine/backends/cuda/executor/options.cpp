#include "options.h"

namespace tyloi::cuda::options {

namespace {
thread_local bool resident_verification = false;
}

VerificationFfnScope::VerificationFfnScope(bool resident) noexcept : previous_(resident_verification) {
    resident_verification = resident;
}

VerificationFfnScope::~VerificationFfnScope() { resident_verification = previous_; }

std::int64_t continuous_ffn_tile() { return resident_verification ? 32 : 16; }

} // namespace tyloi::cuda::options
