#include "mmq.h"
#include "quant_linear.h"
#include "engine/tensor/encoding/formats.h"
#include "engine/backends/cuda/ops/projection/quant.h"

#include <stdexcept>

KlMmqScope::KlMmqScope(KlMmqMode mode, KlMmqState& current) : state(current), previous(current) {
    state.mode = mode;
    state.activation_quantize_calls = 0;
    state.dense_calls = 0;
    state.moe_calls = 0;
    state.fallback_calls = 0;
}

KlMmqScope::~KlMmqScope() { state = previous; }

const char* kl_mmq_mode_name(KlMmqMode mode) {
    switch (mode) {
    case KlMmqMode::Default:
        return "default";
    case KlMmqMode::Nint8One:
        return "nint8_1";
    case KlMmqMode::Fp16:
        return "fp16";
    }
    return "invalid";
}

tyloi::tensor::DenseTensor KlMmqState::prepare_activation(tyloi::tensor::DenseTensor input) {
    if (mode != KlMmqMode::Nint8One)
        return input;
    throw std::runtime_error("NINT activation diagnostics require a compatibility build");
}

void KlMmqState::reset() noexcept { *this = {}; }
