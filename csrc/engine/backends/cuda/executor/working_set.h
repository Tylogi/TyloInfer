#pragma once

#include "engine/executor.h"
#include "engine/tensor/encoding/formats.h"

namespace tyloi::cuda {
class Executor;
namespace gguf {
class EagerRowPacket;
}

/** Create the execution-owned per-job decoded projection working set. */
std::unique_ptr<tyloi::Executor::Work> make_working_set(Executor& executor);

gguf::EagerRowPacket* eager_gguf_row_packet();

} // namespace tyloi::cuda
