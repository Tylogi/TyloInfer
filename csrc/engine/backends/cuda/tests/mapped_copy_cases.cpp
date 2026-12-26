#include "runtime_state_cases.h"
#include "execution_fixture.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::cuda::test::runtime_mapped_copy {
using namespace tyloi;
using namespace tyloi::cuda;
static void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void check_mapped_copy() {
    namespace tb = tyloi::cuda;
    auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    context->begin_graph_pool(stream);
    int blocks = 0, threads = 0;
    TYLOINFER_CUDA_CHECK(moe_wire_launch_geometry(&blocks, &threads));
    std::cout << "mapped_copy launch blocks=" << blocks << " threads=" << threads << " source=VRAM\n";
    for (int fields : {0, 1, 8, 64, 257})
        for (int width : {113, 4096 + 13, 131072})
            for (int misalign : {0, 1, 4}) {
                const int pitch = (width + 31) & ~15, bytes = fields * pitch + 16;
                auto host = tb::empty({bytes}, tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kUInt8));
                auto* values = host.data_ptr<uint8_t>();
                for (int i = 0; i < bytes; ++i)
                    values[i] = uint8_t(i % 251);
                auto source = host.to(tyloi::kCUDA);
                const auto gpu = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8);
                auto cancel = tb::zeros({1}, gpu.dtype(tyloi::kInt32));
                auto destination = tb::empty({bytes}, gpu);
                auto* source_pointer = source.data_ptr<uint8_t>();
                std::vector<int64_t> descriptors(4 + fields * 4);
                descriptors[0] = fields;
                descriptors[1] = int64_t(fields) * pitch;
                for (int i = 0; i < fields; ++i) {
                    descriptors[4 + i * 4] =
                        int64_t(reinterpret_cast<uintptr_t>(destination.data_ptr<uint8_t>() + i * pitch + misalign));
                    descriptors[5 + i * 4] = int64_t(reinterpret_cast<uintptr_t>(source_pointer + i * pitch));
                    descriptors[6 + i * 4] = int64_t(i) * pitch;
                    descriptors[7 + i * 4] = width;
                }
                auto table = tb::tensor(descriptors).to(tyloi::kCUDA);
                for (int arm : {0, 1, 0}) {
                    const auto option = std::to_string(arm);
                    tyloi::cuda::env_set("TYLOINFER_MOE_COPY_RANGES", option.c_str());
                    for (bool aborted : {true, false}) {
                        destination.fill_(255);
                        cancel.fill_(aborted ? 1 : 0);
                        moe_copy_mapped(table.data_ptr(), reinterpret_cast<uint32_t*>(cancel.data_ptr()), blocks,
                                        threads, stream);
                        auto result = destination.cpu();
                        const auto* actual = result.data_ptr<uint8_t>();
                        for (int i = 0; i < bytes; ++i) {
                            const int row = i / pitch, within = i % pitch;
                            const bool copied =
                                !aborted && row < fields && within >= misalign && within < misalign + width;
                            check(actual[i] == (copied ? values[row * pitch + within - misalign] : 255),
                                  "mapped field copy changed data or padding");
                        }
                    }
                }
            }
    context->end_graph_pool(stream);
    std::cout << "mapped_copy unaligned destinations, descriptor gaps, tails, cancellation PASS" << std::endl;
}

} // namespace tyloi::cuda::test::runtime_mapped_copy
