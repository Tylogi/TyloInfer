#pragma once

#include "gguf_storage_fixture.h"

namespace tyloi::cuda::test::gguf_shared_projection_contract {
using gguf_storage_test::require;
namespace gg = tyloi::cuda::gguf;
inline void same(const ::tyloi::DenseTensor& a, const ::tyloi::DenseTensor& b, const char* message) {
    auto x = a.cpu(), y = b.cpu();
    require(x.sizes() == y.sizes() && x.scalar_type() == y.scalar_type() && x.nbytes() == y.nbytes(), message);
    require(!x.nbytes() || std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()) == 0, message);
}

inline ::tyloi::DenseTensor values(std::vector<int64_t> shape, ::tyloi::ScalarType dtype, float phase = 0) {
    auto host = ::tyloi::cuda::empty(shape, ::tyloi::TensorOptions{}.device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
    for (int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = std::sin(float(i) * .127f + phase) * 1.7f;
    return host.to(dtype).to(::tyloi::kCUDA);
}

inline GgmlQuantizedTensor packed_weight(ggml_type type, int rows, int columns, const DenseTensor& bytes, bool quad) {
    GgmlQuantizedTensor weight;
    weight.type = type;
    weight.out = rows;
    weight.neuron_len = columns;
    weight.row_bytes = ggml_row_size(type, columns);
    weight.packed = bytes.to(tyloi::kCUDA);
    if (quad && gg::supports_quad_storage(type)) {
        const auto stream = tyloi::cuda::current_stream();
        const auto native = std::exchange(weight.packed, tyloi::cuda::empty_like(weight.packed));
        gg::pack_quad_storage(type, native.data_ptr(), weight.row_bytes, rows, columns, weight.packed.data_ptr(),
                              stream.stream());
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        weight.quad_storage_rows = rows;
    }
    return weight;
}

inline void verify_shared_projection_inputs(int columns = 256) {
    using namespace tyloi;
    const auto stream = cuda::current_stream().stream();
    for (int tokens : {1, 2, 3, 4}) {
        const gg::DenseProjection empty{nullptr, 0, 0, nullptr, GGML_TYPE_Q8_0};
        gg::matvec_group(&empty, 1, 256, nullptr, nullptr, tokens, false, stream);
        auto invalid = empty;
        invalid.rows = 1;
        bool rejected = false;
        try {
            gg::matvec_group(&invalid, 1, 256, nullptr, nullptr, tokens, false, stream);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "nonempty projection accepted absent backing");
    }
    std::vector<GgmlQuantizedTensor> weights;
    for (auto type : {
#define TYLOINFER_GGUF_TEST_FORMAT(name) GGML_TYPE_##name,
             TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_TEST_FORMAT)
#undef TYLOINFER_GGUF_TEST_FORMAT
         }) {
        const int rows = 7 + static_cast<int>(weights.size() % 3);
        const auto bytes = cuda::empty({static_cast<std::int64_t>(rows * ggml_row_size(type, columns))},
                                       TensorOptions{}.device(kCPU).dtype(kUInt8));
        for (std::size_t i = 0; i < bytes.nbytes(); ++i)
            bytes.data_ptr<std::uint8_t>()[i] = (i * 29 + i / 11 + 7) & 63;
        weights.push_back(packed_weight(type, rows, columns, bytes, true));
    }
    for (int rows : {0, 1, 2, 3, 4, 8, 32})
        for (auto type : {kFloat16, kFloat32, kBFloat16}) {
            const auto input = values({1, rows, columns}, type);
            const auto result = gg::project_group(weights, input);
            require(result.size() == weights.size(), "shared Q8 group lost a projection");
            for (std::size_t i = 0; i < weights.size(); ++i)
                same(result[i], gg::project(weights[i], input), "shared Q8 group changed a mixed-format result");
        }
    const auto q8 =
        std::find_if(weights.begin(), weights.end(), [](const auto& weight) { return weight.type == GGML_TYPE_Q8_0; });
    require(q8 != weights.end(), "Q8 projection fixture is absent");
    const std::vector<GgmlQuantizedTensor> homogeneous{*q8, *q8, *q8};
    for (int rows : {2, 3, 4})
        for (auto type : {kFloat16, kFloat32, kBFloat16}) {
            const auto input = values({1, rows, columns}, type, .3f);
            const auto expected = gg::project(*q8, input);
            const auto result = gg::project_group(homogeneous, input);
            require(result.size() == homogeneous.size(), "homogeneous Q8 group lost a projection");
            for (const auto& output : result)
                same(output, expected, "homogeneous Q8 group changed the projection result");
        }
}
} // namespace tyloi::cuda::test::gguf_shared_projection_contract
