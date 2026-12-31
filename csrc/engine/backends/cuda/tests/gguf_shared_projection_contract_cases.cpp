#include "gguf_projection_cases.h"
#include "gguf_storage_fixture.h"

namespace tyloi::cuda::test::gguf_shared_projection_contract {
using gguf_storage_test::require;
namespace gg = tyloi::cuda::gguf;
void same(const tensor::DenseTensor& a, const tensor::DenseTensor& b, const char* message) {
    auto x = a.cpu(), y = b.cpu();
    require(x.sizes() == y.sizes() && x.scalar_type() == y.scalar_type() && x.nbytes() == y.nbytes(), message);
    require(!x.nbytes() || std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()) == 0, message);
}

tensor::DenseTensor values(std::vector<int64_t> shape, tensor::ScalarType dtype, float phase = 0) {
    auto host = ::tyloi::cuda::empty(shape, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32));
    for (int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = std::sin(float(i) * .127f + phase) * 1.7f;
    return host.to(dtype).to(tensor::kCUDA);
}

using gguf_storage_test::packed_weight;

void verify_shared_projection_inputs(int columns) {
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
    std::vector<encoding::GgmlQuantizedTensor> weights;
    for (auto type : {
#define TYLOINFER_GGUF_TEST_FORMAT(name) GGML_TYPE_##name,
             TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_TEST_FORMAT)
#undef TYLOINFER_GGUF_TEST_FORMAT
         }) {
        const int rows = 7 + static_cast<int>(weights.size() % 3);
        const auto bytes = cuda::empty({static_cast<std::int64_t>(rows * ggml_row_size(type, columns))},
                                       tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kUInt8));
        for (std::size_t i = 0; i < bytes.nbytes(); ++i)
            bytes.data_ptr<std::uint8_t>()[i] = (i * 29 + i / 11 + 7) & 63;
        weights.push_back(packed_weight(type, rows, columns, bytes, true));
    }
    for (int rows : {0, 1, 2, 3, 4, 8, 32})
        for (auto type : {tensor::kFloat16, tensor::kFloat32, tensor::kBFloat16}) {
            const auto input = values({1, rows, columns}, type);
            const auto result = gg::project_group(weights, input);
            require(result.size() == weights.size(), "shared Q8 group lost a projection");
            for (std::size_t i = 0; i < weights.size(); ++i)
                same(result[i], gg::project(weights[i], input), "shared Q8 group changed a mixed-format result");
        }
    const auto q8 =
        std::find_if(weights.begin(), weights.end(), [](const auto& weight) { return weight.type == GGML_TYPE_Q8_0; });
    require(q8 != weights.end(), "Q8 projection fixture is absent");
    const std::vector<encoding::GgmlQuantizedTensor> homogeneous{*q8, *q8, *q8};
    for (int rows : {2, 3, 4})
        for (auto type : {tensor::kFloat16, tensor::kFloat32, tensor::kBFloat16}) {
            const auto input = values({1, rows, columns}, type, .3f);
            const auto expected = gg::project(*q8, input);
            const auto result = gg::project_group(homogeneous, input);
            require(result.size() == homogeneous.size(), "homogeneous Q8 group lost a projection");
            for (const auto& output : result)
                same(output, expected, "homogeneous Q8 group changed the projection result");
        }
}
} // namespace tyloi::cuda::test::gguf_shared_projection_contract
