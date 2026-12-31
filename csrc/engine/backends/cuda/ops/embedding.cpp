#include "backend.h"
#include "engine/backends/cuda/kernels/embedding/raw.h"
#include "engine/backends/cuda/ops/row_stage.h"
#include "engine/weights/tables/rows.h"
#include "engine/backends/cuda/native/memory.h"
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
class DenseRowStage final : public tyloi::weights::RowStage {
  public:
    DenseRowStage(std::vector<tyloi::tensor::Tensor> tables, std::int64_t rows, std::vector<std::int64_t> shape,
                  tyloi::tensor::Device device, std::shared_ptr<tyloi::weights::RowPacketRead> read)
        : shape_(std::move(shape)), device_(device), read_(std::move(read)) {
        if (!device.is_cuda() || tables.empty() || rows <= 0)
            throw std::invalid_argument("invalid dense row stage");
        if (!read_)
            read_ =
                std::make_shared<tyloi::weights::RowPacketRead>(tyloi::weights::dense_row_packet_source(tables, rows));
        const MfqCudaGuard guard(device_);
        context_ = tyloi::cuda::default_context(device_.index);
        auto output_shape = shape_;
        output_shape.push_back(tables.front().size(1));
        output_ = tyloi::cuda::empty(
            output_shape, tyloi::tensor::TensorOptions().device(device_).dtype(tables.front().scalar_type()));
        bytes_ = output_.nbytes();
        host_ = std::make_unique<tyloi::cuda::RowStageStorage>(bytes_);
        // The first graph upload can use another stream and may discard the
        // ordinary fence because its owner has no preceding replay to join.
        const auto stream = tyloi::cuda::current_stream(device_.index);
        fence_.begin_transfer(stream.stream());
        try {
            output_.dense().zero_();
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
            fence_.record_transfer(stream.stream());
        } catch (...) {
            retire(std::current_exception());
            throw;
        }
    }
    ~DenseRowStage() override { retire(); }
    const tyloi::tensor::Tensor& output() const override { return output_; }
    bool mapped_rows() const override { return false; }
    // Dense rows need only a dependency join; their source precision is final.
    void decode() override {
        const MfqCudaGuard guard(device_);
        const auto stream = tyloi::cuda::current_stream(device_.index);
        const auto capture = fence_.join(stream.stream());
        output_.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        fence_.record_consumer(stream.stream(), capture);
    }
    void upload(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) override {
        if (shape != shape_)
            throw std::invalid_argument("dense row upload shape differs");
        const MfqCudaGuard guard(device_);
        fence_.before_write();
        const auto packet = read_->collect(ids, shape);
        if (packet.nbytes() != bytes_)
            throw std::logic_error("dense row packet size changed");
        if (bytes_)
            std::memcpy(host_->data(), packet.data_ptr(), bytes_);
        const auto stream = tyloi::cuda::current_stream(device_.index);
        output_.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        fence_.begin_transfer(stream.stream());
        TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(output_.dense().data_ptr(), host_->data(), bytes_, cudaMemcpyHostToDevice,
                                             stream.stream()));
        fence_.record_transfer(stream.stream());
    }
    void upload_graph(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) override {
        fence_.owner_fenced();
        upload(ids, shape);
    }

  private:
    void retire(std::exception_ptr failure = {}) noexcept {
        try {
            const MfqCudaGuard guard(device_);
            fence_.before_write();
        } catch (...) {
            tyloi::cuda::RowStageStorage::retain_failure(*context_, std::move(host_),
                                                         failure ? failure : std::current_exception(),
                                                         std::move(output_), std::move(fence_));
        }
    }
    std::vector<std::int64_t> shape_;
    tyloi::tensor::Device device_;
    std::shared_ptr<tyloi::cuda::Context> context_;
    tyloi::tensor::Tensor output_;
    std::size_t bytes_ = 0;
    std::unique_ptr<tyloi::cuda::RowStageStorage> host_;
    std::shared_ptr<tyloi::weights::RowPacketRead> read_;
    tyloi::cuda::RowStageFence fence_;
};
} // namespace

std::shared_ptr<tyloi::weights::RowStage>
tyloi::cuda::make_dense_row_stage(const std::vector<tyloi::tensor::Tensor>& tables, std::int64_t rows_per_shard,
                                  const std::vector<std::int64_t>& shape, tyloi::tensor::Device device,
                                  std::shared_ptr<weights::RowPacketRead> read) {
    return std::make_shared<DenseRowStage>(tables, rows_per_shard, shape, device, std::move(read));
}

tyloi::tensor::DenseTensor embedding_lookup_cuda(tyloi::tensor::DenseTensor weight,
                                                 tyloi::tensor::DenseTensor token_ids) {
    if (!(weight.is_cuda() && weight.is_contiguous() && weight.dim() == 2))
        throw std::runtime_error("embedding weight must be contiguous CUDA rank-2");
    if (!(weight.scalar_type() == tyloi::tensor::kFloat32 || weight.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("embedding weight must be fp16 or fp32");
    if (!(token_ids.is_cuda() && token_ids.is_contiguous() && token_ids.scalar_type() == tyloi::tensor::kInt64 &&
          token_ids.device() == weight.device()))
        throw std::runtime_error("embedding token IDs must be contiguous CUDA int64 on the weight device");
    const int vocabulary = static_cast<int>(weight.size(0));
    const int width = static_cast<int>(weight.size(1));
    const int token_count = static_cast<int>(token_ids.numel());
    auto shape = token_ids.sizes().vec();
    shape.push_back(width);
    auto output = ::tyloi::cuda::empty(shape, weight.options());
    if (token_count == 0) {
        return output;
    }
    tyloi::cuda::embedding_raw::dense(
        weight.data_ptr(), token_ids.data_ptr<int64_t>(), output.data_ptr(), token_count, width, vocabulary,
        weight.scalar_type() == tyloi::tensor::kFloat16 ? tyloi::cuda::NumericType::f16 : tyloi::cuda::NumericType::f32,
        mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
