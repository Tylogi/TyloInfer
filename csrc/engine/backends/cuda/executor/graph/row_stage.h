#pragma once

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/weights/rows/stage.h"
#include <memory>
#include <stdexcept>
#include <utility>

namespace tyloi::cuda {

// A window publishes table rows when their GPU consumer reaches the layer.
// Source prefetch can overlap all preceding layers without blocking launch.
class GraphRowStage final : public RowStage, public std::enable_shared_from_this<GraphRowStage> {
public:
    GraphRowStage(DecodeWindow& window, std::shared_ptr<RowStage> stage)
        : window_(window), stage_(std::move(stage)), signal_(window.signal()) {
        if (!stage_) throw std::invalid_argument("missing graph row stage");
        signal_->set_mapped_rows(stage_->mapped_rows());
    }
    const Tensor& output() const override { return stage_->output(); }
    bool mapped_rows() const override { return stage_->mapped_rows(); }
    void upload(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) override {
        upload_graph(ids, shape);
    }
    void upload_graph(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) override {
        ids_ = ids;
        shape_ = shape;
        prepared_ = true;
    }
    bool prefetch(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) override {
        return stage_->prefetch(ids, shape);
    }
    void decode() override {
        if (!prepared_) throw std::logic_error("graph row input was not prepared");
        auto owner = shared_from_this();
        window_.enroll({this,
            [owner] { owner->signal_->reset(); },
            [owner] {
                owner->signal_->wait_route();
                auto scope = owner->window_.transfer_scope();
                owner->stage_->upload_graph(owner->ids_, owner->shape_);
                owner->signal_->publish(owner->stage_->mapped_rows());
            }, {}, [owner] { owner->signal_->cancel(); }});
        signal_->wait_device();
        stage_->decode();
    }
private:
    DecodeWindow& window_;
    std::shared_ptr<RowStage> stage_;
    std::unique_ptr<DecodeWindow::Signal> signal_;
    std::vector<std::int64_t> ids_, shape_;
    bool prepared_ = false;
};

inline std::shared_ptr<RowStage> graph_row_stage(DecodeWindow& window, std::shared_ptr<RowStage> stage) {
    return std::make_shared<GraphRowStage>(window, std::move(stage));
}

} // namespace tyloi::cuda
