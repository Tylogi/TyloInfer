#include "engine/models/qwen35/mtp.h"
#include "engine/ops/ops.h"

namespace tyloi::models::qwen35 {

namespace {

std::vector<MtpState::Layout> layout(const tyloi::models::qwen35::Predictor& model, tensor::Device device) {
    std::vector<MtpState::Layout> result;
    for (const auto& layer : model.layers) {
        const auto& a = layer.attention;
        result.push_back({device, a.kv_heads, a.attention_head_dim, a.max_position_embeddings,
                          a.official_bf16 ? tensor::kBFloat16 : tensor::kFloat16, a.kv_quantization});
    }
    return result;
}

} // namespace

Mtp::Mtp(tyloi::models::qwen35::Predictor model, bool preallocate)
    : model_(std::move(model)), preallocate_(preallocate) {}

std::unique_ptr<tyloi::models::MtpState> Mtp::make_state() const {
    return std::make_unique<MtpState>(*this, layout(model_, model_.device), model_.config.hidden_size);
}

std::vector<std::pair<tensor::Device, std::size_t>> Mtp::reset_growth(const tyloi::models::MtpState& value,
                                                                      int64_t batch) const {
    const auto& request = state<MtpState>(value);
    return preallocate_ ? request.growth(batch, 1, 0, true) : std::vector<std::pair<tensor::Device, std::size_t>>{};
}

void Mtp::reset(tyloi::models::MtpState& value, int64_t batch) const {
    auto& request = state<MtpState>(value);
    request.reset(batch);
    if (preallocate_)
        request.prepare(batch, 1);
}

std::vector<std::pair<tensor::Device, std::size_t>> Mtp::growth(const tyloi::models::MtpState& value,
                                                                const tensor::Tensor& hidden, const tensor::Tensor& ids,
                                                                const tensor::Tensor&,
                                                                const ForwardOptions& options) const {
    if (!hidden || !ids || hidden.dim() != 3 || ids.dim() != 2 || hidden.size(0) != ids.size(0) ||
        hidden.size(1) != ids.size(1))
        throw std::invalid_argument("invalid Qwen MTP input dimensions");
    return state<MtpState>(value).growth(hidden.size(0), hidden.size(1), options.kv_capacity);
}

tyloi::models::MtpStep Mtp::step(tyloi::models::MtpState& value, const tensor::Tensor& hidden,
                                 const tensor::Tensor& next_ids, const tensor::Tensor& positions,
                                 const tyloi::models::ForwardOptions& options) const {
    auto& request = state<MtpState>(value);
    auto output = model_.step(hidden, next_ids, positions, request, options);
    return {output, output};
}

tyloi::models::MtpStep Mtp::prefill(tyloi::models::MtpState& value, const tensor::Tensor& hidden,
                                    const tensor::Tensor& ids, const tensor::Tensor& positions,
                                    const ForwardOptions& options) const {
    if (!model_.device.is_cuda() || model_.layers.size() != 1 || options.trace || positions ||
        !model_.config.mrope_sections.empty() || (model_.rope.sections && model_.rope.sections.numel()) ||
        (model_.layers.front().attention.attention_rope.sections &&
         model_.layers.front().attention.attention_rope.sections.numel()) ||
        model_.layers.front().attention.sliding || !hidden || hidden.is_encoded() || hidden.device() != model_.device ||
        hidden.dim() != 3 || hidden.size(0) != 1 || !ids || ids.is_encoded() || ids.device() != model_.device ||
        ids.dim() != 2 || ids.size(0) != 1)
        return step(value, hidden, ids, positions, options);
    auto& request = state<MtpState>(value);
    (void)model_.step(hidden, ids, positions, request, options, true);
    return {};
}

std::vector<tyloi::models::MtpStep> Mtp::batch_step(std::span<const tyloi::models::MtpRow> rows,
                                                    const tyloi::models::ForwardOptions& options) const {
    if (rows.empty())
        throw std::invalid_argument("Qwen MTP batch is empty");
    for (const auto& row : rows)
        if (!row.state || !row.state->belongs_to(*this))
            throw std::invalid_argument("Qwen MTP batch state belongs to another predictor");
    return model_.batch_step(rows, options);
}

void Mtp::trim_cache_to(tyloi::models::MtpState& value, int64_t position) const {
    state<MtpState>(value).trim(position);
}

MtpSessionState Mtp::capture_session_state(const tyloi::models::MtpState& value, int64_t position,
                                           const tensor::Tensor& hidden) const {
    tyloi::ops::DeviceScope guard(model_.device);
    return state<MtpState>(value).capture(position, hidden);
}

std::optional<MtpSessionState> Mtp::capture_host_session_state(const tyloi::models::MtpState& value,
                                                               std::int64_t position,
                                                               const tensor::Tensor& hidden) const {
    tyloi::ops::DeviceScope guard(model_.device);
    return state<MtpState>(value).capture(position, hidden, true);
}

#if !TYLOINFER_HAS_CUDA
StepSequence<tyloi::models::MtpDraft> Mtp::greedy_draft(const tyloi::models::CausalModel&, tyloi::models::MtpRow, int,
                                                        const tyloi::models::ForwardOptions&) const {
    return {};
}
StepSequence<tyloi::models::MtpStep> Mtp::graph_step(const tyloi::models::CausalModel&, tyloi::models::MtpRow,
                                                     MtpStepMode, const ForwardOptions&) const {
    return {};
}
#endif

} // namespace tyloi::models::qwen35
