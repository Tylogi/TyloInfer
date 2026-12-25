using namespace ::tyloi::cuda;
namespace {

struct GraphCheckpoint {
    std::vector<::tyloi::Tensor> gdn_conv, gdn_state;
    std::vector<::tyloi::Tensor> ple_conv;
    tyloi::ops::Gdn::VerificationRecord record;
    bool records_gdn = false;
};

void add_growth(std::vector<std::pair<Device, std::size_t>>& growth, Device device,
        std::size_t bytes, std::size_t count = 1) {
    tyloi::cuda::add_graph_growth(growth, device, bytes, count);
}

bool expert_graph_requirements(const Ffn& weights, Device device, std::int64_t rows,
        RoutedGraphRequirements* result = nullptr, bool tiled = false) {
    const auto* moe = std::get_if<Moe>(&weights);
    if (!moe) return true;
    if (rows <= 0) return false;
    const auto tile = tiled ? std::min(rows, routed_graph_tile_rows(moe->down)) : rows;
    const auto tiles = 1 + (rows - 1) / tile;
    return routed_graph_requirements(moe->gate_up, moe->down, moe->activation,
        device, tile, moe->top_k, tiles, result);
}

tyloi::ops::Residual::Result graph_attention(const family::Layer& weights, family::LayerState& state,
        ::tyloi::DenseTensor x, const ::tyloi::DenseTensor& ids, const ::tyloi::DenseTensor& positions,
        const ::tyloi::DenseTensor& cache_positions, const ::tyloi::DenseTensor& ple_rows, int layer,
        int64_t confirmed = 0, GraphCheckpoint* checkpoint = nullptr,
        const std::optional<tyloi::ops::Residual::Result>& pending_residual = {},
        Tensor* captured_attention_input = nullptr) {
    if(auto* window=DecodeWindow::recording())window->set_profile_layer_kind(layer,weights.gdn?"gdn":"qsa");
    const auto mark=[&](const char* phase){if(auto* window=DecodeWindow::recording())window->mark(layer,phase);};
    if(weights.ple)x=x+(confirmed
        ? weights.ple->forward_graph(state.ple, x,ids,ple_rows,confirmed,checkpoint->ple_conv)
        : weights.ple->forward_chunk(state.ple, x,ids,true,{},ple_rows)).dense();
    auto [attention_input,attention_residual,attention_gate]=pending_residual
        ? weights.attention_gr.pre_after(x,pending_residual->residual,pending_residual->gate,tyloi::ops::ResidualRole::attention)
        : weights.attention_gr.pre(x,tyloi::ops::ResidualRole::attention);
    if(captured_attention_input)*captured_attention_input=attention_input;
    mark("attention_core_begin");
    auto attention_output=weights.gdn
        ? (confirmed ? (checkpoint->records_gdn ? weights.gdn->verify_readonly(state.gdn, attention_input, checkpoint->record)
                            : weights.gdn->forward_graph(state.gdn, attention_input,confirmed,checkpoint->gdn_conv,checkpoint->gdn_state))
                     : weights.gdn->forward_chunk(state.gdn, attention_input,true))
        : weights.qsa->forward_graph(*state.qsa, attention_input,positions,cache_positions);
    mark("attention_core_end");
    auto ffn_result=weights.ffn_gr.pre_after(attention_output,attention_residual,attention_gate,tyloi::ops::ResidualRole::ffn);
    mark("ffn_pre_end");
    attention_output={};
    return ffn_result;
}

GraphCheckpoint retain_graph_checkpoint(GraphCheckpoint& shared, const Layer& layer, LayerState& state,
        std::size_t count, std::int64_t record_width = 0) {
    const auto retain = [count](std::vector<Tensor>& backing, const Tensor& shape) {
        while (backing.size() < count) backing.push_back(::tyloi::cuda::empty_like(shape.dense()));
        return std::vector<Tensor>(backing.begin(), backing.begin() + count);
    };
    GraphCheckpoint checkpoint;
    if (layer.gdn) {
        checkpoint.records_gdn = layer.gdn->records_verification(state.gdn, record_width);
        if (!checkpoint.records_gdn) {
            const auto tensors = layer.gdn->graph_state(state.gdn);
            checkpoint.gdn_conv = retain(shared.gdn_conv, *tensors[0]);
            checkpoint.gdn_state = retain(shared.gdn_state, *tensors[1]);
        }
    }
    if (layer.ple) checkpoint.ple_conv = retain(shared.ple_conv, layer.ple->conv_state(state.ple));
    return checkpoint;
}

void checkpoint_growth(std::vector<std::pair<Device, std::size_t>>& growth,
        const GraphCheckpoint& shared, const Layer& layer, LayerState& state, std::size_t count,
        std::int64_t record_width = 0, std::vector<std::pair<Device, std::size_t>>* pinned_growth = nullptr) {
    const auto add = [&](const Tensor& shape, std::size_t ready) {
        if (count <= ready) return;
        add_growth(growth, shape.device(), shape.nbytes(), count - ready);
        if (shape.device().is_cpu() && shape.dense().is_pinned())
            tyloi::cuda::add_graph_pinned_growth(pinned_growth, layer.device, shape.nbytes(), count - ready);
    };
    if (layer.gdn && !layer.gdn->records_verification(state.gdn, record_width)) {
        const auto tensors = layer.gdn->graph_state(state.gdn);
        add(*tensors[0], shared.gdn_conv.size());
        add(*tensors[1], shared.gdn_state.size());
    }
    if (layer.ple) add(layer.ple->conv_state(state.ple), shared.ple_conv.size());
}

} // namespace

static bool streamed_decode_graphs() {
    return tyloi::ops::Qsa::Graph({}, false).eligible(true);
}
static ::tyloi::DenseTensor join_request_outputs(
        const std::vector<::tyloi::DenseTensor>& outputs,int64_t axis) {
    const auto option=::tyloi::cuda::options::single_output_view();
    if(outputs.size()==1 && outputs.front().is_contiguous() && (!option || *option))
        return outputs.front();
    return ::tyloi::cuda::cat(outputs,axis);
}
static BatchGrowth batch_position_growth(const auto& graph, const auto& requests, bool buffered) {
    BatchGrowth growth;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        const auto& current = graph.positions[row];
        const auto& history = requests[row]->positions;
        const auto count = buffered ? ::tyloi::cuda::position_history_growth(
            history ? history.dense() : DenseTensor{}, current, graph.position_storage[row],
            graph.model.max_position_embeddings()) : current.numel() + (history ? history.numel() : 0);
        if (count) ::tyloi::cuda::add_graph_growth(growth, current.device(), count, sizeof(std::int64_t));
    }
    return growth;
}

static ::tyloi::DenseTensor append_decode_positions(
        const ::tyloi::DenseTensor& previous,const ::tyloi::DenseTensor& current,
        ::tyloi::DenseTensor& storage,int64_t maximum,
        const char* option_name="TYLOINFER_QWEN4_POSITION_BUFFER") {
    if(const auto option=::tyloi::cuda::options::position_buffer(option_name))if(!*option)
        return previous.defined()?::tyloi::cuda::cat({previous,current},-1):current.clone();
    auto result = ::tyloi::cuda::reserve_position_history(previous, current, storage, maximum);
    result.narrow(-1, result.size(-1) - current.size(-1), current.size(-1)).copy_(current);
    return result;
}

using namespace ::tyloi::cuda;

#include "engine/models/common/qwen4/predictor_graph.inc"

namespace {

::tyloi::DenseTensor qwen4_last_hidden(::tyloi::DenseTensor hidden) {
    return hidden.index({::tyloi::indexing::Slice(), -1, ::tyloi::indexing::Slice()});
}
::tyloi::DenseTensor qwen4_logits_from_hidden(const family::Model& model, ::tyloi::DenseTensor hidden) {
    const auto cap = model.metadata.final_logit_softcapping;
    auto logits = model.logits(hidden).dense();
    return cap > 0.0 ? ::tyloi::cuda::tanh(logits / cap) * cap : logits;
}
::tyloi::DenseTensor qwen4_finalize_hidden(const family::Model& model, ::tyloi::DenseTensor hidden,
                                           std::int64_t, std::int64_t) {
    return model.final_mixer->pre(hidden, tyloi::ops::ResidualRole::final).mixed.dense();
}

::tyloi::DenseTensor qwen4_next_token(const family::Model& model, ::tyloi::DenseTensor hidden) {
    auto* window=DecodeWindow::recording();
    if(window)window->mark(-1,"lm_head_begin");
    auto projected=model.logits(hidden).dense();
    if(window)window->mark(-1,"lm_head_projection_end");
    auto output=::tyloi::cuda::argmax(projected,-1).to(::tyloi::kInt64);
    if(window)window->mark(-1,"lm_head_sample_end");
    return output;
}


} // namespace
std::size_t Model::prefetch_token_rows(State& state,const ::tyloi::Tensor& host_ids,bool early_prefix) const {
    weights::RowPrefetchGroup group;
    for(std::size_t i=0;i<layers.size();++i) {
        const auto& block=layers[i];
        if(block->ple && block->ple->graph_supported()) {
            block->ple->prefetch_tokens(state.layers[i]->ple,host_ids,early_prefix,&group);
        }
    }
    return group.submit();
}

struct Qwen4DecodeGraph final : DecodeGraph {
    bool startup_warmup=false;
    struct PleStage {
        family::Ple* ple;
        family::Ple::State* state;
        ::tyloi::DenseTensor rows;
        std::shared_ptr<RowStage> transfer;
        std::vector<family::NgramEmbedding::Context> prefix_context;
        std::unique_ptr<DecodeWindow::Signal> signal;
        PleStage(family::Ple* p,family::Ple::State& request,int tokens,int64_t hidden,
                Device device, DecodeWindow& window)
            :ple(p),state(&request),signal(window.signal()) {
            transfer=ple->graph_stage(*state,tokens,device);
            signal->set_mapped_rows(transfer->mapped_rows());
            rows=transfer->output().dense().reshape({1,tokens,hidden});
        }
    };
    struct Cell {
        ::tyloi::DenseTensor ids,positions,cache_positions,host_ids,output,raw_hidden,logits,greedy_host,compact_host;
        Tensor verification;
        unsigned used_kinds=0;
        std::vector<std::unique_ptr<PleStage>> ple;
        std::vector<GraphCheckpoint> checkpoints;
        std::unique_ptr<RecordedGdnReplayBatch> replay;
        DecodeWindow window;
        Cell(int tokens,int64_t hidden,Device device,const std::vector<std::unique_ptr<family::Layer>>& weights,
                const std::vector<std::unique_ptr<family::LayerState>>& layers,int confirmed,
                std::vector<GraphCheckpoint>& shared_checkpoints)
            :window(::tyloi::cuda::options::layer_timings()) {
            const auto options=::tyloi::TensorOptions().device(device).dtype(::tyloi::kInt64);
            ids=window.buffer({1,tokens},options,true).dense();
            positions=window.buffer({tokens},options,true).dense();
            cache_positions=window.buffer({tokens},options,true).dense();
            host_ids=window.buffer({1,tokens},options.device(::tyloi::kCPU),true).dense();
            greedy_host=window.buffer({tokens},options.device(::tyloi::kCPU).pinned_memory(true)).dense();
            compact_host=window.buffer({tokens,64},options.device(::tyloi::kCPU).pinned_memory(true)).dense();
            if(confirmed && shared_checkpoints.empty())shared_checkpoints.resize(weights.size());
            std::size_t layer=0;
            for(const auto& block:weights) {
                auto& b=*block;
                if(b.ple)ple.push_back(std::make_unique<PleStage>(b.ple.get(),layers[layer]->ple,tokens,hidden,device,window));
                if (confirmed) checkpoints.push_back(retain_graph_checkpoint(shared_checkpoints[layer],
                    b, *layers[layer], tokens - confirmed, tokens));
                ++layer;
            }
        }
    };
    DecodeStream stream;
    std::map<std::tuple<int,int,int,bool,bool,int>,std::unique_ptr<Cell>> cells;
    // Verification widths execute serially and commit/rollback before the next
    // window. Their snapshots can share stable allocations across graph shapes.
    std::vector<GraphCheckpoint> shared_checkpoints;
    std::vector<DenseTensor> replay_workspace;
    RecordedGdnReplayBatch* pending_replay = nullptr;
    family::State& request;
    std::vector<std::pair<const tyloi::ops::Qsa*,tyloi::ops::Qsa::State*>> qsa;
    ::tyloi::DenseTensor position_storage;
    int64_t kv_capacity=0;
    bool failed=false;
    explicit Qwen4DecodeGraph(const family::Model& model,family::State& state)
        :request(state) {
        for(std::size_t i=0;i<model.layers.size();++i)
            if(auto* attention=model.layers[i]->qsa.get())qsa.emplace_back(attention,request.layers[i]->qsa.get());
    }
    void restore_legacy() {
        pending_replay = nullptr;
        cells.clear();shared_checkpoints.clear();replay_workspace.clear();
        for(auto [attention,state]:qsa)attention->leave_graph(*state);
        for(auto& layer:request.layers)layer->retain_graph_storage=false;
    }
    bool reusable() const {
        return !failed && tyloi::ops::Qsa::Graph({{qsa}}, false).reusable();
    }

    bool reset(std::int64_t batch, bool reuse) override {
        pending_replay = nullptr;
        const bool retain = reuse && batch == 1 && reusable();
        if (retain) for (auto& [key, cell] : cells) cell->used_kinds = 0;
        return retain;
    }
    bool begin_forward(bool reuse) override {
        if (reuse && reusable()) {
            for (auto [attention, state] : qsa) attention->leave_graph(*state);
            return true;
        }
        restore_legacy();
        return false;
    }
    void release() override { restore_legacy(); }
    bool commit_recorded(std::int64_t tokens) override {
        if (!pending_replay) return false;
        pending_replay->run(tokens);
        pending_replay = nullptr;
        return true;
    }
    tyloi::engine::Metrics metrics() const override {
        tyloi::engine::Metrics result;
        for (const auto& [key, cell] : cells) {
            const auto prefix = std::string("cuda_graph_profile_target_rows_") +
                std::to_string(std::get<0>(key)) + "_kind_" + std::to_string(std::get<1>(key)) +
                "_confirmed_" + std::to_string(std::get<2>(key)) +
                (std::get<3>(key) ? "_raw" : "") + (std::get<4>(key) ? "_verify" : "") +
                (std::get<5>(key) ? "_pending_" + std::to_string(std::get<5>(key)) : "") + "_";
            append_graph_profile_metrics(cell->window, prefix, result);
        }
        result.emplace_back("decode_graph_count", double(cells.size()));
        return result;
    }
    std::vector<Tensor> storage() const override {
        std::vector<Tensor> result;
        if (position_storage.defined()) result.emplace_back(position_storage);
        for (const auto& [key, cell] : cells)
            for (const auto& checkpoint : cell->checkpoints) {
                result.insert(result.end(), checkpoint.gdn_conv.begin(), checkpoint.gdn_conv.end());
                result.insert(result.end(), checkpoint.gdn_state.begin(), checkpoint.gdn_state.end());
                result.insert(result.end(), checkpoint.ple_conv.begin(), checkpoint.ple_conv.end());
            }
        return result;
    }

    tyloi::StepSequence<tyloi::models::Decoded> run(const family::Model& model,
            tyloi::models::Input input, tyloi::models::DecodeOptions options, tyloi::ops::Qsa::Graph graph) {
        auto ids=model.device_ids(input.ids).dense();
        const auto tokens=static_cast<int>(ids.size(1));
        const auto confirmed=static_cast<int>(input.confirmed);
        const bool want_raw=input.raw_hidden!=nullptr;
        const auto tap_layers=want_raw && model.predictor() ? model.predictor()->target_layers() : std::span<const int64_t>{};
        const auto projection=options.projection;
        int kind=projection==tyloi::models::DecodeOptions::Projection::greedy ? 2 :
            projection==tyloi::models::DecodeOptions::Projection::logits ? 1 :
            projection==tyloi::models::DecodeOptions::Projection::hidden ? 4 : 3;
        const bool want_logits=kind==4;
        const bool verify=want_logits && tokens>1 && options.readout==tyloi::models::DecodeOptions::Readout::verification;
        tyloi::models::Decoded result;
        if(failed)throw std::runtime_error("MFQ model session requires recovery after its previous error");
        stream.require_current();
        // These consumers use the same single-row backbone. Keep its hidden
        // state, logits and selected token in one graph instead of reserving
        // a complete set of layer buffers for each output representation.
        const int result_kind=kind;
        if(tokens==1 && kind>=1 && kind<=4)kind=4;
        co_yield tyloi::GraphPhase::ready;
        const auto growth=[&](std::int64_t capacity) {
            std::vector<std::pair<tyloi::Device,std::size_t>> result;
            for(std::size_t i=0;i<model.layers.size();++i) {
                const auto& block=*model.layers[i];
                if(!block.qsa)continue;
                const auto bytes=block.qsa->graph_growth_bytes(*request.layers[i]->qsa,capacity);
                if(!bytes)continue;
                const auto device = block.device;
                auto it=std::find_if(result.begin(),result.end(),[&](const auto& item){return item.first==device;});
                if(it==result.end())result.emplace_back(device,bytes);
                else {
                    if(it->second>std::numeric_limits<std::size_t>::max()-bytes)
                        throw std::overflow_error("Qwen4 graph growth overflow");
                    it->second+=bytes;
                }
            }
            return result;
        };
        graph.admit(tokens, kv_capacity, want_raw);
        bool preferred_staging = false;
        auto staging_reservation = graph.preferred_staging_reservation(preferred_staging);
        if (staging_reservation) co_yield std::move(*staging_reservation);
        graph.select_reserved_staging(preferred_staging);
        if (!staging_reservation || !preferred_staging) {
            std::vector<std::pair<Device, std::size_t>> pinned;
            auto growth = graph.growth(&pinned);
            co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, std::move(growth), false, std::move(pinned)};
        }
        graph.materialize();
        if (graph.clear_required()) {
            co_yield tyloi::GraphPhase::ready;
            co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit,nullptr,request.graph_exit_growth()};
            restore_legacy();
            graph.layout();
        }
        kv_capacity = graph.rows().front().capacity;
        co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, growth(kv_capacity)};
        const auto observed=[&] {
            std::vector<Tensor> result;
            for(std::size_t i=0;i<model.layers.size();++i) {
                auto& layer=*request.layers[i];const auto& weights=*model.layers[i];
                for(auto* tensor:layer.graph_state(weights))result.push_back(*tensor);
                if(weights.qsa)for(auto* tensor:weights.qsa->graph_state(*layer.qsa))result.push_back(*tensor);
            }
            return result;
        };
        auto& owner=cells[{tokens,kind,confirmed,!tap_layers.empty() || (want_raw && kind<3),verify,graph.pending_kind()}];
        if(owner && (!owner->window.valid() || !owner->window.matches(graph.storage(), observed())))owner.reset();
        if(!owner) {
            const Device device = model.device;
            const auto ple_count = std::count_if(model.layers.begin(), model.layers.end(),
                [](const auto& layer) { return bool(layer->ple); });
            std::vector<std::pair<Device, std::size_t>> pinned;
            auto fixed = DecodeWindow::fixed_growth(device, ::tyloi::cuda::options::layer_timings(), kind == 4 && tokens > 1, ple_count, &pinned);
            const bool allow_mapped_indexer = !model.config.experts;
            graph.add_indexer_capture_growth(fixed, pinned, allow_mapped_indexer);
            RoutedGraphRequirements experts;
            for (const auto& block : model.layers)
                if (!expert_graph_requirements(block->ffn, device, tokens, &experts)) co_return;
            const auto live = std::ranges::find_if(cells, [](const auto& entry) {
                return entry.second && entry.second->window.valid();
            });
            auto* shared_window = live == cells.end() ? nullptr : &live->second->window;
            const auto upload_bytes = shared_window ? shared_window->routed_upload_growth(experts.peak_images)
                                                    : experts.peak_images;
            add_routed_graph_growth(fixed, device, experts, upload_bytes, &pinned);
            add_growth(fixed, device, std::size_t(tokens) * sizeof(int64_t), 3);
            add_growth(fixed, Device(kCPU), std::size_t(tokens) * sizeof(int64_t), 66);
            add_graph_pinned_growth(&pinned, device, std::size_t(tokens) * sizeof(int64_t), 65);
            for (std::size_t i = 0; i < model.layers.size(); ++i) {
                const auto& layer = *model.layers[i];
                if (layer.ple) {
                    std::size_t pinned_bytes = 0;
                    for (const auto& [target, bytes] : layer.ple->graph_stage_growth(tokens, device, &pinned_bytes))
                        add_growth(fixed, target, bytes);
                    add_graph_pinned_growth(&pinned, device, pinned_bytes);
                }
                if (!confirmed) continue;
                const GraphCheckpoint empty;
                const auto& shared = i < shared_checkpoints.size() ? shared_checkpoints[i] : empty;
                checkpoint_growth(fixed, shared, layer, *request.layers[i], tokens - confirmed, tokens, &pinned);
            }
            co_yield tyloi::GraphRequest{tyloi::GraphPhase::before_discovery, nullptr, std::move(fixed), false, std::move(pinned)};
            auto fresh = std::make_unique<Cell>(tokens,model.config.hidden,device,model.layers,request.layers,confirmed,shared_checkpoints);
            if (shared_window) fresh->window.share_pool(*shared_window);
            fresh->window.reserve_routed_upload(experts.peak_images, device);
            if(allow_mapped_indexer)fresh->window.allow_mapped_qsa_indexer();
            owner = std::move(fresh);
        }
        owner->window.set_profile_geometry(want_raw?"mtp_target":"target_decode",tokens);
        auto& cell=*owner;
        if(kind==4 && tokens>1 && !verify)cell.window.set_compact_sampling(options.compact_sampling,"target",tokens);
        // A retained graph's first replay can still pay cold transfer/cache
        // costs after prefill. Exclude that replay from steady MTP policy data.
        const bool install = !cell.window.valid();
        result.initialized=install || !(cell.used_kinds&(1u<<result_kind));
        if(!cell.ple.empty()) {
            if(input.host_ids) {
                if (!(!input.host_ids.dense().is_cuda() && input.host_ids.dense().scalar_type()==::tyloi::kInt64 &&
                    input.host_ids.dense().sizes()==ids.sizes()))
                    throw std::runtime_error("Qwen4 graph host token geometry changed");
                cell.host_ids.copy_(input.host_ids.dense());
            } else cell.host_ids.copy_(ids.to(::tyloi::kCPU,::tyloi::kInt64));
        }
        cell.ids.copy_(ids);
        mfq_qwen4_exp::fill_decode_positions(cell.cache_positions,cell.positions,request.cache_pos,request.decode_position_delta);
        try {
            // PLE depends only on token IDs and the committed ngram context.
            // Start its read before waiting for adaptive expert exchanges,
            // rather than leaving that CPU interval outside the I/O overlap.
            // Task reset repeats issue() idempotently; it never advances the
            // context, which is still committed by upload_graph().
            const auto* early_ple=tyloi::cuda::env_lookup("TYLOINFER_PLE_EARLY_ISSUE");
            if(!early_ple || early_ple[0]!='0')
                for(const auto& stage:cell.ple)stage->ple->prefetch_tokens(*stage->state,cell.host_ids);
            if (!cell.window.valid()) co_yield tyloi::GraphPhase::ready;
            // Prefix restoration and eager prefill update the same KV/index
            // storage; refresh pooled keys even when this graph is already valid.
            graph.prepare(0, request.positions);
            if(!cell.window.valid()) {
                co_yield tyloi::GraphPhase::prepare;
                GraphStateSnapshots states;
                if (!startup_warmup) for (std::size_t i = 0; i < model.layers.size(); ++i) {
                    auto& layer = *request.layers[i];
                    const bool recorded = confirmed && cell.checkpoints[i].records_gdn;
                    for (auto* value : layer.graph_state(*model.layers[i])) {
                        if (recorded && (value == &layer.gdn.conv || value == &layer.gdn.recurrent)) continue;
                        states.add(*value);
                    }
                }
                if (!states.empty()) co_yield states.request();
                states.save();
                const auto restore = [&] { states.restore(); };
                const auto forward = [&] {
                    cell.window.mark(-1,"window_begin");
                    auto hidden=model.repeat_hidden(model.embed_tokens(cell.ids),model.metadata.hc_mult).dense();
                    models::TargetTaps taps(tap_layers,target_tap_plan.streams(model.metadata.hc_mult),model.device);
                    std::size_t ple_index=0;int layer=0;
                    std::optional<tyloi::ops::Residual::Result> pending_residual;
                    const auto chain_setting=::tyloi::cuda::options::gr_chain_ffn_post();
                    const bool chain_post=(!chain_setting || *chain_setting) && tokens<=8;
                    for(const auto& block:model.layers) {
                        cell.window.mark(layer,"block_begin");
                        auto& b=*block;::tyloi::DenseTensor rows;
                        if(b.ple) {
                            cell.window.mark(layer,"ple_begin");
                            auto* stage=cell.ple[ple_index++].get();rows=stage->rows;
                            cell.window.enroll({stage,
                                [&cell,stage] {stage->signal->reset();stage->ple->prefetch_tokens(*stage->state,cell.host_ids);},
                                [this,&cell,stage,confirmed] {
                                    stage->signal->wait_route();
                                    auto guard=cell.window.transfer_scope();
                                    if(confirmed) {
                                        stage->prefix_context.clear();
                                        for(int i=confirmed;i<cell.ids.size(1);++i)
                                            stage->prefix_context.push_back(stage->ple->graph_prefix_context(*stage->state,cell.host_ids,i));
                                    }
                                    stage->ple->upload_graph(*stage->state,cell.host_ids,*stage->transfer);
                                    stage->signal->publish(stage->transfer->mapped_rows());
                                },{},[stage]{stage->signal->cancel();}});
                            stage->signal->wait_device();
                            stage->transfer->decode();
                            cell.window.mark(layer,"ple_end");
                        }
                        cell.window.mark(layer,"attention_begin");
                        std::optional<tyloi::ops::Residual::Result> next_residual;
                        bool defer=false;
                        if(chain_post && size_t(layer+1)<model.layers.size()) {
                            auto& next=*model.layers[layer+1];
                            defer=!target_tap_plan.needs_output(taps, layer) && !next.ple && next.attention_gr.can_chain(pending_residual?pending_residual->residual:hidden);
                        }
                        {
                            auto& layer_state=*request.layers[layer];
                            Tensor attention_input;
                            auto ffn_result=graph_attention(b,layer_state,std::move(hidden),cell.ids,cell.positions,
                                cell.cache_positions,rows,layer,confirmed,confirmed?&cell.checkpoints[layer]:nullptr,pending_residual,
                                target_tap_plan.input_slot(taps, layer, attention_input));
                            target_tap_plan.capture_input(taps, layer, attention_input);
                            const auto& ffn_input=ffn_result.mixed;
                            auto ffn_output=family::feed_forward(b,ffn_input).dense();
                            if(defer) {
                                next_residual=std::move(ffn_result);
                                hidden=std::move(ffn_output);
                            } else hidden=b.ffn_gr.post(ffn_output,ffn_result.residual,ffn_result.gate).dense();
                        }
                        pending_residual=std::move(next_residual);
                        target_tap_plan.capture_output(taps, layer, hidden);
                        cell.window.mark(layer++,"block_end");
                    }
                    if(kind>=3 || want_raw)cell.raw_hidden=taps.finish(hidden).dense().clone();
                    hidden=qwen4_finalize_hidden(model,std::move(hidden),1,tokens);
                    if(kind>=3) {
                        cell.output=std::move(hidden);
                        if(kind==4) {
                            cell.logits=qwen4_logits_from_hidden(model, cell.output);
                            if(verify) {
                                auto rows=tyloi::ops::reshape(Tensor(cell.logits),{tokens,-1});
                                const std::array<Tensor,2> packet{
                                    cell.ids.narrow(1,1,tokens-1).reshape({tokens-1}),
                                    tyloi::ops::reshape(tyloi::ops::sample_greedy(tyloi::ops::contiguous(rows)),{tokens})};
                                cell.verification=tyloi::ops::cat(packet,0);
                            } else cell.window.sample(cell.logits,cell.greedy_host,cell.compact_host,tokens);
                        }
                    }
                    else if(kind==2)cell.output=qwen4_next_token(model,qwen4_last_hidden(std::move(hidden)));
                    else if(kind==1)cell.output=model.logits(qwen4_last_hidden(std::move(hidden))).dense();
                    else cell.output=qwen4_logits_from_hidden(model, std::move(hidden));
                    cell.window.mark(-1,"window_end");
                };
                auto recording = record_forward(cell.window, cell.output, forward, restore, [&] {
                    cell.raw_hidden = {};
                    cell.logits = {};
                    cell.verification = {};
                    for (auto& checkpoint : cell.checkpoints) checkpoint.record = {};
                }, [&] { states.clear(); });
                while (auto step = recording.next()) if (step.graph) co_yield *step.graph;
                cell.window.retain_result(cell.output);
                cell.window.retain_result(cell.raw_hidden);
                cell.window.retain_result(cell.logits);
                cell.window.retain_result(cell.verification);
                cell.window.retain(graph.storage(), observed());
                if (confirmed) {
                    std::vector<RecordedGdnReplayBatch::Layer> records;
                    for (std::size_t i = 0; i < cell.checkpoints.size(); ++i) {
                        const auto& checkpoint = cell.checkpoints[i];
                        if (!checkpoint.records_gdn) continue;
                        auto& gdn = request.layers[i]->gdn;
                        const auto& record = checkpoint.record;
                        records.push_back({record.qkv.dense(), record.updates.dense(), gdn.conv.dense(),
                            gdn.conv.dense(), gdn.recurrent.dense(), record.key_heads, record.transposed, record.tiled_heads});
                    }
                    if (!records.empty()) {
                        auto plan = RecordedGdnReplayBatch::plan(std::move(records), replay_workspace);
                        if (!plan) throw std::logic_error("GDN verification records do not match recurrent state");
                        states.clear();
                        co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, plan->growth(), true};
                        cell.replay = RecordedGdnReplayBatch::materialize(std::move(*plan), replay_workspace);
                    }
                }
                ++request.decode_graph_captures;
                std::cerr<<"runtime_qwen4_graph_capture role=target rows="<<tokens<<" kind="<<kind
                    <<" confirmed="<<confirmed<<" qsa_pending_device="<<graph.pending_kind()
                    <<" segments="<<cell.window.segments()<<" count="<<request.decode_graph_captures
                    <<" ms="<<cell.window.capture_ms()<<'\n';
            }
            if (!startup_warmup) graph.activate_ram_cache(options.replay_growth);
            if (install) {
                std::vector<std::pair<Device, std::size_t>> pending;
                if (!startup_warmup && tokens == 1 && result_kind != 2 &&
                        options.readout != tyloi::models::DecodeOptions::Readout::verification)
                    add_growth(pending, model.device, std::size_t(model.info().vocab_size), sizeof(float) * 8);
                co_yield tyloi::GraphRequest{tyloi::GraphPhase::installed, nullptr, std::move(pending)};
            }
            cell.window.run();cell.used_kinds|=1u<<result_kind;
            if(confirmed) {
                // Captured copies save the confirmed prefix. Bind their owned
                // storage only after replay, so generic commit/rollback keeps
                // exactly the same transaction lifecycle as eager execution.
                std::size_t ple_index=0,layer=0;
                for(const auto& block:model.layers) {
                    auto& b=*block;
                    const auto& checkpoint=cell.checkpoints[layer];
                    auto& layer_state=*request.layers[layer++];
                    const auto position=request.cache_pos+confirmed;
                    if(b.gdn && !checkpoint.records_gdn)b.gdn->bind_graph_checkpoint(layer_state.gdn,checkpoint.gdn_conv,checkpoint.gdn_state,position);
                    if(b.ple)b.ple->bind_graph_checkpoint(layer_state.ple,checkpoint.ple_conv,cell.ple[ple_index++]->prefix_context,position);
                }
                pending_replay = cell.replay.get();
                request.speculative_start=request.cache_pos;request.speculative_confirmed=confirmed;
                request.speculative_prefix_retention=true;
            }
            for(std::size_t i=0;i<model.layers.size();++i)
                if(model.layers[i]->qsa)model.layers[i]->qsa->advance_graph(*request.layers[i]->qsa,tokens);
            request.cache_pos+=tokens;
            request.positions=append_decode_positions(request.positions ? request.positions.dense() : DenseTensor{},cell.positions,position_storage,
                model.max_position_embeddings());request.batch=1;
            // MTP can retain history until a later probe. Each step must own its
            // raw residual rather than alias the next replay's capture buffer.
            if(want_raw)result.raw=cell.raw_hidden.clone();
            if(kind==4 && tokens>1 && !verify && options.compact_sampling && cell.logits.size(-1)>=64)
                result.compact=cell.compact_host;
            if(want_logits) {
                result.logits=cell.logits.clone();
                if(verify)result.ids=cell.verification;
                else {
                    const auto* first=cell.greedy_host.data_ptr<int64_t>();
                    tyloi::engine::mtp::assign_tokens(result.tokens, {first, std::size_t(tokens)}, model.config.vocab);
                }
            }
            if(tokens==1 && result_kind==1)result.logits=cell.logits.reshape({1,-1});
            else if(tokens==1 && result_kind==2)result.ids=cell.greedy_host;
            else result.hidden=cell.output;
            co_yield std::move(result);
        } catch(...) {failed=true;throw;}
    }
};
tyloi::StepSequence<tyloi::models::Decoded> family::Model::decode(
        tyloi::models::Input input, tyloi::models::State& value,
        const tyloi::models::ForwardOptions&, const tyloi::models::DecodeOptions& options) const {
    auto& state=dynamic_cast<family::State&>(value);
    if (!state.belongs_to(*this)) throw std::invalid_argument("Qwen4 state belongs to a different model");
    if (!options.enabled || !streamed_decode_graphs() || !input.ids || input.embeddings ||
        input.positions || input.lengths || input.cache_positions || input.image_mask || input.suffix ||
        state.speculative_start>=0) co_return;
    auto ids=input.ids.dense();
    if(ids.dim()==1) { ids=ids.unsqueeze(0); input.ids=ids; }
    const auto kind=options.projection;
    const bool hidden=kind==tyloi::models::DecodeOptions::Projection::hidden ||
                      kind==tyloi::models::DecodeOptions::Projection::hidden_only;
    auto* graph = dynamic_cast<Qwen4DecodeGraph*>(state.graph_registry.get());
    if(state.cache_pos==0 && (!hidden || !graph || !graph->reusable())) co_return;
    if(ids.dim()!=2 || ids.size(0)!=1 || ids.size(1)<1 || ids.size(1)>8 ||
        (state.cache_pos!=0 && state.positions.dim()!=1) || input.confirmed<0 ||
        (input.confirmed && input.confirmed>=ids.size(1))) co_return;
    for (const auto& block : layers) {
        if (block->device != device || (block->ple && !block->ple->graph_supported())) co_return;
        if (!expert_graph_requirements(block->ffn, device, ids.size(1))) co_return;
    }
    if (!(state.cache_pos+ids.size(1)<=max_position_embeddings()))
        throw std::runtime_error("MFQ window exceeds context");
    std::vector<std::pair<const tyloi::ops::Qsa*,tyloi::ops::Qsa::State*>> qsa;
    for(std::size_t i=0;i<layers.size();++i)
        if(auto* attention=layers[i]->qsa.get())qsa.emplace_back(attention,state.layers[i]->qsa.get());
    tyloi::ops::Qsa::Graph attention({{std::move(qsa),state.cache_pos,max_position_embeddings(),options.reserve_until,
        1,options.maximum_verification_width}},false);
    if(!attention.eligible(true))co_return;
    if(!state.graph_registry)state.graph_registry=std::make_unique<Qwen4DecodeGraph>(*this,state);
    graph = dynamic_cast<Qwen4DecodeGraph*>(state.graph_registry.get());
    if (!graph) throw std::logic_error("Qwen4 state has a different graph implementation");
    auto job=graph->run(*this,std::move(input),options,std::move(attention));
    while(auto step=job.next()) co_yield std::move(step);
}

tyloi::StepSequence<tyloi::models::Decoded> family::Model::warmup(
        tyloi::models::State& value, const tyloi::models::DecodeOptions& options) const {
    auto& state=dynamic_cast<family::State&>(value);
    if (!state.belongs_to(*this)) throw std::invalid_argument("Qwen4 state belongs to a different model");
    const auto* reuse=tyloi::cuda::env_lookup("TYLOINFER_QWEN4_REUSE_GRAPHS");
    state.reuse_decode_graphs=!reuse || reuse[0]!='0';
    const auto* setting=tyloi::cuda::env_lookup("TYLOINFER_QWEN4_WARMUP_GRAPHS");
    if(!state.reuse_decode_graphs || (setting && setting[0]=='0') || !options.enabled ||
        max_position_embeddings()<32 || !streamed_decode_graphs()) co_return;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = *layers[i];
        if (block.device != device || (block.qsa && !block.qsa->graph_capacity(*state.layers[i]->qsa)) ||
            (block.ple && !block.ple->graph_supported()) ||
            !expert_graph_requirements(block.ffn, device, 1)) co_return;
    }
    struct Reset {
        family::State& state;
        ~Reset() {
            if(auto* graph=dynamic_cast<Qwen4DecodeGraph*>(state.graph_registry.get())) graph->startup_warmup=false;
            try { state.reset(1); } catch (...) {}
        }
    } reset{state};
    const auto start=std::chrono::steady_clock::now();
    co_yield tyloi::GraphPhase::warmup;
    const auto tensor_options=::tyloi::TensorOptions().device(device).dtype(::tyloi::kInt64);
    auto ids = ::tyloi::cuda::tensor(std::vector<std::int64_t>{17 % metadata.vocab_size},
        tensor_options.device(::tyloi::kCPU)).to(device).reshape({1, 1});
    co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit,nullptr,state.reset_growth(1)};
    state.reset(1);
    tyloi::models::ForwardOptions forward_options;
    forward_options.primary=device.index;
    tyloi::models::Input seed;
    seed.ids = ids;
    co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, state.growth(seed, forward_options)};
    (void)forward(std::move(seed), state, forward_options);
    co_yield tyloi::StepState::advanced;
    co_yield tyloi::GraphPhase::target;
    if(!state.graph_registry)state.graph_registry=std::make_unique<Qwen4DecodeGraph>(*this,state);
    auto* graph=dynamic_cast<Qwen4DecodeGraph*>(state.graph_registry.get());
    if (!graph) throw std::logic_error("Qwen4 state has a different graph implementation");
    graph->startup_warmup=true;
    for(auto projection : {tyloi::models::DecodeOptions::Projection::greedy,
                           tyloi::models::DecodeOptions::Projection::logits}) {
        tyloi::models::Input input;
        input.ids=ids.narrow(1,0,1);
        auto policy=options;
        policy.projection=projection;
        auto job=decode(std::move(input),state,{},policy);
        while(auto step=job.next()) {
            if(step.graph || step.workspace || step.layer || !step.value) co_yield std::move(step);
        }
    }
    state.reset(1);
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_get_current_cuda_stream()));
    std::cerr<<"runtime_qwen4_graph_warmup target_captures="<<state.decode_graph_captures<<" ms="
        <<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<'\n';
    co_yield tyloi::GraphPhase::settle;
}
