#include "capture_fixture.h"
#include "engine/backends/cuda/executor/gdn_recorded_replay_batch.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/ops/gdn.h"
#include "engine/weights/memory.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
using Batch=tyloi::cuda::RecordedGdnReplayBatch;
static ::tyloi::DenseTensor data(std::vector<int64_t> shape,float phase,float scale) {
 auto a=::tyloi::cuda::empty(shape,::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
 for(int64_t i=0;i<a.numel();++i)a.data_ptr<float>()[i]=scale*std::sin(float(i)*.037f+phase);
 return a.to(::tyloi::kCUDA);
}
static void exact(const ::tyloi::DenseTensor& a,const ::tyloi::DenseTensor& b,const char* label) {
 auto x=a.cpu().contiguous(),y=b.cpu().contiguous();
 if(x.sizes()!=y.sizes()||x.scalar_type()!=y.scalar_type()||std::memcmp(x.data_ptr(),y.data_ptr(),x.nbytes()))throw std::runtime_error(label);
}
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}

static void check_prefill_state_backing() {
    using namespace tyloi;
    const Device device(kCUDA, mfq_current_cuda_device());
    constexpr int hidden = 32, width = 128, channels = 3 * width;
    ops::GdnWeights weights;
    weights.input_projection = {data({channels, hidden}, .1f, .01f),
        data({width, hidden}, .2f, .01f), data({1, hidden}, .3f, .01f), data({1, hidden}, .4f, .01f)};
    weights.output = data({hidden, width}, .5f, .01f);
    weights.conv = data({channels, 4}, .6f, .01f);
    weights.dt_bias = data({1}, .7f, .01f);
    weights.a_log = data({1}, .8f, .01f);
    weights.norm = cuda::ones({width}, weights.a_log.options());
    ops::Gdn gdn(std::move(weights), 1, 1, width, 4, 1e-6, false, device);
    ops::Gdn::State state;
    if (gdn.ordinary_growth_bytes(state, 1, 129).first != gdn.ordinary_growth_bytes(state, 1, 17).first)
        throw std::runtime_error("GDN persistent state was budgeted against the full prompt");
    (void)gdn.forward_chunk(state, data({1, 129, hidden}, .9f, .1f), true);
    if (!state.conv.defined() || state.conv.backing_nbytes() != state.conv.nbytes())
        throw std::runtime_error("GDN convolution state retained the prompt's backing");
}
struct Fixture {
 std::vector<Batch::Layer> layers;
 std::vector<::tyloi::DenseTensor> initial,reference_state,reference_conv;
 int tokens;
 Fixture(int n,int t,bool uniform=false):tokens(t) {
  for(int i=0;i<n;++i) {
   const int nk=uniform?16:(i%3+1),nv=uniform?48:2*nk,channels=(2*nk+nv)*128;
   auto qkv=data({1,t,channels+(uniform?0:7)},.3f+i,.4f);
   if(i%2)qkv=qkv.to(::tyloi::kFloat16);
   qkv=qkv.narrow(2,0,channels);
   auto updates=data({t,nv,257},.17f+i,.02f);
   auto host=updates.cpu();for(int x=0;x<t*nv;++x)host.data_ptr<float>()[x*257+256]=.98f;updates.copy_(host);
   auto conv=data({1,3,channels},.1f+i,.2f),state=data({1,nv,128,128},.2f+i,.01f);
   initial.push_back(state.clone());reference_state.push_back(state.clone());reference_conv.push_back(::tyloi::cuda::empty_like(conv));
   if(!uniform && i==1) {auto offset=::tyloi::cuda::empty({state.numel()+1},state.options()).narrow(0,1,state.numel()).reshape_as(state);offset.copy_(state);state=std::move(offset);}
   layers.push_back({qkv,updates,conv,::tyloi::cuda::empty_like(conv),state,nk,bool(i%2),bool((i/2)%2)});
  }
 }
 void reset(){for(size_t i=0;i<layers.size();++i){layers[i].recurrent.copy_(initial[i]);reference_state[i].copy_(initial[i]);layers[i].convolution.fill_(-.37f);reference_conv[i].fill_(.91f);}}
 void reference(int keep) {
  for(size_t i=0;i<layers.size();++i) {
   auto& x=layers[i];if(!try_gdn_replay_updates_cuda(x.qkv,x.updates,x.initial_convolution,reference_state[i],reference_conv[i],reference_state[i],keep,x.transposed))throw std::runtime_error("Single layer reference unavailable");
  }
 }
 void verify(){for(size_t i=0;i<layers.size();++i){exact(layers[i].convolution,reference_conv[i],"Batch convolution differs");exact(layers[i].recurrent,reference_state[i],"Batch recurrence differs");}}
};
template<class Execute, class Restore>
void capture(tyloi::cuda::DecodeWindow& window, Execute execute, Restore restore) {
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            execute();
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception())) throw;
            warm = true;
        }
        if (!warm) break;
        restore();
        recording->pause();
        recording->resume();
    }
    recording->complete();
}

static void check_replay_growth() {
    using namespace tyloi;
    Fixture fixture(2, 4, true);
    const auto device = fixture.layers.front().qkv.device();
    const auto descriptors = fixture.layers.size() * sizeof(GdnReplayLayer);
    const auto first_bytes = fixture.layers[0].convolution.nbytes();
    const auto second_bytes = fixture.layers[1].convolution.nbytes();
    const auto context = cuda::default_context(device.index);
    const auto before = context->memory_stats().allocated;
    const auto check_growth = [&](const std::optional<Batch::Plan>& plan, std::size_t scratch) {
        const std::vector<std::pair<Device, std::size_t>> expected{
            {device, descriptors + scratch}, {Device(kCPU), descriptors}};
        if (!plan || plan->growth() != expected)
            throw std::runtime_error("GDN replay admission misstated descriptor or scratch growth");
    };

    check_growth(Batch::plan(fixture.layers, {}), first_bytes + second_bytes);
    if (context->memory_stats().allocated != before)
        throw std::runtime_error("planning fresh GDN replay allocated device memory");
    std::vector<DenseTensor> workspace{cuda::empty_like(fixture.layers[0].convolution)};
    workspace.push_back(workspace.front());
    const auto* reused = workspace.front().data_ptr();
    const auto after_fixture = context->memory_stats().allocated;
    auto planned = Batch::plan(fixture.layers, workspace);
    check_growth(planned, second_bytes);
    if (context->memory_stats().allocated != after_fixture || workspace[1].data_ptr() != reused)
        throw std::runtime_error("planning GDN replay changed the device allocations or workspace");

    workspace.clear();
    auto batch = Batch::materialize(std::move(*planned), workspace);
    if (workspace.size() != fixture.layers.size() || workspace[0].data_ptr() != reused ||
            workspace[1].data_ptr() == reused)
        throw std::runtime_error("GDN replay did not retain the planned scratch or replace its alias");
    check_growth(Batch::plan(fixture.layers, workspace), 0);
    workspace[0] = fixture.layers[0].initial_convolution;
    check_growth(Batch::plan(fixture.layers, workspace), first_bytes);

    auto invalid = fixture.layers;
    invalid[1] = invalid[0];
    if (Batch::plan(std::move(invalid), workspace))
        throw std::runtime_error("GDN replay admitted overlapping recurrent outputs");
    fixture.reset();
    fixture.reference(3);
    batch->run(3);
    fixture.verify();
}

static void check_gdn_weight_preparation() {
    using namespace tyloi;
    using Gdn = ops::Gdn;
    const Device device(kCUDA, mfq_current_cuda_device());
    constexpr int hidden = 32, width = 128, kernel = 4, channels = 3 * width;
    ops::GdnWeights half;
    half.input_projection = {data({channels, hidden}, .1f, .01f), data({width, hidden}, .2f, .01f),
        data({1, hidden}, .3f, .01f), data({1, hidden}, .4f, .01f)};
    half.output = data({hidden, width}, .5f, .01f);
    half.conv = data({channels, kernel}, .6f, .02f).to(kBFloat16);
    half.dt_bias = data({1}, .7f, .01f).to(kBFloat16);
    half.a_log = data({1}, .8f, .01f).to(kBFloat16);
    half.norm = (data({width}, .9f, .1f) + 1.0).to(kBFloat16);
    auto single_precision = half;
    std::size_t prepared_bytes = 0;
    for (auto* constant : {&single_precision.conv, &single_precision.dt_bias,
            &single_precision.a_log, &single_precision.norm}) {
        *constant = constant->dense().to(kFloat32);
        prepared_bytes += constant->nbytes();
    }
    const auto load = [&](ops::GdnWeights source, weights::Memory& ledger) {
        weights::LoadScope load_scope(ledger);
        return std::make_unique<Gdn>(std::move(source), 1, 1, width, kernel, 1e-6, true, device);
    };
    weights::Memory half_ledger, single_ledger;
    const auto actual = load(std::move(half), half_ledger);
    const auto reference = load(std::move(single_precision), single_ledger);
    if (half_ledger.resident_bytes(device) != prepared_bytes || single_ledger.resident_bytes(device) != 0)
        throw std::runtime_error("GDN immutable weight conversion was not counted exactly once");

    enum class Path { single, independent, verify };
    struct Evaluation {
        std::array<Gdn::State, 2> lanes;
        std::array<DenseTensor, 2> initial_conv, initial_recurrent;
        Tensor addresses, output;
        Gdn::VerificationRecord record;
        DenseTensor accepted_conv, accepted_recurrent;
    };
    for (const auto path : {Path::single, Path::independent, Path::verify}) {
        const int lane_count = path == Path::independent ? 2 : 1;
        const int tokens = path == Path::verify ? 3 : 1;
        auto input = data({lane_count, tokens, hidden}, .7f, .2f).to(kFloat16);
        Evaluation candidate, baseline;
        const auto initialize = [&](const Gdn& gdn, Evaluation& eval) {
            for (int lane = 0; lane < lane_count; ++lane) {
                auto& state = eval.lanes[lane];
                gdn.initialize_request_cache(state);
                gdn.forward_chunk(state, data({1, 5, hidden}, .2f + lane, .15f).to(kFloat16), true);
                eval.initial_conv[lane] = state.conv.dense().clone();
                eval.initial_recurrent[lane] = state.recurrent.dense().clone();
            }
            if (path == Path::independent) {
                const std::array<Gdn::IndependentRows, 1> layers{{
                    {{&gdn, &eval.lanes[0]}, {&gdn, &eval.lanes[1]}}}};
                eval.addresses = Gdn::prepare_independent_layers(layers).front();
                if (!eval.addresses) throw std::runtime_error("GDN independent B2 unavailable");
            }
            if (path == Path::verify) {
                if (!gdn.records_verification(eval.lanes[0], tokens))
                    throw std::runtime_error("GDN recorded verification unavailable");
                eval.accepted_conv = cuda::empty_like(eval.initial_conv[0]);
                eval.accepted_recurrent = cuda::empty_like(eval.initial_recurrent[0]);
            }
        };
        const auto reset = [&](Evaluation& eval) {
            for (int lane = 0; lane < lane_count; ++lane) {
                eval.lanes[lane].conv.dense().copy_(eval.initial_conv[lane]);
                eval.lanes[lane].recurrent.dense().copy_(eval.initial_recurrent[lane]);
            }
        };
        const auto run = [&](const Gdn& gdn, Evaluation& eval) {
            auto& state = eval.lanes[0];
            if (path == Path::single) eval.output = gdn.forward_chunk(state, input, true);
            else if (path == Path::independent)
                eval.output = gdn.forward_independent_batch(state, input, gdn.project_inputs(input), eval.addresses);
            else {
                eval.output = gdn.verify_readonly(state, input, eval.record);
                if (!try_gdn_replay_updates_cuda(eval.record.qkv.dense(), eval.record.updates.dense(),
                        state.conv.dense(), state.recurrent.dense(), eval.accepted_conv,
                        eval.accepted_recurrent, 2, eval.record.transposed))
                    throw std::runtime_error("GDN recorded prefix replay unavailable");
            }
            if (!eval.output) throw std::runtime_error("GDN path did not produce output");
        };
        const auto compare = [&] {
            exact(candidate.output.dense(), baseline.output.dense(), "GDN prepared weight output differs");
            for (int lane = 0; lane < lane_count; ++lane) {
                exact(candidate.lanes[lane].conv.dense(), baseline.lanes[lane].conv.dense(),
                    "GDN prepared convolution state differs");
                exact(candidate.lanes[lane].recurrent.dense(), baseline.lanes[lane].recurrent.dense(),
                    "GDN prepared recurrence differs");
            }
            if (path == Path::verify) {
                exact(candidate.record.updates.dense(), baseline.record.updates.dense(), "GDN verification record differs");
                exact(candidate.accepted_conv, baseline.accepted_conv, "GDN accepted convolution differs");
                exact(candidate.accepted_recurrent, baseline.accepted_recurrent, "GDN accepted recurrence differs");
                exact(candidate.lanes[0].conv.dense(), candidate.initial_conv[0], "GDN verification changed live convolution");
                exact(candidate.lanes[0].recurrent.dense(), candidate.initial_recurrent[0], "GDN verification changed live recurrence");
            }
        };
        initialize(*actual, candidate);
        initialize(*reference, baseline);
        run(*actual, candidate);
        run(*reference, baseline);
        compare();
        cuda::DecodeWindow graph(mfq_current_cuda_stream()), expected(mfq_current_cuda_stream());
        const auto record = [&](cuda::DecodeWindow& window, const Gdn& gdn, Evaluation& eval) {
            reset(eval);
            cuda::test::capture_test_window(window, [&] { run(gdn, eval); }, [&] { reset(eval); }, [&] {
                eval.output = {};
                eval.record = {};
            });
        };
        record(graph, *actual, candidate);
        record(expected, *reference, baseline);
        if (!graph.nodes() || graph.nodes() != expected.nodes())
            throw std::runtime_error("BF16 GDN constants introduced extra graph operations");
        reset(candidate);
        reset(baseline);
        for (const float phase : {.1f, -.6f, .8f}) {
            input.copy_(data({lane_count, tokens, hidden}, phase, .3f).to(kFloat16));
            graph.run();
            expected.run();
            compare();
        }
    }
    std::cout << "GDN prepared BF16 constants: M1, independent B2 and verification replays PASS\n";
}

int main(int argc,char** argv)try {
 int devices=0;if(cudaGetDeviceCount(&devices)!=cudaSuccess||!devices)return 77;
 tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
 auto scope = executor.enter();
 const auto stream=mfq_current_cuda_stream();auto pool=tyloi::cuda::GraphPoolLease::acquire(tyloi::cuda::default_context(mfq_current_cuda_device()),stream);::tyloi::cuda::NoGradGuard guard;
 if(argc==2 && std::string(argv[1])=="--copy-batch-override-check") {
  const auto* option=tyloi::cuda::env_lookup("TYLOINFER_RECURRENT_COPY_BATCH");
  if(!option || option[0]!='0')throw std::runtime_error("Copy batch override test requires disabled batching");
  Fixture f(3,4);std::vector<::tyloi::DenseTensor> scratch;
  auto batch=Batch::create(f.layers,scratch);if(!batch)throw std::runtime_error("Valid override batch rejected");
  f.reset();f.reference(3);batch->run(3);f.verify();
  cudaGraph_t captured=nullptr;check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
  batch->run(2);check(cudaStreamEndCapture(stream,&captured));
  size_t count=0;check(cudaGraphGetNodes(captured,nullptr,&count));
  std::vector<cudaGraphNode_t> nodes(count);check(cudaGraphGetNodes(captured,nodes.data(),&count));
  int copies=0,kernels=0;
  for(auto node:nodes) {
   cudaGraphNodeType type;check(cudaGraphNodeGetType(node,&type));
   copies+=type==cudaGraphNodeTypeMemcpy;kernels+=type==cudaGraphNodeTypeKernel;
  }
  check(cudaGraphDestroy(captured));
  if(copies!=int(f.layers.size()) || kernels!=2)throw std::runtime_error("Copy batch override did not select individual copies");
  tyloi::cuda::DecodeWindow graph(stream);capture(graph, [&]{batch->run(2);}, [&]{f.reset();});
  for(auto& layer:f.layers)layer.qkv.copy_(layer.qkv*-.25f);
  f.reset();f.reference(2);graph.run();f.verify();
  std::cout<<"Recorded GDN copy batch override PASS exact_states=12 changed_graphs=1\n";return 0;
 }
 check_prefill_state_backing();
 check_replay_growth();
 check_gdn_weight_preparation();
 int cases=0,graph_cases=0,rejections=0;
 for(int tokens:{1,2,3,4,5,6,7,8}) {
  Fixture f(3,tokens);std::vector<::tyloi::DenseTensor> scratch{f.layers.front().convolution}; // Must replace an aliased workspace.
  auto batch=Batch::create(f.layers,scratch);if(!batch)throw std::runtime_error("Valid mixed batch rejected");
  if(scratch.front().data_ptr()==f.layers.front().convolution.data_ptr())throw std::runtime_error("Aliased scratch reused");
  std::vector<::tyloi::DenseTensor> immutable;for(const auto& x:f.layers)immutable.push_back(x.initial_convolution.clone());
  for(int keep=1;keep<=tokens;++keep){f.reset();f.reference(keep);batch->run(keep);f.verify();for(size_t i=0;i<f.layers.size();++i)exact(f.layers[i].initial_convolution,immutable[i],"Initial convolution changed");cases+=int(f.layers.size())*2;}
  tyloi::cuda::DecodeWindow graph(stream);capture(graph, [&]{batch->run(std::max(1,tokens-1));}, [&]{f.reset();});
  for(float factor:{.75f,-.25f,0.f}){for(auto& x:f.layers){x.qkv.copy_(x.qkv*factor);x.updates.copy_(x.updates*factor);}f.reset();f.reference(std::max(1,tokens-1));graph.run();f.verify();++graph_cases;}
  // One shared output cannot belong to two layers in a parallel commit.
  auto invalid=f.layers;invalid.push_back(invalid.front());auto before=f.layers.front().recurrent.clone();
  if(Batch::create(invalid,scratch))throw std::runtime_error("Overlapping outputs accepted");exact(before,f.layers.front().recurrent,"Rejected batch changed state");++rejections;
  invalid=f.layers;invalid[0].initial_convolution=invalid[0].recurrent.narrow(3,0,1);if(Batch::create(invalid,scratch))throw std::runtime_error("Invalid initial geometry accepted");++rejections;
  for(int bad:{0,tokens+1}){bool rejected=false;try{batch->run(bad);}catch(const std::exception&){rejected=true;}if(!rejected)throw std::runtime_error("Invalid prefix accepted");++rejections;}
 }
 std::vector<::tyloi::DenseTensor> shared;
 Fixture small(3,4),large(3,8,true);
 auto small_batch=Batch::create(small.layers,shared);auto large_batch=Batch::create(large.layers,shared);
 if(!small_batch||!large_batch)throw std::runtime_error("Shared workspace batch rejected");
 for(int keep:{1,3,4}){small.reset();small.reference(keep);small_batch->run(keep);small.verify();cases+=6;}
 for(int keep:{1,7,8}){large.reset();large.reference(keep);large_batch->run(keep);large.verify();cases+=6;}
 tyloi::cuda::DecodeWindow lifetime_graph(stream);capture(lifetime_graph, [&]{small_batch->run(3);}, [&]{small.reset();});
 large_batch.reset();shared.clear();
 for(float scale:{.5f,-.5f}){for(auto& x:small.layers)x.qkv.copy_(x.qkv*scale);small.reset();small.reference(3);lifetime_graph.run();small.verify();++graph_cases;}
 Fixture alias(1,3);alias.reset();alias.layers[0].convolution.copy_(alias.layers[0].initial_convolution);
 alias.layers[0].initial_convolution=alias.layers[0].convolution;std::vector<::tyloi::DenseTensor> alias_work;
 auto alias_batch=Batch::create(alias.layers,alias_work);if(!alias_batch)throw std::runtime_error("Exact conv alias rejected");alias.reference(2);alias_batch->run(2);alias.verify();cases+=2;
 auto partial=alias.layers;auto blob=::tyloi::cuda::empty({partial[0].convolution.numel()+1},partial[0].convolution.options());
 partial[0].initial_convolution=blob.narrow(0,0,blob.numel()-1).reshape_as(partial[0].convolution);
 partial[0].convolution=blob.narrow(0,1,blob.numel()-1).reshape_as(partial[0].convolution);
 if(Batch::create(partial,alias_work))throw std::runtime_error("Partial conv alias accepted");++rejections;
 if(Batch::create({},alias_work))throw std::runtime_error("Empty batch accepted");++rejections;
 std::cout<<"Recorded multilayer GDN replay PASS exact_states="<<cases<<" changed_graphs="<<graph_cases<<" invalid_cases="<<rejections<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
