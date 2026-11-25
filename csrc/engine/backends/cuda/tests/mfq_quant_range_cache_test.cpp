#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/executor/config.h"
#include "engine/backends/cuda/ops/projection/cpu_rows.h"
#include "engine/models/source/model.h"
#include "engine/weights/cache/cache.h"
#include "engine/weights/moe/experts.h"
#include "engine/weights/moe/host/dispatch_plan.h"
#include "engine/weights/moe/prepare/load.h"
#include "engine/weights/moe/prepare/quant_range_source.h"
#include "engine/weights/moe/residency/expert_cache.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tb=tyloi::cuda;
namespace {
// Models may support immediate reads without an independently owned reader.
// The loader must keep their existing cache path, while real I/O failures
// continue to propagate rather than switching to whole-pool materialization.
class WithoutOwningReader final : public tyloi::ModelSource {
public:
    explicit WithoutOwningReader(std::shared_ptr<const tyloi::ModelSource> source):source_(std::move(source)) {}
    const std::vector<std::filesystem::path>& source_paths() const noexcept override { return source_->source_paths(); }
    std::string_view architecture() const noexcept override { return source_->architecture(); }
    const std::unordered_map<std::string,std::string>& metadata() const noexcept override { return source_->metadata(); }
    const std::vector<tyloi::TensorMetadata>& tensors() const noexcept override { return source_->tensors(); }
    const tyloi::TensorMetadata* find_tensor(std::string_view name) const noexcept override { return source_->find_tensor(name); }
    void read_range_into(std::string_view name,std::uint64_t offset,std::byte* data,std::size_t size) const override {
        source_->read_range_into(name,offset,data,size);
    }
    const std::vector<std::string>& assets() const noexcept override { return source_->assets(); }
    bool has_asset(std::string_view name) const noexcept override { return source_->has_asset(name); }
    std::vector<std::byte> read_asset(std::string_view name) const override { return source_->read_asset(name); }
    std::optional<tyloi::ModelGraph> model_graph() const override { return source_->model_graph(); }
private:
    std::shared_ptr<const tyloi::ModelSource> source_;
};

std::vector<float> read(const std::filesystem::path& path,std::size_t count) {
    std::ifstream stream(path,std::ios::binary);
    std::vector<float> values(count);
    stream.read(reinterpret_cast<char*>(values.data()),count*sizeof(float));
    if (!stream || stream.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("invalid independent FP32 fixture: "+path.string());
    return values;
}

std::int64_t slot_bytes(const MixedMoePool& pool) {
    std::vector<tyloi::DenseTensor> fields;
    if (pool.family==MixedMoeFamily::Nint)
        fields={pool.nint.q_packed,pool.nint.row_q_bits,pool.nint.row_q_bit_offsets,
            pool.nint.sub_scale,pool.nint.sub_min,pool.nint.neuron_scale,pool.nint.neuron_min};
    else if(pool.family==MixedMoeFamily::Mxfp4)fields={pool.mxfp4.values,pool.mxfp4.scales};
    else fields={pool.nvq.indices_packed,pool.nvq.aux_packed,pool.nvq.sub_scale_packed,pool.nvq.neuron_scale};
    std::int64_t total=0;
    for (const auto& field:fields) total+=field.numel()*field.element_size();
    return total;
}

MoeRoutePlan route(const std::vector<std::int32_t>& ids,int tokens,int routes) {
    return build_moe_route_plan(tb::tensor(ids,tyloi::TensorOptions().dtype(tyloi::kInt32))
        .reshape({tokens,routes}).to(tyloi::kCUDA),3);
}

// Exercise the production CPU row kernels through immutable source leases.
// The source no longer owns execution; normal mixed dispatch uses Projector.
tyloi::DenseTensor project_source_cpu(const MoeQuantRangeSource& source,
        const tyloi::DenseTensor& input,const MoeRoutePlan& selected) {
    const auto x=input.to(tyloi::kCPU).to(tyloi::kFloat32).contiguous();
    const auto ids=selected.ids.to(tyloi::kCPU).contiguous();
    const auto tokens=ids.size(0),routes=ids.size(1);
    const auto width=source.metadata()->neuron_len,output=source.metadata()->out_per_expert;
    auto result=tb::empty({tokens,routes,output},tyloi::TensorOptions().dtype(tyloi::kFloat16));
    const auto* first=ids.data_ptr<std::int32_t>();
    const auto plan=tyloi::plan_moe_dispatch(
        std::vector<std::int32_t>(first,first+ids.numel()),source.metadata()->n_experts,0,
        [](int){return false;},[](int){return false;});
    std::vector<MoeHostExpertCache::Lease> leases;
    for (const auto& group:plan.groups) {
        leases.push_back(source.acquire_expert(group.expert));
        const auto& pool=leases.back()->weights;
        const auto projection=pool.family==MixedMoeFamily::Nint
            ? make_cpu_projection_rows(pool.nint)
            : pool.family==MixedMoeFamily::Mxfp4
                ? make_cpu_projection_rows(pool.mxfp4) : make_cpu_projection_rows(pool.nvq);
        const auto count=static_cast<int>(group.positions.size());
        std::vector<float> packed(static_cast<std::size_t>(count)*width);
        std::vector<float> values(static_cast<std::size_t>(count)*output);
        for (int row=0;row<count;++row) {
            const auto position=group.positions[row];
            const auto source_row=input.dim()==2 ? position/routes : position;
            std::copy_n(x.data_ptr<float>()+source_row*width,width,packed.data()+row*width);
        }
        projection.run(packed.data(),count,width,values.data(),output,0,output);
        for (int row=0;row<count;++row) {
            auto* destination=result.data_ptr<mfq_half>()+group.positions[row]*output;
            for (int column=0;column<output;++column)
                destination[column]=mfq_half(values[row*output+column]);
        }
    }
    source.record_cpu_projections(leases.size());
    return result.to(input.device());
}

void verify_cpu(const tyloi::DenseTensor& value,const std::vector<float>& reference,
        const std::vector<std::int32_t>& ids,int tokens,int routes,int output) {
    if (!value.is_cuda() || value.dim()!=3 || value.size(0)!=tokens ||
            value.size(1)!=routes || value.size(2)!=output)
        throw std::runtime_error("CPU cold projection output placement/shape mismatch");
    TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
    const auto actual=value.to(tyloi::kCPU).to(tyloi::kFloat32).contiguous();
    for (int sample=0; sample<tokens; ++sample) for (int selected=0; selected<routes; ++selected)
        for (int row=0; row<output; ++row) {
            const double expected=reference[(sample*3+ids[sample*routes+selected])*output+row];
            const double got=actual.data_ptr<float>()[(sample*routes+selected)*output+row];
            if (!std::isfinite(got) || std::abs(got-expected)>1e-5+1e-3*std::abs(expected))
                throw std::runtime_error("selected CPU expert differs from independent FP64 oracle at "+
                    std::to_string(sample)+","+std::to_string(selected)+","+std::to_string(row)+
                    ", error="+std::to_string(std::abs(got-expected)));
        }
}

void verify_gpu(const tyloi::DenseTensor& cached,const tyloi::DenseTensor& original) {
    TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
    const auto actual=cached.to(tyloi::kCPU).contiguous();
    const auto expected=original.to(tyloi::kCPU).contiguous();
    if (actual.sizes()!=expected.sizes() || actual.scalar_type()!=tyloi::kFloat16 ||
            expected.scalar_type()!=tyloi::kFloat16 ||
            std::memcmp(actual.data_ptr(),expected.data_ptr(),actual.numel()*sizeof(mfq_half)))
        throw std::runtime_error("cached GPU expert differs from the canonical full GPU dispatch");
}
}

// This gate exercises production cache registration, misses, hits, eviction,
// failed-read rollback, and original-FP32 CPU fallback on actual layer shapes.
// GPU results must equal the existing canonical GPU dispatch bit-for-bit;
// CPU results are checked against an independent Python codec + FP64 oracle.
int main(int argc,char** argv) try {
    if (argc<2 || argc>7) throw std::runtime_error("expected fixture directory [--host-cache] [--benchmark] [--shared-arena] [--hybrid] [--resident]");
    bool host_cache=false,benchmark=false,shared_arena=false,hybrid=false,resident=false;
    for (int argument=2; argument<argc; ++argument) {
        const std::string option=argv[argument];
        if (option=="--host-cache") host_cache=true;
        else if (option=="--benchmark") benchmark=true;
        else if (option=="--shared-arena") shared_arena=true;
        else if (option=="--hybrid") hybrid=true;
        else if (option=="--resident") resident=true;
        else throw std::runtime_error("unknown range cache test option");
    }
    if (hybrid && (!host_cache || shared_arena)) throw std::runtime_error("hybrid gate requires --host-cache alone");
    if (resident && (!host_cache || hybrid || shared_arena || !tyloi::cuda::env_lookup("TYLOINFER_MOE_PRELOAD_ALL")))
        throw std::runtime_error("resident gate requires --host-cache and TYLOINFER_MOE_PRELOAD_ALL=1 alone");
    const std::filesystem::path root(argv[1]);
    std::ifstream manifest(root/"cases.txt");
    if (!manifest) throw std::runtime_error("missing range cache fixture manifest");
    auto [config,numeric]=tb::load_cuda_execution_config();
    tb::Executor executor(std::move(numeric),0);
    auto execution=executor.enter();
    const tb::FfnMode mode;
    const auto projector=executor.projector(mode);
    std::string name;
    int output,width,tokens,cases=0;
    while (manifest>>name>>output>>width>>tokens) {
        if (tokens!=3) throw std::runtime_error("range cache gate requires three independent samples");
        auto model=tyloi::open_model_source((root/(name+".mfq")).string());
        const auto record=require_tensor(*model,"linear.weight");
        const auto reader=model->tensor_reader("linear.weight");
        std::uint64_t bytes_read=0;
        bool fail_next=false;
        auto store=std::make_shared<tyloi::MfeQuantExpertStore>(record.nbytes,
            [reader,&bytes_read,&fail_next](std::size_t offset,std::uint8_t* data,std::size_t bytes) {
                if (fail_next) { fail_next=false; throw std::runtime_error("injected expert read failure"); }
                bytes_read+=bytes;
                reader(offset,reinterpret_cast<std::byte*>(data),bytes);
            });
        auto source=std::make_shared<MoeQuantRangeSource>(store);
        if (bytes_read>=record.nbytes*2/3)
            throw std::runtime_error("range cache registration materialized the entire expert pool");
        std::int64_t bytes=0;
        for (const auto& pool:source->metadata()->pools) bytes+=slot_bytes(pool);
        // Zero requests automatic sizing; one byte explicitly disables retention.
        const MoeCacheOptions cache_options{
            .policy=config.cache,
            .host_bytes=host_cache ? static_cast<std::size_t>(3*bytes) : 1,
            .preload=config.weights.preload,
            .heterogeneous=config.weights.quant.heterogeneous};
        auto cache=make_moe_expert_cache(hybrid ? 3*bytes : bytes,cache_options);
        auto cached=cache_quant_moe_weight(cache,"linear.weight",source,1,0,"gate");
        finalize_moe_expert_cache(cache);
        // The baseline follows the same canonical field layout and kernels.
        // It is deliberately independent of the range source and cache.
        auto baseline=stage_cpu_mixed_moe(make_mfe(load_mfe_cpu(*model,"linear.weight"),false),
            config.weights.quant.heterogeneous);
        model.reset(); // The owning range reader must survive its ModelSource.
        const auto inputs=read(root/(name+".input.f32"),std::size_t(tokens)*width);
        const auto reference=read(root/(name+".expected.f32"),std::size_t(tokens)*3*output);
        auto x=tb::tensor(inputs).reshape({tokens,width}).to(tyloi::kFloat16).to(tyloi::kCUDA);
        const std::vector<std::int32_t> all={2,0,1,0,1,2,1,2,0};
        const auto cold_route=route(all,tokens,3);
        if (resident) {
            const auto before=bytes_read;
            int cold=0,hot=0;
            for (int expert=0; expert<3; ++expert) {
                if (source->gpu_resident(expert)) ++hot;
                else if (source->host_cache()->contains(source->host_key(expert))) ++cold;
                else throw std::runtime_error("preload left an expert absent from both memory tiers");
            }
            if (!hot || hot+cold!=3 || !source->expert_disk_sealed())
                throw std::runtime_error("resident fixture needs sealed RAM-cold and VRAM-hot experts");
            auto actual=projector.run(*cached,x,cold_route);
            auto gpu=projector.run(*baseline,x,cold_route);
            auto actual_host=actual.to(tyloi::kCPU).to(tyloi::kFloat32).contiguous();
            auto gpu_host=gpu.to(tyloi::kCPU).to(tyloi::kFloat32).contiguous();
            for (int position=0; position<tokens*3; ++position) for (int row=0; row<output; ++row) {
                const int expert=all[position],token=position/3;
                const double expected=source->gpu_resident(expert) ? gpu_host.data_ptr<float>()[position*output+row]
                    : reference[(token*3+expert)*output+row];
                const double got=actual_host.data_ptr<float>()[position*output+row];
                if (!std::isfinite(got) || std::abs(got-expected)>1e-5+1e-3*std::abs(expected))
                    throw std::runtime_error("resident mixed prefill differs from GPU/independent FP64 oracle");
            }
            auto routed=x.unsqueeze(1).expand({tokens,3,width}).contiguous();
            verify_gpu(projector.run(*cached,routed,cold_route),actual);
            // Exercise the one-token adapter and duplicates with every tier.
            auto single=projector.run(*cached,x.narrow(0,0,1).contiguous(),route({2,0,1},1,3));
            auto single_cpu=single.to(tyloi::kCPU).to(tyloi::kFloat32).contiguous();
            auto single_gpu=projector.run(*baseline,x.narrow(0,0,1).contiguous(),route({2,0,1},1,3))
                .to(tyloi::kCPU).to(tyloi::kFloat32).contiguous();
            for (int position=0; position<3; ++position) for (int row=0; row<output; ++row) {
                const double expected=source->gpu_resident(all[position]) ? single_gpu.data_ptr<float>()[position*output+row]
                    : reference[all[position]*output+row];
                const double got=single_cpu.data_ptr<float>()[position*output+row];
                if (!std::isfinite(got) || std::abs(got-expected)>1e-5+1e-3*std::abs(expected))
                    throw std::runtime_error("resident mixed decode differs from GPU/independent FP64 oracle");
            }
            if (bytes_read!=before || source->expert_disk_reads_after_preload()!=0 || source->host_cache()->stats().evictions)
                throw std::runtime_error("resident forward read disk or evicted RAM expert coverage");
            bool refused=false;
            try { source->read_expert(0); } catch (const std::runtime_error&) { refused=true; }
            if (!refused || bytes_read!=before) throw std::runtime_error("sealed expert loader performed a disk read");
            ++cases;
            std::cout<<"resident "<<name<<" all experts preloaded; prefill/decode/route-major oracle PASS; zero expert disk reads"<<std::endl;
            continue;
        }
        if (hybrid) {
            if (!tyloi::cuda::env_lookup("TYLOINFER_MOE_HYBRID_CPU")) throw std::runtime_error("hybrid gate requires TYLOINFER_MOE_HYBRID_CPU=1");
            // Populate RAM with independent FP32 CPU work, then move only
            // expert2 to VRAM. Experts0/1 must execute from their retained RAM
            // fields without rereading SSD; expert2 must remain on the GPU.
            verify_cpu(project_source_cpu(*source,x,cold_route),reference,all,tokens,3,output);
            source->host_cache()->erase(source->host_key(2));
            auto one=x.narrow(0,0,1).contiguous();
            auto hot=route({2},1,1);
            auto expected_hot=projector.run(*baseline,one,hot);
            verify_gpu(projector.run(*cached,one,hot),expected_hot);
            const auto before=bytes_read, projections=source->cpu_projections();
            auto mixed_route=route({2,0,1,0},1,4);
            auto mixed=projector.run(*cached,one,mixed_route);
            verify_gpu(mixed.narrow(1,0,1).contiguous(),expected_hot);
            auto cpu_reference=project_source_cpu(*source,one,route({0,1,0},1,3));
            verify_gpu(mixed.narrow(1,1,3).contiguous(),cpu_reference);
            auto routed_one=one.unsqueeze(1).expand({1,4,width}).contiguous();
            auto routed_mixed=projector.run(*cached,routed_one,mixed_route);
            verify_gpu(routed_mixed,mixed);
            if (bytes_read!=before || !source->gpu_resident(2) || source->gpu_resident(0) ||
                    source->gpu_resident(1) || source->cpu_projections()!=projections+6)
                throw std::runtime_error("hybrid plan reread SSD or changed hot/cold expert ownership");
            // A real SSD miss joins GPU-hot and RAM-cold work in the same call.
            source->host_cache()->erase(source->host_key(1));
            const auto materializations=source->materializations();
            auto three_tiers=projector.run(*cached,one,mixed_route);
            verify_gpu(three_tiers.narrow(1,0,1).contiguous(),expected_hot);
            verify_gpu(three_tiers.narrow(1,2,1).contiguous(),projector.run(*baseline,one,route({1},1,1)));
            verify_gpu(three_tiers.narrow(1,1,1).contiguous(),cpu_reference.narrow(1,0,1).contiguous());
            if (source->materializations()!=materializations+1 || !source->gpu_resident(1) ||
                    !source->gpu_resident(2) || source->gpu_resident(0) || source->cpu_projections()!=projections+7)
                throw std::runtime_error("hybrid SSD admission reread hot weights or misplaced a cold expert");
            ++cases;
            std::cout<<"hybrid "<<name<<" GPU-hot/CPU-cold scalar and route-major output exact PASS"<<std::endl;
            continue;
        }
        if (shared_arena) {
            // Four physical slots serve two independent three-ID sources.
            // The source ID map remains length three and can map into slot 3.
            auto shared=make_moe_expert_cache(4*bytes,cache_options);
            auto first=std::make_shared<MoeQuantRangeSource>(store);
            auto second=std::make_shared<MoeQuantRangeSource>(store);
            auto a=cache_quant_moe_weight(shared,"first.weight",first,1,0,"gate");
            auto b=cache_quant_moe_weight(shared,"second.weight",second,1,1,"gate");
            finalize_moe_expert_cache(shared);
            auto routed=x.unsqueeze(1).expand({tokens,3,width}).contiguous();
            auto prefill=tb::cat({x,x,x,x},0).contiguous();
            std::vector<std::int32_t> prefill_ids;
            for (int repeat=0; repeat<4; ++repeat) prefill_ids.insert(prefill_ids.end(),all.begin(),all.end());
            auto prefill_route=route(prefill_ids,tokens*4,3);
            for (int round=0; round<4; ++round) {
                auto& weight=round%2 ? b : a;
                verify_gpu(projector.run(*weight,x,cold_route),projector.run(*baseline,x,cold_route));
                verify_gpu(projector.run(*weight,routed,cold_route),projector.run(*baseline,routed,cold_route));
                verify_gpu(projector.run(*weight,prefill,prefill_route),projector.run(*baseline,prefill,prefill_route));
            }
            if (first->cpu_projections() || second->cpu_projections())
                throw std::runtime_error("shared physical slots fell back to CPU");
            std::cout<<"shared_arena "<<name<<" source_ids=3 physical_budget_slots=4 GPU bitexact PASS"<<std::endl;
            ++cases;
            continue;
        }
        verify_cpu(projector.run(*cached,x,cold_route),reference,all,tokens,3,output);
        if (source->cpu_projections()!=3) throw std::runtime_error("cold route did not use selected CPU projections");
        const auto cold_read_bytes=bytes_read;
        const auto cold_materializations=source->materializations();
        // Routed inputs use their own route-major row instead of token-major.
        auto routed=x.unsqueeze(1).expand({tokens,3,width}).contiguous();
        verify_cpu(projector.run(*cached,routed,cold_route),reference,all,tokens,3,output);
        if (source->cpu_projections()!=6) throw std::runtime_error("routed CPU input did not use selected experts");
        if (host_cache && (cold_read_bytes!=bytes_read || cold_materializations!=source->materializations()))
            throw std::runtime_error("CPU cold cache hit reread or decoded expert weights");
        for (int expert:{2,0,1,2}) {
            const auto selected=route(std::vector<std::int32_t>(tokens,expert),tokens,1);
            const auto before=bytes_read;
            auto original=projector.run(*baseline,x,selected);
            verify_gpu(projector.run(*cached,x,selected),original);
            if (!host_cache && bytes_read==before) throw std::runtime_error("GPU cache miss did not read the selected expert");
            if (host_cache && bytes_read!=before) throw std::runtime_error("RAM to GPU promotion reread SSD weights");
            const auto after=bytes_read;
            verify_gpu(projector.run(*cached,x,selected),original);
            if (bytes_read!=after) throw std::runtime_error("GPU cache hit reread expert weights");
            if (host_cache) for (int id=0; id<3; ++id) {
                const bool retained=source->host_cache()->contains(source->host_key(id));
                if (retained==source->gpu_resident(id))
                    throw std::runtime_error("RAM cold and GPU hot cache residency is inconsistent");
            }
        }
        const auto selected=route(std::vector<std::int32_t>(tokens,0),tokens,1);
        const auto projected_cpu=source->cpu_projections();
        if (host_cache) {
            const auto before=bytes_read;
            const std::vector<std::int32_t> cold_ids(tokens,0);
            verify_cpu(project_source_cpu(*source,x,selected),reference,cold_ids,tokens,1,output);
            if (bytes_read!=before) throw std::runtime_error("GPU-evicted expert did not execute directly from RAM");
            // Force the existing I/O failure gate to exercise a true SSD miss.
            source->host_cache()->erase(source->host_key(0));
        }
        fail_next=true;
        bool failed=false;
        try { projector.run(*cached,x,selected); }
        catch (const std::runtime_error& error) { failed=std::string(error.what())=="injected expert read failure"; }
        if (!failed || fail_next) throw std::runtime_error("expert read failure was hidden or not exercised");
        verify_gpu(projector.run(*cached,x,selected),projector.run(*baseline,x,selected));
        if (source->cpu_projections()!=projected_cpu+(host_cache ? 1 : 0))
            throw std::runtime_error("GPU hot routes unexpectedly used CPU projections");
        // Exercise the public loader used by the native attention adapters,
        // including its owning ModelSource range callback after model release.
        auto loaded_model=tyloi::open_model_source((root/(name+".mfq")).string());
        const auto load_cached=[&](const tyloi::source::Source& model) {
            tyloi::weights::Cache owner;
            owner.begin_load();
            owner.configure(bytes,config.cache,config.weights.preload,{});
            auto options=config.weights;
            options.min_slots=1;
            auto loaded=owner.loader(model,options,
                {.target=tyloi::Device(tyloi::DeviceType::cuda,0)})
                .experts("linear.weight",true,0,"gate");
            owner.finalize();
            return loaded; // The immutable weight retains its cache owner.
        };
        auto loaded=load_cached(*loaded_model);
        loaded_model.reset();
        verify_gpu(projector.run(loaded,x,selected),projector.run(*baseline,x,selected));
        verify_cpu(projector.run(loaded,x,cold_route),reference,all,tokens,3,output);
        if (!cases) {
            WithoutOwningReader borrowed(tyloi::open_model_source((root/(name+".mfq")).string()));
            auto compatible=load_cached(borrowed);
            verify_gpu(projector.run(compatible,x,selected),projector.run(*baseline,x,selected));
        }
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto stats=source->host_cache()->stats();
        if (stats.managed_peak_bytes>stats.budget_bytes || stats.managed_bytes>stats.budget_bytes || stats.transient_bytes)
            throw std::runtime_error("retained host expert budget or transient lifetime violated");
        if (host_cache && (!stats.gpu_demotions || !stats.promotions || !stats.hits))
            throw std::runtime_error("tiered expert migration was not exercised");
        std::cout<<name<<" shape="<<output<<'x'<<width<<" cache_slots=1 slot_bytes="<<bytes
            <<" cpu_projections="<<source->cpu_projections()<<" read_bytes="<<bytes_read
            <<" host_managed_peak="<<stats.managed_peak_bytes<<" host_budget="<<stats.budget_bytes
            <<" host_hits="<<stats.hits<<" host_demotions="<<stats.gpu_demotions<<std::endl;
        if (benchmark) {
            // Include activation/ID readback, expert materialization on misses,
            // original-FP32 CPU math and result upload. This is a component
            // measurement with a warmed filesystem, not model tokens/second.
            const auto cpu_route=route(std::vector<std::int32_t>(tokens,2),tokens,1);
            if (source->gpu_resident(2)) throw std::runtime_error("benchmark expert must be cold");
            const auto before_read=bytes_read,before_decode=source->materializations();
            tyloi::DenseTensor result;
            const auto started=std::chrono::steady_clock::now();
            for (int repeat=0; repeat<3; ++repeat) {
                result=project_source_cpu(*source,x,cpu_route);
                TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
            }
            const auto elapsed=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-started).count()/3;
            verify_cpu(result,reference,std::vector<std::int32_t>(tokens,2),tokens,1,output);
            std::cout<<"cpu_source_benchmark "<<name<<" host_cache="<<host_cache<<" samples="<<tokens
                <<" repeats=3 us_per_projection="<<elapsed<<" read_bytes="<<bytes_read-before_read
                <<" materializations="<<source->materializations()-before_decode<<std::endl;
        }
        ++cases;
    }
    if (!manifest.eof() || !cases) throw std::runtime_error("invalid range cache manifest");
    std::cout<<"quantized range GPU cache + CPU cold cases passed="<<cases<<'\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
