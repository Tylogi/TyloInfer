#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4_exp/factory.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "capture_fixture.h"
#include "optimizations/qwen4/residual.h"
#include "optimizations/qwen4/gate_up.h"
#include "optimizations/qwen4/down.h"
#include "engine/backends/cuda/kernels/projection/gguf/residual/residual.h"
#include "engine/backends/cuda/kernels/projection/gguf/residual/residual_prepare.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "components/ggml/src/ggml-quants.h"
#include "engine/tensor/encoding/ggml.h"
#include "engine/weights/moe/ggml_bank.h"
#include "engine/weights/moe/prepare/projection.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

using namespace tyloi;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static Tensor values(std::vector<int64_t> shape, ScalarType dtype) {
    auto host = cuda::empty(shape, TensorOptions{}.device(kCPU).dtype(kFloat32));
    for (int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = std::sin(float(i) * .123f) * 3.7f;
    auto typed = host.to(dtype);
    if (dtype == kFloat16 && typed.numel() >= 5) {
        auto* bits = static_cast<std::uint16_t*>(typed.data_ptr());
        bits[0] = 0x8000; bits[1] = 0x0001; bits[2] = 0x7c00;
        bits[3] = 0x7e15; bits[4] = 0xfe29;
    }
    return typed.to(kCUDA);
}

struct SelectionEnvironment {
    std::optional<std::string> saved;
    SelectionEnvironment() {
        if (const auto* value = std::getenv("TYLOINFER_MODEL_OPTIMIZATIONS")) saved = value;
        set("auto");
    }
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s("TYLOINFER_MODEL_OPTIMIZATIONS", value ? value : "");
#else
        if (value) setenv("TYLOINFER_MODEL_OPTIMIZATIONS", value, 1);
        else unsetenv("TYLOINFER_MODEL_OPTIMIZATIONS");
#endif
    }
    ~SelectionEnvironment() { set(saved ? saved->c_str() : nullptr); }
};

static void same(const Tensor& actual, const Tensor& expected) {
    auto a = actual.dense().cpu(), b = expected.dense().cpu();
    require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type(),
        "operator output changed shape or dtype");
    require(a.nbytes() == b.nbytes() && (!a.nbytes() ||
        !std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes())),
        "operator output differs from the original model");
}

static Tensor random_values(std::vector<int64_t> shape, ScalarType dtype, unsigned seed) {
    auto host = cuda::empty(shape, TensorOptions{}.device(kCPU).dtype(kFloat32));
    std::mt19937 generator(seed);
    std::normal_distribution<float> distribution(0, .2f);
    for (int64_t i = 0; i < host.numel(); ++i) host.data_ptr<float>()[i] = distribution(generator);
    return host.to(dtype).to(kCUDA);
}

static void close(const Tensor& actual, const Tensor& expected) {
    auto a = actual.dense().to(kFloat32).cpu(), b = expected.dense().to(kFloat32).cpu();
    require(a.sizes() == b.sizes(), "router output shape changed");
    for (int64_t i = 0; i < a.numel(); ++i) {
        const float x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
        require(std::isfinite(x) && std::abs(x-y) <= 2e-5f * (1 + std::abs(y)),
            "router FP32 accumulation differs from reference");
    }
}

static double router_time(const models::qwen4::Layer& layer, const Tensor& input, const Tensor& weight,
        bool prepare = false) {
    constexpr int count = 100;
    cuda::DecodeWindow graph(mfq_current_cuda_stream());
    std::vector<Tensor> retained;
    models::Moe weights;
    weights.router = weight;
    weights.gate_up = {weight};
    cuda::test::capture_test_window(graph, [&] {
        for (int i = 0; i < count; ++i) {
            if (prepare) {
                auto result = layer.prepare_routing(input, weights);
                retained.push_back(std::move(result.source));
                retained.push_back(std::move(result.logits));
            } else retained.push_back(layer.router_logits(input, weight));
        }
    }, [] {}, [&] { retained.clear(); });
    require(graph.valid(), "router did not record a graph");
    graph.run();
    if (prepare) {
        auto reference = layer.prepare_routing(input, weights);
        same(retained[retained.size()-2], reference.source);
        same(retained.back(), reference.logits);
    } else same(retained.back(), layer.router_logits(input, weight));
    cudaEvent_t begin, end;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaEventCreate(&begin));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaEventCreate(&end));
    std::array<float, 7> samples{};
    for (auto& ms : samples) {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventRecord(begin, mfq_current_cuda_stream()));
        for (int i = 0; i < 5; ++i) graph.run();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventRecord(end, mfq_current_cuda_stream()));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventSynchronize(end));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    }
    cudaEventDestroy(begin); cudaEventDestroy(end);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2] * 1000.0 / (5 * count);
}



template<class Run> static double residual_time(Run run) {
    cuda::DecodeWindow graph(mfq_current_cuda_stream());
    cuda::test::capture_test_window(graph, [&] { for (int i=0;i<64;++i) run(i); }, [] {}, [] {});
    require(graph.valid(), "residual kernel did not capture");
    for(int warm=0;warm<64;++warm)graph.run();
    cudaEvent_t begin, end;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaEventCreate(&begin));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaEventCreate(&end));
    std::array<float,7> samples{};
    for(auto& ms:samples) {
        cudaEventRecord(begin,mfq_current_cuda_stream());
        for(int r=0;r<5;++r)graph.run();
        cudaEventRecord(end,mfq_current_cuda_stream());
        cudaEventSynchronize(end);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms,begin,end));
    }
    cudaEventDestroy(begin);cudaEventDestroy(end);
    std::sort(samples.begin(),samples.end());
    return samples[3]*1000.0/(64*5);
}

static Tensor quantized_residual_weight(int rows,int columns,ggml_type type,unsigned seed=0) {
    auto source=random_values({rows,columns},kFloat32,rows+columns+seed).dense().cpu();
    const auto stride=columns/ggml_blck_size(type)*ggml_type_size(type);
    auto host=cuda::empty({int64_t(rows*stride)},source.options().dtype(kUInt8));
    if(type==GGML_TYPE_Q8_0)quantize_row_q8_0_ref(source.data_ptr<float>(),static_cast<block_q8_0*>(host.data_ptr()),source.numel());
    else if(type==GGML_TYPE_Q4_K)quantize_row_q4_K_ref(source.data_ptr<float>(),static_cast<block_q4_K*>(host.data_ptr()),source.numel());
    else if(type==GGML_TYPE_Q6_K)quantize_row_q6_K_ref(source.data_ptr<float>(),static_cast<block_q6_K*>(host.data_ptr()),source.numel());
    else quantize_row_q5_K_ref(source.data_ptr<float>(),static_cast<block_q5_K*>(host.data_ptr()),source.numel());
    auto encoded=std::make_shared<GgmlQuantizedTensor>();
    encoded->packed=host.to(kCUDA);encoded->out=rows;encoded->neuron_len=columns;
    encoded->row_bytes=stride;encoded->type=type;return encoded;
}

static void test_down(const models::qwen4::Layer& layer) {
    ops::ExpertSpec spec;
    layer.configure_experts(spec);
    require(spec.down != nullptr, "Down optimization was not installed");
    const bool timing = std::getenv("TYLOINFER_TEST_DOWN_TIMING") != nullptr;
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0})
    for (auto shape : {std::array<int, 2>{2048, 512}, {71, 256}, {1024, 1024}}) {
        const auto rows = shape[0], columns = shape[1];
        const int experts = 16, routes = 8;
        auto tensor = quantized_residual_weight(experts * rows, columns, type, 27);
        const auto& weight = *tensor.representation<GgmlQuantizedTensor>();
        for (int tokens : {1, 2, 3, 4, 5, 7, 8}) for (bool masked : {false, true}) {
            auto ids_host = cuda::empty({tokens, routes}, TensorOptions{}.device(kCPU).dtype(kInt64));
            for (int i = 0; i < tokens * routes; ++i) ids_host.data_ptr<int64_t>()[i] = (i % routes + 3 * (i / routes)) % experts;
            if (masked) { ids_host.data_ptr<int64_t>()[0] = -1; ids_host.data_ptr<int64_t>()[1] = experts; }
            auto ids = ids_host.to(kCUDA);
            auto host = cuda::empty({experts}, ids_host.options());
            for (int i = 0; i < experts; ++i) host.data_ptr<uint64_t>()[i] = masked && i % 3 == 0 ? 0 :
                reinterpret_cast<uint64_t>(weight.packed.data_ptr()) + std::uint64_t(i) * rows * weight.row_bytes;
            auto addresses = host.to(kCUDA);
            auto groups = cuda::empty({int64_t((tokens * routes + 1) * sizeof(cuda::RouteGroup))}, ids.options().dtype(kUInt8));
            const auto stream = mfq_current_cuda_stream();
            cuda::prepare_route_groups(ids.data_ptr<int64_t>(), tokens * routes, tokens, groups.data_ptr<cuda::RouteGroup>(), stream);
            auto source = random_values({tokens * routes, columns}, kFloat32, 83);
            auto input = cuda::empty({int64_t(tokens * routes * cuda::gguf::q8_row_bytes(columns))}, groups.options());
            cuda::gguf::quantize_input(source.dense().data_ptr<float>(), tokens * routes, columns, input.data_ptr(), stream);
            auto output = random_values({tokens, routes, rows}, kFloat32, 54).dense();
            auto expected = output.clone();
            const auto baseline = [&](int) {
                cuda::gguf::grouped_routed_matvec_q8(type, addresses.data_ptr<uint64_t>(), weight.row_bytes, experts,
                    rows, columns, ids.data_ptr<int64_t>(), groups.data_ptr<cuda::RouteGroup>(), tokens, routes,
                    input.data_ptr(), true, expected.data_ptr<float>(), stream, masked);
            };
            const auto optimized = [&](int) {
                require(optimizations::qwen4::down_cuda(type, addresses.data_ptr<uint64_t>(), weight.row_bytes, experts,
                    rows, columns, ids.data_ptr<int64_t>(), groups.data_ptr<cuda::RouteGroup>(), tokens, routes,
                    input.data_ptr(), output.data_ptr<float>(), masked, stream), "supported Down shape was rejected");
                TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
            };
            baseline(0); optimized(0);
            try { same(output, expected); }
            catch (...) { std::cerr << "down type=" << int(type) << " N=" << rows << " K=" << columns << " M=" << tokens << '\n'; throw; }
            auto bank=std::make_shared<GgmlExpertBank>();bank->image=weight;bank->image.out=rows;
            bank->source_id=1;bank->experts=experts;bank->target=Device(kCUDA,0);
            weights::ExpertRows route_rows{};
            route_rows.tokens=tokens;route_rows.routes=routes;route_rows.experts=experts;
            route_rows.device_ids=ids;route_rows.device_groups=groups;
            const auto integrated=[&] {return spec.down(bank,addresses,route_rows,input,output,masked);};
            if((type==GGML_TYPE_Q6_K && tokens==1) || (type==GGML_TYPE_Q8_0 && tokens>4))
                require(!integrated(),"preferred generic Down tile was replaced");
            else {
                require(integrated(),"supported Down operator was rejected");same(output,expected);
                if(rows==71 && !masked) {
                    cuda::DecodeWindow graph(stream);
                    cuda::test::capture_test_window(graph,[&]{require(integrated(),"Down capture rejected");},[]{},[]{});
                    require(graph.valid(),"Down operator did not capture");graph.run();same(output,expected);
                    std::swap(host.data_ptr<uint64_t>()[0],host.data_ptr<uint64_t>()[1]);
                    host.data_ptr<uint64_t>()[2]=0;
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(addresses.data_ptr(),host.data_ptr(),host.nbytes(),cudaMemcpyHostToDevice,stream));
                    std::swap(ids_host.data_ptr<int64_t>()[0],ids_host.data_ptr<int64_t>()[routes-1]);
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(ids.data_ptr(),ids_host.data_ptr(),ids.nbytes(),cudaMemcpyHostToDevice,stream));
                    cuda::prepare_route_groups(ids.data_ptr<int64_t>(),tokens*routes,tokens,groups.data_ptr<cuda::RouteGroup>(),stream);
                    baseline(0);graph.run();same(output,expected);
                    if(tokens==1){route_rows.device_groups={};require(integrated(),"single Down route rejected");same(output,expected);}
                    route_rows.tokens=0;require(!integrated(),"unsupported Down window was accepted");
                }
            }
            if (timing && rows == 2048 && !masked) {
                const auto before = residual_time(baseline), after = residual_time(optimized);
                same(output, expected);
                std::cout << "down type=" << int(type) << " M=" << tokens << " generic_us=" << before << " package_us=" << after << '\n';
            }
        }
    }
}

static void test_gate_up(const models::qwen4::Layer& layer) {
    const bool timing=std::getenv("TYLOINFER_TEST_GATE_UP_TIMING")!=nullptr;
    ops::ExpertSpec spec;
    layer.configure_experts(spec);
    require(spec.gate_up!=nullptr,"expert optimization was not installed");
    const auto options=TensorOptions{}.device(kCPU);
    for(auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q5_K})for(auto shape:{std::array<int,2>{512,2048},{96,256},{37,768}}) {
        const auto rows=shape[0],columns=shape[1];
        const int experts=16,routes=8;
        auto wg=quantized_residual_weight(experts*rows,columns,type,11);
        auto wu=quantized_residual_weight(experts*rows,columns,type,37);
        const auto& gate_weight=*wg.representation<GgmlQuantizedTensor>();
        const auto& up_weight=*wu.representation<GgmlQuantizedTensor>();
        for(int tokens:{1,2,3,4,5,7,8})for(bool masked:{false,true}) {
            auto ids_host=cuda::empty({tokens,routes},options.dtype(kInt64));
            for(int i=0;i<tokens*routes;++i)ids_host.data_ptr<int64_t>()[i]=(i%routes+3*(i/routes))%experts;
            if(masked){ids_host.data_ptr<int64_t>()[0]=-1;ids_host.data_ptr<int64_t>()[1]=experts;}
            auto ids=ids_host.to(kCUDA);
            auto ga_host=cuda::empty({experts},options.dtype(kInt64));
            auto ua_host=cuda::empty_like(ga_host);
            for(int i=0;i<experts;++i) {
                ga_host.data_ptr<uint64_t>()[i]=masked && i%3==0?0:
                    reinterpret_cast<uint64_t>(gate_weight.packed.data_ptr())+i*rows*gate_weight.row_bytes;
                ua_host.data_ptr<uint64_t>()[i]=masked && i%4==1?0:
                    reinterpret_cast<uint64_t>(up_weight.packed.data_ptr())+i*rows*up_weight.row_bytes;
            }
            auto ga=ga_host.to(kCUDA),ua=ua_host.to(kCUDA);
            auto groups=cuda::empty({int64_t((tokens*routes+1)*sizeof(cuda::RouteGroup))},options.dtype(kUInt8).device(kCUDA));
            const auto stream=mfq_current_cuda_stream();
            cuda::prepare_route_groups(ids.data_ptr<int64_t>(),tokens*routes,tokens,groups.data_ptr<cuda::RouteGroup>(),stream);
            auto source=random_values({tokens,columns},kFloat32,46);
            auto input=cuda::empty({int64_t(tokens*cuda::gguf::q8_row_bytes(columns))},groups.options());
            cuda::gguf::quantize_input(source.dense().data_ptr<float>(),tokens,columns,input.data_ptr(),stream);
            auto gate=cuda::empty({tokens,routes,rows},source.options()),up=cuda::empty_like(gate);
            auto gate_expected=cuda::empty_like(gate),up_expected=cuda::empty_like(gate);
            auto hidden=cuda::empty({int64_t(tokens*routes*(rows%32==0?cuda::gguf::q8_row_bytes(rows):1))},groups.options());
            auto hidden_expected=cuda::empty_like(hidden);
            const auto baseline=[&](int) {
                cuda::gguf::grouped_routed_matvec_q8(type,ga.data_ptr<uint64_t>(),gate_weight.row_bytes,experts,rows,columns,
                    ids.data_ptr<int64_t>(),groups.data_ptr<cuda::RouteGroup>(),tokens,routes,input.data_ptr(),false,gate_expected.data_ptr<float>(),stream);
                cuda::gguf::grouped_routed_matvec_q8(type,ua.data_ptr<uint64_t>(),up_weight.row_bytes,experts,rows,columns,
                    ids.data_ptr<int64_t>(),groups.data_ptr<cuda::RouteGroup>(),tokens,routes,input.data_ptr(),false,up_expected.data_ptr<float>(),stream);
                if(rows%32==0)cuda::gguf::quantize_moe_hidden(gate_expected.data_ptr<float>(),up_expected.data_ptr<float>(),tokens*routes,rows,
                    true,0,hidden_expected.data_ptr(),stream);
            };
            const auto optimized=[&](int,bool fused) {
                require(optimizations::qwen4::gate_up_cuda(type,ga.data_ptr<uint64_t>(),ua.data_ptr<uint64_t>(),
                    gate_weight.row_bytes,up_weight.row_bytes,experts,rows,columns,ids.data_ptr<int64_t>(),groups.data_ptr<cuda::RouteGroup>(),
                    tokens,routes,input.data_ptr(),gate.data_ptr<float>(),up.data_ptr<float>(),fused?hidden.data_ptr():nullptr,stream),
                    "supported expert pair was rejected");
                TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
                if(!fused && rows%32==0)cuda::gguf::quantize_moe_hidden(gate.data_ptr<float>(),up.data_ptr<float>(),tokens*routes,rows,
                    true,0,hidden.data_ptr(),stream);
            };
            baseline(0);optimized(0,false);
            try{same(gate,gate_expected);same(up,up_expected);}
            catch(...){std::cerr<<"pair type="<<int(type)<<" rows="<<rows<<" K="<<columns<<" M="<<tokens<<" masked="<<masked<<'\n';throw;}
            if(rows%32==0){same(hidden,hidden_expected);optimized(0,true);same(hidden,hidden_expected);}
            auto make_bank=[&](const GgmlQuantizedTensor& image) {
                auto bank=std::make_shared<GgmlExpertBank>();bank->image=image;bank->image.out=rows;
                bank->source_id=1;bank->experts=experts;bank->target=Device(kCUDA,0);return bank;
            };
            const Tensor gate_bank=make_bank(gate_weight),up_bank=make_bank(up_weight);
            auto down_bank=make_bank(up_weight);down_bank->image.neuron_len=rows;down_bank->image.out=columns;
            weights::ExpertRows route_rows{};
            route_rows.tokens=tokens;route_rows.routes=routes;route_rows.experts=experts;
            route_rows.device_ids=ids;route_rows.device_groups=groups;
            const auto integrated=[&] {return spec.gate_up(gate_bank,up_bank,down_bank,ga,ua,route_rows,input,input);};
            auto result=integrated();
            if(rows%32==0)same(result,hidden_expected);
            else require(!result.defined(),"unaligned hidden width did not select the generic implementation");
            if(rows==96 && !masked) {
                cuda::DecodeWindow graph(stream);
                DenseTensor captured;
                cuda::test::capture_test_window(graph,[&]{captured=integrated();},[]{},[&]{captured={};});
                require(graph.valid(),"expert pair did not capture");
                graph.run();same(captured,hidden_expected);
                std::swap(ga_host.data_ptr<uint64_t>()[0],ga_host.data_ptr<uint64_t>()[1]);
                ga_host.data_ptr<uint64_t>()[2]=0;
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(ga.data_ptr(),ga_host.data_ptr(),ga.nbytes(),cudaMemcpyHostToDevice,stream));
                std::swap(ids_host.data_ptr<int64_t>()[0],ids_host.data_ptr<int64_t>()[routes-1]);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(ids.data_ptr(),ids_host.data_ptr(),ids.nbytes(),cudaMemcpyHostToDevice,stream));
                cuda::prepare_route_groups(ids.data_ptr<int64_t>(),tokens*routes,tokens,groups.data_ptr<cuda::RouteGroup>(),stream);
                baseline(0);graph.run();same(captured,hidden_expected);
                if(tokens==1) {
                    route_rows.device_groups={};
                    same(integrated(),hidden_expected);
                }
                route_rows.tokens=0;
                require(!integrated().defined(),"unsupported token window did not select the generic implementation");
            }
            if(timing && rows==512 && !masked) {
                const auto before=residual_time(baseline),paired=residual_time([&](int i){optimized(i,false);}),fused=residual_time([&](int i){optimized(i,true);});
                same(hidden,hidden_expected);
                std::cout<<"gate_up type="<<int(type)<<" M="<<tokens<<" generic_us="<<before<<" paired_us="<<paired<<" fused_us="<<fused<<'\n';
            }
        }
    }
}

static void test_residual_operator(const models::qwen4::Layer& layer) {
    const bool timing=std::getenv("TYLOINFER_TEST_RESIDUAL_TIMING")!=nullptr;
    for(int streams:{1,3,4})for(int hidden:{256,2048})for(auto type:{GGML_TYPE_Q8_0,GGML_TYPE_Q5_K})for(int rank:{256,2048}) {
        if(rank==2048 && (streams!=4 || hidden!=256 || type!=GGML_TYPE_Q8_0))continue;
        const int width=hidden*streams;
        ops::ResidualWeights weights{random_values({width},kFloat32,6),
            quantized_residual_weight(rank,width,type),quantized_residual_weight(width,rank,type),
            quantized_residual_weight(streams,width,type)};
        ops::ResidualConfig config{hidden,streams,1e-6,false,Device(kCUDA)};
        ops::Residual baseline(weights,config);
        layer.configure_residual(config);
        ops::Residual optimized(weights,config);
        for(int tokens:{1,2,3,4,5,6,7,8,9}) {
            auto input=random_values({1,tokens,width},kFloat32,93);
            const auto compare=[&](const auto& a,const auto& b){
                try { same(a.mixed,b.mixed);same(a.residual,b.residual);same(a.gate,b.gate); }
                catch (...) {
                    std::cerr<<"GR mismatch streams="<<streams<<" hidden="<<hidden<<" rank="<<rank<<" format="<<type<<" M="<<tokens<<'\n';
                    for(const auto& pair:{std::pair{a.mixed,b.mixed},std::pair{a.residual,b.residual},std::pair{a.gate,b.gate}}) {
                        auto x=pair.first.dense().to(kFloat32).cpu(),y=pair.second.dense().to(kFloat32).cpu();
                        float error=0;for(std::int64_t i=0;i<x.numel();++i)error=std::max(error,std::abs(x.data_ptr<float>()[i]-y.data_ptr<float>()[i]));
                        std::cerr<<"max_abs_error="<<error<<'\n';
                    }
                    throw;
                }
            };
            compare(optimized.pre(input),baseline.pre(input));
            for(auto dtype:{kFloat16,kFloat32}) {
                auto branch=random_values({1,tokens,hidden},dtype,24);
                auto gate=random_values({1,tokens,streams},dtype,71);
                compare(optimized.pre_after(branch,input,gate),baseline.pre_after(branch,input,gate));
            }
            cuda::DecodeWindow graph(mfq_current_cuda_stream());
            ops::ResidualResult actual;
            cuda::test::capture_test_window(graph,[&]{actual=optimized.pre(input);},[]{},[&]{actual={};});
            require(graph.valid(),"optimized residual operator did not capture");graph.run();
            compare(actual,baseline.pre(input));
            if(timing && streams==4 && hidden==2048 && type==GGML_TYPE_Q8_0 && tokens<=8) {
                std::vector<ops::ResidualResult> retained;
                const auto before=residual_time([&](int){retained.push_back(baseline.pre(input));});
                retained.clear();
                const auto after=residual_time([&](int){retained.push_back(optimized.pre(input));});
                std::cout<<"gr_pre M="<<tokens<<" generic_us="<<before<<" package_us="<<after<<'\n';
            }
        }
    }
}

static void test_residual_input() {
    for(int streams:{1,2,3,4})for(int hidden:{32,64,128,256,2048,3072})for(int tokens:{1,2,3,4,8}) {
        auto residual=random_values({tokens,streams*hidden},kFloat32,41);
        auto norm=random_values({streams*hidden},kFloat32,67);
        auto updated=cuda::empty_like(residual.dense()),expected_updated=cuda::empty_like(residual.dense());
        auto normalized=cuda::empty_like(residual.dense()),expected_normalized=cuda::empty_like(residual.dense());
        auto q8=cuda::empty({std::int64_t(tokens*cuda::gguf::q8_row_bytes(streams*hidden))},residual.options().dtype(kUInt8));
        auto expected_q8=cuda::empty_like(q8);
        const auto stream=mfq_current_cuda_stream();
        for(int mode=0;mode<5;++mode) {
            Tensor branch,gate;
            if(mode) {
                branch=random_values({tokens,hidden},mode&1?kFloat16:kFloat32,25);
                gate=random_values({tokens,streams},mode&2?kFloat16:kFloat32,31);
            }
            const auto run=[&](bool optimized) {
                auto* b=branch.defined()?branch.dense().data_ptr():nullptr;
                auto* g=gate.defined()?gate.dense().data_ptr():nullptr;
                if(optimized)require(optimizations::qwen4::residual_prepare_input_cuda(
                    residual.dense().data_ptr<float>(),b,mode&1,g,mode&2,norm.dense().data_ptr<float>(),
                    tokens,hidden,streams,1e-6f,updated.data_ptr<float>(),normalized.data_ptr<float>(),q8.data_ptr(),stream),
                    "GR input preparation was rejected");
                else cuda::gguf::prepare_residual_input(residual.dense().data_ptr<float>(),b,mode&1,g,mode&2,
                    norm.dense().data_ptr<float>(),tokens,hidden,streams,1e-6f,expected_updated.data_ptr<float>(),
                    expected_normalized.data_ptr<float>(),expected_q8.data_ptr(),stream);
            };
            run(false);run(true);
            same(normalized,expected_normalized);same(q8,expected_q8);
            if(mode)same(updated,expected_updated);
            if(std::getenv("TYLOINFER_TEST_RESIDUAL_TIMING") && streams==4 && hidden==2048 && mode==4) {
                const auto before=residual_time([&](int){run(false);});
                const auto after=residual_time([&](int){run(true);});
                same(normalized,expected_normalized);same(q8,expected_q8);same(updated,expected_updated);
                std::cout<<"gr_input M="<<tokens<<" generic_us="<<before<<" package_us="<<after<<'\n';
            }
        }
    }
}

static void test_residual_mix() {
    const bool benchmark=std::getenv("TYLOINFER_TEST_RESIDUAL_TIMING")!=nullptr;
    for(int streams:{1,2,4}) for(int rank:{64,256,512}) for(int tokens:{1,2,3,4,5,6,7,8}) {
        const int hidden=streams==4?2048:71;
        const int stride=rank/32*sizeof(block_q8_0);
        const bool measure=benchmark && streams==4 && rank==256;
        const int copies=measure?16:1;
        auto weight=random_values({int64_t(hidden)*streams,rank},kFloat32,42).dense().cpu();
        auto host=cuda::empty({int64_t(hidden)*streams*stride},TensorOptions{}.device(kCPU).dtype(kUInt8));
        quantize_row_q8_0_ref(weight.data_ptr<float>(),static_cast<block_q8_0*>(host.data_ptr()),weight.numel());
        auto packed=cuda::empty({copies,host.numel()},host.options().device(kCUDA));
        for(int i=0;i<copies;++i)packed.select(0,i).copy_(host);
        auto source=random_values({tokens,rank},kFloat32,31);
        auto normalized=random_values({tokens,hidden*streams},kFloat32,93);
        auto activation=cuda::empty({int64_t(tokens*cuda::gguf::q8_row_bytes(rank))},host.options().device(kCUDA));
        auto output=cuda::empty({tokens,hidden},source.options()),expected=cuda::empty_like(output);
        const auto stream=mfq_current_cuda_stream();
        cuda::gguf::quantize_input(source.dense().data_ptr<float>(),tokens,rank,activation.data_ptr(),stream);
        const auto baseline=[&](int i) {
            for(int first=0;first<tokens;first+=4) {
                const auto count=std::min(tokens-first,4);
                cuda::gguf::residual_mix(GGML_TYPE_Q8_0,packed.select(0,i%copies).data_ptr(),stride,hidden*streams,rank,
                    static_cast<const unsigned char*>(activation.data_ptr())+first*cuda::gguf::q8_row_bytes(rank),count,
                    normalized.dense().data_ptr<float>()+first*hidden*streams,streams,expected.data_ptr<float>()+first*hidden,stream);
            }
        };
        const auto optimized=[&](int i) {
            require(optimizations::qwen4::residual_mix_q8_cuda(packed.select(0,i%copies).data_ptr(),stride,hidden,rank,
                streams,tokens,activation.data_ptr(),normalized.dense().data_ptr<float>(),output.data_ptr<float>(),stream),
                "supported residual geometry was rejected");
            TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
        };
        // The tiled reference retains the narrow window's fragment reduction;
        // the full operator test checks wide windows against their exact path.
        const auto compare=[&] { if(tokens<=4)same(output,expected);else close(output,expected); };
        baseline(0);optimized(0);compare();
        auto injection=random_values({tokens,streams},kFloat32,38);
        auto gates=cuda::empty({tokens,streams},source.options()),expected_gates=cuda::empty_like(gates);
        const auto prepare=[&] {
            cuda::gguf::prepare_residual_activation(source.dense().data_ptr<float>(),injection.dense().data_ptr<float>(),
                tokens,rank,streams,activation.data_ptr(),expected_gates.data_ptr<float>(),stream);
        };
        const auto composed=[&](int i){prepare();baseline(i);};
        const auto fused=[&](int i) {
            require(optimizations::qwen4::residual_activate_mix_q8_cuda(packed.select(0,i%copies).data_ptr(),stride,
                hidden,rank,streams,tokens,source.dense().data_ptr<float>(),injection.dense().data_ptr<float>(),
                normalized.dense().data_ptr<float>(),output.data_ptr<float>(),gates.data_ptr<float>(),stream),
                "supported fused residual geometry was rejected");
            TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
        };
        composed(0);fused(0);compare();same(gates,expected_gates);
        if(measure) {
            const double before=residual_time(baseline),after=residual_time(optimized);
            compare();
            std::cout<<"gr_up M="<<tokens<<" bytes="<<host.nbytes()<<" copies="<<copies
                <<" generic_us="<<before<<" package_us="<<after<<'\n';
            const double prep=residual_time([&](int){prepare();});
            const double full=residual_time(composed),combined=residual_time(fused);
            compare();same(gates,expected_gates);
            std::cout<<"gr_act_up M="<<tokens<<" prepare_us="<<prep<<" generic_us="<<full
                <<" package_us="<<combined<<'\n';
        }
    }
}

int main(int argc, char** argv) try {
    using namespace models::qwen4;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    const MfqCudaGuard guard(0);
    SelectionEnvironment selection;
    static_assert(!std::is_base_of_v<models::qwen4_exp::Model, models::qwen4::Model>);
    auto flash = models::qwen4_exp::make_model(Device(kCUDA, 0));
    require(flash->optimization_package().empty() && !flash->layer_factory(),
        "Qwen4 plugin changed Flash-Next");
    auto cpu = make_model(Device(kCPU));
    auto generic = make_model(Device(kCUDA, 0), false);
    auto selected = make_model(Device(kCUDA, 0));
    const bool legacy = argc > 1 && std::string(argv[1]) == "--legacy";
    if (argc > 1) {
        const std::string expected(argv[1]);
        require(expected == "--present" || expected == "--absent" || expected == "--legacy", "unknown package expectation");
        require(selected->optimization_package().empty() == (expected == "--absent"),
            "runtime plugin selection did not match the expected installation");
    }
    require(cpu->optimization_package().empty(), "CUDA package selected for CPU");
    require(generic->optimization_package().empty(), "explicit generic selection ignored");
    require(!generic->layer_factory() && !cpu->layer_factory(), "generic layer selection changed");
    ops::ExpertSpec generic_experts;
    models::qwen4::Layer generic_layer;
    generic_layer.device=Device(kCUDA,0);
    generic_layer.configure_experts(generic_experts);
    require(!generic_experts.gate_up && !generic_experts.down, "generic expert implementation changed");
    require(selected->optimization_package().empty() != optimization_package_available(),
        "package factory disagrees with the loaded plugin");
    selection.set("off");
    require(make_model(Device(kCUDA, 0))->optimization_package().empty(),
        "runtime opt-out ignored");
    selection.set("invalid");
    bool rejected = false;
    try { make_model(Device(kCUDA, 0)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected == optimization_package_available(),
        "an absent package changed legacy option handling");
    selection.set("auto");

    cuda::Executor executor({}, 0);
    auto execution = executor.enter();
    if (selected->layer_factory()) {
        if (!legacy) {
            auto down_layer=selected->layer_factory()();down_layer->device=Device(kCUDA,0);
            test_down(*down_layer);
            if(std::getenv("TYLOINFER_TEST_DOWN_TIMING"))return 0;
            auto expert_layer=selected->layer_factory()();expert_layer->device=Device(kCUDA,0);
            test_gate_up(*expert_layer);
            if(std::getenv("TYLOINFER_TEST_GATE_UP_TIMING"))return 0;
            test_residual_mix();
            test_residual_input();
        }
        if (const auto factory=selected->layer_factory())test_residual_operator(*factory());
        if (std::getenv("TYLOINFER_TEST_RESIDUAL_TIMING")) return 0;
    }
    const auto factory = selected->layer_factory();
    auto optimized_layer = factory ? factory() : std::make_unique<Layer>();
    Layer original_layer;
    ops::ExpertSpec original_experts;
    original_layer.configure_experts(original_experts);
    require(!original_experts.gate_up,"generic expert kernels changed");
    for (int width : {37, 2048, 3073}) for (int experts : {17, 256}) for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
        auto input = random_values({rows, width}, kFloat16, 13 + rows);
        auto weight = random_values({experts, width}, kFloat32, 37 + experts);
        const auto expected = original_layer.router_logits(input, weight);
        const auto actual = optimized_layer->router_logits(input, weight);
        same(actual, expected);
        const ops::MoeRouting routing{ops::RouterActivation::softmax, true};
        const auto before = ops::topk(expected, 8, routing), after = ops::topk(actual, 8, routing);
        same(after.ids, before.ids);
        close(after.weights, before.weights);
        models::Moe weights;
        weights.router = weight;
        weights.gate_up = {weight};
        auto full_input = random_values({1, rows, width}, kFloat32, 71 + rows);
        const auto prepared = optimized_layer->prepare_routing(full_input, weights);
        const auto reference = original_layer.prepare_routing(full_input, weights);
        same(prepared.source, reference.source);
        same(prepared.logits, reference.logits);
        if (rows == 4) {
            auto strided = ops::transpose(random_values({width, rows}, kFloat16, 12), 0, 1);
            same(optimized_layer->router_logits(strided, weight), original_layer.router_logits(strided, weight));
        }
        same(optimized_layer->router_logits(input, weight, 1), original_layer.router_logits(input, weight, 1));
        for (auto dtype : {kFloat32, kBFloat16}) {
            auto fallback = ops::cast(input, dtype);
            same(optimized_layer->router_logits(fallback, weight), original_layer.router_logits(fallback, weight));
        }
        if (width == 2048 && experts == 256 && (rows <= 4 || rows == 8)) {
            const auto baseline = router_time(original_layer, input, weight);
            const auto optimized = router_time(*optimized_layer, input, weight);
            std::cout << "router M=" << rows << " generic_us=" << baseline
                      << " package_us=" << optimized << '\n';
            const auto before_prepare = router_time(original_layer, full_input, weight, true);
            const auto after_prepare = router_time(*optimized_layer, full_input, weight, true);
            std::cout << "router_prepare M=" << rows << " generic_us=" << before_prepare
                      << " package_us=" << after_prepare << '\n';
        }
    }
    for (int width : {37, 256, 513}) for (int rows : {1, 4, 19})
    for (int streams : {1, 3, 4}) for (auto dtype : {kFloat16, kFloat32, kBFloat16}) {
        auto input = values({2, rows, width}, dtype);
        const auto reference = generic->repeat_hidden(input, streams);
        const auto actual = selected->repeat_hidden(input, streams);
        same(actual, reference);
        auto view = ops::transpose(input, 1, 2);
        same(selected->repeat_hidden(view, streams), generic->repeat_hidden(view, streams));

        if (rows != 4 || streams != 3) continue;
        cuda::DecodeWindow graph(mfq_current_cuda_stream());
        Tensor captured;
        cuda::test::capture_test_window(graph, [&] { captured = selected->repeat_hidden(input, streams); },
            [] {}, [&] { captured = {}; });
        require(graph.valid(), "residual expansion did not record a graph");
        graph.run();
        same(captured, actual);
        graph.run();
        same(captured, actual);
    }
    std::cout << "model selection, router accuracy, bit-exact expansion, fallback and graph replay passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
