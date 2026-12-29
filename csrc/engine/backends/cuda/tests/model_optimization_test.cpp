#include "engine/backends/cuda/native/env.h"
#include "model_optimization_cases.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4_exp/factory.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "capture_fixture.h"
#include "engine/plugins/qwen4/selection.h"
#include "tests/packed_tq_fixture.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace model_optimization {
static std::shared_ptr<PackageSource> test_format_selection(models::qwen4::Model& model) {
    using optimizations::qwen4::Format;
    using optimizations::qwen4::select_format;
    PackageEnvironment tq("TYLOINFER_QWEN4_TQ"), gguf("TYLOINFER_QWEN4_GGUF");
    auto source = std::make_shared<PackageSource>();
    require(select_format(nullptr) == Format::unsupported, "unknown source enabled package");
    require(select_format(source.get()) == Format::unsupported, "dense source enabled package");
    source->records.push_back({"projection.weight", "TQ", "TQ"});
    require(select_format(source.get()) == Format::tq, "TQ source not selected");
    for (const auto* backbone : {"qwen4_exp", "qwen3", "deepseek_v4", ""}) {
        model.source = source;
        model.graph.backbone = backbone;
        require(!model.layer_factory(), "foreign backbone enabled package");
    }
    gguf.set("0");
    require(select_format(source.get()) == Format::tq, "GGUF switch changed TQ");
    tq.set("0");
    require(select_format(source.get()) == Format::unsupported, "TQ opt-out ignored");
    tq.set("invalid");
    bool rejected = false;
    try {
        (void)select_format(source.get());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "invalid format option ignored");
    tq.set("0");
    gguf.set("1");
    source->records.clear();
    source->properties["gguf_metadata"] = "{}";
    require(select_format(source.get()) == Format::gguf, "TQ switch changed GGUF");
    source->records.push_back({"projection.weight", "TQ", "TQ"});
    require(select_format(source.get()) == Format::unsupported, "mixed source enabled package");
    source->records.clear();
    model.source = source;
    model.graph.backbone = "qwen4";
    gguf.set("0");
    require(!model.layer_factory() && model.optimization_package().empty(),
            "disabled format installed specialized layers");
    auto hidden = values({1, 1, 32}, kFloat32);
    models::qwen4::Model reference;
    same(model.repeat_hidden(hidden, 2), reference.repeat_hidden(hidden, 2));
    gguf.set("1");
    auto layer = model.layer_factory()();
    layer->device = Device(kCUDA, 0);
    ops::ExpertSpec experts;
    layer->configure_experts(experts);
    require(!experts.indexed_down && !experts.indexed_short && !experts.stage_indexed_jobs,
            "TQ indexed callbacks or staging leaked into GGUF");
    return source;
}

static void test_selected_experts(const auto& layer) {
    PackageEnvironment setting("TYLOINFER_QWEN4_TOPK");
    const auto stream = mfq_current_cuda_stream();
    models::Moe weights;
    weights.top_k = 8;
    weights.routing = {ops::RouterActivation::softmax, true, false, 1.0};
    const auto equal = [](const ops::SelectedExperts& actual, const ops::SelectedExperts& expected) {
        require(actual.ids.scalar_type() == kInt32 || actual.ids.scalar_type() == kInt64, "route IDs are not integers");
        same(actual.ids.dense().to(kInt64), expected.ids.dense().to(kInt64));
        same(actual.weights, expected.weights);
    };
    for (auto dtype : {kFloat32, kFloat16, kBFloat16})
        for (int rows : {1, 2, 4, 9, 32, 129})
            for (int experts : {17, 256}) {
                auto logits = random_values({rows, experts}, dtype, 71 + rows + experts);
                for (int scenario = 0; scenario < 6; ++scenario) {
                    if (scenario == 1)
                        logits.dense().fill_(0.f);
                    if (scenario == 2)
                        logits.dense().fill_(-INFINITY);
                    if (scenario == 3)
                        logits.dense().fill_(NAN);
                    if (scenario == 4)
                        logits.dense().fill_(INFINITY);
                    if (scenario == 5)
                        logits = random_values({rows, experts}, dtype, 19);
                    auto expected = ops::topk(logits, 8, weights.routing),
                         actual = layer.select_experts(logits, weights);
                    equal(actual, expected);
                }
                setting.set("0");
                auto disabled = layer.select_experts(logits, weights);
                setting.set("1");
                auto expected = ops::topk(logits, 8, weights.routing);
                equal(disabled, expected);
                if (dtype == kBFloat16 || experts != 256)
                    continue;
                ops::SelectedExperts captured;
                cuda::DecodeWindow graph(stream);
                cuda::test::capture_test_window(
                    graph, [&] { captured = layer.select_experts(logits, weights); }, [] {}, [&] { captured = {}; });
                require(graph.valid(), "top-8 graph capture failed");
                for (float value : {.25f, -3.f, 0.f}) {
                    logits.dense().fill_(value);
                    graph.run();
                    auto result = ops::topk(logits, 8, weights.routing);
                    equal(captured, result);
                }
                for (auto route : {ops::MoeRouting{ops::RouterActivation::softmax, false, false, 1.},
                                   ops::MoeRouting{ops::RouterActivation::softmax, false, true, 1.},
                                   ops::MoeRouting{ops::RouterActivation::sigmoid, true, false, 1.}}) {
                    weights.routing = route;
                    auto x = layer.select_experts(logits, weights), y = ops::topk(logits, 8, route);
                    equal(x, y);
                }
                weights.routing = {ops::RouterActivation::softmax, true, false, 1.0};
            }
    std::cout << "Qwen4 top-8: exact ties/nonfinite, shape/dtype/activation/opt-out fallback and changed graph PASS\n";
}

static void test_shared_routing(models::qwen4_exp::Model& model, bool installed) {
    PackageEnvironment tq("TYLOINFER_QWEN4_TQ"), gguf("TYLOINFER_QWEN4_GGUF");
    auto source = std::make_shared<PackageSource>();
    model.source = source;
    model.graph.backbone = "qwen4_exp";
    require(!model.layer_factory(), "dense model enabled routed package");
    source->records.push_back({"projection.weight", "TQ", "TQ"});
    for (const auto target : {Device(kCUDA, 0), Device(kCPU)}) {
        auto disabled = models::qwen4_exp::make_model(target, target.is_cpu());
        disabled->source = source;
        disabled->graph.backbone = "qwen4_exp";
        require(!disabled->layer_factory(), "disabled or CPU model enabled routed callbacks");
    }
    model.graph.backbone = "qwen4";
    require(!model.layer_factory(), "routed adapter accepted the wrong model");
    model.graph.backbone = "qwen4_exp";
    tq.set("0");
    require(!model.layer_factory(), "disabled TQ enabled routed package");
    tq.set("1");
    auto factory = model.layer_factory();
    require(bool(factory) == installed && model.optimization_package().empty() != installed,
            "routed adapter disagrees with package availability");
    if (!installed)
        return;
    auto layer = factory();
    layer->device = Device(kCUDA, 0);
    ops::ExpertSpec spec;
    spec.activation = ops::MlpActivation::silu_gated;
    layer->configure_experts(spec);
    require(spec.fixed && spec.indexed_down && !spec.gate_up, "TQ expert callbacks missing");
    models::qwen4_exp::Layer reference;
    for (int rows : {1, 4, 9}) {
        auto input = random_values({rows, 37}, kFloat16, 15 + rows);
        auto weight = random_values({256, 37}, kFloat32, 71);
        same(layer->router_logits(input, weight), reference.router_logits(input, weight));
    }
    test_selected_experts(*layer);
    source->properties["gguf_metadata"] = "{}";
    require(!model.layer_factory() && model.optimization_package().empty(), "mixed source enabled routed package");
    source->records.clear();
    factory = model.layer_factory();
    require(factory != nullptr, "GGUF routed adapter missing");
    auto gguf_layer = factory();
    gguf_layer->device = Device(kCUDA, 0);
    ops::ExpertSpec clipped;
    clipped.activation = ops::MlpActivation::silu_gated;
    clipped.swiglu_limit = 1;
    gguf_layer->configure_experts(clipped);
    require(clipped.down && !clipped.gate_up && !clipped.fixed, "unsafe GGUF expert callback selection");
    ops::ExpertSpec cpu;
    gguf_layer->device = Device(kCPU);
    gguf_layer->configure_experts(cpu);
    require(!cpu.down && !cpu.gate_up, "CPU layer enabled CUDA expert callbacks");
}
} // namespace model_optimization

int main(int argc, char** argv) try {
    using namespace tyloi;
    using namespace model_optimization;
    using namespace models::qwen4;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    const MfqCudaGuard guard(0);
    SelectionEnvironment selection;
    static_assert(!std::is_base_of_v<models::qwen4_exp::Model, models::qwen4::Model>);
    auto flash = models::qwen4_exp::make_model(Device(kCUDA, 0));
    require(flash->optimization_package().empty() && !flash->layer_factory(),
            "unloaded Flash-Next claimed an optimization package");
    auto cpu = make_model(Device(kCPU));
    auto generic = make_model(Device(kCUDA, 0), false);
    auto selected = make_model(Device(kCUDA, 0));
    if (argc > 1) {
        const std::string expected(argv[1]);
        require(expected == "--present" || expected == "--absent", "unknown package expectation");
        require(selected->optimization_package().empty() == (expected == "--absent"),
                "runtime plugin selection did not match the expected installation");
    }
    require(cpu->optimization_package().empty(), "CUDA package selected for CPU");
    require(generic->optimization_package().empty(), "explicit generic selection ignored");
    require(!generic->layer_factory() && !cpu->layer_factory(), "generic layer selection changed");
    ops::ExpertSpec generic_experts;
    models::qwen4::Layer generic_layer;
    generic_layer.device = Device(kCUDA, 0);
    generic_layer.configure_experts(generic_experts);
    require(!generic_experts.gate_up && !generic_experts.down, "generic expert implementation changed");
    require(selected->optimization_package().empty() != optimization_package_available(),
            "package factory disagrees with the loaded plugin");
    selection.set("off");
    require(make_model(Device(kCUDA, 0))->optimization_package().empty(), "runtime opt-out ignored");
    selection.set("invalid");
    bool rejected = false;
    try {
        make_model(Device(kCUDA, 0));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "invalid Qwen4 optimization selection ignored");
    rejected = false;
    try {
        models::qwen4_exp::make_model(Device(kCUDA, 0));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "invalid Flash-Next selection ignored before format detection");
    selection.set("auto");

    cuda::Executor executor({}, 0);
    auto execution = executor.enter();
    if (tyloi::cuda::env_value("TYLOINFER_TEST_ROUTER_ONLY") == "1") {
        require(!selected->optimization_package().empty(), "router check requires the package");
        test_format_selection(*selected);
        auto layer = selected->layer_factory()();
        layer->device = Device(kCUDA, 0);
        test_router_projection(*layer);
        return 0;
    }
    if (tyloi::cuda::env_value("TYLOINFER_TEST_MOE_HC_ONLY") == "1") {
        test_format_selection(*selected);
        require(selected->layer_factory() != nullptr, "MoE/HC check requires the package");
        auto layer = selected->layer_factory()();
        layer->device = Device(kCUDA, 0);
        test_moe_hc_chain(*layer);
        return 0;
    }
    test_residual_admission();
    test_gguf_mmq_preparation();
    test_gguf_dense_direct();
    test_shared_routing(*flash, !selected->optimization_package().empty());
    if (!selected->optimization_package().empty())
        test_format_selection(*selected);
    if (const auto factory = selected->layer_factory()) {
        auto layer = factory();
        layer->device = Device(kCUDA, 0);
        test_residual_dense_up(*layer);
    }

    if (selected->layer_factory()) {
        test_tq_decode();
        test_tq_wide();
        test_tq_prefill(*selected);
        test_tq_residual(*selected);
    }
    if (selected->layer_factory()) {
        auto down_layer = selected->layer_factory()();
        down_layer->device = Device(kCUDA, 0);
        test_down(*down_layer);
        auto expert_layer = selected->layer_factory()();
        expert_layer->device = Device(kCUDA, 0);
        test_gate_up(*expert_layer);
        test_residual_mix();
        test_residual_input();
        if (const auto factory = selected->layer_factory()) {
            test_residual_operator(*factory());
            test_verification_residual(*factory());
        }
    }
    const auto factory = selected->layer_factory();
    auto optimized_layer = factory ? factory() : std::make_unique<Layer>();
    test_selected_experts(*optimized_layer);
    test_router_projection(*optimized_layer);
    for (int width : {37, 256, 513})
        for (int rows : {1, 4, 19})
            for (int streams : {1, 3, 4})
                for (auto dtype : {kFloat16, kFloat32, kBFloat16}) {
                    auto input = values({2, rows, width}, dtype);
                    const auto reference = generic->repeat_hidden(input, streams);
                    const auto actual = selected->repeat_hidden(input, streams);
                    same(actual, reference);
                    auto view = ops::transpose(input, 1, 2);
                    same(selected->repeat_hidden(view, streams), generic->repeat_hidden(view, streams));

                    if (rows != 4 || streams != 3)
                        continue;
                    cuda::DecodeWindow graph(mfq_current_cuda_stream());
                    Tensor captured;
                    cuda::test::capture_test_window(
                        graph, [&] { captured = selected->repeat_hidden(input, streams); }, [] {},
                        [&] { captured = {}; });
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
