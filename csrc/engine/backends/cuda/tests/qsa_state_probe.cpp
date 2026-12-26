// Full QSA boundary using the existing production attention/graph fixtures.
// UD-Q4 stores Q/K/V/O as Q8_0 and the two index projections as BF16.
#include "attention_runtime_fixture.h"
#include "capture_fixture.h"
#include "qsa_state_trace.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/weights/group.h"
#include "engine/state/kv/qsa/session.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
using namespace tyloi;
namespace tb = tyloi::cuda;
using namespace tyloi::cuda::test;
void ck(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
void event(cudaEvent_t e, cudaStream_t s) {
    cudaStreamCaptureStatus c;
    ck(cudaStreamIsCapturing(s, &c));
    if (c == cudaStreamCaptureStatusNone)
        ck(cudaEventRecord(e, s));
    else
        ck(cudaEventRecordWithFlags(e, s, cudaEventRecordExternal));
}
DenseTensor data(std::vector<int64_t> shape, int salt, float scale = 0.2f, ScalarType type = kFloat32) {
    int64_t n = 1;
    for (auto d : shape)
        n *= d;
    std::vector<float> v(n);
    for (int64_t i = 0; i < n; ++i)
        v[i] = std::sin(float(i) * .173f + salt) * scale;
    return tb::tensor(v).reshape(shape).to(type).to(kCUDA);
}
Tensor q8(int in, int out, int salt) {
    auto w = std::make_shared<GgmlQuantizedTensor>();
    w->out = out;
    w->neuron_len = in;
    w->type = GGML_TYPE_Q8_0;
    w->row_bytes = ggml_row_size(w->type, in);
    auto h = tb::empty({int64_t(out * w->row_bytes)}, TensorOptions{}.device(kCPU).dtype(kUInt8));
    auto* p = h.data_ptr<uint8_t>();
    for (size_t i = 0; i < h.nbytes(); i += 34) {
        p[i] = 0;
        p[i + 1] = 0x10;
        for (int k = 2; k < 34; ++k)
            p[i + k] = uint8_t((i * 13 + k * 17 + salt * 7) % 255);
    }
    w->packed = h.to(kCUDA);
    return Tensor{w};
}
ops::QsaWeights make_weights(int salt) {
    ops::QsaWeights w;
    w.input_projection = weights::pack_projections(
        {q8(2048, 8192, salt), q8(2048, 512, salt + 1), q8(2048, 512, salt + 2)}, true, false);
    w.output = q8(4096, 2048, salt + 3);
    w.split_index_projection = {data({512, 2048}, salt + 4, .005f, kBFloat16),
                                data({128, 2048}, salt + 5, .005f, kBFloat16)};
    w.query_norm = data({256}, 1, .01f);
    w.key_norm = data({256}, 2, .01f);
    w.index_query_norm = data({128}, 3, .01f);
    w.index_key_norm = data({128}, 4, .01f);
    w.prepared_q8_output = true;
    return w;
}
void save(std::ofstream& f, const DenseTensor& t) {
    if (!t.defined())
        return;
    auto h = t.contiguous().cpu();
    f.write((const char*)h.data_ptr(), h.nbytes());
}
void finite(const DenseTensor& t) {
    auto h = t.to(kFloat32).contiguous().cpu();
    for (int64_t i = 0; i < h.numel(); ++i)
        if (!std::isfinite(h.data_ptr<float>()[i]))
            throw std::runtime_error("nonfinite output/state");
}
int main(int argc, char** argv) try {
    const int banks = argc > 1 ? std::stoi(argv[1]) : 10, samples = argc > 2 ? std::stoi(argv[2]) : 5;
    const std::string stem = argc > 3 ? argv[3] : "complete";
    const bool audit = argc > 4 && std::string(argv[4]) == "audit";
    if (banks != 1 && banks != 10)
        throw std::runtime_error("banks must be 1 or 10");
    const MfqCudaGuard guard(0);
    TestExecution ex;
    engine::KvOptions policy;
    policy.placement = "ram";
    policy.qsa_ram_bits = 16;
    policy.qsa_fixed_precision = true;
    ex.executor.init_kv(policy, true);
    const auto stream = mfq_current_cuda_stream();
    std::vector<ops::QsaWeights> ws;
    for (int i = 0; i < banks; ++i)
        ws.push_back(make_weights(10 + i));
    ops::QsaConfig cfg{16, 2,         256,          4,    128, 4,         2048, 8192, 9.999999974752427e-07,
                       64, 10000000., {11, 11, 10}, true, {},  ex.device, {}};
    std::vector<std::unique_ptr<QsaFixture>> layers;
    for (int i = 0; i < 10; ++i)
        layers.push_back(std::make_unique<QsaFixture>(ex.executor, ws[i % banks], cfg));
    ex.executor.finalize_kv(ex.weights);
    auto history = tb::arange(8192, TensorOptions{}.device(kCUDA).dtype(kInt64));
    auto seed = data({1, 4096, 2048}, 7);
    for (auto& l : layers)
        l->forward(seed, history.narrow(0, 0, 4096), history.narrow(0, 0, 4096), true, nullptr, {}, false, true);
    std::cout << "seeded layers=10 position=4096 banks=" << banks << " projection_weight_bytes=" << banks * 31588352ULL
              << std::endl;
    ops::Qsa::Graph::Request request;
    request.position = 4096;
    request.maximum = 8192;
    for (auto& l : layers)
        request.layers.push_back({l->operation.get(), l->state.get()});
    ops::Qsa::Graph plan({request}, false);
    if (!plan.eligible(true))
        throw std::runtime_error("ineligible QSA graph");
    plan.admit(1);
    std::vector<std::pair<Device, size_t>> pinned;
    auto growth = plan.growth(&pinned);
    ex.budget.reserve_graph(growth, false, pinned);
    plan.materialize();
    auto pos = tb::tensor(std::vector<int64_t>{4096}, history.options());
    auto input = data({1, 1, 2048}, 50);
    std::vector<DenseTensor> outputs(10);
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a));
    ck(cudaEventCreate(&b));
    tb::DecodeWindow window(stream);
    plan.prepare(0, history.narrow(0, 0, 4096));
    capture_test_window(
        window,
        [&] {
            event(a, stream);
            for (int i = 0; i < 10; ++i)
                outputs[i] = layers[i]->forward_graph(input, pos, pos);
            event(b, stream);
        },
        [] {},
        [&] {
            for (auto& o : outputs)
                o = {};
        });
    window.retain(plan.storage(), {});
    plan.activate_ram_cache(0);
    std::ofstream out(stem + "-output.bin", std::ios::binary), state(stem + "-state.bin", std::ios::binary);
    std::cout << std::fixed << std::setprecision(6);
    std::ofstream blocks;
    if (audit)
        blocks.open(stem + "-blocks.bin", std::ios::binary);
    std::ofstream trace(stem + "-cpu.jsonl");
    trace << std::setprecision(9);
    for (int sample = 0; sample < samples; ++sample) {
        if (sample)
            for (auto& l : layers)
                l->truncate(4096);
        double total = 0;
        std::vector<double> steps;
        for (int step = 0; step < 63; ++step) {
            const int p = 4096 + step;
            input.copy_(data({1, 1, 2048}, 50 + step + 100 * (sample % 2)));
            pos.copy_(tb::tensor(std::vector<int64_t>{p}, history.options()));
            qsa_state_trace::reset();
            qsa_state_trace::enabled = true;
            ops::Qsa::Graph::Request current = request;
            current.position = p;
            std::unique_ptr<ops::Qsa::Graph> next;
            {
                qsa_state_trace::Scope cpu(34);
                next = std::make_unique<ops::Qsa::Graph>(std::vector<ops::Qsa::Graph::Request>{current}, false);
            }
            {
                qsa_state_trace::Scope cpu(35);
                next->admit(1);
            }
            {
                qsa_state_trace::Scope cpu(36);
                std::vector<std::pair<Device, size_t>> pin;
                auto g = next->growth(&pin);
                ex.budget.reserve_graph(g, false, pin);
            }
            {
                qsa_state_trace::Scope cpu(37);
                next->materialize();
            }
            {
                qsa_state_trace::Scope cpu(0);
                next->prepare(0, history.narrow(0, 0, p));
            }
            if (!window.matches(next->storage(), {}))
                throw std::runtime_error("QSA graph state identity changed");
            {
                qsa_state_trace::Scope cpu(1);
                window.run();
                ck(cudaEventSynchronize(b));
            }
            float ms;
            ck(cudaEventElapsedTime(&ms, a, b));
            total += ms * 1000;
            steps.push_back(ms * 1000);
            {
                qsa_state_trace::Scope cpu(2);
                for (auto& l : layers)
                    l->advance_graph(1);
            }
            qsa_state_trace::enabled = false;
            qsa_state_trace::dump(trace, sample, p);
            if (sample < 2)
                for (auto& o : outputs) {
                    finite(o);
                    save(out, o);
                }
            if (audit && sample < 2 && p % 4 == 3)
                for (auto& l : layers) {
                    ops::Qsa::Snapshot snapshot;
                    size_t bytes = 0;
                    l->capture_session(snapshot, p + 1, bytes);
                    if (!snapshot.ram || snapshot.ram->tokens != p + 1)
                        throw std::runtime_error("incomplete block snapshot");
                    auto& r = *snapshot.ram;
                    const auto image = r.kv->blocks.back().read();
                    if (image.key_bits || image.value_bits || r.kv->blocks.size() != size_t((p + 1) / 4) ||
                        r.index.size() != r.kv->blocks.size())
                        throw std::runtime_error("block state/tier changed");
                    blocks.write((const char*)image.key.data(), image.key.size());
                    blocks.write((const char*)image.value.data(), image.value.size());
                    const auto index = r.index.back()->read();
                    blocks.write((const char*)index->data(), index->size());
                }
        }
        std::cout << "sample=" << sample << " full_10layer_us=" << total / 63 << " steps_us=";
        for (auto us : steps)
            std::cout << us << ",";
        std::cout << std::endl;
        std::cout << "memory sample=" << sample << " pinned_live_bytes=" << tb::pinned_memory_budget_stats().live_bytes
                  << " tensor_host_bytes=" << tb::tensor_host_bytes.load() << std::endl;
        if (sample < 2)
            for (auto& l : layers) {
                ops::Qsa::Snapshot snapshot;
                size_t bytes = 0;
                l->capture_session(snapshot, 4159, bytes);
                if (!snapshot.ram || snapshot.ram->tokens != 4159)
                    throw std::runtime_error("missing RAM snapshot");
                auto& r = *snapshot.ram;
                for (auto* t : {&r.tail_keys, &r.tail_values, &r.tail_index}) {
                    if (t->defined())
                        finite(*t);
                    save(state, *t);
                }
                for (size_t i = 0; i < r.kv->blocks.size(); ++i) {
                    auto image = r.kv->blocks[i].read();
                    if (image.key_bits || image.value_bits)
                        throw std::runtime_error("KV precision changed");
                    state.write((char*)image.key.data(), image.key.size());
                    state.write((char*)image.value.data(), image.value.size());
                }
                for (auto& index : r.index) {
                    auto image = index->read();
                    state.write((char*)image->data(), image->size());
                }
            }
    }
    if (!out.good() || !state.good())
        throw std::runtime_error("write failed");
    ck(cudaEventDestroy(a));
    ck(cudaEventDestroy(b));
    std::cout << "PASS full_qsa_projection_rotary_append_index_cache_attention_gate_output "
                 "changed_inputs_positions=126 layers=10 model_requests=0\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
