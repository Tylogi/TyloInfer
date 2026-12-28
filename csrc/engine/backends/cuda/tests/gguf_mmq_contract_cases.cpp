#include "gguf_projection_cases.h"
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/executor/residency/prepare/gguf_weight.h"
#include <iostream>
#include "engine/backends/cuda/kernels/projection/gguf/mmq/mmq.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/projection/mmq.h"
#include "engine/ops/ffn.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <optional>
#include <tuple>

namespace tyloi::cuda::test {
namespace gguf_mmq_contract_detail {
using gguf_storage_test::require;
using Source = gguf_storage_test::Source;

struct Settings {
    std::map<std::string, std::optional<std::string>> previous;
    void set(const char* name, const char* value) {
        if (!previous.contains(name))
            previous.emplace(name, cuda::env_value(name));
        cuda::env_set(name, value);
    }
    ~Settings() {
        for (const auto& [name, value] : previous)
            if (value)
                cuda::env_set(name.c_str(), value->c_str());
            else
                cuda::env_clear(name.c_str());
    }
};

void exact(const DenseTensor& actual, const DenseTensor& expected, const char* message) {
    const auto left = actual.cpu().contiguous(), right = expected.cpu().contiguous();
    require(left.sizes() == right.sizes() && left.scalar_type() == right.scalar_type() &&
                left.nbytes() == right.nbytes() && !std::memcmp(left.data_ptr(), right.data_ptr(), left.nbytes()),
            message);
}

::tyloi::DenseTensor quantized_reference(const ::tyloi::DenseTensor& input) {
    auto host = input.to(::tyloi::kFloat32).cpu().contiguous();
    const auto columns = host.size(-1), rows = host.numel() / columns;
    auto* data = host.data_ptr<float>();
    for (int64_t row = 0; row < rows; ++row)
        for (int64_t first = 0; first < columns; first += 32) {
            const auto count = std::min(int64_t(32), columns - first);
            float maximum = 0.f;
            for (int64_t k = 0; k < count; ++k)
                maximum = std::max(maximum, std::abs(data[row * columns + first + k]));
            const float inverse = maximum > 0 ? 127.f / maximum : 0.f, scale = inverse > 0 ? 1.f / inverse : 0.f;
            for (int64_t k = 0; k < count; ++k)
                data[row * columns + first + k] = std::round(data[row * columns + first + k] * inverse) * scale;
        }
    return host.to(input.device());
}
void products() {
    namespace mmq = tyloi::cuda::gguf::mmq;
    const auto options = ::tyloi::TensorOptions()
                             .device(::tyloi::Device(::tyloi::kCUDA, mfq_current_cuda_device()))
                             .dtype(::tyloi::kFloat32);
    for (auto format : {GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                        GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
                        GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q5_1})
        for (int rows : {17, 256})
            for (int columns : {format == GGML_TYPE_Q2_0 ? 640 : 768, 1024}) {
                if (!mmq::fits(format, rows, mfq_current_cuda_device()))
                    continue;
                Source source;
                source.add("w", {2 * rows, columns}, format);
                auto w = gguf_storage_test::load_canonical(source, "w", mfq_current_cuda_device());
                const auto guard = 128 * ggml_type_size(format);
                auto packed = ::tyloi::cuda::zeros({w.packed.numel() + int64_t(guard)}, w.packed.options());
                packed.narrow(0, 0, w.packed.numel()).copy_(w.packed);
                auto x = ::tyloi::cuda::empty({17, columns}, options.device(::tyloi::kCPU));
                for (int64_t i = 0; i < x.numel(); ++i)
                    x.data_ptr<float>()[i] = .1f * std::sin(float(i) * .17f);
                x = x.to(::tyloi::Device(::tyloi::kCUDA, mfq_current_cuda_device()));
                auto ids = ::tyloi::cuda::arange(40, options.dtype(::tyloi::kInt32)).remainder(17).to(::tyloi::kInt32);
                auto output_ids = (::tyloi::cuda::arange(40 + mmq::id_guard, options.dtype(::tyloi::kInt32)) * 17)
                                      .remainder(40)
                                      .to(::tyloi::kInt32)
                                      .narrow(0, 0, 40);
                auto bounds = ::tyloi::cuda::empty({3}, options.device(::tyloi::kCPU).dtype(::tyloi::kInt32));
                bounds.data_ptr<int32_t>()[0] = 0;
                bounds.data_ptr<int32_t>()[1] = 29;
                bounds.data_ptr<int32_t>()[2] = 40;
                bounds = bounds.to(::tyloi::Device(::tyloi::kCUDA, mfq_current_cuda_device()));
                auto q = ::tyloi::cuda::empty({int64_t(mmq::activation_bytes(40, columns))}, packed.options());
                mmq::quantize(x.data_ptr<float>(), ids.data_ptr<int32_t>(), q.data_ptr(), int(format), columns, 40,
                              mfq_current_cuda_stream());
                auto output = ::tyloi::cuda::full({40, rows}, NAN, options);
                mmq::Context context;
                context.run({packed.data_ptr(), int(format), rows, columns, std::size_t(rows * w.row_bytes), 2,
                             q.data_ptr(), bounds.data_ptr<int32_t>(), output_ids.data_ptr<int32_t>(), 40, 29,
                             output.data_ptr<float>(), rows},
                            mfq_current_cuda_stream());
                if (mmq::direct_fits(format, rows, columns, mfq_current_cuda_device())) {
                    const auto bytes = rows * w.row_bytes;
                    // Separate allocations and nonzero tails expose accidental use of
                    // a contiguous stride or an unguarded K over-read.
                    std::array<::tyloi::DenseTensor, 2> scattered_weights;
                    std::array<const void*, 2> table;
                    for (int e = 0; e < 2; ++e) {
                        scattered_weights[e] = ::tyloi::cuda::full({int64_t(bytes + guard)}, 0x7c, packed.options());
                        scattered_weights[e].narrow(0, 0, bytes).copy_(w.packed.narrow(0, e * bytes, bytes));
                        table[e] = scattered_weights[e].data_ptr();
                    }
                    for (int maximum : {29, 128, 513}) {
                        auto direct = ::tyloi::cuda::full({40, rows}, NAN, options);
                        context.run({packed.data_ptr(), int(format), rows, columns, std::size_t(bytes), 2, q.data_ptr(),
                                     bounds.data_ptr<int32_t>(), output_ids.data_ptr<int32_t>(), 40, maximum,
                                     direct.data_ptr<float>(), rows, table.data()},
                                    mfq_current_cuda_stream());
                        const auto actual = direct.cpu();
                        // Each width is compared with the same upstream schedule.
                        auto gathered = ::tyloi::cuda::full({40, rows}, NAN, options);
                        context.run({packed.data_ptr(), int(format), rows, columns, std::size_t(bytes), 2, q.data_ptr(),
                                     bounds.data_ptr<int32_t>(), output_ids.data_ptr<int32_t>(), 40, maximum,
                                     gathered.data_ptr<float>(), rows},
                                    mfq_current_cuda_stream());
                        const auto expected = gathered.cpu();
                        require(actual.nbytes() == expected.nbytes() &&
                                    std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes()) == 0,
                                "GGUF direct MMQ differs from the contiguous schedule");
                    }
                }
                auto dense = gguf::dequantize(w);
                const auto selected = quantized_reference(x).index_select(0, ids.to(::tyloi::kInt64));
                const auto scattered = output.index_select(0, output_ids.to(::tyloi::kInt64));
                for (const auto [first, count, expert] : {std::tuple{0, 29, 0}, std::tuple{29, 11, 1}}) {
                    const auto input = selected.narrow(0, first, count),
                               weight = dense.narrow(0, expert * rows, rows).transpose(0, 1);
                    const auto expected = ::tyloi::cuda::matmul(input, weight),
                               magnitude = ::tyloi::cuda::matmul(input.abs(), weight.abs());
                    const auto error = (scattered.narrow(0, first, count) - expected).abs();
                    const auto normalized = (error / (magnitude * .012f + 1e-5f)).max().item<float>();
                    if (!std::isfinite(normalized) || normalized > 1.f)
                        std::cerr << "MMQ format=" << int(format) << " rows=" << rows
                                  << " normalized_error=" << normalized << '\n';
                    require(std::isfinite(normalized) && normalized <= 1.f,
                            "GGUF MMQ changed quantized multiplication, expert bounds, or output permutation");
                }
            }
}

void scatter_output() {
    const auto device = Device(kCUDA, mfq_current_cuda_device());
    const auto host = TensorOptions().device(kCPU);
    constexpr int rows = 19, slots = 31;
    auto ids = cuda::empty({rows}, host.dtype(kInt32));
    for (int i = 0; i < rows; ++i)
        ids.data_ptr<int32_t>()[i] = (17 * i + 7) % slots;
    ids = ids.to(device);
    for (int width : {132, 139})
        for (int offset : {0, 1}) {
            auto x = cuda::empty({rows * width + offset}, host.dtype(kFloat32));
            for (int i = 0; i < x.numel(); ++i)
                x.data_ptr<float>()[i] = std::sin(.113f * i);
            auto source = x.to(device).narrow(0, offset, rows * width).reshape({rows, width});
            auto result = cuda::zeros({slots, width}, source.options().dtype(kFloat16));
            auto expected = cuda::zeros({slots, width}, result.options());
            expected.index_copy_(0, ids.to(kInt64), source.to(kFloat16));
            gguf::mmq::scatter(source.data_ptr<float>(), result.data_ptr(), ids.data_ptr<int32_t>(), rows, width,
                               mfq_current_cuda_stream(), true);
            require(std::memcmp(expected.cpu().data_ptr(), result.cpu().data_ptr(), slots * width * 2) == 0,
                    "MMQ scattered output differs from FP16 indexed copy");
        }
}

void scatter() {
    namespace mmq = tyloi::cuda::gguf::mmq;
    const auto options = ::tyloi::TensorOptions()
                             .device(::tyloi::Device(::tyloi::kCUDA, mfq_current_cuda_device()))
                             .dtype(::tyloi::kFloat32);
    constexpr int tokens = 17, routes = 3, slots = tokens * routes, first = 7, count = 35, rows = 256;
    for (auto format : {GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                        GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
                        GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q5_1}) {
        if (!mmq::fits(format, rows, mfq_current_cuda_device()))
            continue;
        const int columns = format == GGML_TYPE_Q2_0 ? 640 : 768;
        Source source;
        source.add("w", {2 * rows, columns}, format);
        auto weight = gguf_storage_test::load_canonical(source, "w", mfq_current_cuda_device());
        auto packed = ::tyloi::cuda::zeros({weight.packed.numel() + 128 * int64_t(ggml_type_size(format))},
                                           weight.packed.options());
        packed.narrow(0, 0, weight.packed.numel()).copy_(weight.packed);
        auto x = ::tyloi::cuda::empty({tokens, columns}, options.device(::tyloi::kCPU));
        for (int64_t i = 0; i < x.numel(); ++i)
            x.data_ptr<float>()[i] = .1f * std::sin(float(i) * .17f);
        x = x.to(::tyloi::Device(::tyloi::kCUDA, mfq_current_cuda_device()));
        auto inverse = ::tyloi::cuda::empty({slots}, options.device(::tyloi::kCPU).dtype(::tyloi::kInt32));
        auto indices = ::tyloi::cuda::empty_like(inverse);
        for (int slot = 0; slot < slots; ++slot) {
            const int compact = (slot * 13 + 5) % slots;
            inverse.data_ptr<int32_t>()[slot] = compact;
            indices.data_ptr<int32_t>()[compact] = slot / routes;
        }
        inverse = inverse.to(::tyloi::Device(::tyloi::kCUDA, mfq_current_cuda_device()));
        indices = indices.to(::tyloi::Device(::tyloi::kCUDA, mfq_current_cuda_device()));
        const auto qoptions = options.dtype(::tyloi::kUInt8);
        auto scattered = ::tyloi::cuda::full({int64_t(mmq::activation_bytes(slots, columns))}, 0xa5, qoptions);
        auto gathered = ::tyloi::cuda::full(scattered.sizes(), 0xa5, qoptions);
        mmq::quantize_scatter(x.data_ptr<float>(), inverse.data_ptr<int32_t>(), scattered.data_ptr(), int(format),
                              columns, tokens, routes, mfq_current_cuda_stream());
        mmq::quantize(x.data_ptr<float>(), indices.data_ptr<int32_t>(), gathered.data_ptr(), int(format), columns,
                      slots, mfq_current_cuda_stream());
        const auto sh = scattered.cpu(), gh = gathered.cpu();
        require(sh.nbytes() == gh.nbytes() && !std::memcmp(sh.data_ptr(), gh.data_ptr(), sh.nbytes()),
                "GGUF single-token scatter changed a Q8 code, scale, sum, padding or route permutation");
        auto output_ids = ::tyloi::cuda::full({2 * slots + mmq::id_guard}, -1, inverse.options());
        mmq::scatter_output_ids(inverse.data_ptr<int32_t>(), output_ids.data_ptr<int32_t>(), slots,
                                mfq_current_cuda_stream());
        const auto ids = output_ids.cpu();
        for (int slot = 0; slot < slots; ++slot) {
            require(ids.data_ptr<int32_t>()[(slot * 13 + 5) % slots] == slot, "Incorrect routed output slot");
            require(ids.data_ptr<int32_t>()[slots + slot] == slot, "Incorrect local output slot");
        }
        for (int i = 0; i < mmq::id_guard; ++i)
            require(!ids.data_ptr<int32_t>()[2 * slots + i], "Nonzero routed output guard");
        auto x16 = x.to(::tyloi::kFloat16);
        auto widened = x16.to(::tyloi::kFloat32);
        auto direct16 = ::tyloi::cuda::full(scattered.sizes(), 0xa5, qoptions);
        auto widened32 = ::tyloi::cuda::full(scattered.sizes(), 0xa5, qoptions);
        mmq::quantize_scatter(x16.data_ptr(), inverse.data_ptr<int32_t>(), direct16.data_ptr(), int(format), columns,
                              tokens, routes, mfq_current_cuda_stream(), true);
        mmq::quantize(widened.data_ptr<float>(), indices.data_ptr<int32_t>(), widened32.data_ptr(), int(format),
                      columns, slots, mfq_current_cuda_stream());
        require(!std::memcmp(direct16.cpu().data_ptr(), widened32.cpu().data_ptr(), direct16.nbytes()),
                "Direct FP16 scatter changed a routed Q8 packet");
        const auto row_bytes = mmq::activation_bytes(2, columns) - mmq::activation_bytes(1, columns);
        for (auto at = std::size_t(slots) * row_bytes; at < sh.nbytes(); ++at)
            require(sh.data_ptr<std::uint8_t>()[at] == 0 && gh.data_ptr<std::uint8_t>()[at] == 0,
                    "GGUF quantization left poison in its padded Q8 guard");
        auto compact = ::tyloi::cuda::full({int64_t(mmq::activation_bytes(count, columns))}, 0xa5, qoptions);
        mmq::quantize(x.data_ptr<float>(), indices.data_ptr<int32_t>() + first, compact.data_ptr(), int(format),
                      columns, count, mfq_current_cuda_stream());
        auto bounds = ::tyloi::cuda::empty({3}, options.device(::tyloi::kCPU).dtype(::tyloi::kInt32));
        bounds.data_ptr<int32_t>()[0] = 0;
        bounds.data_ptr<int32_t>()[1] = 19;
        bounds.data_ptr<int32_t>()[2] = count;
        bounds = bounds.to(::tyloi::Device(::tyloi::kCUDA, mfq_current_cuda_device()));
        auto identity = ::tyloi::cuda::arange(count + mmq::id_guard, options.dtype(::tyloi::kInt32));
        auto expected = ::tyloi::cuda::full({count, rows}, NAN, options),
             actual = ::tyloi::cuda::full({count, rows}, NAN, options);
        mmq::Context context;
        mmq::Product product{packed.data_ptr(),
                             int(format),
                             rows,
                             columns,
                             std::size_t(rows * weight.row_bytes),
                             2,
                             compact.data_ptr(),
                             bounds.data_ptr<int32_t>(),
                             identity.data_ptr<int32_t>(),
                             count,
                             19,
                             expected.data_ptr<float>(),
                             rows};
        context.run(product, mfq_current_cuda_stream());
        product.activation = scattered.data_ptr();
        product.activation_rows = slots;
        product.activation_offset = first;
        product.output = actual.data_ptr<float>();
        context.run(product, mfq_current_cuda_stream());
        const auto ah = actual.cpu(), eh = expected.cpu();
        require(!std::memcmp(ah.data_ptr(), eh.data_ptr(), ah.nbytes()),
                "GGUF global activation row stride/offset changed MMQ output");
        if (mmq::direct_fits(format, rows, columns, mfq_current_cuda_device())) {
            const void* table[2] = {packed.data_ptr(), packed.data_ptr<std::uint8_t>() + rows * weight.row_bytes};
            product.weight_addresses = table;
            product.activation = compact.data_ptr();
            product.activation_rows = 0;
            product.activation_offset = 0;
            product.output = expected.data_ptr<float>();
            context.run(product, mfq_current_cuda_stream());
            product.activation = scattered.data_ptr();
            product.activation_rows = slots;
            product.activation_offset = first;
            product.output = actual.data_ptr<float>();
            context.run(product, mfq_current_cuda_stream());
            const auto direct = actual.cpu(), reference = expected.cpu();
            require(!std::memcmp(direct.data_ptr(), reference.data_ptr(), direct.nbytes()),
                    "GGUF scattered-weight MMQ changed global activation view");
        }
    }
    std::cout << "GGUF per-token quantize/scatter all layouts + nonzero-offset group views exact PASS\n";
}
void compact_gather() {
    namespace mmq = tyloi::cuda::gguf::mmq;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kUInt8);
    for (int experts : {1, 5, 16}) {
        mmq::Copy jobs[3];
        std::array<::tyloi::DenseTensor, 3> expected, destinations;
        std::vector<::tyloi::DenseTensor> sources;
        for (int role = 0; role < 3; ++role) {
            auto& job = jobs[role];
            job.bytes = role == 0 ? 4111 : role == 1 ? 4099 : 19;
            job.offset = role + 1;
            job.stride = job.bytes + job.offset + 23;
            job.guard_bytes = 7 + role * 6;
            expected[role] = ::tyloi::cuda::full({int64_t(experts * job.stride + job.guard_bytes)}, 0xa5, options);
            destinations[role] = expected[role].to(::tyloi::Device(::tyloi::kCUDA, mfq_current_cuda_device()));
            job.destination = destinations[role].data_ptr();
            for (int e = 0; e < experts; ++e) {
                if (e % 3 == 0) {
                    job.source[e] = destinations[role].data_ptr<uint8_t>() + e * job.stride + job.offset;
                    continue;
                }
                const auto offset = e % 4 + 1;
                auto host = ::tyloi::cuda::empty({int64_t(job.bytes + offset)}, options);
                for (int i = 0; i < host.numel(); ++i)
                    host.data_ptr<uint8_t>()[i] = uint8_t(i * 29 + e * 7 + role);
                sources.push_back(host.to(::tyloi::Device(::tyloi::kCUDA, mfq_current_cuda_device())));
                job.source[e] = sources.back().data_ptr<uint8_t>() + offset;
                std::memcpy(expected[role].data_ptr<uint8_t>() + e * job.stride + job.offset,
                            host.data_ptr<uint8_t>() + offset, job.bytes);
            }
            std::memset(expected[role].data_ptr<uint8_t>() + experts * job.stride, 0, job.guard_bytes);
        }
        mmq::gather(jobs, experts, mfq_current_cuda_stream());
        for (int role = 0; role < 3; ++role) {
            const auto actual = destinations[role].cpu();
            require(std::memcmp(actual.data_ptr(), expected[role].data_ptr(), actual.nbytes()) == 0,
                    "GGUF compact MMQ copy changed a skipped range, unaligned tail, guard or gap");
        }
        for (auto& job : jobs) {
            job.bytes = 0;
            job.guard_bytes = 0;
        }
        mmq::gather(jobs, experts, mfq_current_cuda_stream());
    }
}

double metric(const weights::RoutedExpertCache& cache, const char* name) {
    for (const auto& [key, value] : cache.metrics())
        if (key == name)
            return value;
    throw std::runtime_error(std::string("MMQ contract missing metric: ") + name);
}

void inplace_prefill(Executor& executor) {
    namespace mmq = tyloi::cuda::gguf::mmq;
    const Device device(kCUDA, mfq_current_cuda_device());
    constexpr int experts = 4, tokens = 67, routes = 3, width = 1024, hidden = 512;
    // Gate/Up and Down must each support scattered canonical MMQ matrices.
    if (!mmq::direct_fits(GGML_TYPE_IQ3_XXS, hidden, width, device.index) ||
        !mmq::direct_fits(GGML_TYPE_Q2_0, width, hidden, device.index)) {
        std::cout << "MMQ resident direct contract unavailable for these kernel capabilities SKIP\n";
        return;
    }
    Settings settings;
    settings.set("TYLOINFER_GGUF_PREFILL_MMQ", "1");
    settings.set("TYLOINFER_GGUF_PREFILL_DIRECT", "0");
    KlMmqScope arithmetic(KlMmqMode::Default, executor.mmq());
    auto cache = std::make_shared<weights::RoutedExpertCache>(8ULL << 20, 8ULL << 20, 0);
    Source source;
    std::array<std::shared_ptr<GgmlExpertBank>, 3> banks;
    const std::array<std::string, 3> names{"gate", "up", "down"};
    for (int role = 0; role < 3; ++role) {
        const int out = role == 2 ? width : hidden, in = role == 2 ? hidden : width;
        const auto type = role == 2 ? GGML_TYPE_Q2_0 : GGML_TYPE_IQ3_XXS;
        source.add(names[role], {experts * out, in}, type);
        auto image = weights::load_gguf(source, names[role], Device(kCPU));
        const auto backing = image.packed;
        image.packed = {};
        image.out = out;
        auto bank = std::make_shared<GgmlExpertBank>();
        bank->cache = cache;
        bank->target = device;
        bank->experts = experts;
        bank->image = std::move(image);
        bank->expert_bytes = out * bank->image.row_bytes;
        bank->source_id = cache->register_source(bank,
                                                 [backing](std::uint64_t offset, std::byte* output, std::size_t size) {
                                                     if (offset > backing.nbytes() || size > backing.nbytes() - offset)
                                                         throw std::out_of_range("MMQ resident fixture source range");
                                                     std::memcpy(output, backing.data_ptr<std::byte>() + offset, size);
                                                 },
                                                 {});
        require(!bank->resident.defined() && !bank->image.packed.defined(),
                "MMQ resident fixture bypassed the shared reclaimable cache");
        banks[role] = std::move(bank);
    }
    const std::array<std::int64_t, experts> all{0, 1, 2, 3};
    std::array<weights::PreparedExperts, 3> retained;
    std::size_t payload = 0;
    for (int role = 0; role < 3; ++role) {
        retained[role] = weights::prepare_indexed_projection(*banks[role], all);
        retained[role].wait();
        payload += banks[role]->total_bytes();
        require(retained[role].ggml.size() == experts, "MMQ resident fixture lost an expert view");
    }
    require(cache->resident_bytes() >= payload && cache->resident_bytes() <= cache->budget(),
            "MMQ fixture did not populate the shared GPU cache within its budget");
    const auto transferred = cache->streamed_bytes();
    const auto reads = metric(*cache, "ssd_expert_read_count");
    const auto options = TensorOptions{}.device(device);
    auto input = cuda::full({tokens, width}, .0001, options.dtype(kFloat16));
    const auto ids = cuda::arange(tokens * routes, options.dtype(kInt32)).remainder(experts).reshape({tokens, routes});
    const auto scores = cuda::full({tokens, routes}, 1. / routes, options.dtype(kFloat32));
    const auto rows = weights::group_expert_rows(ids, experts);

    // Explicitly compare one product with the same resident pointers that the
    // direct prefill branch consumes. This verifies the scattered execution
    // path independently of the removed private in-place byte counter.
    const auto& gate = banks[0]->image;
    const auto input_float = input.to(kFloat32);
    auto quantized = cuda::empty({std::int64_t(mmq::activation_bytes(tokens * routes, width))}, options.dtype(kUInt8));
    auto indexes = rows.indices().inputs.to(kInt32);
    mmq::quantize(input_float.data_ptr<float>(), indexes.data_ptr<std::int32_t>(), quantized.data_ptr(), gate.type,
                  width, tokens * routes, mfq_current_cuda_stream());
    auto host_bounds = cuda::empty({experts + 1}, options.device(kCPU).dtype(kInt32));
    std::array<const void*, experts> pointers{};
    std::int64_t maximum = 0;
    for (int index = 0; index < experts; ++index) {
        const auto& group = rows.groups[index];
        host_bounds.data_ptr<std::int32_t>()[index] = static_cast<std::int32_t>(group.begin);
        pointers[index] = retained[0].ggml[group.expert].packed.data_ptr();
        maximum = std::max(maximum, group.count);
    }
    host_bounds.data_ptr<std::int32_t>()[experts] = tokens * routes;
    const auto bounds = host_bounds.to(device);
    const auto identity = cuda::arange(tokens * routes + mmq::id_guard, options.dtype(kInt32));
    const auto guard = 128 * ggml_type_size(gate.type);
    auto gathered = cuda::empty({std::int64_t(experts * banks[0]->expert_bytes + guard)}, options.dtype(kUInt8));
    mmq::Copy copy[3]{};
    std::copy(pointers.begin(), pointers.end(), copy[0].source);
    copy[0].destination = gathered.data_ptr();
    copy[0].bytes = copy[0].stride = banks[0]->expert_bytes;
    copy[0].guard_bytes = guard;
    mmq::gather(copy, experts, mfq_current_cuda_stream());
    auto contiguous = cuda::full({tokens * routes, hidden}, NAN, options.dtype(kFloat32));
    auto direct = cuda::empty_like(contiguous);
    mmq::Context context;
    mmq::Product product{gathered.data_ptr(),
                         gate.type,
                         hidden,
                         width,
                         std::size_t(banks[0]->expert_bytes),
                         experts,
                         quantized.data_ptr(),
                         bounds.data_ptr<std::int32_t>(),
                         identity.data_ptr<std::int32_t>(),
                         tokens * routes,
                         maximum,
                         contiguous.data_ptr<float>(),
                         hidden};
    context.run(product, mfq_current_cuda_stream());
    product.weights = nullptr;
    product.weight_addresses = pointers.data();
    product.output = direct.data_ptr<float>();
    context.run(product, mfq_current_cuda_stream());
    exact(direct, contiguous, "resident address-table MMQ changed contiguous product bits");

    const std::array gate_up{Tensor(banks[0]), Tensor(banks[1])};
    const Tensor down(banks[2]);
    const auto run = [&] {
        weights::ExpertBatch batch(gate_up, down, Tensor(ids), 0, tokens, ::tyloi::ops::MlpActivation::silu_gated,
                                   true);
        ::tyloi::ops::ExpertSpec spec;
        return ::tyloi::ops::Ffn::combine(::tyloi::ops::Ffn::routed(Tensor(input), Tensor(scores), batch, spec),
                                          Tensor(scores), {})
            .dense();
    };
    // A defined result confirms this geometry is accepted by the actual fused
    // MMQ adapter; the public FFN below must preserve the same full output.
    const auto gathered_pairs = gguf::project_prefill_moe(*banks[0], *banks[1], *banks[2], rows, input, std::nullopt);
    require(gathered_pairs.defined(), "resident GGUF MMQ prefill rejected the legacy contract geometry");
    const auto expected = run().cpu();
    settings.set("TYLOINFER_GGUF_PREFILL_DIRECT", "1");
    const auto direct_pairs = gguf::project_prefill_moe(*banks[0], *banks[1], *banks[2], rows, input, std::nullopt);
    require(direct_pairs.defined(), "resident direct GGUF MMQ prefill was not dispatched");
    exact(direct_pairs, gathered_pairs, "resident direct MMQ changed routed pair bits");
    const auto actual = run().cpu();
    exact(actual, expected, "resident direct MMQ changed public FFN output bits");
    for (int role = 0; role < 3; ++role) {
        auto again = weights::prepare_indexed_projection(*banks[role], all);
        again.wait();
        for (int expert = 0; expert < experts; ++expert)
            require(again.ggml[expert].packed.data_ptr() == retained[role].ggml[expert].packed.data_ptr(),
                    "resident MMQ replaced an expert address while its lease was live");
        again.retire();
        retained[role].retire();
    }
    require(cache->streamed_bytes() == transferred && metric(*cache, "ssd_expert_read_count") == reads,
            "resident direct MMQ reread or reuploaded already resident expert images");
    const auto values = actual.to(kFloat32);
    bool nonzero = false;
    for (std::int64_t i = 0; i < values.numel(); ++i) {
        const auto value = values.data_ptr<float>()[i];
        require(std::isfinite(value), "resident direct MMQ produced a nonfinite output");
        nonzero |= value != 0;
    }
    require(nonzero, "resident direct MMQ fixture produced only zero outputs");
    std::cout << "public resident MMQ: address-table product, direct0/1 pairs+FFN bitwise, stable leases, zero "
                 "reupload PASS\n";
}
} // namespace gguf_mmq_contract_detail

void verify_gguf_mmq_contract(Executor& executor) {
    gguf_mmq_contract_detail::products();
    gguf_mmq_contract_detail::scatter();
    gguf_mmq_contract_detail::scatter_output();
    gguf_mmq_contract_detail::compact_gather();
    gguf_mmq_contract_detail::inplace_prefill(executor);
    std::cout << "GGUF strict MMQ products, scatter, compact gather and resident direct contracts PASS\n";
}
} // namespace tyloi::cuda::test
