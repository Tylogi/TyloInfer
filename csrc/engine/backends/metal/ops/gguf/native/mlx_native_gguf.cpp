#include "mlx_native_gguf.h"
#include "gguf_sources.h"
#include "engine/backends/metal/native/kernel.h"
#include "engine/backends/metal/native/device.h"
#include "engine/backends/metal/native/env.h"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/HyperConnection.hpp"
#include "metal/abi/GgufRepack.h"
#include "metal/abi/Gguf.h"
#include "engine/backends/metal/native/allocation.h"

#include <mlx/allocator.h>
#include <mlx/backend/metal/utils.h>
#include <mlx/primitives.h>
#include <algorithm>
#include <climits>
#include <cctype>
#include <cstring>
#include <memory>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace tyloi::metal {
namespace {
using namespace mlx::core;
using splash::metal::CommandGraph;
using splash::metal::MetalBuffer;
using namespace splash::ops;

array row_major_view(const array& input) {
    return tyloi::metal::row_contiguous_view(input, default_stream(Device::gpu));
}

const char* source_for(const std::string& name) {
    if (name.starts_with("gguf_gdn_q80_"))
        return native_gguf::gdn_projection_source;
    if (name.starts_with("draft_affine_") || name.starts_with("gguf_matrix_q80_"))
        return native_gguf::draft_matrix_source;
    if (name.starts_with("dense_gguf_gate_up_pair"))
        return native_gguf::dense_pair_source;
    if (name.starts_with("dense_gguf_gate_up"))
        return native_gguf::dense_source;
    if (name.starts_with("hyper_connection") || name.starts_with("gguf_hyper_"))
        return native_gguf::hyper_source;
    if (name == "gguf_repack" || name == "moe_expert_load")
        return native_gguf::repack_source;
    if (name.starts_with("gguf_decode_sg_") || name == "decode_linear_gguf_prepare" ||
        name.starts_with("moe_expert_gguf_sg"))
        return native_gguf::register_source;
    if (name.starts_with("gguf_float"))
        return native_gguf::float_source;
    if (name == "moe_expert_gguf_pack_chain" || name == "moe_expert_gguf_chain")
        return native_gguf::chain_moe_source;
    if (name.starts_with("moe_native_pair_"))
        return native_gguf::pair_moe_source;
    if (name.starts_with("moe_native_vector_"))
        return native_gguf::vector_source;
    if (name.starts_with("moe_expert_gguf") || name.starts_with("moe_affine_vector_") ||
        name.starts_with("moe_native_single_") || name == "moe_single_reduce")
        return native_gguf::moe_projection_source;
    if (name.starts_with("moe_"))
        return native_gguf::moe_source;
    if (name.starts_with("gguf_"))
        return native_gguf::linear_source;
    throw std::invalid_argument("unavailable native GGUF pipeline: " + name);
}

struct Pipeline {
    std::string name;
    std::vector<std::uint32_t> formats;
    MTL::ComputePipelineState* value = nullptr;
    std::mutex mutex;
    explicit Pipeline(std::string name, std::vector<std::uint32_t> formats)
        : name(std::move(name)), formats(std::move(formats)) {}
    std::string key() const {
        auto result = name;
        for (const auto format : formats)
            result += '_' + std::to_string(format);
        return result;
    }
    MTL::ComputePipelineState* prepare(Stream stream) {
        std::lock_guard lock(mutex);
        if (!value) {
            const char* source = source_for(name);
            auto& device = tyloi::metal::kernel_device(stream.device);
            const auto hash = std::hash<std::string_view>{}(source);
            static std::mutex libraries_mutex;
            static std::unordered_map<const char*, std::shared_ptr<std::mutex>> library_mutexes;
            std::shared_ptr<std::mutex> library_mutex;
            {
                std::lock_guard libraries_lock(libraries_mutex);
                auto& mutex = library_mutexes[source];
                if (!mutex)
                    mutex = std::make_shared<std::mutex>();
                library_mutex = mutex;
            }
            MTL::Library* library;
            {
                std::lock_guard library_lock(*library_mutex);
                library = device.get_library("tinfer_native_gguf_" + std::to_string(hash),
                                             CompileOptions(static_cast<int>(MathMode::Fast)),
                                             [&] { return std::string(source); });
            }
            if (formats.empty())
                value = device.get_kernel(name, library);
            else {
                mlx::core::metal::MTLFCList constants;
                for (std::size_t i = 0; i < formats.size(); ++i) {
                    constants.emplace_back(&formats[i], MTL::DataType::DataTypeUInt, i);
                }
                value = device.get_kernel(name, library, key(), constants);
            }
        }
        return value;
    }
};

std::shared_ptr<Pipeline> pipeline(const std::string& name, const std::vector<std::uint32_t>& formats = {}) {
    static std::mutex mutex;
    static std::map<std::pair<std::string, std::vector<std::uint32_t>>, std::shared_ptr<Pipeline>> values;
    std::lock_guard lock(mutex);
    auto& value = values[{name, formats}];
    if (!value)
        value = std::make_shared<Pipeline>(name, formats);
    return value;
}

template <typename Projection> struct RoutedProjectionParams {
    Projection projection;
    uint32_t routes;
};

using PairGateUpParams = RoutedProjectionParams<MoeGgufGateUpParams>;
using DownCombineParams = RoutedProjectionParams<MoeGgufExpertParams>;
static_assert(sizeof(PairGateUpParams) == 8 * sizeof(uint32_t));
static_assert(sizeof(DownCombineParams) == 6 * sizeof(uint32_t));

bool grid_weight_format(uint32_t format) {
    return format == GGUF_FMT_IQ2XXS || format == GGUF_FMT_IQ2XS || format == GGUF_FMT_IQ2S ||
           format == GGUF_FMT_IQ3XXS || format == GGUF_FMT_IQ3S;
}

struct Graph {
    CommandGraph commands;
    std::vector<std::size_t> scratch;
    std::vector<bool> clear;
    std::vector<std::shared_ptr<Pipeline>> pipelines;
    std::size_t inputs = 0;
    std::uint64_t sparse_weight_inputs = 0;
    std::size_t route_slot = 0;
    bool pooled = false;
    bool specialize_moe_columns = false;
    std::uint32_t direct_tile_bound = 0;
    int rows = 0;
    MetalBuffer temporary(std::size_t bytes, bool zero = false) {
        if (!bytes)
            return {};
        if (bytes > INT_MAX)
            throw std::overflow_error("native GGUF scratch exceeds array size");
        const std::size_t slot = inputs + 1 + scratch.size();
        scratch.push_back(bytes);
        clear.push_back(zero);
        return {slot, bytes};
    }
    void finish() {
        if (!pipelines.empty())
            return;
        if (!commands.command().events.empty())
            throw std::invalid_argument("native GGUF graph contains unsupported host/event steps");
        for (const auto& dispatch : commands.dispatches()) {
            std::vector<std::uint32_t> formats;
            auto name = dispatch.pipelineName;
            const bool pair_gate_up = dispatch.pipelineName.starts_with("moe_native_pair_gate_up");
            if (pair_gate_up || dispatch.pipelineName.starts_with("moe_native_single_gate_up")) {
                const auto expected = pair_gate_up ? sizeof(PairGateUpParams) : sizeof(MoeGgufGateUpParams);
                if (dispatch.bytes.size() != 1 || dispatch.bytes.front().sizeBytes != expected)
                    throw std::invalid_argument("native GGUF Gate/Up parameters differ");
                MoeGgufGateUpParams p;
                std::memcpy(&p, dispatch.bytes.front().data, sizeof(p));
                formats = {p.gate_routed_format, p.gate_shared_format, p.up_routed_format, p.up_shared_format};
            } else if (dispatch.pipelineName == "moe_native_pair_down_combine") {
                if (dispatch.bytes.size() != 1 || dispatch.bytes.front().sizeBytes != sizeof(DownCombineParams))
                    throw std::invalid_argument("native GGUF Down parameters differ");
                DownCombineParams p;
                std::memcpy(&p, dispatch.bytes.front().data, sizeof(p));
                formats = {p.projection.routed_format, p.projection.shared_format};
            } else if (specialize_moe_columns &&
                       (name == "moe_expert_gguf_m8_gate_up" || name == "moe_expert_gguf_m8_gate_up_mixed")) {
                if (dispatch.bytes.size() != 1 || dispatch.bytes.front().sizeBytes != sizeof(MoeGgufGateUpParams))
                    throw std::invalid_argument("native GGUF staged Gate/Up parameters differ");
                MoeGgufGateUpParams p;
                std::memcpy(&p, dispatch.bytes.front().data, sizeof(p));
                if (p.gate_routed_format == p.up_routed_format && grid_weight_format(p.gate_routed_format)) {
                    name += "_fixed_column";
                    formats = {p.gate_routed_format};
                }
            }
            pipelines.push_back(pipeline(name, formats));
        }
    }
};

struct Workspace {
    std::mutex mutex;
    std::vector<std::optional<array>> buffers;
    std::size_t retained = 0;
};

std::shared_ptr<Workspace> workspace(Stream stream) {
    struct Entry {
        std::shared_ptr<Workspace> buffers;
        std::uint64_t used;
    };
    static std::mutex mutex;
    static std::map<Stream, Entry> streams;
    static std::uint64_t clock = 0;
    std::lock_guard lock(mutex);
    if (auto found = streams.find(stream); found != streams.end()) {
        found->second.used = ++clock;
        return found->second.buffers;
    }
    if (streams.size() >= 4) {
        const auto oldest = std::min_element(
            streams.begin(), streams.end(), [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
        streams.erase(oldest);
    }
    auto result = std::make_shared<Workspace>();
    streams.emplace(stream, Entry{result, ++clock});
    return result;
}

using GraphKey = std::vector<std::uint64_t>;

template <typename Build> std::shared_ptr<Graph> cached_graph(GraphKey key, bool enabled, Build build) {
    if (!enabled)
        return build();
    struct Entry {
        std::shared_ptr<Graph> graph;
        std::uint64_t used;
    };
    static std::mutex mutex;
    static std::map<GraphKey, Entry> plans;
    static std::uint64_t clock = 0;
    std::lock_guard lock(mutex);
    if (auto found = plans.find(key); found != plans.end()) {
        found->second.used = ++clock;
        return found->second.graph;
    }
    auto graph = build();
    graph->finish();
    if (plans.size() >= 128) {
        const auto oldest = std::min_element(
            plans.begin(), plans.end(), [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
        plans.erase(oldest);
    }
    plans.emplace(std::move(key), Entry{graph, ++clock});
    return graph;
}

GraphKey graph_key(std::uint64_t kind, std::uint64_t rows, std::span<const MlxNativeGgufWeight> weights) {
    auto& gpu = mlx::core::metal::device(Device::gpu);
    GraphKey key{kind, rows,
                 std::uint64_t(!mlx_metal_nax_disabled() && gpu.mtl_device()->supportsFamily(MTL::GPUFamilyApple10)),
                 std::uint64_t(metal_apple_gpu_core_count())};
    for (const auto& weight : weights) {
        key.insert(key.end(), {std::uint64_t(weight.format), std::uint64_t(weight.width), std::uint64_t(weight.outputs),
                               std::uint64_t(weight.storage_outputs()), std::uint64_t(weight.experts)});
        for (const auto& plane : weight.planes)
            key.push_back(plane.nbytes());
    }
    return key;
}

class NativeGraph final : public Primitive, public tyloi::metal::PreparableKernel {
  public:
    NativeGraph(Stream stream, std::shared_ptr<Graph> graph) : Primitive(stream), graph_(std::move(graph)) {}
    const char* name() const override { return "MlxNativeGgufGraph"; }
    std::string preparation_key() const override {
        std::string key = "native_gguf";
        for (const auto& pipeline : graph_->pipelines)
            key += ':' + pipeline->key();
        return key;
    }
    void prepare_gpu() override {
        for (const auto& pipeline : graph_->pipelines)
            pipeline->prepare(stream());
    }
    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("native GGUF kernels require Metal");
    }
    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        auto& output = outputs.front();
        output.set_data(allocator::malloc(output.nbytes()));
        std::vector<array> storage = inputs;
        storage.push_back(output);
        std::vector<array> temporary;
        const auto pool = graph_->pooled ? workspace(stream()) : nullptr;
        std::unique_lock<std::mutex> pool_lock;
        if (pool) {
            pool_lock = std::unique_lock(pool->mutex);
            if (pool->buffers.size() < graph_->scratch.size())
                pool->buffers.resize(graph_->scratch.size());
        }
        for (std::size_t i = 0; i < graph_->scratch.size(); ++i) {
            const auto bytes = graph_->scratch[i];
            auto value = [&] {
                // A sampled router writes its usual IDs directly to an MLX output.
                // The next layer may overwrite pooled scratch before CPU inspection.
                if (outputs.size() == 2 && storage.size() == graph_->route_slot) {
                    auto& routes = outputs[1];
                    if (routes.nbytes() != bytes)
                        throw std::logic_error("Metal route output size mismatch");
                    routes.set_data(allocator::malloc(bytes));
                    return routes;
                }
                if (pool && !graph_->clear[i]) {
                    auto& slot = pool->buffers[i];
                    const auto previous = slot ? slot->nbytes() : 0;
                    if (previous >= bytes)
                        return *slot;
                    if (pool->retained - previous + bytes <= (32u << 20)) {
                        slot.emplace(allocator::malloc(bytes), Shape{int(bytes)}, uint8);
                        pool->retained += bytes - previous;
                        return *slot;
                    }
                }
                return array(allocator::malloc(bytes), Shape{int(bytes)}, uint8);
            }();
            if (graph_->clear[i])
                std::memset(value.data<std::uint8_t>(), 0, bytes);
            temporary.push_back(value);
            storage.push_back(std::move(value));
        }
        if (pool_lock.owns_lock())
            pool_lock.unlock();
        auto& encoder = mlx::core::metal::get_command_encoder(stream());
        const bool bind_weights = graph_->pooled && graph_->sparse_weight_inputs;
        const auto bind_input = [&](const array& value, std::size_t slot, int index, std::int64_t offset = 0) {
            if (bind_weights && slot < 64 && (graph_->sparse_weight_inputs & (std::uint64_t(1) << slot)))
                encoder.set_buffer(static_cast<const MTL::Buffer*>(value.buffer().ptr()), index,
                                   value.offset() + offset);
            else
                encoder.set_input_array(value, index, offset);
        };
        if (bind_weights)
            encoder.barrier();
        if (!graph_->direct_tile_bound &&
            std::any_of(graph_->commands.dispatches().begin(), graph_->commands.dispatches().end(),
                        [](const auto& dispatch) { return bool(dispatch.indirectThreadgroups.buffer); })) {
            for (std::size_t slot = 0; slot < storage.size(); ++slot)
                if (storage[slot].size())
                    bind_input(storage[slot], slot, 0);
            auto& device = mlx::core::metal::device(stream().device);
            auto* update = device.get_kernel("fence_update");
            auto* wait = device.get_kernel("fence_wait");
            array fence(allocator::malloc(sizeof(uint32_t)), {1}, uint32);
            fence.data<uint32_t>()[0] = 0;
            encoder.barrier();
            encoder.set_compute_pipeline_state(update);
            encoder.set_output_array(fence, 0);
            encoder.set_bytes(uint32_t(1), 1);
            encoder.dispatch_threads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
            encoder.end_encoding();
            auto* buffer = encoder.get_command_buffer();
            auto raw = NS::RetainPtr(buffer->computeCommandEncoder(MTL::DispatchTypeSerial));
            const auto* timestamp = static_cast<const MTL::Buffer*>(fence.buffer().ptr());
            const uint32_t ready = 1, done = 2;
            raw->setComputePipelineState(wait);
            raw->setBuffer(timestamp, fence.offset(), 0);
            raw->setBytes(&ready, sizeof(ready), 1);
            raw->dispatchThreads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
            raw->memoryBarrier(MTL::BarrierScopeBuffers);
            std::size_t index = 0;
            for (const auto& dispatch : graph_->commands.dispatches()) {
                raw->setComputePipelineState(graph_->pipelines[index++]->prepare(stream()));
                for (const auto& binding : dispatch.buffers) {
                    const auto slot = binding.buffer ? binding.buffer.slot() : 0;
                    const auto& value = storage.at(slot);
                    raw->setBuffer(static_cast<const MTL::Buffer*>(value.buffer().ptr()),
                                   value.offset() + binding.buffer.offset(), binding.index);
                }
                for (const auto& bytes : dispatch.bytes)
                    raw->setBytes(bytes.data, bytes.sizeBytes, bytes.index);
                const auto& threads = dispatch.threadsPerThreadgroup;
                const MTL::Size group(threads.x, threads.y, threads.z);
                if (dispatch.indirectThreadgroups.buffer) {
                    const auto& grid = dispatch.indirectThreadgroups;
                    const auto& value = storage.at(grid.buffer.slot());
                    raw->dispatchThreadgroups(static_cast<const MTL::Buffer*>(value.buffer().ptr()),
                                              value.offset() + grid.buffer.offset() + grid.offsetBytes, group);
                } else {
                    const auto& groups = dispatch.threadgroups;
                    raw->dispatchThreadgroups(MTL::Size(groups.x, groups.y, groups.z), group);
                }
                raw->memoryBarrier(MTL::BarrierScopeBuffers);
            }
            raw->setComputePipelineState(update);
            raw->setBuffer(timestamp, fence.offset(), 0);
            raw->setBytes(&done, sizeof(done), 1);
            raw->dispatchThreads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
            raw->endEncoding();
            encoder.set_compute_pipeline_state(wait);
            encoder.set_input_array(fence, 0);
            encoder.set_bytes(done, 1);
            encoder.register_output_array(output);
            if (graph_->pooled)
                for (const auto& value : temporary)
                    encoder.register_output_array(value);
            encoder.dispatch_threads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
            buffer->addCompletedHandler([storage = std::move(storage), fence](MTL::CommandBuffer*) {});
            return;
        }
        std::size_t index = 0;
        for (const auto& dispatch : graph_->commands.dispatches()) {
            auto* state = graph_->pipelines[index++]->prepare(stream());
            encoder.set_compute_pipeline_state(state);
            for (const auto& binding : dispatch.buffers) {
                const auto slot = binding.buffer ? binding.buffer.slot() : 0;
                auto& value = storage.at(slot);
                if (slot < graph_->inputs)
                    bind_input(value, slot, binding.index, binding.buffer.offset());
                else
                    encoder.set_output_array(value, binding.index, binding.buffer.offset());
            }
            for (const auto& bytes : dispatch.bytes)
                encoder.set_bytes(static_cast<const std::uint8_t*>(bytes.data), int(bytes.sizeBytes), bytes.index);
            const auto& threads = dispatch.threadsPerThreadgroup;
            if (threads.x * threads.y * threads.z > state->maxTotalThreadsPerThreadgroup())
                throw std::invalid_argument("native GGUF threadgroup exceeds the pipeline limit");
            auto groups = dispatch.threadgroups;
            if (dispatch.indirectThreadgroups.buffer)
                groups.y = graph_->direct_tile_bound;
            encoder.dispatch_threadgroups(MTL::Size(groups.x, groups.y, groups.z),
                                          MTL::Size(threads.x, threads.y, threads.z));
        }
        if (temporary.empty())
            return;
        if (graph_->pooled) {
            encoder.get_command_buffer()->addCompletedHandler(
                [temporary = std::move(temporary)](MTL::CommandBuffer*) {});
        } else
            encoder.add_temporaries(std::move(temporary));
    }

  private:
    std::shared_ptr<Graph> graph_;
};

array execute(std::shared_ptr<Graph> graph, std::vector<array> inputs, Shape shape, Dtype dtype) {
    graph->finish();
    return array(std::move(shape), dtype, std::make_shared<NativeGraph>(default_stream(Device::gpu), std::move(graph)),
                 std::move(inputs));
}

splash::DeviceCapabilities capabilities() {
    splash::DeviceCapabilities device;
    auto& gpu = mlx::core::metal::device(Device::gpu);
    device.appleGpuFamily =
        !mlx_metal_nax_disabled() && gpu.mtl_device()->supportsFamily(MTL::GPUFamilyApple10) ? 10 : 9;
    device.gpuCoreCount = metal_apple_gpu_core_count();
    return device;
}

LinearScratch scratch(Graph& graph, const LinearScratchSize& size) {
    return {graph.temporary(size.input), graph.temporary(size.sums), graph.temporary(size.partials),
            graph.temporary(size.counters, true), graph.temporary(size.rotated)};
}

// A short verification tile has a single gate/up format (including the
// codebook in threadgroup memory). Each of its (at most 32) down stripes can
// be finished by the last producer if its consumer ran too early.
bool chained_formats(const MlxNativeGgufMoe& weights) {
    const auto gate = weights.routed[0].format, down = weights.routed[2].format;
    return gate == weights.routed[1].format &&
           std::all_of(weights.shared.begin(), weights.shared.end(),
                       [](const auto& weight) { return weight.format == GGUF_FMT_Q80; }) &&
           (gate == GGUF_FMT_Q80 || gate == GGUF_FMT_Q4K || gate == GGUF_FMT_Q5K || gate == GGUF_FMT_IQ4XS) &&
           (down == GGUF_FMT_Q80 || down == GGUF_FMT_Q5K || down == GGUF_FMT_Q6K);
}

bool supports_chained_moe(const MoePlan& plan, const MlxNativeGgufMoe& weights) {
    const auto shape = plan.shape();
    return plan.configuration().ggufTile == MoeGgufTile::Staged && plan.tileRows() == 8 && plan.rows() >= 3 &&
           plan.rows() <= 64 && shape.hiddenSize <= 2048 && shape.hiddenSize % 256 == 0 &&
           shape.expertIntermediateSize % 256 == 0 && chained_formats(weights);
}

// With up to eight verification lanes the 256-expert grid stays sparse
// enough to chain another 32 rows on large Apple10 GPUs. Keep the regular
// plan for other shapes, quantizations and ordinary prefill.
bool wide_verification_tiles(const MlxNativeGgufMoe& weights) {
    const auto& gate = weights.routed[0];
    if (gate.width != 2048 || gate.outputs != 512 || gate.experts != 256 || weights.top_k != 8 ||
        !chained_formats(weights))
        return false;
    const auto device = capabilities();
    return device.appleGpuFamily >= 10 && device.gpuCoreCount >= 32;
}

void add_chained_moe(Graph& graph, const MoeBuffers& buffers, const BlockMoeWeights& block, const MoePlan& plan) {
    const auto shape = plan.shape();
    const uint32_t k = shape.hiddenSize, n = shape.expertIntermediateSize, tiles = plan.maximumTiles();
    const uint32_t routes = shape.routesPerToken(), experts = shape.experts;
    const auto& work = buffers.scratch;
    MoE::addRouting(graph.commands, buffers, block, plan);
    const auto flags = graph.temporary(std::size_t(tiles) * (1 + k / 64) * sizeof(uint32_t));
    // The short verification path has a bounded number of tiles. Use a
    // direct grid for the chain so routing, packing and the two projections
    // use the same MLX dispatch path. Inactive groups return before tile access.
    graph.commands.add(
        "moe_expert_gguf_pack_chain",
        {buffers.input, work.groupedRoutes, work.tileDescriptors, work.tileCount, work.groupedInput, flags},
        std::array{k, routes}, {tiles, k / 256, 1}, {256, 1, 1});
    const auto& g = block.gate;
    const auto& u = block.up;
    const auto& d = block.down;
    struct Params {
        MoeGgufGateUpParams upper;
        MoeGgufExpertParams lower;
    };
    graph.commands.add(
        "moe_expert_gguf_chain", {work.groupedInput,
                                  work.tileDescriptors,
                                  work.tileCount,
                                  g.routed.plane0,
                                  g.routed.plane1Slot(),
                                  g.routed.meta,
                                  g.shared.plane0,
                                  g.shared.plane1Slot(),
                                  g.shared.meta,
                                  u.routed.plane0,
                                  u.routed.plane1Slot(),
                                  u.routed.meta,
                                  u.shared.plane0,
                                  u.shared.plane1Slot(),
                                  u.shared.meta,
                                  work.expertIntermediate,
                                  block.slotTable,
                                  d.routed.plane0,
                                  d.routed.plane1Slot(),
                                  d.routed.meta,
                                  d.shared.plane0,
                                  d.shared.plane1Slot(),
                                  d.shared.meta,
                                  work.expertOutput,
                                  flags},
        Params{{k, n, experts, g.routed.formatId, g.shared.formatId, u.routed.formatId, u.shared.formatId},
               {n, k, experts, d.routed.formatId, d.shared.formatId}},
        {tiles * (n / 32 + k / 64), 1, 1}, {64, 1, 1});
    graph.commands.add("moe_combine",
                       {work.expertOutput, work.routeRows, work.routingWeights, buffers.residual, buffers.output},
                       MoeCombineParams{plan.rows(), k, routes}, {plan.rows(), k / 256, 1});
}

bool single_row_moe(const MlxNativeGgufMoe& weights, int actual) {
    const int width = weights.routed[0].width, intermediate = weights.routed[0].outputs,
              experts = weights.routed[0].experts;
    if (actual != 1 || width <= 0 || experts <= 0 || experts > 512 || weights.top_k <= 0 || weights.top_k > experts ||
        weights.slots.dtype() != uint32 || weights.slots.size() < std::size_t(experts) ||
        weights.router.size() != std::size_t(experts) * width ||
        (weights.router.dtype() != float32 && weights.router.dtype() != bfloat16) ||
        weights.scalar_gate.dtype() != float32 || weights.scalar_gate.size() != std::size_t(width))
        return false;
    const auto valid = [](const MlxNativeGgufWeight& w, int count, int k, int n) {
        if (w.format < 0 || w.format >= GGUF_FMT_COUNT || w.experts != count || w.width != k || w.outputs != n ||
            w.storage_outputs() != n || k <= 0 || n <= 0 || k % 64 || n % 64)
            return false;
        const auto& format = kQuantFormats[w.format];
        const std::uint64_t groups = std::uint64_t(count) * n * k / 32;
        return w.planes[0].nbytes() >= groups * format.plane0_bytes &&
               w.planes[1].nbytes() >= groups * format.plane1_bytes &&
               w.planes[2].nbytes() >= groups / format.meta_groups * format.meta_bytes;
    };
    for (int i = 0; i < 3; ++i) {
        const int k = i == 2 ? intermediate : width, n = i == 2 ? width : intermediate;
        if (!valid(weights.routed[i], experts, k, n) || !valid(weights.shared[i], 1, k, n))
            return false;
    }
    return true;
}

} // namespace

MlxNativeGgufWeight mlx_native_gguf_float(const array& weight) {
    if (weight.dtype() == float16) {
        auto exact = astype(weight, float32);
        exact.eval();
        tyloi::metal::AllocationScope::record(exact);
        return mlx_native_gguf_float(exact);
    }
    if (weight.ndim() != 2 || (weight.dtype() != bfloat16 && weight.dtype() != float32))
        throw std::invalid_argument("native float projection requires BF16 or F32 matrices");
    return {{weight, weight, weight},
            int(weight.dtype() == bfloat16 ? QuantizedSegment::kBFloat16 : QuantizedSegment::kFloat32),
            weight.shape(1),
            weight.shape(0)};
}

bool mlx_native_gguf_q8_hyper_supported(const MlxNativeGgufWeight& down, const MlxNativeGgufWeight& up) {
    const auto valid = [](const MlxNativeGgufWeight& w, int width, int outputs) {
        return w.format == GGUF_FMT_Q80 && w.experts == 1 && w.width == width && w.outputs == outputs &&
               w.storage_outputs() == outputs && w.planes[0].nbytes() >= std::size_t(outputs) * width &&
               w.planes[2].nbytes() >= std::size_t(outputs) * width / 16;
    };
    return valid(down, 8192, 256) && valid(up, 256, 8192) && capabilities().appleGpuFamily >= 10;
}

std::array<array, 2> mlx_native_gguf_hyper(const array& streams, const array& norm, const MlxNativeGgufWeight& down,
                                           const MlxNativeGgufWeight& up, const array* inject) {
    const int width = down.width, hidden = width / 4, actual = int(streams.size() / width);
    if (streams.ndim() < 2 || streams.shape(-1) != width ||
        (hidden != HYPER_CONNECTION_NORM_HIDDEN && hidden != 2048) || norm.dtype() != float32 || norm.size() != width ||
        actual < 1 || down.outputs != up.width || up.outputs != width ||
        (inject && (inject->dtype() != float32 || inject->size() != 4 * width)))
        throw std::invalid_argument("native hyper-connection geometry differs");
    const bool quantized_mix =
        hidden == 2048 && actual <= kQ8HyperMaxRows && mlx_native_gguf_q8_hyper_supported(down, up);
    // On large Apple10 GPUs a 16-row Q8 tile is faster even for a short
    // tail. Normalization masks the padded rows before either projection.
    const int decode_tile = quantized_mix && metal_apple_gpu_core_count() >= 32 ? 16 : 8;
    const int multiple = actual <= 32 ? decode_tile : quantized_mix ? 32 : 1;
    const int rows = (actual + multiple - 1) / multiple * multiple;
    const bool short_dense_mix =
        actual >= 5 && actual <= 8 && down.outputs == 320 && down.format == QuantizedSegment::kBFloat16 &&
        up.format == QuantizedSegment::kBFloat16 &&
        std::min(down.planes[0].nbytes(), up.planes[0].nbytes()) >= std::size_t(width) * down.outputs * 2 &&
        capabilities().appleGpuFamily >= 10;
    const bool bfloat_input = streams.dtype() == bfloat16 && (actual >= 8 || hidden == 2048);
    const auto input_dtype = bfloat_input ? bfloat16 : float32;
    auto x = reshape(row_major_view(astype(streams, input_dtype)), {actual, width});
    std::vector<array> inputs{x, norm, inject ? *inject : norm};
    for (const auto* weight : {&down, &up})
        inputs.insert(inputs.end(), weight->planes.begin(), weight->planes.end());
    const std::array projections{down, up};
    auto key = graph_key(3, rows, projections);
    key.push_back(inject != nullptr);
    key.push_back(bfloat_input);
    key.push_back(short_dense_mix);
    key.push_back(quantized_mix);
    if (quantized_mix)
        key.push_back(actual);
    auto graph = cached_graph(std::move(key), actual <= 32 || quantized_mix, [&] {
        if (quantized_mix) {
            // All four passes share the same padded rows. The low-rank
            // projection produces only eight column tiles, so distribute K
            // across fewer groups as more rows become available.
            const uint32_t tile = rows > 32 ? 32 : rows % 16 == 0 ? 16 : 8;
            const uint32_t groups = uint32_t(rows) / tile;
            // The former three 8-row groups used 16 splits. Keep their K
            // reduction order when packing those rows into two 16-row tiles.
            uint32_t splits = actual > 16 && actual <= 24 ? 16 : 32;
            while (splits > 1 && groups * splits > 64)
                splits /= 2;
            auto result = std::make_shared<Graph>();
            result->inputs = inputs.size();
            result->rows = rows;
            result->pooled = rows <= 32;
            const auto normalized = result->temporary(std::size_t(rows) * width * sizeof(uint16_t));
            const auto low = result->temporary(std::size_t(rows) * down.outputs * sizeof(uint16_t));
            const auto sums = result->temporary(std::size_t(rows) * down.outputs * splits * sizeof(float));
            const auto branch_bytes = std::size_t(rows) * hidden * sizeof(uint16_t);
            const MetalBuffer branch{result->inputs, branch_bytes};
            const MetalBuffer weights{result->inputs, std::size_t(rows) * 4 * sizeof(float), branch_bytes};
            const bool quarters = inject && rows <= HYPER_CONNECTION_NORM_QUARTER_ROWS;
            const std::string name =
                bfloat_input ? "hyper_connection_norm_bfloat_2048" : "hyper_connection_norm_float_2048";
            result->commands.add(
                name + (quarters ? "_quarters" : "_loaded"),
                {{0, std::size_t(actual) * width * input_dtype.size()},
                 {1, norm.nbytes()},
                 {2, inject ? inject->nbytes() : norm.nbytes()},
                 normalized,
                 weights},
                HyperConnectionParams{uint32_t(actual), uint32_t(hidden), 4, uint32_t(down.outputs),
                                      uint32_t(inject != nullptr)},
                {uint32_t(rows), 1, 1},
                {quarters ? HYPER_CONNECTION_NORM_QUARTER_THREADS : HYPER_CONNECTION_ROW_THREADS, 1, 1});
            result->commands.add("gguf_hyper_down_q80_m" + std::to_string(tile),
                                 {normalized, {3, down.planes[0].nbytes()}, {5, down.planes[2].nbytes()}, sums}, splits,
                                 {uint32_t(down.outputs) / 32, splits, groups}, {32, 1, 1});
            result->commands.add("gguf_hyper_q80_low", {sums, low}, std::array{tile, splits}, {tile * 8, groups, 1},
                                 {32, 1, 1});
            result->commands.add("gguf_hyper_up_q80_m" + std::to_string(tile),
                                 {low, {6, up.planes[0].nbytes()}, {8, up.planes[2].nbytes()}, normalized, branch},
                                 {uint32_t(hidden / 32), groups, 1}, {128, 1, 1});
            return result;
        }
        std::size_t slot = 3;
        const auto projection = [&](const MlxNativeGgufWeight& weight) {
            const auto at = slot;
            slot += 3;
            auto segment = weight.format < 0
                               ? QuantizedSegment::floats(weight.outputs, weight.width, {at, weight.planes[0].nbytes()},
                                                          uint32_t(weight.format))
                               : QuantizedSegment::planes(
                                     weight.format, weight.outputs, weight.width, {at, weight.planes[0].nbytes()},
                                     {at + 1, weight.planes[1].nbytes()}, {at + 2, weight.planes[2].nbytes()});
            return Projection(weight.outputs, weight.width, BlockWeights{{segment}});
        };
        const auto lower = projection(down), upper = projection(up);
        Linear linear(capabilities());
        struct Part {
            int begin, rows;
            LinearPlan low, up;
        };
        std::vector<Part> parts;
        LinearScratchSize size;
        int stored = 0, largest = 0;
        for (int begin = 0; begin < rows; begin += SPLASH_PREFILL_TOKEN_BUDGET) {
            const int count = std::min(rows - begin, int(SPLASH_PREFILL_TOKEN_BUDGET));
            const int padded = count <= 32 ? (count + 7) / 8 * 8 : count;
            auto low_plan = count <= 32 ? linear.decodePlan(lower, padded / 8)
                                        : linear.prefillPlan(lower, count, LinearEpilogue::None);
            auto up_plan = count <= 32 ? linear.decodePlan(upper, padded / 8)
                                       : linear.prefillPlan(upper, count, LinearEpilogue::None);
            const int capacity = std::max(low_plan.storageRows(), up_plan.storageRows());
            stored = begin + capacity;
            largest = std::max(largest, capacity);
            size.include(low_plan.scratchSize());
            size.include(up_plan.scratchSize());
            parts.push_back({begin, padded, std::move(low_plan), std::move(up_plan)});
        }
        auto result = std::make_shared<Graph>();
        result->inputs = inputs.size();
        result->pooled = actual <= 32;
        result->rows = stored;
        const auto work = scratch(*result, size);
        const auto normalized = result->temporary(std::size_t(largest) * width * 2);
        const auto low = result->temporary(std::size_t(largest) * down.outputs * 2);
        const auto gate = short_dense_mix ? MetalBuffer{} : result->temporary(std::size_t(largest) * width * 2);
        const std::size_t branch_bytes = std::size_t(stored) * hidden * 2, weights_bytes = std::size_t(stored) * 4 * 4;
        const HyperShape shape{uint32_t(hidden), 4, uint32_t(down.outputs)};
        for (const auto& part : parts) {
            const MetalBuffer branch{result->inputs, branch_bytes - std::size_t(part.begin) * hidden * 2,
                                     std::size_t(part.begin) * hidden * 2};
            const MetalBuffer weights{result->inputs, weights_bytes - std::size_t(part.begin) * 4 * 4,
                                      branch_bytes + std::size_t(part.begin) * 4 * 4};
            const MetalBuffer source{0, std::uint64_t(stored - part.begin) * width * input_dtype.size(),
                                     std::uint64_t(part.begin) * width * input_dtype.size()};
            if (bfloat_input || hidden == 2048) {
                const bool quarters = inject && part.rows <= HYPER_CONNECTION_NORM_QUARTER_ROWS;
                const std::string kernel = hidden != 2048 ? "hyper_connection_norm_bfloat"
                                           : bfloat_input ? "hyper_connection_norm_bfloat_2048"
                                                          : "hyper_connection_norm_float_2048";
                result->commands.add(
                    kernel + (quarters ? "_quarters" : "_loaded"),
                    {source,
                     {1, norm.nbytes()},
                     {2, inject ? inject->nbytes() : norm.nbytes()},
                     normalized,
                     inject ? weights : MetalBuffer{1, norm.nbytes()}},
                    HyperConnectionParams{uint32_t(part.rows), uint32_t(hidden), 4, uint32_t(down.outputs),
                                          uint32_t(inject != nullptr)},
                    {uint32_t(part.rows), 1, 1},
                    {quarters ? HYPER_CONNECTION_NORM_QUARTER_THREADS : HYPER_CONNECTION_ROW_THREADS, 1, 1});
            } else
                HyperConnection::addNorm(result->commands, source, {{1, norm.nbytes()}, true},
                                         inject ? MetalBuffer{2, inject->nbytes()} : MetalBuffer{}, normalized, weights,
                                         shape, part.rows);
            if (short_dense_mix) {
                const uint32_t rank = down.outputs;
                result->commands.add("gguf_float_bf16_hyper_low_m8", {normalized, {3, down.planes[0].nbytes()}, low},
                                     GgufFloatParams{8, uint32_t(width), {rank}, {rank}, {}}, {rank / 8, 1, 1},
                                     {256, 1, 1});
                result->commands.add("gguf_float_bf16_hyper_up_mix_m8",
                                     {low, {6, up.planes[0].nbytes()}, normalized, branch},
                                     {uint32_t(hidden / 8), 1, 1}, {160, 1, 1});
            } else {
                linear.add(result->commands, {.input = normalized, .output = low, .scratch = work}, lower, part.low);
                const auto layout = part.rows <= 32 && up.format >= 0 ? part.up.input() : LinearInput::Plain;
                const auto prepared = HyperConnection::addLow(result->commands, low, shape, part.rows, work, layout);
                linear.add(result->commands, {.input = low, .output = gate, .scratch = work, .prepared = prepared},
                           upper, part.up);
                HyperConnection::addMix(result->commands, normalized, gate, branch, shape, part.rows);
            }
        }
        return result;
    });
    const int stored = graph->rows;
    if (!quantized_mix && stored > actual)
        inputs[0] = concatenate({inputs[0], zeros({stored - actual, width}, input_dtype)}, 0);
    const std::size_t branch_bytes = std::size_t(stored) * hidden * 2, weights_bytes = std::size_t(stored) * 4 * 4;
    const auto result = execute(graph, std::move(inputs), {int(branch_bytes + weights_bytes)}, uint8);
    auto branch_shape = streams.shape();
    branch_shape.back() = hidden;
    auto b = reshape(view(slice(result, {0}, {int(branch_bytes)}), bfloat16), {stored, hidden});
    auto w = inject
                 ? slice(reshape(view(slice(result, {int(branch_bytes)}, {int(branch_bytes + weights_bytes)}), float32),
                                 {stored, 4}),
                         {0, 0}, {actual, 4})
                 : zeros({actual, 4}, float32);
    return {reshape(slice(b, {0, 0}, {actual, hidden}), branch_shape), w};
}

bool mlx_native_gguf_supported(int type, int rows, int width) noexcept {
    if (rows <= 0 || width <= 0 || width % 64)
        return false;
    for (const auto& format : kQuantFormats)
        if (format.ggml_type == std::uint32_t(type))
            return width % format.block_elements == 0;
    return false;
}

std::optional<std::size_t> mlx_native_gguf_packed_bytes(int type, int rows, int width) noexcept {
    if (!mlx_native_gguf_supported(type, rows, width))
        return std::nullopt;
    const auto padded = (std::size_t(rows) + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
    for (const auto& f : kQuantFormats)
        if (f.ggml_type == std::uint32_t(type)) {
            const auto groups = padded * std::size_t(width) / 32;
            const auto bytes = groups * (f.plane0_bytes + f.plane1_bytes) + groups / f.meta_groups * f.meta_bytes;
            if (bytes <= INT_MAX)
                return bytes;
        }
    return std::nullopt;
}

MlxNativeGgufWeight mlx_native_gguf_pack(const array& packed, int type, int rows, int width, int row_bytes) {
    std::uint32_t format = GGUF_FMT_COUNT;
    for (std::uint32_t i = 0; i < GGUF_FMT_COUNT; ++i)
        if (kQuantFormats[i].ggml_type == std::uint32_t(type))
            format = i;
    if (!mlx_native_gguf_supported(type, rows, width) || packed.nbytes() != std::size_t(rows) * row_bytes)
        throw std::invalid_argument("unsupported native GGUF repack geometry");
    if (rows % QUANT_TILE_ROWS) {
        const int padded = (rows + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
        auto values = concatenate({reshape(packed, {-1}), zeros({(padded - rows) * row_bytes}, uint8)}, 0);
        auto result = mlx_native_gguf_pack(values, type, padded, width, row_bytes);
        result.outputs = rows;
        result.padded_outputs = padded;
        return result;
    }
    const auto& f = kQuantFormats[format];
    const std::size_t groups = std::size_t(rows) * width / 32;
    const std::size_t p0 = groups * f.plane0_bytes, p1 = groups * f.plane1_bytes,
                      meta = groups / f.meta_groups * f.meta_bytes;
    if (p0 + p1 + meta > INT_MAX)
        throw std::overflow_error("native GGUF repack exceeds array size");
    auto graph = std::make_shared<Graph>();
    graph->inputs = 1;
    GgufRepackParams params{std::uint32_t(rows),      std::uint32_t(width), format,
                            std::uint32_t(row_bytes), std::uint32_t(p0),    std::uint32_t(p0 + p1)};
    graph->commands.add("gguf_repack", {{0, packed.nbytes()}, {1, p0 + p1 + meta}}, params,
                        {(groups + 255) / 256, 1, 1}, {256, 1, 1});
    auto all = execute(graph, {packed}, {int(p0 + p1 + meta)}, uint8);
    return {{slice(all, {0}, {int(p0)}), slice(all, {int(p0)}, {int(p0 + p1)}),
             slice(all, {int(p0 + p1)}, {int(p0 + p1 + meta)})},
            int(format),
            width,
            rows};
}

bool mlx_native_affine_supported(int bits, int group, int outputs, int width) noexcept {
    return bits > 0 && bits <= 255 && group > 0 && group <= 255 &&
           mlx_native_gguf_supported(QUANT_AFFINE_TYPE(bits, group), outputs, width);
}

MlxNativeGgufWeight mlx_native_affine_pack(const array& values, const array& scales, const array& biases, int bits,
                                           int group) {
    if (bits <= 0 || group <= 0 || (values.ndim() != 2 && values.ndim() != 3) || values.dtype() != uint32 ||
        scales.dtype() != bfloat16 || biases.dtype() != bfloat16 || (values.ndim() == 3 && values.shape(-2) % 64))
        throw std::invalid_argument("native affine planes require BF16 group coefficients");
    static const auto kernel = tyloi::metal::custom_kernel(
        "tinfer_native_affine_blocks", {"values", "scales", "biases", "params"}, {"blocks"}, R"METAL(
    const uint i = thread_position_in_grid.x, k = params[0], n = params[1], bits = params[2], gs = params[3];
    const uint groups = k / gs;
    if (i >= n * groups) return;
    const uint words = gs / 32u * bits, bytes = 4u + words * 4u;
    auto block = blocks + ulong(i) * bytes;
    reinterpret_cast<device bfloat*>(block)[0] = scales[i];
    reinterpret_cast<device bfloat*>(block)[1] = biases[i];
    for (uint j = 0u; j < words; ++j) reinterpret_cast<device uint*>(block + 4u)[j] = values[ulong(i) * words + j];
    )METAL");
    const int width = values.shape(-1) / bits * 32, outputs = values.shape(-2);
    const int experts = values.ndim() == 3 ? values.shape(0) : 1, rows = experts * outputs;
    const int stride = width / group * (4 + group / 8 * bits);
    if (!mlx_native_affine_supported(bits, group, outputs, width))
        throw std::invalid_argument("unsupported native affine format");
    auto expected = values.shape();
    expected.back() = width / group;
    if (scales.shape() != expected || biases.shape() != expected)
        throw std::invalid_argument("native affine group coefficient shapes differ");
    auto packed =
        kernel({values, scales, biases, array({uint32_t(width), uint32_t(rows), uint32_t(bits), uint32_t(group)})},
               {{rows * stride}}, {uint8}, {((rows * (width / group) + 127) / 128) * 128, 1, 1}, {128, 1, 1}, {},
               std::nullopt, false, {})[0];
    auto result = mlx_native_gguf_pack(packed, QUANT_AFFINE_TYPE(bits, group), rows, width, stride);
    result.outputs = outputs;
    result.experts = experts;
    return result;
}

namespace {
// A draft lane contributes eight rows. Above four lanes the generic affine
// path uses prefill tiles. These short batches can still hold all fragments
// in registers on Apple10. Selection requires an explicit draft weight.
bool draft_projection(const array& input, std::span<const MlxNativeGgufWeight> weights) {
    if (!weights.front().draft || input.ndim() != 3 || input.shape(0) < 3 || input.shape(0) > 8 ||
        input.shape(1) != 8 || input.dtype() != bfloat16)
        return false;
    // The 24-row draft benefits from the padded 32-row tile. Keep the
    // existing full 32-row decode path for four concurrent requests.
    if (input.shape(0) == 4)
        return false;
    if (input.shape(0) == 3 && weights.front().width != 2048 && weights.front().outputs != 2048)
        return false;
    const auto device = capabilities();
    return device.appleGpuFamily >= 10 && device.gpuCoreCount >= 32 &&
           std::all_of(weights.begin(), weights.end(), [](const auto& w) {
               return w.draft && w.experts == 1 && w.format == GGUF_FMT_AF4G64 && w.width % 256 == 0 &&
                      w.storage_outputs() % 64 == 0;
           });
}

std::shared_ptr<Graph> register_projection_graph(int count, std::span<const MlxNativeGgufWeight> weights, bool swiglu) {
    auto result = std::make_shared<Graph>();
    result->inputs = 1 + weights.size() * 3;
    result->pooled = true;
    // Q8 output kernels handle partial fragments directly. Affine draft
    // projections still use full fragments with external padding.
    const int padded = (count + 15) / 16 * 16;
    const bool tail = weights.front().format == GGUF_FMT_Q80 && count != padded;
    result->rows = tail ? count : padded;
    const auto rows = std::uint32_t(result->rows), width = std::uint32_t(weights.front().width);
    std::uint32_t total = weights.front().storage_outputs();
    if (!swiglu)
        for (const auto& w : weights.subspan(1))
            total += w.storage_outputs();
    const auto bytes = std::uint64_t(rows) * total * sizeof(std::uint16_t);
    const MetalBuffer output{result->inputs, bytes};
    const auto gate = swiglu ? result->temporary(bytes) : output;
    const MetalBuffer x{0, std::uint64_t(rows) * width * sizeof(std::uint16_t)};
    std::size_t slot = 1;
    std::uint32_t offset = 0;
    for (const auto& w : weights) {
        const bool up = swiglu && slot != 1;
        const auto segment =
            QuantizedSegment::planes(w.format, w.storage_outputs(), width, {slot, w.planes[0].nbytes()},
                                     {slot + 1, w.planes[1].nbytes()}, {slot + 2, w.planes[2].nbytes()});
        const auto prefix = tail                       ? "gguf_matrix_q80_tail"
                            : w.format == GGUF_FMT_Q80 ? "gguf_matrix_q80_m"
                            : up                       ? "draft_affine_gate_m"
                                                       : "draft_affine_m";
        const auto kernel = prefix + std::to_string(padded);
        result->commands.add(
            kernel,
            {x, segment.plane0, segment.plane1Slot(), segment.meta, swiglu && !up ? gate : output, up ? gate : x},
            std::array{rows, width, total, offset}, {std::uint32_t(w.storage_outputs()) / 32, 1, 1}, {256, 1, 1});
        slot += 3;
        if (!swiglu)
            offset += w.storage_outputs();
    }
    return result;
}
} // namespace

std::vector<array> mlx_native_gguf_gdn_project(std::span<const MlxNativeGgufWeight> weights, const array& input) {
    constexpr int width = 2048, beta = 32, wide = 8192 + 4096 + 64;
    constexpr int columns[] = {8192, 4096, 32, 32};
    if (weights.size() != 4 || input.ndim() < 1 || input.shape(-1) != width || input.size() < 5 * width ||
        input.size() > 32 * width)
        return {};
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto& w = weights[i];
        if (w.width != width || w.experts != 1 || w.draft || w.format != GGUF_FMT_Q80 || w.outputs != columns[i] ||
            w.storage_outputs() != std::max(columns[i], 64))
            return {};
    }
    const auto device = capabilities();
    if (device.appleGpuFamily < 10 || device.gpuCoreCount < 32)
        return {};

    const int count = int(input.size() / width), lanes = (count + 7) / 8;
    auto graph = cached_graph(graph_key(7, lanes, weights), true, [&] {
        auto result = std::make_shared<Graph>();
        // Match the ordinary three-segment wide plan and the independent
        // register tile for beta, including its split-K reduction order.
        const auto plane = [&](std::size_t i, std::size_t p) {
            return MetalBuffer{1 + 3 * i + p, weights[i].planes[p].nbytes()};
        };
        const auto plan = [&](std::size_t first, std::size_t end) {
            std::vector<QuantizedSegment> segments;
            int offset = 0;
            for (auto i = first; i < end; ++i) {
                const auto& w = weights[i];
                auto segment = QuantizedSegment::planes(w.format, w.storage_outputs(), width, plane(i, 0), plane(i, 1),
                                                        plane(i, 2));
                segment.columnOffset = offset;
                segments.push_back(std::move(segment));
                offset += w.storage_outputs();
            }
            Projection projection(offset, width, BlockWeights{std::move(segments)});
            return Linear(device).decodePlan(projection, lanes);
        };
        auto main = plan(0, 3);
        const auto tail = plan(3, 4);
        auto config = main.configuration();
        if (config.tile != LinearTile::GgufStaged || tail.configuration().tile != LinearTile::GgufRegister)
            return result;
        config.splits = 1;
        main = Linear::plan(main.workload(), config, main.destination());
        const auto rows = main.storageRows();
        const std::uint32_t splits = tail.configuration().splits;
        if ((rows != 8 && rows != 16 && rows != 32) || rows < tail.storageRows() || !splits || splits > 32)
            return result;
        result->rows = rows;
        result->pooled = true;
        result->inputs = 1 + 3 * weights.size();
        auto partials = result->temporary(std::size_t(rows) * beta * splits * sizeof(float));
        auto counter = result->temporary(sizeof(std::uint32_t), true);
        result->commands.add("gguf_gdn_q80_" + std::to_string(rows),
                             {{0, std::size_t(rows) * width * 2},
                              plane(0, 0),
                              plane(0, 2),
                              plane(1, 0),
                              plane(1, 2),
                              plane(2, 0),
                              plane(2, 2),
                              plane(3, 0),
                              plane(3, 2),
                              {result->inputs, std::size_t(rows) * (wide + beta) * 2},
                              partials,
                              counter},
                             std::array{splits, std::uint32_t(config.spread)}, {wide / 64 + splits, 1, 1}, {64, 1, 1});
        return result;
    });
    const int rows = graph->rows;
    if (!rows)
        return {};
    auto x = reshape(row_major_view(astype(input, bfloat16)), {count, width});
    if (rows > count)
        x = concatenate({x, zeros({rows - count, width}, bfloat16)}, 0);
    std::vector<array> inputs{x};
    inputs.reserve(graph->inputs);
    for (const auto& w : weights)
        inputs.insert(inputs.end(), w.planes.begin(), w.planes.end());
    auto all = execute(graph, std::move(inputs), {rows, wide + beta}, bfloat16);
    auto parts = mlx::core::split(reshape(all, {-1}), Shape{rows * wide}, 0);
    auto group = reshape(parts[0], {rows, wide});
    std::vector<array> result;
    int offset = 0;
    for (const auto& w : weights.first(3)) {
        auto shape = input.shape();
        shape.back() = w.outputs;
        result.push_back(reshape(slice(group, {0, offset}, {count, offset + w.outputs}), shape));
        offset += w.storage_outputs();
    }
    auto shape = input.shape();
    shape.back() = beta;
    result.push_back(reshape(slice(reshape(parts[1], {rows, beta}), {0, 0}, {count, beta}), shape));
    return result;
}

std::vector<array> mlx_native_gguf_project(std::span<const MlxNativeGgufWeight> weights, const array& input,
                                           std::optional<Dtype> output_dtype) {
    if (weights.empty() || input.ndim() < 1)
        throw std::invalid_argument("native GGUF projection requires matrices");
    const auto result_dtype = output_dtype.value_or(input.dtype());
    if (result_dtype != float16 && result_dtype != bfloat16 && result_dtype != float32)
        throw std::invalid_argument("native GGUF output dtype must be floating point");
    if (weights.size() > 3) {
        auto first = mlx_native_gguf_project(weights.first(3), input, result_dtype);
        auto rest = mlx_native_gguf_project(weights.subspan(3), input, result_dtype);
        first.insert(first.end(), rest.begin(), rest.end());
        return first;
    }
    const int width = weights.front().width, count = int(input.size() / width);
    if (input.shape(-1) != width || count < 1)
        throw std::invalid_argument("native GGUF projection input shape differs");
    if (count > SPLASH_PREFILL_TOKEN_BUDGET && result_dtype == float32) {
        const auto flat = reshape(input, {count, width});
        std::vector<std::vector<array>> chunks(weights.size());
        for (int begin = 0; begin < count; begin += SPLASH_PREFILL_TOKEN_BUDGET) {
            auto part = mlx_native_gguf_project(
                weights, slice(flat, {begin, 0}, {std::min(count, begin + int(SPLASH_PREFILL_TOKEN_BUDGET)), width}),
                result_dtype);
            for (std::size_t i = 0; i < part.size(); ++i)
                chunks[i].push_back(std::move(part[i]));
        }
        std::vector<array> result;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            auto shape = input.shape();
            shape.back() = weights[i].outputs;
            result.push_back(reshape(concatenate(chunks[i], 0), shape));
        }
        return result;
    }
    std::vector<array> inputs{reshape(row_major_view(astype(input, bfloat16)), {count, width})};
    inputs.reserve(1 + 3 * weights.size());
    int total = 0;
    const int requested = count <= 32 ? (count + 7) / 8 * 8 : count;
    for (const auto& weight : weights) {
        if (weight.width != width)
            throw std::invalid_argument("native GGUF projections have different inputs");
        inputs.insert(inputs.end(), weight.planes.begin(), weight.planes.end());
        total += weight.storage_outputs();
    }
    const auto output_type = result_dtype == float32 && count <= 32 && weights.size() == 1 ? float32 : bfloat16;
    const int gpu_cores = count <= 4 ? std::max(1, metal_apple_gpu_core_count()) : 1;
    const bool vector_decode = count == 1 && total / 64 <= gpu_cores * 8 &&
                               std::none_of(weights.begin(), weights.end(), [gpu_cores, total](const auto& weight) {
                                   return weight.format == GGUF_FMT_IQ4XS && weight.width >= 4096 &&
                                          weight.width > weight.outputs && total / 64 * 8 < gpu_cores * 6;
                               });
    const bool small_decode =
        count >= 2 && count <= 4 && total / 64 <= gpu_cores * 8 &&
        std::none_of(weights.begin(), weights.end(),
                     [](const auto& weight) { return quant_affine_format(weight.format); }) &&
        !(count > 2 && (width > total || total / 64 >= gpu_cores) &&
          std::all_of(weights.begin(), weights.end(), [](const auto& weight) { return weight.format >= 0; }) &&
          capabilities().appleGpuFamily >= 10);
    // Eight SIMD groups split K for mid-sized Q8_0 output projections.
    // Keep the existing 8-row kernel for smaller verification trees.
    const bool q8_output = count >= 9 && count <= 32 && width == 4096 && total == 2048 && weights.size() == 1 &&
                           weights.front().format == GGUF_FMT_Q80 && weights.front().experts == 1 &&
                           capabilities().appleGpuFamily >= 10 && capabilities().gpuCoreCount >= 32;
    const bool matrix = result_dtype == bfloat16 && (q8_output || draft_projection(input, weights));
    // Partial Q8 fragments encode the exact row count in the dispatch.
    auto key = graph_key(matrix ? 5 : 1, matrix && q8_output ? count : requested, weights);
    key.push_back(output_type == float32);
    key.push_back(vector_decode);
    key.push_back(small_decode ? count : 0);
    auto graph = cached_graph(std::move(key), count <= 32 || matrix, [&] {
        if (matrix)
            return register_projection_graph(count, weights, false);
        const auto device = capabilities();
        Linear linear(device);
        auto result = std::make_shared<Graph>();
        result->inputs = inputs.size();
        result->pooled = count <= 32;
        if (vector_decode || small_decode) {
            result->rows = count;
            GgufDecodeFusedParams params{};
            params.input_size = width;
            params.out_stride = total;
            params.splits = 1;
            const auto target = gpu_cores * (width >= 4096 && width < total ? 48 : 6);
            while (params.splits < 8 && total / 64 * params.splits < target && width / 32 % (params.splits * 2) == 0 &&
                   width / 32 / (params.splits * 2) >= 8)
                params.splits *= 2;
            std::vector<MetalBuffer> buffers{{0, std::uint64_t(count) * width * 2}};
            int offset = 0;
            for (std::size_t i = 0; i < 3; ++i) {
                const auto segment = std::min(i, weights.size() - 1);
                const auto& weight = weights[segment];
                for (int plane = 0; plane < 3; ++plane)
                    buffers.push_back({1 + 3 * segment + plane, weight.planes[plane].nbytes()});
                if (i < weights.size()) {
                    params.cols[i] = weight.storage_outputs();
                    params.fmt[i] = weight.format;
                    params.offset[i] = offset;
                    offset += weight.storage_outputs();
                }
            }
            buffers.push_back({result->inputs, std::uint64_t(count) * total * size_of(output_type)});
            const auto suffix = output_type == float32 ? "f32" : "bf16";
            const auto grid =
                splash::metal::DispatchSize{std::uint64_t(total / (small_decode || params.splits > 1 ? 32 : 64)), 1, 1};
            const auto threads =
                splash::metal::DispatchSize{small_decode || params.splits > 1 ? params.splits * 32 : 64, 1, 1};
            if (small_decode && count > 2) {
                struct VectorParams {
                    GgufDecodeFusedParams projection;
                    uint32_t rows;
                };
                static_assert(sizeof(VectorParams) == 14 * sizeof(uint32_t));
                result->commands.add(std::string("moe_native_vector_small_") + suffix, std::move(buffers),
                                     VectorParams{params, uint32_t(count)}, grid, threads);
            } else
                result->commands.add(std::string(small_decode        ? "moe_native_vector_combine_pair_"
                                                 : params.splits > 1 ? "moe_native_vector_combine_"
                                                                     : "moe_native_vector_") +
                                         suffix,
                                     std::move(buffers), params, grid, threads);
            return result;
        }
        std::vector<QuantizedSegment> segments;
        std::size_t slot = 1;
        int offset = 0;
        for (const auto& weight : weights) {
            auto segment = QuantizedSegment::planes(
                weight.format, weight.storage_outputs(), width, {slot, weight.planes[0].nbytes()},
                {slot + 1, weight.planes[1].nbytes()}, {slot + 2, weight.planes[2].nbytes()});
            segment.columnOffset = offset;
            slot += 3;
            offset += weight.storage_outputs();
            segments.push_back(std::move(segment));
        }
        Projection projection(total, width, BlockWeights{std::move(segments)});
        if (output_type == float32)
            projection.destination = FloatOutput::Float32;
        std::vector<std::pair<int, LinearPlan>> parts;
        LinearScratchSize size;
        for (int begin = 0; begin < requested; begin += SPLASH_PREFILL_TOKEN_BUDGET) {
            const int rows = std::min(requested - begin, int(SPLASH_PREFILL_TOKEN_BUDGET));
            auto plan = rows <= 32 ? linear.decodePlan(projection, (rows + 7) / 8)
                                   : linear.prefillPlan(projection, rows, LinearEpilogue::None);
            // A full grid of wide Q8_0 tiles on Apple10 already has enough
            // parallel work. Splitting K adds a write and reduction of every
            // row of every partial projection, especially for 16-32 rows.
            const bool wide_input = width == 2048 && total >= 8192 && total <= 12544;
            const bool wide_output = width == 4096 && total == 2048 && rows > 8;
            if (rows <= 32 && (wide_input || wide_output) && plan.configuration().splits > 1 &&
                std::all_of(weights.begin(), weights.end(), [](const auto& w) { return w.format == GGUF_FMT_Q80; }) &&
                device.appleGpuFamily >= 10 && device.gpuCoreCount >= 32) {
                auto config = plan.configuration();
                config.splits = 1;
                plan = Linear::plan(plan.workload(), config, plan.destination());
            }
            result->rows = begin + plan.storageRows();
            size.include(plan.scratchSize());
            parts.emplace_back(begin, std::move(plan));
        }
        const auto work = scratch(*result, size);
        for (const auto& [begin, plan] : parts)
            linear.add(result->commands,
                       {.input = {0, std::uint64_t(result->rows - begin) * width * 2, std::uint64_t(begin) * width * 2},
                        .output = {result->inputs, std::uint64_t(result->rows - begin) * total * size_of(output_type),
                                   std::uint64_t(begin) * total * size_of(output_type)},
                        .scratch = work},
                       projection, plan);
        return result;
    });
    const int rows = graph->rows;
    if (rows > count)
        inputs[0] = concatenate({inputs[0], zeros({rows - count, width}, bfloat16)}, 0);
    std::vector<array> result;
    auto all = execute(graph, std::move(inputs), {rows, total}, output_type);
    if (rows == 1 && weights.size() > 1)
        all = astype(all, result_dtype);
    int begin = 0;
    for (const auto& weight : weights) {
        auto block = slice(all, {0, begin}, {count, begin + weight.outputs});
        auto shape = input.shape();
        shape.back() = weight.outputs;
        result.push_back(reshape(astype(block, result_dtype), shape));
        begin += weight.storage_outputs();
    }
    return result;
}

static array native_gguf_swiglu_impl(const MlxNativeGgufWeight& gate, const MlxNativeGgufWeight& up, const array& input,
                                     bool bfloat_intermediate, std::optional<Dtype> activation_dtype = std::nullopt) {
    if (gate.width != up.width || gate.outputs != up.outputs || input.ndim() < 2 || input.shape(-1) != gate.width)
        throw std::invalid_argument("native GGUF Gate/Up shapes differ");
    const int width = gate.width, count = int(input.size() / width), output = gate.storage_outputs();
    if (output != up.storage_outputs())
        throw std::invalid_argument("native GGUF Gate/Up storage differs");
    if (count > SPLASH_PREFILL_TOKEN_BUDGET) {
        auto flat = reshape(input, {count, width});
        std::vector<array> chunks;
        for (int begin = 0; begin < count; begin += SPLASH_PREFILL_TOKEN_BUDGET)
            chunks.push_back(mlx_native_gguf_swiglu(
                gate, up, slice(flat, {begin, 0}, {std::min(count, begin + int(SPLASH_PREFILL_TOKEN_BUDGET)), width})));
        auto shape = input.shape();
        shape.back() = gate.outputs;
        return reshape(concatenate(chunks, 0), shape);
    }
    std::vector<array> inputs{reshape(row_major_view(astype(input, bfloat16)), {count, width})};
    for (const auto* weight : {&gate, &up}) {
        inputs.insert(inputs.end(), weight->planes.begin(), weight->planes.end());
    }
    const bool decode = count <= 32;
    const int requested = decode ? (count + 7) / 8 * 8 : count;
    const std::array weights{gate, up};
    const bool column_decode = count <= 2 && output >= width && gate.format >= 0 && up.format >= 0 &&
                               gate.format < GGUF_FMT_COUNT && up.format < GGUF_FMT_COUNT &&
                               !quant_affine_format(gate.format) && !quant_affine_format(up.format);
    const auto dtype = activation_dtype.value_or(input.dtype());
    const bool round_fp16 = bfloat_intermediate && column_decode && dtype == float16;
    const bool matrix = dtype == bfloat16 && draft_projection(input, weights);
    auto key = graph_key(matrix ? 6 : 2, requested, weights);
    key.push_back(column_decode ? count : 0);
    key.push_back(round_fp16);
    auto graph = cached_graph(std::move(key), decode || matrix, [&] {
        if (matrix)
            return register_projection_graph(count, weights, true);
        if (column_decode) {
            auto result = std::make_shared<Graph>();
            result->inputs = inputs.size();
            result->pooled = true;
            result->rows = count;
            std::vector<MetalBuffer> buffers{{0, uint64_t(count) * width * 2}};
            for (const auto offset : {1, 4})
                for (int plane = 0; plane < 3; ++plane)
                    buffers.push_back(
                        {std::size_t(offset + plane), weights[offset == 1 ? 0 : 1].planes[plane].nbytes()});
            buffers.push_back({result->inputs, uint64_t(count) * output * 2});
            const int target = width >= 4096 ? 4 : 1;
            int splits = 1;
            while (splits < target && width / 32 % (2 * splits) == 0 && width / 32 / (2 * splits) >= 8)
                splits *= 2;
            const auto compact_format = [](int format) {
                return format == GGUF_FMT_IQ2XXS || format == GGUF_FMT_IQ2XS || format == GGUF_FMT_IQ2S ||
                       format == GGUF_FMT_IQ3XXS || format == GGUF_FMT_IQ3S;
            };
            const auto kernel = std::string(count == 2 ? "dense_gguf_gate_up_pair" : "dense_gguf_gate_up") +
                                (compact_format(gate.format) && compact_format(up.format) ? "_grid" : "") +
                                (splits == 4   ? "_split4"
                                 : splits == 2 ? "_split"
                                               : "");
            struct DenseGateUpParams {
                uint32_t input_size, output_size, gate_format, up_format, round_fp16;
            };
            result->commands.add(kernel, std::move(buffers),
                                 DenseGateUpParams{uint32_t(width), uint32_t(output), uint32_t(gate.format),
                                                   uint32_t(up.format), uint32_t(round_fp16)},
                                 {uint32_t(output / (32 / splits)), 1, 1}, {64, 1, 1});
            return result;
        }
        Linear linear(capabilities());
        auto result = std::make_shared<Graph>();
        result->inputs = 7;
        result->pooled = decode;
        std::vector<Projection> projections;
        std::size_t slot = 1;
        for (const auto* weight : {&gate, &up}) {
            projections.emplace_back(output, width,
                                     BlockWeights{{QuantizedSegment::planes(weight->format, output, width,
                                                                            {slot, weight->planes[0].nbytes()},
                                                                            {slot + 1, weight->planes[1].nbytes()},
                                                                            {slot + 2, weight->planes[2].nbytes()})}});
            slot += 3;
        }
        auto plan = decode ? linear.decodePlan(projections[1], requested / 8, LinearEpilogue::GateUp, &projections[0])
                           : linear.prefillPlan(projections[1], requested, LinearEpilogue::UpWithGate);
        auto bound = plan.scratchSize();
        const int rows = result->rows = plan.storageRows();
        if (!decode)
            bound.include(linear.prefillPlan(projections[0], rows, LinearEpilogue::None).scratchSize());
        const auto work = scratch(*result, bound);
        const auto intermediate = result->temporary(decode ? plan.gateScratchBytes() : std::size_t(rows) * output * 2);
        const MetalBuffer x{0, std::uint64_t(rows) * width * 2}, y{7, std::uint64_t(rows) * output * 2};
        if (!decode)
            linear.add(result->commands, {.input = x, .output = intermediate, .scratch = work}, projections[0],
                       linear.prefillPlan(projections[0], rows, LinearEpilogue::None));
        linear.add(result->commands, {.input = x, .output = y, .gateScratch = intermediate, .scratch = work},
                   projections[1], plan, decode ? &projections[0] : nullptr);
        return result;
    });
    const int rows = graph->rows;
    if (rows > count)
        inputs[0] = concatenate({inputs[0], zeros({rows - count, width}, bfloat16)}, 0);
    auto all = execute(graph, std::move(inputs), {rows, output}, bfloat16);
    auto shape = input.shape();
    shape.back() = gate.outputs;
    return reshape(astype(slice(all, {0, 0}, {count, gate.outputs}), round_fp16 ? bfloat16 : dtype), shape);
}

array mlx_native_gguf_swiglu(const MlxNativeGgufWeight& gate, const MlxNativeGgufWeight& up, const array& input) {
    return native_gguf_swiglu_impl(gate, up, input, false);
}

array mlx_native_gguf_ffn(const MlxNativeGgufWeight& gate, const MlxNativeGgufWeight& up,
                          const MlxNativeGgufWeight& down, const array& input, std::optional<Dtype> activation_dtype) {
    if (down.width != gate.outputs)
        throw std::invalid_argument("native GGUF FFN intermediate width differs");
    const auto middle = native_gguf_swiglu_impl(gate, up, input, true, activation_dtype);
    return astype(mlx_native_gguf_project(std::span(&down, 1), middle)[0], activation_dtype.value_or(input.dtype()));
}

array mlx_native_gguf_moe(const MlxNativeGgufMoe& weights, const array& input, bool uniform_expert_rows,
                          bool use_short_expert_tiles, std::optional<array>* selected_experts) {
    const int width = weights.routed[0].width, actual = int(input.size() / width);
    if (input.ndim() < 2 || input.shape(-1) != width || actual < 1)
        throw std::invalid_argument("native GGUF MoE input shape differs");
    if (actual > SPLASH_PREFILL_TOKEN_BUDGET) {
        auto flat = reshape(input, {actual, width});
        std::vector<array> chunks;
        for (int begin = 0; begin < actual; begin += SPLASH_PREFILL_TOKEN_BUDGET)
            chunks.push_back(mlx_native_gguf_moe(
                weights, slice(flat, {begin, 0}, {std::min(actual, begin + int(SPLASH_PREFILL_TOKEN_BUDGET)), width}),
                uniform_expert_rows, false, begin == 0 ? selected_experts : nullptr));
        return reshape(concatenate(chunks, 0), input.shape());
    }
    const bool short_expert_tiles = uniform_expert_rows && use_short_expert_tiles &&
                                    (actual <= 32 || (actual <= 64 && wide_verification_tiles(weights)));
    const bool pool = actual <= 32 || short_expert_tiles;
    const bool single = !uniform_expert_rows && single_row_moe(weights, actual);
    const bool vector = single &&
                        std::all_of(weights.routed.begin(), weights.routed.end(),
                                    [](const auto& weight) { return quant_affine_format(weight.format); }) &&
                        std::all_of(weights.shared.begin(), weights.shared.end(),
                                    [](const auto& weight) { return quant_affine_format(weight.format); });
    const bool pair = !uniform_expert_rows && (actual == 2 || actual == 4) && weights.top_k < 16 &&
                      single_row_moe(weights, 1) &&
                      std::none_of(
                          weights.routed.begin(), weights.routed.end(),
                          [](const auto& weight) { return quant_affine_format(weight.format); });
    const int intermediate = weights.routed[0].outputs, experts = weights.routed[0].experts;
    const int rows = actual;
    auto x = reshape(row_major_view(astype(input, bfloat16)), {actual, width});
    std::vector<array> inputs{x, weights.router, weights.scalar_gate, weights.slots};
    inputs.reserve(22);
    for (int i = 0; i < 3; ++i) {
        for (const auto* weight : {&weights.routed[i], &weights.shared[i]})
            inputs.insert(inputs.end(), weight->planes.begin(), weight->planes.end());
    }
    auto key = graph_key(4, rows, weights.routed);
    const auto shared_key = graph_key(4, rows, weights.shared);
    key.insert(key.end(), shared_key.begin(), shared_key.end());
    key.insert(key.end(),
               {std::uint64_t(weights.top_k), std::uint64_t(weights.router.dtype() == bfloat16),
                weights.router.nbytes(), weights.scalar_gate.nbytes(), weights.slots.nbytes(),
                std::uint64_t(actual == 1), std::uint64_t(uniform_expert_rows), std::uint64_t(short_expert_tiles)});
    auto graph = cached_graph(std::move(key), pool, [&] {
        const auto device = capabilities();
        Linear linear(device);
        MoeShape shape{uint32_t(width),
                       uint32_t(weights.routed[0].experts),
                       uint32_t(weights.top_k),
                       uint32_t(weights.routed[0].outputs),
                       uint32_t(weights.routed[0].format),
                       true};
        for (const auto* projection : {&weights.routed, &weights.shared})
            for (const auto& weight : *projection)
                shape.registerFormats &= quant_register_tensor(weight.format, weight.width);
        const auto tile = moeGgufTile(gpuFamilyClass(device.appleGpuFamily), shape);
        const MoeConfig configuration{
            actual <= 32 || uniform_expert_rows ? MoeExpertTile::M8 : moeGgufPrefillTile(shape, rows, tile), tile,
            linear.ggufFloatTile(rows, shape.experts), uniform_expert_rows && !short_expert_tiles};
        BlockMoeWeights block;
        block.router = QuantizedSegment::floats(shape.experts, width, {1, weights.router.nbytes()},
                                                weights.router.dtype() == bfloat16 ? QuantizedSegment::kBFloat16
                                                                                   : QuantizedSegment::kFloat32);
        block.sharedScalarGate = QuantizedSegment::floats(1, width, {2, weights.scalar_gate.nbytes()});
        block.slotTable = {3, weights.slots.nbytes()};
        block.slots = shape.experts;
        std::size_t slot = 4;
        std::uint64_t sparse_weight_inputs = 0;
        const auto bind = [&](const MlxNativeGgufWeight& weight, bool routed) {
            const auto at = slot;
            slot += 3;
            if (routed)
                sparse_weight_inputs |= std::uint64_t(7) << at;
            return QuantizedSegment::planes(weight.format, weight.outputs * (routed ? weight.experts : 1), weight.width,
                                            {at, weight.planes[0].nbytes()}, {at + 1, weight.planes[1].nbytes()},
                                            {at + 2, weight.planes[2].nbytes()});
        };
        for (int i = 0; i < 3; ++i) {
            auto& projection = i == 0 ? block.gate : i == 1 ? block.up : block.down;
            projection.routed = bind(weights.routed[i], true);
            projection.shared = bind(weights.shared[i], false);
        }
        auto result = std::make_shared<Graph>();
        result->inputs = inputs.size();
        result->pooled = pool;
        if (actual == 1)
            result->direct_tile_bound = shape.routesPerToken();
        result->sparse_weight_inputs = sparse_weight_inputs;
        if (single || pair) {
            const int routes = weights.top_k + 1;
            const auto scores = result->temporary(std::size_t(actual) * shape.routerWidth() * 4);
            const auto ids = result->temporary(std::size_t(actual) * routes * 4),
                       probabilities = result->temporary(std::size_t(actual) * routes * 4);
            const auto middle = result->temporary(std::size_t(actual) * (pair ? 2 : 1) * routes * intermediate * 2);
            result->route_slot = ids.slot();
            MoE::addRoutes(result->commands, {0, x.nbytes()}, block.router, block.sharedScalarGate, scores, ids,
                           probabilities, actual, shape, configuration.ggufRouterTile);
            const auto fields = [](const BlockExpertProjection& p) {
                return std::array{p.routed.plane0, p.routed.plane1Slot(), p.routed.meta,
                                  p.shared.plane0, p.shared.plane1Slot(), p.shared.meta};
            };
            std::vector<MetalBuffer> upper{{0, x.nbytes()}, ids, block.slotTable};
            for (const auto* projection : {&block.gate, &block.up}) {
                const auto values = fields(*projection);
                upper.insert(upper.end(), values.begin(), values.end());
            }
            upper.push_back(middle);
            const int gate_format = weights.routed[0].format, up_format = weights.routed[1].format;
            const bool split_formats =
                grid_weight_format(gate_format) || grid_weight_format(up_format) ||
                (gate_format != up_format && (gate_format == GGUF_FMT_IQ4XS || up_format == GGUF_FMT_IQ4XS));
            if (pair) {
                const bool split_gate_up = width >= 1024 && intermediate < width && split_formats;
                result->commands.add(
                    split_gate_up ? "moe_native_pair_gate_up_split" : "moe_native_pair_gate_up", std::move(upper),
                    PairGateUpParams{{uint32_t(width), uint32_t(intermediate), uint32_t(experts),
                                      block.gate.routed.formatId, block.gate.shared.formatId, block.up.routed.formatId,
                                      block.up.shared.formatId},
                                     uint32_t(routes)},
                    {uint32_t(intermediate / (split_gate_up ? 16 : 32)), uint32_t(2 * routes), uint32_t(actual / 2)},
                    {64, 1, 1});
            } else {
                const auto low_bit = [&](int format) {
                    return format == GGUF_FMT_Q2K || format == GGUF_FMT_Q3K || grid_weight_format(format);
                };
                const auto cores = metal_apple_gpu_core_count();
                const auto tiles = std::uint64_t(intermediate / 32) * routes;
                const bool low_pair = gate_format != GGUF_FMT_IQ3S && up_format != GGUF_FMT_IQ3S &&
                                      low_bit(gate_format) && low_bit(up_format);
                const bool split_gate_up =
                    !vector && width >= 1024 && intermediate < width &&
                    ((grid_weight_format(gate_format) && grid_weight_format(up_format)) || low_pair) && cores > 0 &&
                    tiles <= std::uint64_t(cores) * 8;
                const int splits = split_gate_up ? (low_pair && tiles <= std::uint64_t(cores) * 4 ? 4 : 2) : 1;
                result->commands.add(vector          ? "moe_affine_vector_gate_up"
                                     : split_gate_up ? splits == 4 ? "moe_native_single_gate_up_split4"
                                                                   : "moe_native_single_gate_up_split"
                                                     : "moe_native_single_gate_up",
                                     std::move(upper),
                                     MoeGgufGateUpParams{uint32_t(width), uint32_t(intermediate), uint32_t(experts),
                                                         block.gate.routed.formatId, block.gate.shared.formatId,
                                                         block.up.routed.formatId, block.up.shared.formatId},
                                     {uint32_t(intermediate / (vector && width <= intermediate ? 64 : 32 / splits)),
                                      uint32_t(routes), 1},
                                     {uint32_t(vector ? 256 : 64), 1, 1});
            }
            const auto values = fields(block.down);
            std::vector<MetalBuffer> lower{middle, ids, block.slotTable};
            lower.insert(lower.end(), values.begin(), values.end());
            if (!vector && routes <= 32) {
                lower.push_back({result->inputs, std::uint64_t(actual * width) * 2});
                lower.push_back(probabilities);
                result->commands.add(pair ? "moe_native_pair_down_combine" : "moe_native_single_down_combine",
                                     std::move(lower),
                                     DownCombineParams{{uint32_t(intermediate), uint32_t(width), uint32_t(experts),
                                                        block.down.routed.formatId, block.down.shared.formatId},
                                                       uint32_t(routes)},
                                     {uint32_t(width / 32), uint32_t(pair ? actual / 2 : 1), 1},
                                     {uint32_t(routes * (pair ? 64 : 32)), 1, 1});
                return result;
            }
            const auto down = result->temporary(std::size_t(routes) * width * 2);
            lower.push_back(down);
            result->commands.add(vector ? "moe_affine_vector_down" : "moe_native_single_down", std::move(lower),
                                 MoeGgufExpertParams{uint32_t(intermediate), uint32_t(width), uint32_t(experts),
                                                     block.down.routed.formatId, block.down.shared.formatId},
                                 {uint32_t(width / (vector && intermediate > width ? 32 : 64)), uint32_t(routes), 1},
                                 {uint32_t(vector ? 256 : 64), 1, 1});
            result->commands.add("moe_single_reduce", {down, probabilities, {result->inputs, std::uint64_t(width) * 2}},
                                 MoeCombineParams{1, uint32_t(width), uint32_t(routes)},
                                 {uint32_t((width + 255) / 256), 1, 1}, {256, 1, 1});
            return result;
        }
        const auto plan = actual <= 32 ? MoE::decodeRowsPlan(shape, rows, configuration)
                                       : MoE::prefillPlan(shape, rows, configuration);
        result->specialize_moe_columns = !uniform_expert_rows && actual <= 8 && tile == MoeGgufTile::Staged;
        MoeScratch work;
        for (const auto& field : kMoeScratchFields)
            work.*field.buffer =
                result->temporary(plan.workspace().*field.bytes, field.buffer == &MoeScratch::routeRows);
        result->route_slot = work.selectedExperts.slot();
        const auto residual = result->temporary(std::size_t(rows) * width * 2, true);
        const MoeBuffers buffers{.input = {0, x.nbytes()},
                                 .residual = residual,
                                 .output = {result->inputs, std::uint64_t(rows) * width * 2},
                                 .scratch = work};
        if (short_expert_tiles && device.appleGpuFamily >= 10 && supports_chained_moe(plan, weights))
            add_chained_moe(*result, buffers, block, plan);
        else
            MoE::add(result->commands, buffers, block, plan);
        return result;
    });
    auto result = [&] {
        if (!selected_experts)
            return execute(graph, std::move(inputs), {rows, width}, bfloat16);
        graph->finish();
        auto outputs = array::make_arrays({{rows, width}, {rows, weights.top_k + 1}}, {bfloat16, uint32},
                                          std::make_shared<NativeGraph>(default_stream(Device::gpu), graph), inputs);
        *selected_experts = std::move(outputs[1]);
        return std::move(outputs[0]);
    }();
    return reshape(astype(result, input.dtype()), input.shape());
}

} // namespace tyloi::metal
