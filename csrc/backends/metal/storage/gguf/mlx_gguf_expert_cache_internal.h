#pragma once
#include "mlx_gguf_expert_cache.h"
#include "mlx_expert_segment_cache.h"
#include "engine/weights/source/meta.h"
#include "engine/weights/source/source.h"
#include <algorithm>
#include <array>
#include <climits>
#include <unordered_map>
#include <type_traits>

namespace tyloi::metal {
namespace gguf_cache_detail {
using mlx::core::Shape;
struct Projection {
    struct Rotation {
        std::int64_t block;
        std::vector<float> signs;
    };
    std::string dtype;
    Shape shape;
    int stride = 0;
    std::vector<std::string> expert_dtypes;
    std::optional<Rotation> rotation;
};
using Layer = std::array<Projection, 3>;
std::size_t metadata_reservation(const std::vector<Layer>& layers);
std::size_t resident_reservation(const std::vector<Layer>& layers);

using StringMetadata = std::unordered_map<std::string, std::string>;
const StringMetadata& metadata(const MfqContainer&);
const StringMetadata& metadata(const tyloi::weights::Source&);
const std::string& dtype(const MfqContainer&, const std::string&);
const std::string& dtype(const tyloi::weights::Source&, const std::string&);
std::uint64_t extent(const MfqContainer&, const std::string&);
std::uint64_t extent(const tyloi::weights::Source&, const std::string&);
std::vector<std::int64_t> shape(const MfqContainer&, const std::string&, tyloi::weights::Metadata&);
std::vector<std::int64_t> shape(const tyloi::weights::Source&, const std::string&, tyloi::weights::Metadata&);
void prepared(const MfqContainer&, const std::string&);
void prepared(const tyloi::weights::Source&, const std::string&);
std::optional<Projection::Rotation> rotation(const MfqContainer&, const tyloi::weights::Metadata&, const std::string&);
std::optional<Projection::Rotation> rotation(const tyloi::weights::Source&, const tyloi::weights::Metadata&,
                                             const std::string&);
bool normalized_rotations(const MfqContainer&);
bool normalized_rotations(const tyloi::weights::Source&);
struct Description {
    std::vector<Layer> layers;
    std::vector<tyloi::weights::Segments> segments;
};
template <class Source> Description describe(const Source& model, const std::vector<std::string>& prefixes) {
    Description result;
    const StringMetadata& meta = metadata(model);
    const auto mixed = meta.find("gguf_mixed_experts");
    const tyloi::weights::Metadata mixed_layouts =
        mixed == meta.end() ? tyloi::weights::Metadata::Object{} : tyloi::weights::Metadata::parse(mixed->second);
    const auto rotations = meta.find("gguf_hadamard");
    const tyloi::weights::Metadata rotation_layouts = rotations == meta.end() || normalized_rotations(model)
                                                          ? tyloi::weights::Metadata::Object{}
                                                          : tyloi::weights::Metadata::parse(rotations->second);
    tyloi::weights::Metadata shapes;
    for (const auto& prefix : prefixes) {
        const auto combined_name = prefix + ".mlp.experts.gate_up.weight";
        bool combined = false;
        if constexpr (std::is_base_of_v<tyloi::weights::Source, Source>)
            combined = model.find_tensor(combined_name) != nullptr;
        Layer layer;
        tyloi::weights::Segments definition;
        for (int p = 0; p < 3; ++p) {
            const bool split = combined && p < 2;
            const auto name =
                split ? combined_name : prefix + ".mlp.experts." + std::array{"gate", "up", "down"}[p] + ".weight";
            auto& projection = layer[p];
            projection.dtype = dtype(model, name);
            const auto shape = gguf_cache_detail::shape(model, name, shapes);
            projection.rotation = rotation(model, rotation_layouts, name);
            if (!is_gguf_dtype(projection.dtype) || shape.size() != 3 ||
                std::any_of(shape.begin(), shape.end(), [](auto d) { return d < 1 || d > INT_MAX; }))
                throw std::invalid_argument("GGUF expert cache requires native rank-three tensors");
            for (const auto d : shape)
                projection.shape.push_back(int(d));
            if (split) {
                if (shape[1] % 2)
                    throw std::invalid_argument("combined GGUF Gate/Up has odd row count");
                projection.shape[1] /= 2;
            }
            if (projection.dtype == "GGUF_MIXED") {
                const auto& entries = mixed_layouts.at(name);
                if (!entries.is_array() || entries.elements().size() != std::size_t(shape[0]))
                    throw std::invalid_argument("GGUF mixed cache expert count differs");
                tyloi::weights::Segment field{name};
                std::size_t next = 0;
                for (const auto& entry : entries.elements()) {
                    const auto dtype = entry.at("dtype").get<std::string>();
                    const auto offset = entry.at("offset").get<std::uint64_t>();
                    const auto bytes = entry.at("nbytes").get<std::size_t>();
                    const auto stride = gguf_packed_row_bytes(dtype, projection.shape[2]);
                    if (offset != next || offset > extent(model, name) || bytes > extent(model, name) - offset ||
                        stride > INT_MAX || bytes != std::size_t(shape[1]) * stride)
                        throw std::invalid_argument("GGUF mixed cache expert byte range differs");
                    field.expert_offsets.push_back(offset + (split ? std::size_t(p) * (bytes / 2) : 0));
                    field.expert_sizes.push_back(split ? bytes / 2 : bytes);
                    projection.expert_dtypes.push_back(dtype);
                    next += bytes;
                }
                if (next != extent(model, name))
                    throw std::invalid_argument("GGUF mixed cache has trailing bytes");
                definition.experts = int(shape[0]);
                definition.fields.push_back(std::move(field));
                prepared(model, name);
                continue;
            }
            const auto stride = gguf_packed_row_bytes(projection.dtype, projection.shape[2]);
            if (stride > INT_MAX || std::size_t(shape[1]) > SIZE_MAX / stride)
                throw std::overflow_error("GGUF expert extent is too large");
            projection.stride = int(stride);
            const auto bytes = std::size_t(shape[1]) * stride;
            if (bytes > SIZE_MAX / shape[0] || bytes * shape[0] != extent(model, name))
                throw std::invalid_argument("GGUF expert extent differs from tensor geometry");
            definition.experts = int(shape[0]);
            tyloi::weights::Segment field{name, 0, bytes};
            if (split) {
                field.expert_bytes = bytes / 2;
                for (int expert = 0; expert < shape[0]; ++expert) {
                    field.expert_offsets.push_back(std::size_t(expert) * bytes + std::size_t(p) * (bytes / 2));
                    field.expert_sizes.push_back(bytes / 2);
                }
            }
            definition.fields.push_back(std::move(field));
            prepared(model, name);
        }
        if (layer[0].shape != layer[1].shape ||
            layer[2].shape != Shape{layer[0].shape[0], layer[0].shape[2], layer[0].shape[1]})
            throw std::invalid_argument("GGUF expert Gate/Up/Down geometry differs");
        result.layers.push_back(std::move(layer));
        result.segments.push_back(std::move(definition));
    }
    return result;
}
} // namespace gguf_cache_detail
struct MlxGgufExpertCache::Plan::Impl {
    std::vector<gguf_cache_detail::Layer> layers;
    MlxExpertSegmentCache::Plan segments;
    std::size_t resident_capacity;
    Impl(std::vector<gguf_cache_detail::Layer> value, MlxExpertSegmentCache::Plan plan)
        : layers(std::move(value)), segments(std::move(plan)),
          resident_capacity(std::max(segments.capacity(), gguf_cache_detail::resident_reservation(layers))) {}
};
} // namespace tyloi::metal
