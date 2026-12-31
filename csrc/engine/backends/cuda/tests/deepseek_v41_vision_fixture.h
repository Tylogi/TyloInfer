#pragma once

#include "engine/models/source/model.h"

#include <cstring>
#include <memory>
#include <stdexcept>

namespace tyloi::tests::axial_vision {

struct Source final : tyloi::ModelSource {
    std::vector<tyloi::weights::TensorMetadata> records;
    std::unordered_map<std::string, std::vector<std::byte>> blobs;
    mutable int reads = 0;
    mutable int tower_reads = 0;
    void add(std::string name, std::vector<int64_t> shape, std::vector<float> values) {
        uint32_t rank = uint32_t(shape.size());
        std::vector<std::byte> blob(4 + 8 * shape.size() + 4 * values.size());
        std::memcpy(blob.data(), &rank, 4);
        std::memcpy(blob.data() + 4, shape.data(), 8 * shape.size());
        std::memcpy(blob.data() + 4 + 8 * shape.size(), values.data(), 4 * values.size());
        records.push_back({name, "F32", "F32", shape, blob.size()});
        blobs.emplace(std::move(name), std::move(blob));
    }
    void matrix(const std::string& prefix, int out, int in, bool bias = true) {
        add(prefix + ".weight", {out, in}, std::vector<float>(out * in));
        if (bias)
            add(prefix + ".bias", {out}, std::vector<float>(out));
    }
    const std::vector<std::filesystem::path>& source_paths() const noexcept override {
        static const std::vector<std::filesystem::path> paths;
        return paths;
    }
    std::string_view architecture() const noexcept override { return "deepseek_v41"; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override {
        static const std::unordered_map<std::string, std::string> values;
        return values;
    }
    const std::vector<tyloi::weights::TensorMetadata>& tensors() const noexcept override { return records; }
    const tyloi::weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        for (const auto& record : records)
            if (record.name == name)
                return &record;
        return nullptr;
    }
    void read_range_into(std::string_view name, uint64_t offset, std::byte* target, std::size_t bytes) const override {
        const auto& data = blobs.at(std::string(name));
        if (offset > data.size() || bytes > data.size() - offset)
            throw std::out_of_range("vision fixture read is out of bounds");
        ++reads;
        if (!name.starts_with("vision.special_token."))
            ++tower_reads;
        std::memcpy(target, data.data() + offset, bytes);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> values;
        return values;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override { return {}; }
    std::optional<tyloi::ModelGraph> model_graph() const override { return {}; }
};

inline std::shared_ptr<Source> fixture() {
    auto s = std::make_shared<Source>();
    s->add("vision.patch_embedding.weight", {8, 12}, std::vector<float>(8 * 12));
    std::vector<float> patch(8);
    for (int i = 0; i < 8; ++i)
        patch[i] = .1f * (i + 1);
    s->add("vision.patch_embedding.bias", {8}, patch);
    s->add("vision.output_norm.weight", {8}, std::vector<float>(8, 1.f));
    for (auto name : {"norm1", "norm2"})
        s->add(std::string("vision.block.0.") + name + ".weight", {8}, std::vector<float>(8, 1.f));
    s->matrix("vision.block.0.attention.qkv", 24, 8);
    s->matrix("vision.block.0.attention.output", 8, 8);
    s->matrix("vision.block.0.mlp.gate_up", 24, 8, false);
    s->matrix("vision.block.0.mlp.down", 8, 12, false);
    std::vector<float> up(16 * 72), down(16 * 16), bias(16);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 72; ++j)
            up[i * 72 + j] = float((i * 7 + j * 11) % 17) * .001f;
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
            down[i * 16 + j] = float((i + j) % 5) * .003f;
    for (int i = 0; i < 16; ++i)
        bias[i] = float(i) * .003f;
    s->add("vision.aligner.input.weight", {16, 72}, up);
    s->add("vision.aligner.input.bias", {16}, bias);
    s->add("vision.aligner.output.weight", {16, 16}, down);
    s->add("vision.aligner.output.bias", {16}, std::vector<float>(16, .2f));
    s->add("vision.special_token.start", {16}, std::vector<float>(16, 1.f));
    s->add("vision.special_token.newline", {16}, std::vector<float>(16, -1.f));
    s->add("vision.special_token.end", {16}, std::vector<float>(16, 2.f));
    return s;
}

} // namespace tyloi::tests::axial_vision
