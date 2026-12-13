// Standalone native port of the tyloinfer "fit-residual" command: fit
// independent per-output-neuron Gyro residuals (TQ2_T / TQK4..TQK7 / TQP5..TQP7)
// against an immutable GGUF base without ever rewriting the base weights.
//
// Reuses the repository GGUF reader (tyloi::gguf::Shard / Record), the row
// decoder (tyloi::gguf::decode_row) and the AgentionAI Gyro C core
// (components/agention-gyro). Output is the TQRES001 row-residual format.

#include <regex>
#include <sstream>
#include <random>
#include "engine/weights/encoding/gguf/decode.h"
#include "engine/weights/encoding/gguf_quant.h"
#include "engine/weights/prepare/gguf.h"
#include "engine/weights/source/gguf.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <atomic>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
extern "C" {
#include "components/agention-gyro/fit_core.inc"
const std::uint16_t tq_codebook_f16[2 * TQ_CB_SIZE] = {
#include "components/agention-gyro/codebook_f16.inc"
};
}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace fs = std::filesystem;
namespace gguf = tyloi::gguf;
using njson = nlohmann::json;

namespace {

struct FormatInfo {
    std::string_view name;
    int type;
};
constexpr FormatInfo kFormats[] = {
    {"TQ2_T", TQ_TYPE_TQ2_T}, {"TQK4", TQ_TYPE_TQK4}, {"TQK5", TQ_TYPE_TQK5}, {"TQK6", TQ_TYPE_TQK6},
    {"TQK7", TQ_TYPE_TQK7},   {"TQP5", TQ_TYPE_TQP5}, {"TQP6", TQ_TYPE_TQP6}, {"TQP7", TQ_TYPE_TQP7},
};

int format_type(std::string_view name) {
    for (const auto& format : kFormats)
        if (format.name == name)
            return format.type;
    return 0;
}

// ------------------------------------------------------------------- Hadamard

// The normalized Walsh-Hadamard transform is its own inverse.
void fwht(float* values, std::int64_t count, std::int64_t block) {
    if (block < 1 || (block & (block - 1)) || count % block != 0)
        throw std::invalid_argument("Hadamard block must be a power of two dividing the row width");
    const float scale = 1.0f / std::sqrt(static_cast<float>(block));
    for (std::int64_t base = 0; base < count; base += block) {
        float* v = values + base;
        for (std::int64_t length = 1; length < block; length *= 2)
            for (std::int64_t i = 0; i < block; i += 2 * length)
                for (std::int64_t j = 0; j < length; ++j) {
                    const float a = v[i + j], b = v[i + j + length];
                    v[i + j] = a + b;
                    v[i + j + length] = a - b;
                }
        for (std::int64_t i = 0; i < block; ++i)
            v[i] *= scale;
    }
}

struct Rotation {
    std::int64_t block = 1;
    bool explicit_signs = false;
    std::map<std::int64_t, std::vector<std::int8_t>> signs; // width -> pattern
    std::vector<std::string> weight_names;
    std::vector<std::string> inverse_weight_names;
    bool gdn_v_grouped = false;
};

// Parses the prism.hadamard.* metadata; nullopt when the checkpoint has none.
std::optional<Rotation> parse_rotation(const njson& meta) {
    if (!meta.contains("prism.hadamard.version"))
        return std::nullopt;
    Rotation rotation;
    const int version = meta.at("prism.hadamard.version");
    if (version != 1 && version != 2)
        throw std::invalid_argument("unsupported prism.hadamard.version " + std::to_string(version));
    rotation.block = meta.at("prism.hadamard.block_size");
    if (rotation.block < 1 || (rotation.block & (rotation.block - 1)))
        throw std::invalid_argument("prism.hadamard.block_size must be a power of two");
    if (meta.value("prism.hadamard.transform", std::string{}) != "normalized-sylvester-walsh-hadamard")
        throw std::invalid_argument("unsupported prism.hadamard.transform");
    if (meta.value("prism.hadamard.axis", std::string{}) != "input-last-dimension")
        throw std::invalid_argument("unsupported prism.hadamard.axis");
    const auto mode = meta.value("prism.hadamard.sign_mode", std::string{});
    if (mode == "identity") {
        rotation.explicit_signs = false;
    } else if (mode == "explicit") {
        rotation.explicit_signs = true;
        const auto widths = meta.at("prism.hadamard.sign_widths").get<std::vector<std::int64_t>>();
        const auto values = meta.at("prism.hadamard.sign_values").get<std::vector<int>>();
        std::int64_t offset = 0;
        for (const auto width : widths) {
            if (width < 1 || width % rotation.block ||
                width > static_cast<std::int64_t>(values.size()) - offset || rotation.signs.contains(width))
                throw std::invalid_argument("invalid prism.hadamard sign widths");
            auto& pattern = rotation.signs[width];
            pattern.reserve(static_cast<std::size_t>(width));
            for (std::int64_t i = 0; i < width; ++i) {
                const int sign = values[static_cast<std::size_t>(offset++)];
                if (sign != 1 && sign != -1)
                    throw std::invalid_argument("prism.hadamard sign values must be +1/-1");
                pattern.push_back(static_cast<std::int8_t>(sign));
            }
        }
        if (widths.empty() || offset != values.size())
            throw std::invalid_argument("bad prism.hadamard.sign_widths / sign_values");
    } else {
        throw std::invalid_argument("unsupported prism.hadamard.sign_mode");
    }
    rotation.weight_names = meta.value("prism.hadamard.weight_names", std::vector<std::string>{});
    rotation.inverse_weight_names =
        meta.value("prism.hadamard.inverse_weight_names", std::vector<std::string>{});
    rotation.gdn_v_grouped = meta.value("prism.hadamard.gdn_v_grouped", false);
    return rotation;
}

// ------------------------------------------------------------ GGUF row source

struct SourceRows {
    std::string name;
    std::int64_t rows = 0;
    std::int64_t columns = 0;
    ggml_type type = GGML_TYPE_F32;
    std::uint64_t row_bytes = 0;
    gguf::Record record;
    std::vector<float> npy;
    std::size_t payload = 0; // logical offset where the packed payload starts
    std::optional<Rotation> rotation;

    // One bounded row read: decode, undo any checkpoint rotation, validate.
    std::vector<float> read_row(std::int64_t index) const {
        if (index < 0 || index >= rows)
            throw std::out_of_range("GGUF source row is out of bounds");
        if (!npy.empty())
            return {npy.begin() + columns * index, npy.begin() + columns * (index + 1)};
        std::vector<std::byte> raw(static_cast<std::size_t>(row_bytes));
        record.read(payload + std::uint64_t(index) * row_bytes, raw.data(), raw.size());
        std::vector<float> value(static_cast<std::size_t>(columns));
        gguf::decode_row(type, raw.data(), value.data(), columns);
        const bool rotated =
            rotation &&
            (std::find(rotation->weight_names.begin(), rotation->weight_names.end(), name) !=
                 rotation->weight_names.end() ||
             std::find(rotation->inverse_weight_names.begin(), rotation->inverse_weight_names.end(), name) !=
                 rotation->inverse_weight_names.end());
        if (rotated) {
            if (rotation->gdn_v_grouped && name.find(".ssm_out.") != std::string::npos)
                throw std::invalid_argument(
                    "grouped GDN source requires its feature permutation before residual fitting");
            fwht(value.data(), columns, rotation->block);
            if (rotation->explicit_signs) {
                const auto found = rotation->signs.find(columns);
                if (found == rotation->signs.end())
                    throw std::invalid_argument("prism.hadamard has no sign vector for width " +
                                                std::to_string(columns));
                for (std::int64_t i = 0; i < columns; ++i)
                    value[static_cast<std::size_t>(i)] *= found->second[static_cast<std::size_t>(i)];
            }
        }
        for (const float item : value)
            if (!std::isfinite(item))
                throw std::invalid_argument("expected a finite weight row of the declared width");
        return value;
    }
};

// NPY carries a short literal header. Accept only contiguous floating-point data.
SourceRows open_npy(const fs::path& path, bool importance) {
    std::ifstream in(path, std::ios::binary);
    unsigned char pre[12]{};
    if (!in.read(reinterpret_cast<char*>(pre), 10) || std::memcmp(pre, "\x93NUMPY", 6) || pre[6] < 1 ||
        pre[6] > 3 || (pre[6] > 1 && !in.read(reinterpret_cast<char*>(pre + 10), 2)))
        throw std::invalid_argument("Invalid NPY header");
    const uint32_t length = pre[8] + 256u * pre[9] + 65536u * pre[10] + 16777216u * pre[11];
    if (!length || length > 4096)
        throw std::invalid_argument("Invalid NPY header size");
    std::string header(length, ' ');
    if (!in.read(header.data(), length))
        throw std::invalid_argument("Truncated NPY header");
    std::smatch match;
    if (!std::regex_search(header, match, std::regex("'descr' *: *'[<=]f([248])'")) ||
        !std::regex_search(header, std::regex("'fortran_order' *: *False")))
        throw std::invalid_argument("Expected little-endian C-order float16, float32 or float64 NPY");
    const int size = std::stoi(match[1]);
    if (!std::regex_search(header, match, std::regex("'shape' *: *[(]([0-9 ,]+)[)]")))
        throw std::invalid_argument("Missing NPY shape");
    std::istringstream shape(match[1].str());
    int64_t count = 1, dim = 0;
    int rank = 0;
    SourceRows src;
    while (shape >> dim) {
        if (dim <= 0 || count > INT64_MAX / size / dim)
            throw std::invalid_argument("Invalid NPY dimensions");
        count *= dim;
        src.columns = dim;
        ++rank;
        if (!(shape >> std::ws).eof() && shape.get() != ',')
            throw std::invalid_argument("Invalid NPY shape");
    }
    if (rank < (importance ? 1 : 2) || uint64_t(count) * size + uint64_t(in.tellg()) != fs::file_size(path))
        throw std::invalid_argument("NPY dimensions and file size disagree");
    src.rows = count / src.columns;
    src.npy.resize(count);
    for (float& v : src.npy) {
        if (size == 4)
            in.read(reinterpret_cast<char*>(&v), 4);
        else if (size == 2) {
            uint16_t half{};
            in.read(reinterpret_cast<char*>(&half), 2);
            v = tq_fp16_to_fp32(half);
        } else {
            double x{};
            in.read(reinterpret_cast<char*>(&x), 8);
            v = float(x);
        }
        if (!in || !std::isfinite(v) || (importance && v < 0))
            throw std::invalid_argument("Invalid NPY value");
    }
    return src;
}

SourceRows open_rows(const fs::path& path, const std::string& tensor, const fs::path& output,
                     const fs::path& manifest) {
    if (path.extension() == ".npy")
        return open_npy(path, false);
    if (tensor.empty())
        throw std::invalid_argument("A tensor name is required for GGUF sources");
    std::vector<std::unique_ptr<gguf::Shard>> shards;
    const auto parts = gguf::paths(path, gguf::splits(path));
    for (const auto& part : parts) {
        shards.push_back(std::make_unique<gguf::Shard>(part, int(parts.size()), shards.size()));
        for (const auto& source : shards.back()->source_paths()) {
            const auto shard = fs::canonical(source);
            if (shard == output || shard == manifest)
                throw std::invalid_argument("residual files must not overwrite a GGUF shard");
        }
    }
    gguf::Shard* owner = nullptr;
    std::int64_t index = -1;
    for (auto& shard : shards) {
        const auto names = shard->names();
        const auto found = std::find(names.begin(), names.end(), tensor);
        if (found == names.end())
            continue;
        if (owner)
            throw std::invalid_argument("expected exactly one GGUF tensor named '" + tensor + "'");
        owner = shard.get();
        index = std::distance(names.begin(), found);
    }
    if (!owner)
        throw std::invalid_argument("expected exactly one GGUF tensor named '" + tensor + "'");

    SourceRows result;
    result.name = tensor;
    const auto info = owner->tensor(index);
    const auto& shape = info.shape;
    if (shape.size() < 2)
        throw std::invalid_argument("residual fitting requires matrix or expert-bank rows");
    const auto columns = shape.back();
    if (columns < 1 || info.elements < 1 || info.elements % columns)
        throw std::invalid_argument("Invalid GGUF row geometry");
    result.rows = info.elements / columns;
    result.columns = columns;
    result.type = static_cast<ggml_type>(info.type);
    result.row_bytes = gguf::row_bytes(result.type, columns);
    result.record = gguf::prepare(info, tensor, shape);
    result.payload = result.record.prefix.size();
    const auto available = result.record.tensor.nbytes - result.payload;
    if (result.rows > 0 && result.row_bytes > available / static_cast<std::uint64_t>(result.rows))
        throw std::invalid_argument("truncated GGUF weight tensor: " + tensor);
    if (result.rows < 1)
        throw std::invalid_argument("residual fitting requires matrix or expert-bank rows");
    result.rotation = parse_rotation(owner->metadata());
    return result;
}

// ------------------------------------------------------------------ fitting

struct FittedRow {
    int type = 0; // 0 means "no correction for this neuron"
    std::vector<std::byte> packed;
};

// Keep a correction only when it reduces the sum of squared errors.
std::optional<FittedRow> fit_row_values(const std::vector<float>& target, const std::vector<float>& original,
                                        int type, const std::vector<float>& weights = {}) {
    const std::int64_t n = static_cast<std::int64_t>(original.size());
    const std::int64_t padded = (n + 127) / 128 * 128;
    std::vector<float> residual(static_cast<std::size_t>(padded), 0.0f);
    double before = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        const float difference = target[static_cast<std::size_t>(i)] - original[static_cast<std::size_t>(i)];
        if (!std::isfinite(difference))
            throw std::invalid_argument("residual exceeds float32 range");
        residual[static_cast<std::size_t>(i)] = difference;
        const double error = static_cast<double>(target[static_cast<std::size_t>(i)]) -
                             static_cast<double>(original[static_cast<std::size_t>(i)]);
        before += error * error * (weights.empty() ? 1 : weights[i]);
    }
    if (before == 0.0)
        return std::nullopt;
    // The C encoder treats a null importance as all-ones, which would score
    // the zero padding; pass explicit 1/0 weights whenever a row is padded.
    auto padded_weights = weights;
    if (padded != n) {
        if (padded_weights.empty())
            padded_weights.resize(n, 1);
        padded_weights.resize(padded);
    }
    const auto* importance = padded_weights.empty() ? nullptr : padded_weights.data();
    const std::size_t bytes = tq_row_bytes(type, padded);
    std::vector<std::byte> packed(bytes);
    if (fit_target_row(type, residual.data(), packed.data(), padded, importance) != bytes)
        throw std::runtime_error("Gyro residual encoding failed");
    std::vector<float> decoded(static_cast<std::size_t>(padded));
    if (tq_dequantize_row(type, packed.data(), decoded.data(), padded) != 0)
        throw std::runtime_error("Gyro residual decode failed");
    double after = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        const double corrected = static_cast<double>(original[static_cast<std::size_t>(i)]) +
                                 static_cast<double>(decoded[static_cast<std::size_t>(i)]);
        const double error = static_cast<double>(target[static_cast<std::size_t>(i)]) - corrected;
        after += error * error * (weights.empty() ? 1 : weights[i]);
    }
    if (after >= before)
        return std::nullopt;
    FittedRow fitted;
    fitted.type = type;
    fitted.packed = std::move(packed);
    return fitted;
}

// -------------------------------------------------------------- serialization

void append_le(std::string& out, unsigned long long value, int bytes) {
    for (int i = 0; i < bytes; ++i)
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
}

// TQRES001 layout: 48-byte header, one 16-byte descriptor per row, payload.
std::string serialize_residual(std::int64_t rows, std::int64_t columns,
                               const std::vector<FittedRow>& fitted) {
    std::string payload;
    for (const auto& row : fitted)
        if (!row.packed.empty())
            payload.append(reinterpret_cast<const char*>(row.packed.data()), row.packed.size());
    std::string out;
    out.insert(out.end(), {'T', 'Q', 'R', 'E', 'S', '0', '0', '1'});
    append_le(out, 1, 4); // version
    append_le(out, 0, 4); // flags
    append_le(out, static_cast<unsigned long long>(rows), 8);
    append_le(out, static_cast<unsigned long long>(columns), 8);
    append_le(out, static_cast<unsigned long long>((columns + 127) / 128 * 128), 8);
    append_le(out, payload.size(), 8);
    unsigned long long offset = 0;
    for (const auto& row : fitted) {
        append_le(out, offset, 8);
        append_le(out, static_cast<unsigned long long>(row.type), 4);
        append_le(out, row.packed.size(), 4);
        offset += row.packed.size();
    }
    out += payload;
    return out;
}

void atomic_write(const fs::path& path, const std::string& data) {
    if (!path.parent_path().empty())
        fs::create_directories(path.parent_path());
    auto temporary = path.string() + ".tmp." + std::to_string(std::random_device{}());
    std::FILE* stream = std::fopen(temporary.c_str(), "wbx");
    if (!stream)
        throw std::runtime_error("cannot create " + temporary);
    bool wrote = std::fwrite(data.data(), 1, data.size(), stream) == data.size() && std::fflush(stream) == 0;
#ifdef _WIN32
    if (wrote)
        wrote = _commit(_fileno(stream)) == 0;
#else
    if (wrote)
        wrote = fsync(fileno(stream)) == 0;
#endif
    const bool closed = std::fclose(stream) == 0;
    if (!wrote || !closed) {
        std::remove(temporary.c_str());
        throw std::runtime_error("cannot write " + temporary);
    }
    std::error_code error;
    fs::rename(temporary, path, error);
    if (error) {
        std::remove(temporary.c_str());
        throw std::runtime_error("cannot replace " + path.string() + ": " + error.message());
    }
}

std::string relative_to(const fs::path& target, const fs::path& directory) {
    return fs::relative(target, directory).generic_string();
}

bool ends_with_gguf(const fs::path& path) {
    const auto suffix = path.filename().string();
    return suffix.size() >= 5 && std::equal(suffix.end() - 5, suffix.end(), ".gguf", [](char a, char b) {
               return std::tolower(static_cast<unsigned char>(a)) == b;
           });
}

std::string read_text(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("cannot read " + path.string());
    return {(std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>()};
}

// ------------------------------------------------------------------ self test

int self_test() {
    // The normalized Hadamard transform must be its own inverse.
    std::vector<float> values(128), original(128);
    for (int i = 0; i < 128; ++i)
        original[static_cast<std::size_t>(i)] = std::sin(i * 0.7f) * 0.4f;
    values = original;
    fwht(values.data(), 128, 128);
    fwht(values.data(), 128, 128);
    for (int i = 0; i < 128; ++i)
        if (std::fabs(values[static_cast<std::size_t>(i)] - original[static_cast<std::size_t>(i)]) > 1e-4)
            throw std::runtime_error("Hadamard round trip differs");
    // A fittable residual must come back with strictly lower SSE.
    std::vector<float> base(128), reference(128);
    for (int i = 0; i < 128; ++i) {
        base[static_cast<std::size_t>(i)] = std::sin(i * 1.3f) * 0.25f;
        reference[static_cast<std::size_t>(i)] =
            base[static_cast<std::size_t>(i)] + std::cos(i * 0.9f) * 0.05f;
    }
    const auto fitted = fit_row_values(reference, base, TQ_TYPE_TQK6);
    if (!fitted || fitted->type != TQ_TYPE_TQK6)
        throw std::runtime_error("self-test residual was rejected");
    if (fitted->packed.size() != tq_row_bytes(TQ_TYPE_TQK6, 128))
        throw std::runtime_error("self-test packed row size differs");
    std::cout << "{\"self_test\":\"ok\"}\n";
    return 0;
}

// ----------------------------------------------------------------------- CLI

int run(int argc, char** argv) {
    const std::vector<std::string> args(argv + 1, argv + argc);
    std::string base, tensor, reference_name, reference_tensor, runtime_tensor;
    std::string output, manifest, importance, row_formats, format = "TQK6";
    int workers = 0;
    bool self_test_only = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto value = [&](const char* name) -> std::optional<std::string> {
            if (args[i] != name)
                return std::nullopt;
            if (i + 1 == args.size())
                throw std::invalid_argument(std::string(name) + " requires a value");
            return args[++i];
        };
        if (auto v = value("--base"))
            base = *v;
        else if (auto v = value("--tensor"))
            tensor = *v;
        else if (auto v = value("--reference"))
            reference_name = *v;
        else if (auto v = value("--reference-tensor"))
            reference_tensor = *v;
        else if (auto v = value("--runtime-tensor"))
            runtime_tensor = *v;
        else if (auto v = value("--format"))
            format = *v;
        else if (auto v = value("--row-formats"))
            row_formats = *v;
        else if (auto v = value("--importance"))
            importance = *v;
        else if (auto v = value("--workers")) {
            workers = std::stoi(*v);
            if (workers < 1)
                throw std::invalid_argument("--workers must be positive");
        } else if (auto v = value("--output"))
            output = *v;
        else if (auto v = value("--manifest"))
            manifest = *v;
        else if (args[i] == "--self-test")
            self_test_only = true;
        else
            throw std::invalid_argument("unknown argument: " + args[i]);
    }
    if (self_test_only)
        return self_test();
    if (base.empty() || reference_name.empty() || output.empty())
        throw std::invalid_argument(
            "usage: tyloi-fit-residual --base FILE [--tensor NAME] --reference FILE "
            "[--reference-tensor NAME] [--runtime-tensor NAME] [--format TQK6] "
            "[--row-formats JSON] [--importance NPY] [--workers N] --output FILE [--manifest FILE]");
    if (!format_type(format))
        throw std::invalid_argument("unsupported Gyro format: " + format);

    const auto base_path = fs::canonical(base);
    const auto reference_path = fs::canonical(reference_name);
    const auto output_path = fs::weakly_canonical(output);
    if (output_path == base_path || output_path == reference_path)
        throw std::invalid_argument("residual output must not overwrite a source checkpoint");

    SourceRows base_rows, reference_rows;

    std::optional<njson> document;

    const auto manifest_path = manifest.empty() ? fs::path{} : fs::weakly_canonical(manifest);
    for (const auto& input : {importance, row_formats}) {
        if (input.empty())
            continue;
        const auto path = fs::canonical(input);
        if (path == output_path || path == manifest_path)
            throw std::invalid_argument("residual files must not overwrite input data");
    }
    if (!manifest.empty()) {
        if (manifest_path == base_path || manifest_path == reference_path || manifest_path == output_path)
            throw std::invalid_argument("manifest and weight paths must be distinct");
        if (tensor.empty() || !ends_with_gguf(base_path))
            throw std::invalid_argument("runtime manifests require a named GGUF base tensor");
        document = njson{
            {"format", "tyloinfer-row-residual-v1"},
            {"base", relative_to(base_path, manifest_path.parent_path())},
            {"tensors", njson::object()},
        };
        if (fs::exists(manifest_path)) {
            const auto existing = njson::parse(read_text(manifest_path));
            if (existing.at("format") != document->at("format") ||
                existing.at("base") != document->at("base"))
                throw std::invalid_argument("existing residual manifest refers to a different base");
            document = std::move(existing);
        }
        document->at("tensors")[runtime_tensor.empty() ? tensor : runtime_tensor] =
            relative_to(output_path, manifest_path.parent_path());
    }

    base_rows = open_rows(base_path, tensor, output_path, manifest_path);
    reference_rows = open_rows(reference_path, reference_tensor.empty() ? tensor : reference_tensor,
                               output_path, manifest_path);
    if (base_rows.rows != reference_rows.rows || base_rows.columns != reference_rows.columns)
        throw std::invalid_argument("reference and base must have the same nonempty matrix shape");

    // Per-neuron format choices; a null entry disables that neuron.
    std::vector<int> choices(static_cast<std::size_t>(base_rows.rows), format_type(format));
    if (!row_formats.empty()) {
        const auto parsed = njson::parse(read_text(row_formats));
        if (!parsed.is_array() || parsed.size() != static_cast<std::size_t>(base_rows.rows))
            throw std::invalid_argument("--row-formats must list one format per output neuron");
        for (std::size_t i = 0; i < parsed.size(); ++i) {
            if (parsed[i].is_null()) {
                choices[i] = 0;
                continue;
            }
            const auto type = format_type(parsed[i].get<std::string>());
            if (!type)
                throw std::invalid_argument("unsupported Gyro format: " + parsed[i].get<std::string>());
            choices[i] = type;
        }
    }

    std::optional<SourceRows> weights;
    if (!importance.empty()) {
        weights = open_npy(importance, true);
        if ((weights->columns != base_rows.columns && weights->columns != 1) ||
            (weights->rows != 1 && weights->rows != base_rows.rows))
            throw std::invalid_argument("Importance shape does not match weights");
    }
    const auto thread_count =
        workers > 0 ? workers : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    const auto used = std::min<std::int64_t>(thread_count, base_rows.rows);
    std::vector<FittedRow> fitted(static_cast<std::size_t>(base_rows.rows));
    std::vector<std::exception_ptr> failures(static_cast<std::size_t>(used));
    std::vector<std::jthread> threads;
    for (std::int64_t worker = 0; worker < used; ++worker) {
        const std::int64_t begin = base_rows.rows * worker / used;
        const std::int64_t end = base_rows.rows * (worker + 1) / used;
        threads.emplace_back([&, begin, end, worker] {
            try {
                for (std::int64_t i = begin; i < end; ++i) {
                    if (!choices[static_cast<std::size_t>(i)])
                        continue;
                    const auto target = reference_rows.read_row(i);
                    const auto original = base_rows.read_row(i);
                    auto im = weights ? weights->read_row(i % weights->rows) : std::vector<float>{};
                    if (im.size() == 1)
                        im.resize(base_rows.columns, im[0]);
                    if (auto row = fit_row_values(target, original, choices[static_cast<std::size_t>(i)], im))
                        fitted[static_cast<std::size_t>(i)] = std::move(*row);
                }
            } catch (...) {
                failures[static_cast<std::size_t>(worker)] = std::current_exception();
            }
        });
    }
    for (auto& thread : threads)
        thread.join();
    for (const auto& failure : failures)
        if (failure)
            std::rethrow_exception(failure);

    const auto bytes = serialize_residual(base_rows.rows, base_rows.columns, fitted);
    atomic_write(output_path, bytes);
    if (document)
        atomic_write(manifest_path, document->dump(2) + "\n");

    std::int64_t corrected = 0;
    for (const auto& row : fitted)
        corrected += row.type != 0;
    std::cout << njson{
        {"rows", base_rows.rows},
        {"corrected_rows", corrected},
        {"bytes", bytes.size()},
        {"output", output},
    }.dump()
              << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "fit-residual: " << error.what() << "\n";
        return 1;
    }
}
