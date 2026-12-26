#include "packed_tq_fixture.h"
#include "engine/backends/cpu/native/features.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace tyloi;
using test::packed_tq::Fixture;
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

float old_lane_sum(const std::array<float, 8>& values) {
    const float even = (values[0] + values[4]) + (values[2] + values[6]);
    const float odd = (values[1] + values[5]) + (values[3] + values[7]);
    return even + odd;
}

// Decode one weight through the independent bit reader. Only the established
// FP32 lane/FMA reduction order is retained here; no packed window indices,
// gather, SIMD permute or candidate eligibility conditions are reproduced.
float old_decoded_dot(const Fixture& fixture, int row, const float* input, int columns, bool factored) {
    std::array<float, 8> lanes{};
    float total = 0;
    for (int first = 0; first < columns; first += 8) {
        for (int lane = 0; lane < 8; ++lane) {
            const int column = first + lane;
            const float x = column < columns ? input[column] : 0.f;
            if (factored) {
                const float gaussian = fixture.gaussian(row, column);
                const float weight =
                    fixture.columns ? float(double(gaussian) * fixture.relative(row, column)) : gaussian;
                lanes[lane] = std::fma(weight, x, lanes[lane]);
            } else {
                // Decoded-F16 deliberately has separate multiply/add rounding.
                const volatile float product = fixture.decoded(row, column) * x;
                lanes[lane] += product;
            }
        }
        if (factored && ((first + 8) % 16 == 0 || first + 8 >= columns)) {
            const float scale = fixture.columns ? 1.f : fixture.relative(row, first);
            total = std::fma(scale, old_lane_sum(lanes), total);
            lanes.fill(0.f);
        }
    }
    return factored ? fixture.anchor(row) * total : old_lane_sum(lanes);
}

int check_bitwise_windows(cpu::PackedTqRows decoded, cpu::PackedTqRows factored) {
    if (!decoded && !factored)
        return 0;
    int cases = 0, geometry = 0;
    for (const bool columns : {false, true})
        for (const int stored : {32, 64, 96, 192, 256, 288, 320, 448, 512, 576, 640, 768, 1024, 2560}) {
            if (!columns && stored % 256)
                continue;
            for (const int gslog : columns ? std::vector<int>{4} : std::vector<int>{4, 6, 10}) {
                const int rows = 1 + (geometry++ * 5) % 17;
                const Fixture fixture(rows, stored, columns, gslog, 173u + unsigned(geometry));
                // Change the absolute packed-base alignment while preserving
                // each descriptor's independent nonzero relative row offset.
                std::vector<std::uint32_t> packed(fixture.words.size() + 4, 0xcafebabeu);
                std::size_t prefix = 1;
                while (reinterpret_cast<std::uintptr_t>(packed.data() + prefix) % 16 == 0)
                    ++prefix;
                std::memcpy(packed.data() + prefix, fixture.words.data(), fixture.words.size() * 4);
                std::vector<int> logical{1,   7,   8,   9,   15,  16,  17,         31,         32,    33,
                                         127, 128, 129, 247, 248, 249, stored - 7, stored - 1, stored};
                std::sort(logical.begin(), logical.end());
                logical.erase(std::unique(logical.begin(), logical.end()), logical.end());
                for (const int width : logical) {
                    if (width <= 0 || width > stored)
                        continue;
                    auto view = fixture.view(width);
                    view.words = packed.data() + prefix;
                    cpu::validate_packed_tq(view);
                    for (const int batch : {1, 3, 7}) {
                        const int input_stride = width + 5, output_stride = rows + 3;
                        std::vector<float> input(std::size_t(batch) * input_stride, 999.f);
                        for (int sample = 0; sample < batch; ++sample)
                            for (int column = 0; column < width; ++column) {
                                const float x = float((column * 37 + sample * 61 + 7) % 131 - 65) / (43 + sample * 3);
                                input[std::size_t(sample) * input_stride + column] =
                                    sample & 1 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)) : x;
                            }
                        for (const bool mode : {false, true}) {
                            const auto kernel = mode ? factored : decoded;
                            if (!kernel)
                                continue;
                            const int begin = rows > 2 ? 1 : 0;
                            std::vector<float> output(std::size_t(batch) * output_stride, -999.f);
                            kernel(view, input.data(), batch, input_stride, output.data(), output_stride, begin, rows);
                            for (int sample = 0; sample < batch; ++sample)
                                for (int row = 0; row < output_stride; ++row) {
                                    const float expected =
                                        row < begin || row >= rows
                                            ? -999.f
                                            : old_decoded_dot(fixture, row,
                                                              input.data() + std::size_t(sample) * input_stride, width,
                                                              mode);
                                    const auto actual = output[std::size_t(sample) * output_stride + row];
                                    if (std::memcmp(&actual, &expected, sizeof(float)))
                                        throw std::runtime_error(
                                            "TQ bitwise old decode order differs: stored=" + std::to_string(stored) +
                                            " columns=" + std::to_string(width) + " rows=" + std::to_string(rows) +
                                            " output=" + std::to_string(row) + " batch=" + std::to_string(batch) +
                                            " factored=" + std::to_string(mode));
                                }
                            ++cases;
                        }
                    }
                }
            }
        }
    return cases;
}

void check(const Fixture& fixture, int columns, cpu::PackedTqRows kernel, bool simd) {
    auto view = fixture.view(columns);
    cpu::validate_packed_tq(view);
    for (const int batch : {1, 3, 7}) {
        const int input_stride = columns + 5, output_stride = fixture.outputs + 3;
        std::vector<float> input(batch * input_stride, 999), output(batch * output_stride, -999);
        for (int sample = 0; sample < batch; ++sample)
            for (int col = 0; col < columns; ++col)
                input[sample * input_stride + col] =
                    float(((col * 37 + sample * 61 + 7) % 131) - 65) / (43 + sample * 3);
        kernel(view, input.data(), batch, input_stride, output.data(), output_stride, 1, fixture.outputs - 1);
        for (int sample = 0; sample < batch; ++sample) {
            for (int row = 0; row < output_stride; ++row) {
                const auto actual = output[sample * output_stride + row];
                if (row < 1 || row >= fixture.outputs - 1) {
                    require(actual == -999, "TQ row kernel overwrote an inactive output");
                    continue;
                }
                double expected = 0, magnitude = 0;
                for (int col = 0; col < columns; ++col) {
                    const auto product = double(fixture.decoded(row, col)) * input[sample * input_stride + col];
                    expected += product;
                    magnitude += std::abs(product);
                }
                if (std::abs(actual - expected) > test::packed_tq::dot_bound(columns, magnitude, simd))
                    throw std::runtime_error(
                        "packed TQ independent FP64 dot bound failed: width=" + std::to_string(columns) +
                        " row=" + std::to_string(row) + " sample=" + std::to_string(sample));
            }
        }
    }
    // Basis inputs expose the exact F16 weight before any reduction error.
    std::vector<int> basis;
    for (int col = 0; col < columns; ++col)
        if (col < 17 || col >= columns - 17 || (col & 255) < 9 || (col & 255) >= 247 || col % 64 == 31)
            basis.push_back(col);
    std::vector<float> input(basis.size() * columns), output(basis.size() * fixture.outputs);
    for (std::size_t row = 0; row < basis.size(); ++row)
        input[row * columns + basis[row]] = 1;
    kernel(view, input.data(), std::int64_t(basis.size()), columns, output.data(), fixture.outputs, 0, fixture.outputs);
    for (std::size_t sample = 0; sample < basis.size(); ++sample)
        for (int row = 0; row < fixture.outputs; ++row)
            require(output[sample * fixture.outputs + row] == fixture.decoded(row, basis[sample]),
                    "packed TQ changed a state/scale/F16 decode boundary");
}

void check_factored(const Fixture& fixture, int columns, cpu::PackedTqRows kernel, bool simd) {
    const auto view = fixture.view(columns);
    cpu::validate_packed_tq(view);
    for (const int batch : {1, 2, 3, 4}) {
        const int input_stride = columns + 5, output_stride = fixture.outputs + 3;
        std::vector<float> input(batch * input_stride, 999), output(batch * output_stride, -999);
        for (int sample = 0; sample < batch; ++sample)
            for (int col = 0; col < columns; ++col)
                input[sample * input_stride + col] = ggml_fp16_to_fp32(
                    ggml_fp32_to_fp16(float(((col * 37 + sample * 61 + 7) % 131) - 65) / (43 + sample * 3)));
        kernel(view, input.data(), batch, input_stride, output.data(), output_stride, 1, fixture.outputs - 1);
        for (int sample = 0; sample < batch; ++sample)
            for (int row = 0; row < output_stride; ++row) {
                const auto actual = output[sample * output_stride + row];
                if (row < 1 || row >= fixture.outputs - 1) {
                    require(actual == -999, "factored TQ overwrote an inactive output");
                    continue;
                }
                double expected = 0, magnitude = 0;
                // Independent bit decoding and FP64 products. Column scaling has
                // a required F32 rounding; group scaling follows each partial dot.
                for (int first = 0; first < columns; first += 16) {
                    double partial = 0, partial_magnitude = 0;
                    for (int col = first; col < std::min(columns, first + 16); ++col) {
                        const auto gaussian = fixture.gaussian(row, col);
                        const auto weight =
                            fixture.columns ? float(double(gaussian) * fixture.relative(row, col)) : gaussian;
                        const double product = double(weight) * input[sample * input_stride + col];
                        partial += product;
                        partial_magnitude += std::abs(product);
                    }
                    const double scale = fixture.columns ? 1. : fixture.relative(row, first);
                    expected += partial * scale;
                    magnitude += partial_magnitude * scale;
                }
                expected *= fixture.anchor(row);
                magnitude *= fixture.anchor(row);
                if (!std::isfinite(actual) ||
                    std::abs(actual - expected) > test::packed_tq::factored_dot_bound(columns, magnitude, simd))
                    throw std::runtime_error(
                        "factored TQ independent FP64 dot bound failed: width=" + std::to_string(columns) +
                        " row=" + std::to_string(row) + " sample=" + std::to_string(sample));
            }
    }
    std::vector<int> basis;
    for (const int column : {0, 1, 7, 15, 16, 31, 63, 64, 127, 128, 255, 256, 511, 512, columns - 3, columns - 1})
        if (column >= 0 && column < columns && std::find(basis.begin(), basis.end(), column) == basis.end())
            basis.push_back(column);
    std::vector<float> input(basis.size() * columns), output(basis.size() * fixture.outputs);
    for (std::size_t row = 0; row < basis.size(); ++row)
        input[row * columns + basis[row]] = 1;
    kernel(view, input.data(), std::int64_t(basis.size()), columns, output.data(), fixture.outputs, 0, fixture.outputs);
    int distinct = 0;
    for (std::size_t sample = 0; sample < basis.size(); ++sample)
        for (int row = 0; row < fixture.outputs; ++row) {
            const auto expected = fixture.factored_basis(row, basis[sample]);
            require(output[sample * fixture.outputs + row] == expected,
                    "factored TQ changed its Gaussian/scale boundary or rounded a decoded weight to F16");
            distinct += expected != fixture.decoded(row, basis[sample]);
        }
    require(distinct > 0, "factored TQ fixture did not distinguish the decoded-F16 contract");
}
} // namespace

int main() {
    try {
        const auto simd = cpu::packed_tq_rows_kernel();
        require(bool(simd) == cpu::has_avx2_f16c(), "TQ ISA capability differs from selected arithmetic");
        require(simd == cpu::packed_tq_rows_kernel(cpu::PackedTqMath::decoded_f16),
                "TQ default arithmetic no longer preserves decoded-F16 weights");
        const auto factored = cpu::packed_tq_rows_kernel(cpu::PackedTqMath::factored_f16);
        require(bool(factored) == cpu::has_avx2_f16c_fma(), "factored TQ ignored FMA capability");
        require(!cpu::packed_tq_rows_kernel(static_cast<cpu::PackedTqMath>(-1)), "invalid TQ math mode was accepted");
        std::cout << "packed TQ bitwise independent decode, unaligned windows and logical tails cases="
                  << check_bitwise_windows(simd, factored) << " PASS\n";
        int cases = 0;
        for (const bool columns : {false, true})
            for (const int width : {32, 64, 96, 192, 256, 288, 320, 448, 512, 768}) {
                if (!columns && width % 256)
                    continue;
                for (const int gslog : columns ? std::vector<int>{4} : std::vector<int>{4, 6, 10}) {
                    const Fixture fixture(11, width, columns, gslog);
                    for (const int logical : {width, width - 3}) {
                        check(fixture, logical, cpu::detail::packed_tq_scalar_rows, false);
                        if (simd)
                            check(fixture, logical, simd, true);
                        ++cases;
                    }
                    auto bad = fixture.view();
                    --bad.word_count;
                    bool rejected = false;
                    try {
                        cpu::validate_packed_tq(bad);
                    } catch (const std::invalid_argument&) {
                        rejected = true;
                    }
                    require(rejected, "TQ row validation accepted truncated packed storage");
                    bad = fixture.view();
                    bad.scale_bytes = 0;
                    rejected = false;
                    try {
                        cpu::validate_packed_tq(bad);
                    } catch (const std::invalid_argument&) {
                        rejected = true;
                    }
                    require(rejected, "TQ row validation accepted truncated scales");
                }
            }
        std::cout << "packed TQ CPU exact decode + FP64 dot bounds cases=" << cases << " SIMD=" << bool(simd)
                  << " PASS\n";
        int factored_cases = 0;
        for (const bool columns : {false, true})
            for (const int width : {32, 64, 96, 192, 256, 288, 320, 448, 512, 576, 640, 768, 2560}) {
                if (!columns && width % 256)
                    continue;
                for (const int gslog : columns ? std::vector<int>{4} : std::vector<int>{4, 6, 10}) {
                    const Fixture fixture(11, width, columns, gslog);
                    auto logical = std::vector<int>{width, width - 3};
                    if (!columns && width == 768)
                        logical.push_back(640);
                    for (const int count : logical) {
                        check_factored(fixture, count, cpu::detail::packed_tq_factored_scalar_rows, false);
                        if (factored)
                            check_factored(fixture, count, factored, true);
                        ++factored_cases;
                    }
                }
            }
        std::cout << "packed TQ CPU factored Gaussian/scale boundaries + FP64 dot bounds M1..4 cases=" << factored_cases
                  << " SIMD=" << bool(factored) << " PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
