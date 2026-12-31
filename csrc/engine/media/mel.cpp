#include "prepare.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>

namespace tyloi::media {
namespace {
constexpr int length = 400, hop = 160, channels = 80, bins = length / 2 + 1;
using Complex = std::complex<double>;
constexpr double tau = 2 * std::numbers::pi;

struct MelFilters {
    std::array<double, length> window;
    std::array<Complex, length> roots;
    double filters[channels][bins]{};
    MelFilters() {
        for (int i = 0; i < length; ++i) {
            roots[i] = std::polar(1., -tau * i / length);
            window[i] = .5 - .5 * roots[i].real();
        }
        // Slaney's scale is linear below 1 kHz and logarithmic above it.
        double hz[channels + 2];
        const double step = std::log(6.4) / 27;
        for (int i = 0; i < channels + 2; ++i) {
            const double m = i * (15 + std::log(8.) / step) / (channels + 1);
            hz[i] = m < 15 ? m * 200 / 3 : 1000 * std::exp((m - 15) * step);
        }
        for (int m = 0; m < channels; ++m)
            for (int k = 0; k < bins; ++k) {
                const double f = double(k) * 16000 / length;
                const double lo = (f - hz[m]) / (hz[m + 1] - hz[m]);
                const double hi = (hz[m + 2] - f) / (hz[m + 2] - hz[m + 1]);
                filters[m][k] = std::max(0., std::min(lo, hi)) * 2 / (hz[m + 2] - hz[m]);
            }
    }

    // A 400-point transform keeps the 40 Hz bin spacing of the model.
    template <int N> void fft(const double* src, Complex* dst) const {
        if constexpr (N == 1) {
            *dst = *src;
        } else {
            constexpr int radix = N % 2 ? 5 : 2, block = N / radix, stride = length / N;
            for (int j = 0; j < radix; ++j)
                fft<block>(src + j * stride, dst + j * block);
            for (int k = 0; k < block; ++k) {
                Complex parts[radix];
                for (int j = 0; j < radix; ++j)
                    parts[j] = dst[j * block + k];
                for (int i = k; i < N; i += block) {
                    Complex sum = parts[0];
                    for (int j = 1; j < radix; ++j)
                        sum += parts[j] * roots[(i * j * stride) % length];
                    dst[i] = sum;
                }
            }
        }
    }
};
} // namespace

std::vector<float> mel(std::span<const float> samples, bool fixed_floor) {
    static const MelFilters bank;
    if (samples.size() < length || samples.size() > 16000 * 600)
        throw std::runtime_error("Invalid Mel input length");
    const int n = int(samples.size()), frames = n / hop;
    std::vector<float> result(channels * frames);
    for (int f = 0; f < frames; ++f) {
        double frame[length];
        for (int i = 0; i < length; ++i) {
            int index = std::abs(f * hop + i - length / 2);
            if (index >= n)
                index = 2 * n - index - 2;
            frame[i] = samples[index] * bank.window[i];
        }
        Complex spectrum[length];
        bank.fft<length>(frame, spectrum);
        double power[bins];
        for (int k = 0; k < bins; ++k)
            power[k] = std::norm(spectrum[k]);
        for (int m = 0; m < channels; ++m) {
            double sum = 0;
            for (int k = 0; k < bins; ++k)
                sum += bank.filters[m][k] * power[k];
            result[m * frames + f] = float(std::log10(std::max(1e-10, sum)));
        }
    }
    const float floor = fixed_floor ? -10.f : *std::max_element(result.begin(), result.end()) - 8;
    for (auto& v : result)
        v = (std::max(floor, v) + 4) / 4;
    return result;
}
} // namespace tyloi::media
