#pragma once

#include "engine/models/common/mtp.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <map>
#include <span>
#include <vector>

namespace tyloi::engine::mtp {
class TreeLookup {
  public:
    void append(std::span<const std::int64_t> tokens) {
        for (auto token : tokens) {
            tokens_.push_back(static_cast<std::int32_t>(token));
            if (tokens_.size() >= 3)
                endings_[suffix()].push_back(tokens_.size());
        }
    }

    models::MtpTreeInput propose(int depth, int rows) const {
        models::MtpTreeInput result{depth, rows, {}, {}};
        if (tokens_.size() < 4)
            return result;
        const auto& ends = endings_.at(suffix());
        std::size_t best = 2, end = 0;
        const auto limit = std::min<std::size_t>(tokens_.size() - 1, 64);
        for (auto it = std::next(ends.rbegin()); it != ends.rend(); ++it) {
            const auto candidate = *it;
            std::size_t length = 3;
            while (length < std::min(limit, candidate) &&
                   tokens_[candidate - length - 1] == tokens_[tokens_.size() - length - 1])
                ++length;
            if (length > best) {
                best = length;
                end = candidate;
            }
            if (best == limit)
                break;
        }
        if (!end)
            return result;
        const auto count = std::min<std::size_t>(depth, tokens_.size() - end);
        result.lookup.assign(tokens_.begin() + end, tokens_.begin() + end + count);
        // Splash LookupAcceptance's greedy prior, through DFlash2's seven positions.
        static constexpr std::array<float, 4> rates[6][4] = {{{0.966F, 0.214F, 0.125F, 0.648F},
                                                              {0.973F, 0.307F, 0.232F, 0.709F},
                                                              {0.980F, 0.516F, 0.559F, 0.787F},
                                                              {0.979F, 0.652F, 0.732F, 0.830F}},
                                                             {{0.975F, 0.249F, 0.153F, 0.749F},
                                                              {0.980F, 0.349F, 0.276F, 0.798F},
                                                              {0.985F, 0.564F, 0.614F, 0.857F},
                                                              {0.984F, 0.694F, 0.775F, 0.888F}},
                                                             {{0.981F, 0.307F, 0.163F, 0.812F},
                                                              {0.985F, 0.419F, 0.292F, 0.851F},
                                                              {0.989F, 0.634F, 0.633F, 0.897F},
                                                              {0.988F, 0.753F, 0.789F, 0.920F}},
                                                             {{0.987F, 0.327F, 0.220F, 0.867F},
                                                              {0.990F, 0.441F, 0.374F, 0.896F},
                                                              {0.992F, 0.655F, 0.714F, 0.929F},
                                                              {0.992F, 0.770F, 0.844F, 0.946F}},
                                                             {{0.995F, 0.648F, 0.439F, 0.935F},
                                                              {0.996F, 0.750F, 0.624F, 0.950F},
                                                              {0.997F, 0.878F, 0.874F, 0.967F},
                                                              {0.997F, 0.927F, 0.937F, 0.975F}},
                                                             {{0.999F, 0.955F, 0.859F, 0.993F},
                                                              {1.000F, 0.972F, 0.928F, 0.995F},
                                                              {1.000F, 0.988F, 0.982F, 0.997F},
                                                              {1.000F, 0.993F, 0.992F, 0.997F}}};
        const auto length_bucket = std::bit_width(best) - 2;
        for (std::size_t row = 0; row < count; ++row)
            result.lookup_rates.push_back(rates[length_bucket][std::bit_width(row)]);
        return result;
    }

  private:
    std::array<std::int32_t, 3> suffix() const {
        const auto end = tokens_.size();
        return {tokens_[end - 3], tokens_[end - 2], tokens_[end - 1]};
    }
    std::vector<std::int32_t> tokens_;
    std::map<std::array<std::int32_t, 3>, std::vector<std::size_t>> endings_;
};

} // namespace tyloi::engine::mtp
