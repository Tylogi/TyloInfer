#include "tests/support/check.h"
#include "numerical_check.h"

#include <array>
#include <limits>
#include <string>

using test_check::require;

template <class Function> void expect_failure(Function function, const std::string& message) {
    try {
        function();
    } catch (const std::runtime_error& error) {
        require(std::string(error.what()).find(message) != std::string::npos);
        return;
    }
    require(false && "expected validation failure");
}

void check_numerical_values() {
    using tyloi::bench::max_absolute_difference;
    const std::array<float, 3> reference{1.0f, -2.0f, 0.0f};
    const std::array<float, 3> candidate{1.25f, -2.5f, 0.0f};
    require(max_absolute_difference(reference.data(), reference.data(), reference.size()) == 0.0f);
    require(max_absolute_difference(reference.data(), candidate.data(), reference.size()) == 0.5f);
    for (float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
        for (std::size_t index = 0; index < candidate.size(); ++index) {
            auto invalid = candidate;
            invalid[index] = value;
            expect_failure([&] { max_absolute_difference(reference.data(), invalid.data(), reference.size()); },
                           "non-finite");
            expect_failure([&] { max_absolute_difference(invalid.data(), reference.data(), reference.size()); },
                           "non-finite");
        }
    }
    const float positive = std::numeric_limits<float>::max(), negative = -positive;
    expect_failure([&] { max_absolute_difference(&positive, &negative, 1); }, "non-finite");
}

int main() { check_numerical_values(); }
