#pragma once

#include <exception>
#include <source_location>

void require(bool ok, std::source_location location = std::source_location::current());

template <class F> void rejects(F&& fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected);
}
