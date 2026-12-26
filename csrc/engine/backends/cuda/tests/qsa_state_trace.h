#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <ostream>
namespace qsa_state_trace {
using Clock = std::chrono::steady_clock;
inline thread_local bool enabled = false;
inline thread_local std::array<double, 48> us{};
inline thread_local std::array<uint64_t, 48> calls{}, bytes{};
struct Scope {
    int id;
    bool active;
    Clock::time_point start;
    explicit Scope(int i) : id(i), active(enabled) {
        if (active)
            start = Clock::now();
    }
    ~Scope() {
        if (active) {
            us[id] += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            ++calls[id];
        }
    }
};
inline void count(int id, size_t n) {
    if (enabled) {
        ++calls[id];
        bytes[id] += n;
    }
}
inline void reset() {
    us = {};
    calls = {};
    bytes = {};
}
inline void dump(std::ostream& o, int sample, int position) {
    o << "{\"sample\":" << sample << ",\"position\":" << position << ",\"stages\":[";
    bool comma = false;
    for (int i = 0; i < 48; ++i)
        if (calls[i]) {
            if (comma)
                o << ",";
            comma = true;
            o << "[" << i << "," << us[i] << "," << calls[i] << "," << bytes[i] << "]";
        }
    o << "]}\n";
}
} // namespace qsa_state_trace
