#include "tests/support/check.h"
#include "transport/protocol/decision.h"
#include "transport/protocol/protocol.h"

#include <string>

using test_check::require;

int main() {
    using namespace tyloi::protocol;
    const auto request = [](const std::string& state) {
        return R"({"state":")" + state + R"(","questions":{"check":{"type":"noul","instructions":"Is it valid?"}}})";
    };
    const std::string state(2 * 1024 * 1024, 'x');
    const auto body = request(state);
    const auto parsed = parse_decision_request(body);
    require(parsed.input.reads.size() == 1);
    require(parsed.input.reads.front().state == state);
    const auto ordered = parse_d1_decision_request(body);
    require(ordered.input.reads.front().state == parsed.input.reads.front().state);

    const auto oversized = request(std::string(decision_payload_bytes + 1, 'x'));
    bool rejected = false;
    try {
        parse_decision_request(oversized);
    } catch (const ApiError&) {
        rejected = true;
    }
    require(rejected);
}
