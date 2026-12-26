#include "components/protocol/decision.h"

#include <cassert>
#include <string>

int main() {
    using namespace tyloi::protocol;
    const auto body = json{{"state", std::string(2 * 1024 * 1024, 'x')},
                           {"questions", {{"check", {{"type", "noul"}, {"instructions", "Is it valid?"}}}}}};
    const auto parsed = parse_decision_request(body);
    assert(parsed.input.reads.size() == 1);
    assert(parsed.input.reads.front().state == body.at("state").get<std::string>());
    const auto ordered = parse_d1_decision_request(nlohmann::ordered_json::parse(body.dump()));
    assert(ordered.input.reads.front().state == parsed.input.reads.front().state);

    auto oversized = body;
    oversized["state"] = std::string(decision_payload_bytes + 1, 'x');
    bool rejected = false;
    try {
        parse_decision_request(oversized);
    } catch (const ApiError&) {
        rejected = true;
    }
    assert(rejected);
}
