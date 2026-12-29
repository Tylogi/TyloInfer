#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>
#include <vector>
#include "tests/support/d1_request.h"
#include "tests/support/check.h"
#include "transport/protocol/decision.h"
#include "transport/protocol/protocol.h"

#include <string>

using test_check::require;

static void check_d1_request() {
    const auto body = nlohmann::ordered_json::parse(d1_request);
    const auto decision = tyloi::protocol::parse_d1_decision_request(body.dump());
    require(decision.questions.size() == 3);
    if (decision.questions.front().id != "duplicate" ||
        decision.questions.back().options != std::vector<std::string>{"shipping", "billing"})
        throw std::runtime_error("D1 request order changed");
    std::vector<tyloi::engine::DecisionReadResult> reads(3);
    reads[0].probabilities = {0.75, 0.25};
    reads[1].probabilities = {0.25, 0.25, 0.5};
    reads[2].probabilities = {0.125, 0.875};
    const auto response =
        nlohmann::ordered_json::parse(tyloi::protocol::decision_result_json(decision, reads, "fixture"));
    const auto& answers = response.at("answers");
    require(answers.size() == 3);
    require(answers.at("duplicate").at("type") == "noul" && answers.at("duplicate").at("noul") == 0.75);
    require(answers.at("priority").at("type") == "score" && answers.at("priority").at("score") == 1.25);
    require(answers.at("handling").at("type") == "choice" && answers.at("handling").at("choice") == "billing");

    const auto invalid = [&](const char* field, nlohmann::ordered_json value) {
        auto request = body;
        request[field] = std::move(value);
        try {
            (void)tyloi::protocol::parse_d1_decision_request(request.dump());
        } catch (const tyloi::protocol::ApiError& error) {
            if (error.status == 400 && error.param == field)
                return;
            throw;
        }
        throw std::runtime_error("D1 accepted an invalid field");
    };
    invalid("state", nullptr);
    invalid("chat_template_kwargs", {{"enable_thinking", true}});
}

int main() {
    check_d1_request();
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
