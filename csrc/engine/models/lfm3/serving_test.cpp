#include "serving.h"
#include "decision.h"
#include "engine/engine.h"

#include <cstdlib>
#include <iostream>

int main(int argc, char** argv) {
    const auto* checkpoint = argc > 1 ? argv[1] : std::getenv("TYLOINFER_TEST_D1_MODEL");
    if (!checkpoint || !*checkpoint) return 77;
    try {
        auto engine = tyloi::models::lfm3::d1::load_decision_engine(std::filesystem::u8path(checkpoint), 0, true, 0);
        const nlohmann::ordered_json body = {{"model", "fixture"}, {"state", "A payment was submitted twice."},
            {"questions", {{"duplicate", {{"type", "noul"}, {"instructions", "Was this payment duplicated?"}}},
                {"priority", {{"type", "score"}, {"instructions", "Set a priority."},
                    {"criteria", {"routine", "important", "urgent"}}}},
                {"handling", {{"type", "choice"}, {"instructions", "Which team should handle this?"},
                    {"criteria", {{"shipping", "Delivery issues"}, {"billing", "Payments and refunds"}}}}}}}};
        auto decision = tyloi::protocol::parse_d1_decision_request(body);
        if (decision.questions.front().id != "duplicate" ||
                decision.questions.back().options != std::vector<std::string>{"shipping", "billing"})
            throw std::runtime_error("D1 request order changed");
        const auto invalid = [&](const char* field, nlohmann::ordered_json value) {
            auto request = body;
            request[field] = std::move(value);
            try { (void)tyloi::protocol::parse_d1_decision_request(request); }
            catch (const tyloi::protocol::ApiError& error) {
                if (error.status == 400 && error.param == field) return;
                throw;
            }
            throw std::runtime_error("D1 accepted an invalid field");
        };
        invalid("state", nullptr);
        invalid("chat_template_kwargs", {{"enable_thinking", true}});
        tyloi::engine::EngineRequest work;
        work.id = "d1-native-serving-test";
        work.decision = std::move(decision.input);
        auto output = engine->submit(std::move(work));
        const auto reads = tyloi::protocol::collect_decisions(*output);
        engine->shutdown();
        const auto response = tyloi::protocol::decision_result_json(decision, reads, "fixture");
        if (response["answers"].size() != 3 ||
                response["answers"]["priority"]["type"] != "score" ||
                response["answers"]["handling"]["type"] != "choice" ||
                response["answers"]["duplicate"]["type"] != "noul")
            throw std::runtime_error("incorrect d1 decisions");
        std::cout << "D1 native decision scheduling passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
