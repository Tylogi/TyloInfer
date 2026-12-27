#include "engine/models/lfm3/serving.h"
#include "transport/protocol/decision.h"
#include "transport/protocol/protocol.h"
#include "engine/engine.h"
#include "engine/io/path.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
    const auto* checkpoint = argc > 1 ? argv[1] : std::getenv("TYLOINFER_TEST_D1_MODEL");
    if (!checkpoint || !*checkpoint)
        return 77;
    try {
        auto engine = tyloi::models::lfm3::d1::load_decision_engine(tyloi::path_from_utf8(checkpoint), 0, true, 0);
        const auto info = engine->info();
        if (!info.decisions || info.model_type != "lfm3_d1")
            throw std::runtime_error("D1 engine did not publish decision capabilities");
        const auto& inputs = info.decision_capabilities;
        if (info.multimodal || info.capabilities.image_input || info.capabilities.video_input)
            throw std::runtime_error("D1 advertised media generation");
        if (inputs.image_input && (inputs.media_processor != "d1" || !inputs.video_input || !inputs.interleaved_vision))
            throw std::runtime_error("D1 vision capabilities are incomplete");
        const nlohmann::ordered_json body = {
            {"model", "fixture"},
            {"state", "A payment was submitted twice."},
            {"questions",
             {{"duplicate", {{"type", "noul"}, {"instructions", "Was this payment duplicated?"}}},
              {"priority",
               {{"type", "score"},
                {"instructions", "Set a priority."},
                {"criteria", {"routine", "important", "urgent"}}}},
              {"handling",
               {{"type", "choice"},
                {"instructions", "Which team should handle this?"},
                {"criteria", {{"shipping", "Delivery issues"}, {"billing", "Payments and refunds"}}}}}}}};
        auto decision = tyloi::protocol::parse_d1_decision_request(body.dump());
        if (decision.questions.front().id != "duplicate" ||
            decision.questions.back().options != std::vector<std::string>{"shipping", "billing"})
            throw std::runtime_error("D1 request order changed");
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
        tyloi::engine::EngineRequest work;
        work.id = "d1-native-serving-test";
        work.decision = std::move(decision.input);
        auto output = engine->submit(std::move(work));
        const auto reads = tyloi::protocol::collect_decisions(*output);
        if (inputs.image_input) {
            tyloi::engine::EngineRequest visual;
            visual.id = "d1-image-video";
            auto multi = body;
            for (int i = 0; i < 16; ++i)
                multi["questions"][std::to_string(i)] = body["questions"]["duplicate"];
            visual.decision = tyloi::protocol::parse_d1_decision_request(multi.dump()).input;
            visual.input.prompt = "<|vision_start|><|image|><|vision_end|>"
                                  "<0.25 seconds><|vision_start|><|video|><|vision_end|>"
                                  "<1.25 seconds><|vision_start|><|video|><|vision_end|>";
            auto& media = visual.input.media.emplace();
            media.processor = MfqMultimodalProcessor::grid_vision;
            media.processor_name = "grid_vision";
            media.vision_grid = {1, 2, 2, 2, 2, 2};
            media.vision_grid_shape = {2, 3};
            media.vision_types = {1, 2};
            media.image_grid = {1, 2, 2};
            media.video_grid = {2, 2, 2};
            media.image_grid_shape = media.video_grid_shape = {1, 3};
            media.pixel_shape = {12, 1536};
            media.pixel_values.resize(12 * 1536, 0.5f);
            auto result = engine->submit(std::move(visual));
            if (tyloi::protocol::collect_decisions(*result).size() != multi["questions"].size())
                throw std::runtime_error("D1 media request lost a decision");
        }
        engine->shutdown();
        const auto response =
            nlohmann::ordered_json::parse(tyloi::protocol::decision_result_json(decision, reads, "fixture"));
        if (response["answers"].size() != 3 || response["answers"]["priority"]["type"] != "score" ||
            response["answers"]["handling"]["type"] != "choice" || response["answers"]["duplicate"]["type"] != "noul")
            throw std::runtime_error("incorrect d1 decisions");
        std::cout << "D1 native decision scheduling passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
