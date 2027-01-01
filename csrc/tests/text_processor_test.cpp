#include "engine/models/source/model.h"
#include "engine/text/processor.h"
#include "engine/generation/policy.h"
#include "engine/models/metadata.h"
#include "engine/models/prompt.h"
#include "engine/models/source/decision.h"
#include "engine/models/source/tokenizer_inspect.h"
#include "engine/tensor/encoding/ggml/include/gguf.h"
#include "engine/text/tokenizer/tokenizer.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

struct TokenizerFixture {
    std::filesystem::path path =
        std::filesystem::current_path() /
        ("mfq-text-prefix-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    int vocabulary = 0;

    explicit TokenizerFixture(const char* chat_template = nullptr) {
        std::vector<std::string> names{"<unk>", "<s>", "</s>"};
        std::vector<std::int32_t> types{tyloi::text::TokenType::unknown, tyloi::text::TokenType::control,
                                        tyloi::text::TokenType::control};
        for (int value = 0; value < 256; ++value) {
            char name[7];
            std::snprintf(name, sizeof(name), "<0x%02X>", value);
            names.emplace_back(name);
            types.push_back(tyloi::text::TokenType::byte);
        }
        for (const auto* name : {"<｜deepseek_image｜>", "<think>", "</think>"}) {
            names.emplace_back(name);
            types.push_back(tyloi::text::TokenType::control);
        }
        vocabulary = static_cast<int>(names.size());
        std::vector<const char*> tokens;
        for (const auto& name : names)
            tokens.push_back(name.c_str());
        std::vector<float> scores(names.size());
        auto* metadata = gguf_init_empty();
        require(metadata != nullptr, "cannot create tokenizer fixture");
        gguf_set_val_str(metadata, "general.architecture", "mfq-test");
        gguf_set_val_str(metadata, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(metadata, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
        gguf_set_arr_data(metadata, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        gguf_set_arr_data(metadata, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
        gguf_set_val_u32(metadata, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(metadata, "tokenizer.ggml.eos_token_id", 2);
        gguf_set_val_bool(metadata, "tokenizer.ggml.add_space_prefix", false);
        gguf_set_val_str(
            metadata, "tokenizer.chat_template",
            chat_template
                ? chat_template
                : "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}"
                  "{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}");
        const bool written = gguf_write_to_file(metadata, path.string().c_str(), true);
        gguf_free(metadata);
        require(written, "cannot write tokenizer fixture");
    }
    ~TokenizerFixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

class EmbeddedTokenizerFixture final : public tyloi::ModelSource {
  public:
    std::unordered_map<std::string, std::string> blobs{
        {"__mfq_asset__/model_config.json", R"({"model_type":"qwen3_8","text_config":{"vocab_size":8}})"},
        {"__mfq_asset__/hf/tokenizer.json",
         R"({"model":{"type":"BPE","vocab":{"h":0,"i":1,"hi":2,"\u010a":5},"merges":[["h","i"]]},"added_tokens":[{"id":3,"content":"<eos>","special":true},{"id":4,"content":"<end>","special":true}]})"},
        {"__mfq_asset__/hf/tokenizer_config.json",
         R"({"bos_token":"<end>","eos_token":"<eos>","pad_token":"<end>","add_bos_token":false})"},
        {"__mfq_asset__/hf/generation_config.json", R"({"eos_token_id":[3,4]})"},
        {"__mfq_asset__/hf/chat_template.jinja", "{{ messages[0]['content'] }}"},
    };

    const std::vector<std::filesystem::path>& source_paths() const noexcept override { return paths_; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override { return metadata_; }
    const std::vector<tyloi::weights::TensorMetadata>& tensors() const noexcept override { return tensors_; }
    const tyloi::weights::TensorMetadata* find_tensor(std::string_view) const noexcept override { return nullptr; }
    void read_range_into(std::string_view, std::uint64_t, std::byte*, std::size_t) const override {
        throw std::out_of_range("fixture has no tensors");
    }
    const std::vector<std::string>& assets() const noexcept override { return names_; }
    bool has_asset(std::string_view name) const noexcept override {
        return std::any_of(blobs.begin(), blobs.end(), [&](const auto& entry) { return entry.first == name; });
    }
    std::vector<std::byte> read_asset(std::string_view name) const override {
        const auto& value = blobs.at(std::string(name));
        const auto* begin = reinterpret_cast<const std::byte*>(value.data());
        return {begin, begin + value.size()};
    }
    std::string_view architecture() const noexcept override { return "qwen3_8"; }
    std::optional<tyloi::ModelGraph> model_graph() const override { return std::nullopt; }

  private:
    const std::vector<std::filesystem::path> paths_;
    const std::unordered_map<std::string, std::string> metadata_;
    const std::vector<tyloi::weights::TensorMetadata> tensors_;
    const std::vector<std::string> names_;
};

void test_embedded_hf_tokenizer() {
    using namespace tyloi::engine;
    EmbeddedTokenizerFixture source;
    const auto processor = tyloi::text::TextProcessor::load(source, "", 8);
    require(tyloi::models::inspect_tokenizer(source).thinking &&
                processor->chat_template_capabilities().default_thinking_level == "on",
            "model inspection and generation must use the same profile even without Jinja thinking tags");
    const auto& tokenizer = processor->tokenizer();
    require(tokenizer.vocab_size() == 8 && tokenizer.eos_token() == 3 && !tokenizer.add_bos(),
            "embedded generation settings changed");
    require(tokenizer.is_eog(3) && tokenizer.is_eog(4), "an embedded stopping ID was lost");
    require(tokenizer.tokenize("hi", true) == std::vector<std::int64_t>{2}, "embedded BPE merge was lost");
    require(tokenizer.chat_template() == "{{ messages[0]['content'] }}", "embedded chat template was lost");

    for (const char* family : {"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"}) {
        source.blobs["__mfq_asset__/model_config.json"] =
            nlohmann::json{{"model_type", family}, {"text_config", {{"vocab_size", 8}}}}.dump();
        const auto compatible = tyloi::text::TextProcessor::load(source, "", 8);
        require(compatible->tokenizer().tokenize("hi", true) == std::vector<std::int64_t>{2},
                "Qwen tokenizer compatibility lost the embedded BPE merge");
    }

    source.blobs["__mfq_asset__/hf/generation_config.json"] = R"({"eos_token_id":[8]})";
    bool rejected = false;
    try {
        (void)tyloi::text::TextProcessor::load(source, "", 8);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "out-of-vocabulary embedded EOS was accepted");
}

void test_decision_temperature() {
    EmbeddedTokenizerFixture source;
    nlohmann::json config{{"format_version", 1},
                          {"format_id", "d3-code-readout-v1"},
                          {"prompt_layout", "header-v1"},
                          {"temperature", 1.3},
                          {"temperature_by_questions", {{"max_questions", {1, 4}}, {"temperature", {1.05, 1.1, 1.2}}}}};
    for (int i = 0; i < 255; ++i) {
        config["codes"].push_back("code" + std::to_string(i));
        config["token_ids"].push_back(i);
    }
    auto& asset = source.blobs[tyloi::models::decision_config_asset];
    asset = config.dump();
    const auto model = tyloi::models::decision_spec(source);
    require(model && model->question_header && model->temperature_for("choice", 1) == 1.05 &&
                model->temperature_for("noul", 4) == 1.1 && model->temperature_for("score", 5) == 1.2,
            "decision calibration ignored the request's question count");
    config["validated_length"] = 32768;
    config["max_length"] = nullptr;
    asset = config.dump();
    require(!tyloi::models::decision_spec(source)->max_tokens, "validated length became a hard input limit");
    config["max_length"] = 262144;
    asset = config.dump();
    require(tyloi::models::decision_spec(source)->max_tokens == 262144,
            "explicit decision input limit was not preserved");
    config["temperature_by_questions"]["max_questions"] = {4, 1};
    asset = config.dump();
    bool rejected = false;
    try {
        (void)tyloi::models::decision_spec(source);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "decision calibration accepted unsorted question limits");
}

} // namespace

int main() try {
    test_embedded_hf_tokenizer();
    test_decision_temperature();
    using namespace tyloi::engine;
    TokenizerFixture thinking("{% if enable_thinking %}on{% else %}off{% endif %}:{{ reasoning_effort|default('-') }}");
    const auto render = [&](std::string_view family, std::string effort = {}, bool audio = false) {
        tyloi::text::TextProcessor processor(thinking.path.string(), thinking.vocabulary,
                                             tyloi::models::thinking_capabilities(family));
        InferenceInput request;
        request.sampling.max_tokens = 1;
        if (audio)
            request.media.emplace().audio_features.push_back(1);
        auto& inputs = request.chat_input.emplace().template_inputs;
        inputs.messages.emplace_back("user", "question");
        inputs.reasoning_effort = std::move(effort);
        std::string prompt;
        const auto work = processor.prepare(std::move(request), 1024, &prompt);
        require(work.sampling.enable_thinking == prompt.starts_with("on:"), "Jinja and sampling disagree");
        return prompt;
    };
    require(render("generic_qwen") == "off:-" && render("lfm3", "none") == "off:-", "unregistered thinking");
    require(render("qwen3_5") == "on:-" && render("qwen3_5", "low") == "on:-", "switch default or alias");
    require(render("gemma4") == "off:-" && render("gemma4", "high") == "on:-", "Gemma switch default");
    require(render("deepseek_v4", "none") == "off:-", "DeepSeek ignored none");
    require(render("minicpmo45", "on", true) == "off:-", "audio must disable thinking");
    require(render("hy_v4_flash") == "on:high" && render("hy_v4_flash", "none") == "off:no_think", "HY4 effort");
    require(render("qwen4") == "on:high" && render("qwen4_moe", "none") == "off:off", "Qwen4 effort");
    require(render("qwen4_exp") == "on:xhigh" && render("qwen4_exp", "medium") == "on:medium", "Qwen4 Exp effort");
    require(render("qwen4", "on") == "on:high" && render("qwen4_exp", "on") == "on:xhigh",
            "on must resolve to the model's default enabled level");
    require(render("inkling2_loop", "max") == "on:max" && render("inkling2_loop", "none") == "off:none",
            "Inkling effort");
    for (std::string_view family : {"generic_qwen", "qwen4_exp"}) {
        bool rejected = false;
        try {
            (void)render(family, "high");
        } catch (const InferenceInputError& error) {
            const auto expected = family == "generic_qwen" ? "none" : "none, low, medium, xhigh";
            rejected = error.field == "reasoning_effort" &&
                       std::string_view(error.what()).find(expected) != std::string_view::npos;
        }
        require(rejected, "unsupported reasoning effort must report the allowed values");
    }
    require(TemplateInputs{}.reasoning_format == ReasoningFormat::None &&
                ChatInput{}.template_inputs.reasoning_format == ReasoningFormat::Auto,
            "standalone and request reasoning defaults changed");
    TokenizerFixture schema_fixture("{% for message in messages %}{{ message['content'] }}{% endfor %}");
    tyloi::text::TextProcessor schema_processor(schema_fixture.path.string(), schema_fixture.vocabulary);
    for (bool preformatted : {true, false}) {
        InferenceInput input;
        input.sampling.max_tokens = 1;
        auto& chat = input.chat_input.emplace();
        if (preformatted)
            chat.preformatted_prompt = "hello";
        else
            chat.template_inputs.messages.emplace_back("user", "hello");
        chat.template_inputs.json_schema = R"({"type":"string","minLength":1,"maxLength":2001})";
        bool rejected = false;
        try {
            (void)schema_processor.prepare(input, 1024);
        } catch (const InferenceInputError& error) {
            rejected = error.code == InferenceInputErrorCode::Invalid && error.field == "json_schema";
        }
        require(rejected, "oversized grammar was not rejected as invalid input");
        chat.template_inputs.json_schema = R"({"type":"string","minLength":1,"maxLength":2000})";
        require(schema_processor.prepare(input, 1024).token_constraint != nullptr,
                "grammar at the repetition limit did not produce a constraint");
    }
    TokenizerFixture fixture;
    tyloi::text::TextProcessor recurrent(fixture.path.string(), fixture.vocabulary);
    {
        InferenceInput input;
        input.chat = false;
        input.prompt = "abc";
        input.sampling.max_tokens = 65536;
        input.default_output_limit = true;
        const auto normal = recurrent.prepare(input, 262144);
        require(normal.sampling.max_tokens == 65536, "default output limit was reduced without context pressure");
        const auto compact = recurrent.prepare(input, 32);
        require(compact.prompt.size() + compact.sampling.max_tokens == 32,
                "default output limit did not use the remaining context");
        input.default_output_limit = false;
        bool rejected = false;
        try {
            (void)recurrent.prepare(input, 32);
        } catch (const InferenceInputError& error) {
            rejected = error.code == InferenceInputErrorCode::ContextLength;
        }
        require(rejected, "explicit output limit silently changed");
        input.sampling.max_tokens = 7;
        require(recurrent.prepare(input, 32).sampling.max_tokens == 7, "explicit output limit was lost");
        input.default_output_limit = true;
        rejected = false;
        try {
            (void)recurrent.prepare(input, normal.prompt.size());
        } catch (const InferenceInputError& error) {
            rejected = error.code == InferenceInputErrorCode::ContextLength;
        }
        require(rejected, "a full context accepted generation");
    }
    const auto prepare = [&](const std::string& user, bool cache = true) {
        InferenceInput input;
        input.chat = true;
        input.prefix_cache_enabled = cache;
        input.sampling.max_tokens = 1;
        auto& messages = input.chat_input.emplace().template_inputs.messages;
        messages.emplace_back("system", "Keep this context across requests.");
        messages.emplace_back("user", user);
        return recurrent.prepare(std::move(input), 1024, nullptr, tyloi::models::captures_system_prefix("qwen4_exp"));
    };
    const auto first = prepare("How many?");
    const auto second = prepare("What changed?");
    const auto shared = first.cache_plan.system_prefix_tokens;
    const auto expected = recurrent.tokenizer().tokenize("system: Keep this context across requests.\n", true);
    require(shared == expected.size() && shared == second.cache_plan.system_prefix_tokens,
            "different user suffixes changed the system prefix boundary");
    require(std::equal(expected.begin(), expected.end(), first.prompt.begin()) &&
                std::equal(expected.begin(), expected.end(), second.prompt.begin()) &&
                shared < first.cache_plan.stable_prefix_tokens && first.prompt != second.prompt,
            "system checkpoint does not match the exact tokens of both requests");
    require(prepare("No cache.", false).cache_plan.system_prefix_tokens == 0,
            "disabled prefix cache retained a system checkpoint");
    require_cached_prefix(0, 0);
    require_cached_prefix(shared, shared);
    require_cached_prefix(shared, shared + 1);
    for (const auto restored : {std::size_t{0}, shared - 1}) {
        bool rejected = false;
        try {
            require_cached_prefix(shared, restored);
        } catch (const InferenceInputError& error) {
            rejected = error.code == InferenceInputErrorCode::PrefixCacheMiss;
        }
        require(rejected, "required prefix accepted insufficient restored tokens");
    }

    tyloi::text::TextProcessor processor(fixture.path.string(), fixture.vocabulary,
                                         tyloi::models::thinking_capabilities("deepseek_v41"));
    for (const auto& prompt : std::vector<std::string>{"abc", "<s>abc</s>", std::string(4096, 'a')})
        require(processor.count_tokens(prompt) == processor.tokenizer().tokenize(prompt, false, false).size(),
                "token count differs from raw scoring tokenization");
    require(processor.count_tokens("<s>") > 1, "token count parsed a special token");
    for (const std::string& prompt : {std::string(), std::string(262145, 'a')}) {
        bool rejected = false;
        try {
            (void)processor.count_tokens(prompt);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "token count accepted an unbounded prompt");
    }
    for (int images : {0, 1, 2})
        for (bool enabled : {false, true}) {
            InferenceInput input;
            input.chat = true;
            input.sampling.max_tokens = 1;
            input.prefix_cache_enabled = enabled;
            input.chat_input.emplace().template_inputs.reasoning_effort = "none";
            std::string prompt = "a";
            for (int i = 0; i < images; ++i)
                prompt += "<｜deepseek_image｜>b";
            prompt += "</think>";
            input.chat_input->preformatted_prompt = prompt;
            input.chat_input->template_inputs.add_generation_prompt = true;
            if (images) {
                input.media.emplace();
                input.media->processor = MultimodalProcessor::deepseek_v41;
                input.media->processor_name = "deepseek_v41";
                input.media->pixel_shape = {images, 18, 588};
                input.media->pixel_values.resize(images * 18 * 588);
                input.media->vision_grid_shape = {images, 4};
                for (int i = 0; i < images; ++i)
                    input.media->vision_grid.insert(input.media->vision_grid.end(), {3, 6, 1, 2});
            }
            auto result = processor.prepare(std::move(input), 1024);
            tyloi::models::prepare_prompt("deepseek_v41", processor.tokenizer(), fixture.vocabulary, 1024, true, true,
                                          false, result);
            require(result.cache_plan.stable_prefix_tokens == (enabled ? result.prompt.size() - 1 : 0),
                    "image expansion moved the stable prefix away from its token boundary");
            if (images) {
                require(result.vision && result.vision->image_bounds.size() == static_cast<std::size_t>(images * 4),
                        "image expansion lost image bounds");
                require(result.cache_plan.stable_prefix_tokens == 0 ||
                            result.cache_plan.stable_prefix_tokens >=
                                static_cast<std::size_t>(result.vision->image_bounds.back()),
                        "stable prefix does not include expanded image spans");
            }
        }
    std::cout << "MFQ text processor media-prefix boundaries passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
