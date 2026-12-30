#include "engine/requests/token_type.h"
#include "serving.h"
#include "engine.h"
#include "engine/weights/source/meta.h"

#if !defined(TYLOINFER_HAS_METAL) || !TYLOINFER_HAS_METAL
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/executor/executor.h"
#endif
#include "engine/tensor/encoding/ggml/include/gguf.h"
#include "engine/engine.h"
#include "engine/requests/tokenizer.h"
#include "engine/scheduler/request.h"
#include "engine/weights/source/formats.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string_view>

namespace tyloi::models::lfm3::d1 {

#if !defined(TYLOINFER_HAS_METAL) || !TYLOINFER_HAS_METAL
std::unique_ptr<::tyloi::Executor> make_executor(int device) {
    return std::make_unique<cuda::Executor>(cuda::Executor::Options{}, device);
}

#endif

namespace {
using nlohmann::json;
using RequestJson = nlohmann::ordered_json;
namespace fs = std::filesystem;

std::unique_ptr<engine::MfqTokenizer> hf_tokenizer(const json& definition, const json& config) {
    const auto& model = definition.at("model");
    const auto& pre = definition.at("pre_tokenizer").at("pretokenizers");
    constexpr auto lfm_pattern =
        R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
    if (model.at("type") != "BPE" || !model.value("ignore_merges", false) || model.value("byte_fallback", false) ||
        !definition.at("normalizer").is_null() || pre.size() != 2 || pre[0].at("pattern").at("Regex") != lfm_pattern ||
        pre[0].value("type", "") != std::string_view("Split") ||
        pre[0].value("behavior", "") != std::string_view("Isolated") || pre[0].value("invert", true) ||
        pre[1].value("type", "") != std::string_view("ByteLevel") || pre[1].value("add_prefix_space", true) ||
        pre[1].value("use_regex", true))
        throw std::invalid_argument("unsupported d1 HF tokenizer");
    const auto vocabulary = Config::from_json(config.dump()).vocabulary;
    if (vocabulary > (1 << 20))
        throw std::invalid_argument("invalid d1 vocabulary size");
    std::vector<std::string> tokens(vocabulary);
    std::vector<std::int32_t> types(vocabulary, TYLOINFER_TEXT_TOKEN_TYPE_UNUSED);
    const auto put = [&](int id, std::string value, std::int32_t type) {
        if (id < 0 || id >= vocabulary || !tokens[id].empty() || value.empty())
            throw std::invalid_argument("invalid d1 vocabulary entry");
        tokens[id] = std::move(value);
        types[id] = type;
    };
    for (const auto& token : model.at("vocab").items())
        put(token.value().get<int>(), token.key(), TYLOINFER_TEXT_TOKEN_TYPE_NORMAL);
    for (const auto& entry : definition.at("added_tokens")) {
        const auto value = entry.at("content").get<std::string>();
        const auto control =
            entry.value("special", false) || value == "<|tool_call_start|>" || value == "<|tool_call_end|>";
        put(entry.at("id").get<int>(), value,
            control ? TYLOINFER_TEXT_TOKEN_TYPE_CONTROL : TYLOINFER_TEXT_TOKEN_TYPE_USER_DEFINED);
    }
    for (int id = 0; id < vocabulary; ++id)
        if (tokens[id].empty())
            tokens[id] = "[PAD" + std::to_string(id) + "]";

    std::vector<std::string> merges;
    for (const auto& merge : model.at("merges")) {
        if (!merge.is_array() || merge.size() != 2)
            throw std::invalid_argument("invalid d1 tokenizer merge");
        merges.push_back(merge[0].get<std::string>() + " " + merge[1].get<std::string>());
    }
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(gguf_init_empty(), gguf_free);
    if (!metadata)
        throw std::bad_alloc();
    const auto put_strings = [&](const char* key, const std::vector<std::string>& strings) {
        std::vector<const char*> pointers;
        pointers.reserve(strings.size());
        for (const auto& value : strings)
            pointers.push_back(value.c_str());
        gguf_set_arr_str(metadata.get(), key, pointers.data(), pointers.size());
    };
    gguf_set_val_str(metadata.get(), "general.architecture", "lfm3");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.pre", "lfm2");
    put_strings("tokenizer.ggml.tokens", tokens);
    put_strings("tokenizer.ggml.merges", merges);
    gguf_set_arr_data(metadata.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    const auto special = [&](const char* key, const char* field) {
        const auto value = config.at(field).get<int>();
        if (value < 0 || value >= vocabulary)
            throw std::invalid_argument("invalid d1 tokenizer special ID");
        gguf_set_val_u32(metadata.get(), key, static_cast<std::uint32_t>(value));
    };
    special("tokenizer.ggml.bos_token_id", "bos_token_id");
    special("tokenizer.ggml.eos_token_id", "eos_token_id");
    special("tokenizer.ggml.padding_token_id", "pad_token_id");
    gguf_set_val_bool(metadata.get(), "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(metadata.get(), "tokenizer.ggml.add_eos_token", false);
    std::vector<std::uint8_t> data(gguf_get_meta_size(metadata.get()));
    gguf_get_meta_data(metadata.get(), data.data());
    return std::make_unique<engine::MfqTokenizer>(data);
}

std::unique_ptr<engine::MfqTokenizer> load_tokenizer(const fs::path& path, const json& tokenizer, const json& config) {
    if (fs::is_directory(path))
        return hf_tokenizer(tokenizer, config);
    const auto data = gguf::Shard(path).tokenizer();
    if (data.empty())
        throw std::invalid_argument("d1 GGUF tokenizer is missing");
    return std::make_unique<engine::MfqTokenizer>(
        std::vector<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(data.data()),
                                  reinterpret_cast<const std::uint8_t*>(data.data()) + data.size()));
}

struct Choice {
    std::string suffix, type;
    std::vector<std::vector<int>> options;
};

class Prompts {
  public:
    Prompts(const fs::path& path, const json& config)
        : bos_(config.at("bos_token_id").get<int>()), scheme_(config.at("d1_codes").get<int>()) {
        const auto tokenizer = json::parse(read_json(assets(path) / "tokenizer.json", 64u << 20));
        tokens_ = load_tokenizer(path, tokenizer, config);
        if (scheme_ < 1 || scheme_ > 2 || bos_ < 0 || bos_ >= tokens_->vocab_size() ||
            config.value("d1_prompt", 1) != 1)
            throw std::invalid_argument("unsupported d1 prompt or answer code scheme");
        for (const auto& token : tokenizer.value("added_tokens", json::array())) {
            const auto content = token.value("content", std::string{});
            if (token.value("special", false) && content.size() > 1)
                specials_.push_back(content);
        }
        std::sort(specials_.begin(), specials_.end(),
                  [](const auto& left, const auto& right) { return left.size() > right.size(); });
    }

    int vocabulary() const { return tokens_->vocab_size(); }
    std::vector<int> encode(const std::string& value) const {
        const auto tokens = tokens_->tokenize(value, true);
        std::vector<int> ids;
        ids.reserve(tokens.size());
        for (const auto token : tokens) {
            if (token < 0 || token >= tokens_->vocab_size())
                throw std::invalid_argument("invalid d1 token ID");
            ids.push_back(static_cast<int>(token));
        }
        return ids;
    }

    std::string prefix(const RequestJson& state, std::string_view media = {}) const {
        const auto text = state.is_string() ? state.get<std::string>() : state.dump(2);
        // The processor's markers must bypass plain() to preserve tokenizer controls.
        return tokens_->piece(bos_, true) + "<|im_start|>user\n" + std::string(media) + plain(text + "\n\n") +
               "\nQUESTION:\n";
    }

    Choice prepare(const RequestJson& question, const std::string& shared) const {
        Choice result;
        result.type = question.at("type").get<std::string>();
        auto content = shared;
        if (!content.empty())
            content += "\n\n";
        content += question.value("instructions", std::string{});
        const auto criteria = question.value("criteria", RequestJson{});
        if (result.type == "choice") {
            content += "\n\nOptions:\n";
            const auto codes = aliases(criteria);
            std::size_t index = 0;
            for (const auto& option : criteria.items()) {
                auto text = option.value().is_null() ? std::string{} : option.value().get<std::string>();
                if (text.empty()) {
                    text = option.key();
                    std::replace(text.begin(), text.end(), '_', ' ');
                }
                const auto& [code, id] = codes[index++];
                content += code + " " + text + "\n";
                result.options.push_back({id});
                const auto spaced = encode(" " + code);
                if (spaced.size() == 1 && spaced.front() != id)
                    result.options.back().push_back(spaced.front());
            }
            content += "\nReply with the option code only.";
        } else if (result.type == "noul") {
            if (!criteria.is_null()) {
                const auto describe = [&](const char* key) {
                    return criteria.contains(key) && criteria[key].is_string() ? criteria[key].get<std::string>()
                                                                               : std::string("None");
                };
                content += "\nYes: " + describe("true") + "\nNo: " + describe("false");
            }
            content += "\n\nReply with yes or no only.";
            for (const auto* forms : {"yes|Yes|YES", "no|No|NO"}) {
                std::vector<int> row;
                const std::string candidates(forms);
                std::size_t begin = 0;
                do {
                    const auto end = candidates.find('|', begin);
                    const auto ids = encode(candidates.substr(begin, end - begin));
                    if (ids.size() == 1 && std::find(row.begin(), row.end(), ids.front()) == row.end())
                        row.push_back(ids.front());
                    if (end == std::string::npos)
                        break;
                    begin = end + 1;
                } while (begin < candidates.size());
                result.options.push_back(std::move(row));
            }
        } else if (result.type == "score") {
            content += "\n\n";
            for (std::size_t index = 0; index < criteria.size(); ++index) {
                const auto digit = std::to_string(index);
                const auto ids = encode(digit);
                if (ids.size() != 1)
                    throw std::invalid_argument("d1 score requires single-token digits");
                result.options.push_back(ids);
                content += digit + " " + criteria[index].get<std::string>() + "\n";
            }
            content += "\nReply with a single digit 0-" + std::to_string(criteria.size() - 1) + " only.";
        } else
            throw std::invalid_argument("unsupported d1 question type");
        if (result.options.empty() ||
            std::any_of(result.options.begin(), result.options.end(), [](const auto& row) { return row.empty(); }))
            throw std::invalid_argument("d1 tokenizer has no single-token answer");
        result.suffix = plain(std::move(content)) + "<|im_end|>\n<|im_start|>assistant\n<think></think>";
        return result;
    }

  private:
    std::string plain(std::string value) const {
        for (const auto& special : specials_) {
            auto start = value.find(special);
            while (start != std::string::npos) {
                value.insert(start + 1, "\xE2\x80\x8B");
                start = value.find(special, start + special.size() + 3);
            }
        }
        return value;
    }

    std::vector<std::pair<std::string, int>> aliases(const RequestJson& criteria) const {
        const auto alphabet = [](char start, std::size_t index) { return std::string(1, char(start + index)); };
        const auto number = [](std::size_t i) { return (i < 10 ? "0" : "") + std::to_string(i); };
        std::vector<std::string> fallback;
        for (std::size_t i = 0; i < 26; ++i)
            fallback.push_back(alphabet('A', i));
        for (std::size_t i = 0; i < 100; ++i)
            fallback.push_back(number(i));
        for (std::size_t i = 0; i < 26; ++i)
            fallback.push_back(alphabet('a', i));
        for (int i = 0; i < 200; ++i)
            fallback.push_back("#" + std::to_string(i));
        for (std::size_t i = 0; i < 26 * 26; ++i)
            fallback.push_back(alphabet('A', i / 26) + alphabet('A', i % 26));
        std::vector<std::string> names;
        for (const auto& item : criteria.items())
            names.push_back(item.key());
        const bool custom = std::all_of(names.begin(), names.end(), [](const std::string& name) {
            return name.size() == 1 && ((name[0] >= 'A' && name[0] <= 'Z') || (name[0] >= 'a' && name[0] <= 'z'));
        });
        if (scheme_ == 1 && !custom && names.size() > 100)
            throw std::invalid_argument("d1 choices exceed the model answer code scheme");
        std::set<int> used;
        std::vector<std::pair<std::string, int>> result;
        for (std::size_t index = 0; index < names.size(); ++index) {
            const auto code = custom               ? names[index]
                              : names.size() <= 26 ? alphabet('A', index)
                              : scheme_ == 1       ? number(index)
                              : index < 26         ? alphabet('A', index)
                                           : alphabet('A', (index - 26) / 26) + alphabet('A', (index - 26) % 26);
            const auto add = [&](const auto& candidate) {
                const auto ids = encode(candidate);
                if (ids.size() != 1 || !used.insert(ids.front()).second)
                    return false;
                result.emplace_back(candidate, ids.front());
                return true;
            };
            if (!add(code) && std::none_of(fallback.begin(), fallback.end(), add))
                throw std::invalid_argument("d1 tokenizer has insufficient distinct answer aliases");
        }
        return result;
    }

    std::unique_ptr<engine::MfqTokenizer> tokens_;
    int bos_, scheme_;
    std::vector<std::string> specials_;
};

struct Packed {
    std::vector<int> tokens, groups, slots, candidates;
    std::vector<Choice> choices;
    std::size_t prefix_tokens = 0;
};

Packed pack(const Prompts& tokenizer, const std::string& prefix, std::vector<Choice> choices) {
    Packed result;
    result.choices = std::move(choices);
    const auto& first = result.choices.front().suffix;
    result.tokens = tokenizer.encode(prefix + first);
    const auto suffix = tokenizer.encode(first).size();
    if (!suffix || suffix > result.tokens.size())
        throw std::invalid_argument("invalid d1 prompt segment");
    result.prefix_tokens = result.tokens.size() - suffix;
    result.groups.assign(result.prefix_tokens, -1);
    result.groups.resize(result.tokens.size(), 1);
    result.slots.push_back(static_cast<int>(result.tokens.size() - 1));
    for (std::size_t row = 1; row < result.choices.size(); ++row) {
        const auto own = tokenizer.encode("QUESTION:\n" + result.choices[row].suffix);
        if (own.empty())
            throw std::invalid_argument("empty d1 question tokens");
        result.tokens.insert(result.tokens.end(), own.begin(), own.end());
        result.groups.insert(result.groups.end(), own.size(), static_cast<int>(row + 1));
        result.slots.push_back(static_cast<int>(result.tokens.size() - 1));
    }
    std::set<int> candidates;
    for (const auto& choice : result.choices)
        for (const auto& option : choice.options)
            candidates.insert(option.begin(), option.end());
    result.candidates.assign(candidates.begin(), candidates.end());
    return result;
}

class DecisionEngine final : public engine::Engine {
  public:
    DecisionEngine(const fs::path& path, const json& config, std::int64_t context, bool streamed, int device)
        : device_(device), prompts_(path, config),
          cal_(json::parse(read_json(assets(path) / "calibration.json", 1u << 20))) {
        Input input(assets(path), path);
        if (prompts_.vocabulary() != input.config.vocabulary)
            throw std::invalid_argument("d1 tokenizer vocabulary differs from checkpoint");
        maximum_ = context ? context : input.config.context;
        if (maximum_ < 1 || maximum_ > input.config.context)
            throw std::invalid_argument("d1 context exceeds the trained model limit");
        set_size_ = input.config.set_size;
        if (!cal_.at("temperatures").is_object())
            throw std::invalid_argument("invalid d1 temperatures");
        for (const auto& value : cal_["temperatures"])
            check_temperature(value.get<double>());
        check_temperature(cal_.value("default", 1.0));
        executor_ = make_executor(device_);
        auto scope = executor_->enter();
        runtime_ = std::make_unique<d1::Engine>(input, true, streamed);
        const auto weights = runtime_->ready();
        multimodal_ = weights.at("vision_available").get<bool>();
        metrics_ = {{"ram_weight_bytes", weights.at("streamed_weight_bytes").get<double>()},
                    {"resident_weight_bytes", weights.at("resident_packed_weight_bytes").get<double>() +
                                                  weights.at("resident_bf16_weight_bytes").get<double>()},
                    {"resident_buffer_bytes", weights.at("layer_buffer_bytes").get<double>()}};
        start();
    }
    ~DecisionEngine() override { shutdown(); }

  protected:
    engine::EngineInfo describe() const override {
        engine::EngineInfo info;
        info.max_context = maximum_;
        info.max_requests = 1;
        info.vocab_size = prompts_.vocabulary();
        info.model_type = info.capabilities.family = "lfm3_d1";
        info.capabilities.source = "native-d1";
        info.capabilities.text = false;
        auto& decision = info.decision_capabilities;
        decision = info.capabilities;
        decision.text = true;
        if (multimodal_) {
            decision.media_processor = "d1";
            decision.image_input = true;
            decision.video_input = true;
            decision.interleaved_vision = true;
        }
        info.decisions = true;
        return info;
    }
    bool ready() const override { return static_cast<bool>(runtime_); }
    std::unique_ptr<Executor::Scope> enter() override { return executor_->enter(); }
    void retire_request(engine::Request& request) noexcept override {
        request.generation = {};
        try {
            auto scope = enter();
            if (runtime_)
                runtime_->release();
            return_execution_storage();
        } catch (...) {
            if (request.output)
                request.output->cleanup_failure = std::current_exception();
        }
    }
    void prepare_request(engine::Request& request, bool) override {
        if (!request.submitted.decision)
            throw std::invalid_argument("d1 is a decision model; use the decide operation");
        request.decisions.emplace();
        request.output.emplace(request.input, nullptr, request.submitted.id);
    }
    engine::Generation generate(const engine::RequestId&, engine::Request& request) override {
        const auto& specification = *request.submitted.decision;
        const auto& media = request.submitted.input.media;
        const auto& media_prompt = request.submitted.input.prompt;
        if (specification.model_format_request.empty())
            throw std::invalid_argument("d1 requires a structured decision request");
        if (media && !multimodal_)
            throw std::invalid_argument("d1 vision weights are unavailable");
        const auto body = RequestJson::parse(specification.model_format_request);
        const auto prefix = prompts_.prefix(body.at("state"), media_prompt);
        const auto shared = body.value("instructions", std::string{});
        std::vector<Choice> choices;
        std::vector<Packed> packs;
        std::size_t total = 0;
        const auto finish_pack = [&] {
            auto next = pack(prompts_, prefix, std::move(choices));
            total += next.tokens.size();
            if (next.tokens.size() > static_cast<std::size_t>(maximum_) || total > (1u << 20))
                throw std::invalid_argument("d1 packed decisions exceed the loaded context");
            packs.push_back(std::move(next));
            choices.clear();
        };
        for (const auto& question : body.at("questions")) {
            choices.push_back(prompts_.prepare(question, shared));
            if (choices.size() == static_cast<std::size_t>(set_size_))
                finish_pack();
        }
        if (!choices.empty())
            finish_pack();
        auto& output = *request.output;
        const auto longest = std::max_element(
            packs.begin(), packs.end(), [](const auto& a, const auto& b) { return a.tokens.size() < b.tokens.size(); });
        if (longest == packs.end())
            throw std::invalid_argument("d1 requires at least one question");
        if (executor_->transient_storage_bytes()) {
#if !defined(TYLOINFER_HAS_METAL) || !TYLOINFER_HAS_METAL
            borrow_execution_storage(Device(kCUDA, device_), runtime_->workspace_bytes(longest->tokens.size()));
#endif
        }
        std::optional<VisualInput> visual;
        if (media && !output.stopped()) {
            const auto& first = packs.front();
            auto timer = executor_->timer();
            visual = runtime_->prepare_media(*media, std::span(first.tokens).first(first.prefix_tokens));
            timer->stop({visual->features});
            output.metrics.multimodal_ms += timer->elapsed_ms();
        }
        for (const auto& group : packs) {
            if (output.stopped())
                co_return;
            const auto result = runtime_->evaluate(
                {group.tokens, group.groups, group.slots, group.candidates, static_cast<int>(group.prefix_tokens)},
                visual ? &*visual : nullptr);
            const auto elapsed = result.at("gpu_ms").at(0).get<double>();
            output.metrics.prefill_tokens += group.tokens.size();
            output.metrics.prefill_ms += elapsed;
            output.metrics.model_prefill_ms += elapsed;
            output.metrics.saw_prefill = true;
            for (std::size_t row = 0; row < group.choices.size(); ++row) {
                if (output.stopped())
                    co_return;
                auto read = answer(group, row, result.at("logits").at(row).get<std::vector<double>>());
                if (row == 0) {
                    read.prefill_ms = elapsed;
                    read.prompt_tokens = group.tokens.size();
                }
                co_yield engine::EventData(std::move(read));
            }
        }
        output.result.finish_reason = "stop";
    }
    void unload_model() override {
        auto scope = enter();
        if (runtime_)
            runtime_->release();
        return_execution_storage();
        runtime_.reset();
    }
    engine::ControlResult control_command(engine::ControlRequest request) override {
        if (std::holds_alternative<engine::GetMetrics>(request)) {
            const auto current = runtime_->ready();
            return engine::Metrics{
                {"ram_weight_bytes", current.at("streamed_weight_bytes").get<double>()},
                {"file_layer_weight_bytes", current.at("file_layer_weight_bytes").get<double>()},
                {"resident_weight_bytes", current.at("resident_packed_weight_bytes").get<double>() +
                                              current.at("resident_bf16_weight_bytes").get<double>()},
                {"resident_buffer_bytes", current.at("layer_buffer_bytes").get<double>()}};
        }
        return engine::Engine::control_command(std::move(request));
    }
    engine::SessionResult session_command(const engine::SessionCommand& command) override {
        if (command.kind == engine::SessionCommand::Kind::metrics)
            return {};
        throw std::invalid_argument("d1 decisions do not keep session KV");
    }

  private:
    static void check_temperature(double value) {
        if (!std::isfinite(value) || value <= 0)
            throw std::invalid_argument("invalid d1 calibration temperature");
    }
    engine::DecisionReadResult answer(const Packed& group, std::size_t row, const std::vector<double>& logits) const {
        const auto& choice = group.choices[row];
        const auto count = choice.options.size();
        const auto key = choice.type == "noul"    ? "noul"
                         : choice.type == "score" ? "score:" + std::to_string(count)
                         : count <= 3             ? "choice:small"
                         : count <= 8             ? "choice:mid"
                         : count <= 26            ? "choice:large"
                                                  : "choice:inventory";
        const auto temperature = cal_["temperatures"].value(key, cal_.value("default", 1.0));
        engine::DecisionReadResult result;
        auto& values = result.probabilities;
        for (const auto& option : choice.options) {
            double peak = -std::numeric_limits<double>::infinity();
            for (const auto token : option) {
                const auto index = std::lower_bound(group.candidates.begin(), group.candidates.end(), token) -
                                   group.candidates.begin();
                peak = std::max(peak, logits.at(static_cast<std::size_t>(index)));
            }
            values.push_back(peak / temperature);
        }
        const auto peak = *std::max_element(values.begin(), values.end());
        double sum = 0.0;
        for (auto& value : values) {
            value = std::exp(value - peak);
            sum += value;
        }
        for (auto& value : values)
            value /= sum;
        result.confidence = 1.0 / sum;
        if (choice.type == "score") {
            double cumulative = 0.0;
            for (std::size_t level = 0; level < values.size(); ++level) {
                cumulative += values[level];
                if (cumulative >= 0.5) {
                    result.score = static_cast<double>(level);
                    break;
                }
            }
        }
        return result;
    }

    int device_, set_size_ = 0;
    std::int64_t maximum_ = 0;
    bool multimodal_ = false;
    Prompts prompts_;
    json cal_;
    engine::Metrics metrics_;
    std::unique_ptr<d1::Engine> runtime_;
};
} // namespace

bool has_model_config(const fs::path& requested) {
    try {
        const auto path = native_path(requested);
        std::error_code error;
        const bool directory = fs::is_directory(path, error);
        if (error)
            return false;
        if (!directory) {
            if (!is_gguf_file(path))
                return false;
            const gguf::Shard header(path);
            const auto architecture = header.scalar("general.architecture");
            const auto decision = header.scalar("lfm3.decision.type");
            if (!architecture.is_string() || !decision.is_string() ||
                !matches_gguf(architecture.get<std::string>(), decision.get<std::string>()))
                return false;
        }
        const auto config = (directory ? path : path.parent_path()) / "config.json";
        if (!fs::is_regular_file(config, error) || fs::file_size(config, error) > (1u << 20) || error)
            return false;
        return matches_model_config(read_json(config, 1u << 20));
    } catch (const std::exception&) {
        return false;
    }
}

std::unique_ptr<engine::Engine> load_decision_engine(const fs::path& path, std::int64_t context, bool streamed,
                                                     int device) {
    return std::make_unique<DecisionEngine>(path, json::parse(model_config(path)), context, streamed, device);
}
} // namespace tyloi::models::lfm3::d1
