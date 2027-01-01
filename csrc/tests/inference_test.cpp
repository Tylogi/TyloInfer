#include "tests/support/check.h"
#include "engine/tensor/encoding/ggml/include/gguf.h"
#include "engine/models/prepare.h"
#include "engine/generation/output.h"
#include "engine/text/stream.h"
#include "engine/text/tokenizer/tokenizer.h"
#include "engine/generation/policy.h"
#include "tests/support/chat_fixture.h"
#include <stdexcept>
#include <utility>

using tyloi::test::require;
int main() {
    using namespace tyloi::engine;
    using tyloi::models::stop_token_ids;
    InferenceMetrics metrics;
    metrics.mark_token();
    require(metrics.saw_token && metrics.first_token == metrics.last_token);
    const auto first = metrics.first_token;
    metrics.mark_token();
    require(metrics.first_token == first && metrics.last_token >= first);
    InferenceRequest request;
    request.prompt = {1, 2, 3};
    request.sampling.max_tokens = 3;
    auto plan = plan_generation(request.prompt, 32, 8, 20, 2);
    require(plan.generation_tokens == 5 && plan.stable_prefix_tokens == 2);
    auto chunk = next_prefill_chunk(9, 4, 3);
    require(chunk.count == 3 && !chunk.last);
    InferenceOutput output(request, nullptr, "raw");
    auto delta = output.append({4, 5, 6, 7});
    require((delta.token_ids == std::vector<int64_t>{4, 5, 6}));
    require(output.stopped() && output.result.completion_tokens == 3);
    require(output.metrics.saw_token && output.metrics.last_token >= output.metrics.first_token);
    const auto last = output.metrics.last_token;
    require(output.append({8}).token_ids.empty());
    require(output.metrics.last_token == last);
    output.result.cancelled = true;
    output.finish();
    require(output.result.finish_reason == "cancelled");
    require(output.metrics.last_token == last);
    require(output.finish().diffs.empty());
    require(stop_token_ids(R"({"eos_token_id":[0,7,7,-1,32,"8",true,1.5,18446744073709551615]})", 32) ==
            (std::unordered_set<std::int64_t>{0, 7}));
    require(stop_token_ids(R"({"eos_token_id":3,"text_config":{"eos_token_id":[4,5]}})", 32) ==
            (std::unordered_set<std::int64_t>{4, 5}));
    require(stop_token_ids(R"({"eos_token_id":0,"text_config":{}})", 32).contains(0));
    require(stop_token_ids(R"({"eos_token_id":7,"text_config":{"eos_token_id":[]}})", 32).empty());
    require(stop_token_ids("{}", 32).empty());
    require(stop_token_ids("invalid", 32).empty());
    for (const auto eos : {0, 7}) {
        InferenceRequest raw;
        raw.sampling.max_tokens = 64;
        raw.stop_token_ids = {0, 7};
        InferenceOutput stopped(raw, nullptr, "eos");
        require((stopped.append({4, eos, 5}).token_ids == std::vector<int64_t>{4, eos}));
        require(stopped.stopped() && stopped.result.completion_tokens == 2);
        stopped.finish();
        require(stopped.result.finish_reason == "stop" && stopped.result.text.empty());
        require(stopped.append({5}).token_ids.empty());
    }
    InferenceRequest single;
    single.sampling.max_tokens = 1;
    single.stop_token_ids = {7};
    InferenceOutput first_eos(single, nullptr, "first-eos");
    require((first_eos.append({7, 8}).token_ids == std::vector<int64_t>{7}));
    first_eos.finish();
    require(first_eos.result.finish_reason == "stop");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(gguf_init_empty(), &gguf_free);
    const char* pieces[] = {"a",
                            "b",
                            "c",
                            "d",
                            "e",
                            "f",
                            "g",
                            "<eos>",
                            "record[ARGS]{\"body\":\"unfinished",
                            "record[ARGS]{\"body\":\"complete\"}"};
    const int32_t types[] = {1, 1, 1, 1, 1, 1, 1, 3, 1, 1};
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.pre", "gpt-2");
    gguf_set_arr_str(metadata.get(), "tokenizer.ggml.tokens", pieces, std::size(pieces));
    gguf_set_arr_str(metadata.get(), "tokenizer.ggml.merges", nullptr, 0);
    gguf_set_arr_data(metadata.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, std::size(types));
    gguf_set_val_u32(metadata.get(), "tokenizer.ggml.eos_token_id", 7);
    const uint32_t eog_ids[] = {5, 7};
    gguf_set_arr_data(metadata.get(), "tokenizer.ggml.eog_token_ids", GGUF_TYPE_UINT32, eog_ids, 2);
    gguf_set_val_bool(metadata.get(), "tokenizer.ggml.add_bos_token", false);
    std::vector<uint8_t> bytes(gguf_get_meta_size(metadata.get()));
    gguf_get_meta_data(metadata.get(), bytes.data());
    tyloi::text::Tokenizer tokenizer(bytes);
    require(tokenizer.is_eog(5));
    require(tokenizer.is_eog(7));
    InferenceRequest text;
    text.chat = false;
    text.sampling.max_tokens = 64;
    text.stop_token_ids = {4};
    InferenceOutput tokenized(text, &tokenizer, "tokenizer-priority");
    require((tokenized.append({4, 5, 7}).token_ids == std::vector<int64_t>{4}));
    require(tokenized.stopped() && tokenized.result.finish_reason == "stop");
    tokenized.finish();
    auto original = text;
    original.stop_token_ids.clear();
    InferenceOutput unchanged(original, &tokenizer, "tokenizer-original");
    require((unchanged.append({4, 5, 7}).token_ids == std::vector<int64_t>{4, 5}));
    unchanged.finish();
    require(tokenized.result.text.empty() && unchanged.result.text == "e");
    require(tokenized.result.finish_reason == unchanged.result.finish_reason);
    require(tokenized.result.completion_tokens == 1 && unchanged.result.completion_tokens == 2);

    InferenceRequest chat;
    chat.chat = true;
    chat.sampling.max_tokens = 16;
    chat.stops = {"cd"};
    const auto check_stream = [&](const InferenceRequest& request) {
        InferenceOutput grouped(request, &tokenizer, "grouped");
        InferenceOutput serial(request, &tokenizer, "serial");
        const auto window = grouped.append({0, 1, 2});
        auto preview = grouped;
        preview.append({0});
        preview.finish();
        require(preview.result.text == "abca" && !grouped.stopped());
        const auto stop = grouped.append({3, 4, 7});
        for (const auto token : {0, 1, 2, 3})
            serial.append({token});
        require((window.token_ids == std::vector<int64_t>{0, 1, 2}));
        require((stop.token_ids == std::vector<int64_t>{3}));
        require(grouped.stopped() && serial.stopped());
        std::string streamed;
        for (const auto& diff : window.diffs)
            streamed += diff.content_delta;
        require(streamed == "ab" && stop.diffs.empty());
        grouped.finish();
        serial.finish();
        require(grouped.result.text == "ab" && grouped.result.text == serial.result.text);
        require(grouped.result.finish_reason == "stop" && grouped.result.completion_tokens == 4);
    };
    check_stream(chat);
    chat.chat_parser = tyloi::test::content_parser();
    check_stream(chat);
    try {
        tyloi::text::ChatStream invalid(nullptr);
        require(false);
    } catch (const std::invalid_argument&) {
    }
    {
        tyloi::text::ChatStream stream(chat.chat_parser);
        InferenceResult result;
        TokenOutput output;
        stream.parse("a", true, "retry", result, output);
        try {
            stream.parse("x", true, "retry", result, output);
            require(false);
        } catch (const std::runtime_error&) {
        }
        stream.parse("ab", true, "retry", result, output);
        require(result.text == "ab" && output.diffs.size() == 2);
        require(output.diffs[0].content_delta == "a" && output.diffs[1].content_delta == "b");
    }
    chat.stops.clear();
    chat.chat_parser = tyloi::test::reasoning_parser();
    InferenceOutput reasoning(chat, &tokenizer, "reasoning");
    const auto thought = reasoning.append({0, 1});
    require(thought.diffs.size() == 2);
    require(thought.diffs[0].reasoning_content_delta == "a" && thought.diffs[0].content_delta.empty());
    require(thought.diffs[1].content_delta == "b" && thought.diffs[1].reasoning_content_delta.empty());
    auto continued = std::move(reasoning);
    const auto answer = continued.append({2, 7});
    require(answer.diffs.size() == 1 && answer.diffs[0].content_delta == "c");
    require(continued.finish().diffs.empty());
    require(continued.result.text == "bc" && continued.result.reasoning_text == "a");

    chat.chat_parser = tyloi::test::tool_parser();
    chat.sampling.max_tokens = 1;
    InferenceOutput truncated(chat, &tokenizer, "truncated-tool");
    const auto fragment = truncated.append({8});
    require(fragment.diffs.size() == 1 && fragment.diffs.front().tool_call_delta.name == "record");
    require(fragment.diffs.front().tool_call_delta.arguments == R"({"body":"unfinished)");
    require(truncated.finish().diffs.empty());
    require(truncated.result.finish_reason == "length" && truncated.result.tool_calls.empty());

    chat.sampling.max_tokens = 2;
    for (const auto token : {8, 9}) {
        InferenceOutput cancelled(chat, &tokenizer, "cancelled-tool");
        cancelled.append({token});
        cancelled.result.cancelled = true;
        const auto tail = cancelled.finish();
        require(cancelled.result.finish_reason == "cancelled");
        require(cancelled.result.tool_calls.empty() && tail.diffs.empty());
        require(cancelled.finish().diffs.empty());
    }

    InferenceOutput complete(chat, &tokenizer, "completed-tool");
    const auto tail = complete.append({9});
    require(complete.append({7}).diffs.empty());
    require(tail.diffs.size() == 1 && tail.diffs.front().tool_call_index == 0);
    const auto& call = tail.diffs.front().tool_call_delta;
    require(call.name == "record" && call.id == "call_completed-tool_0");
    require(call.arguments == R"({"body":"complete"})");
    require(complete.finish().diffs.empty());
    require(complete.result.finish_reason == "tool_calls" && complete.result.tool_calls.size() == 1);
    require(complete.result.tool_calls.front().name == "record");
    require(complete.result.tool_calls.front().arguments == R"({"body":"complete"})");
}
