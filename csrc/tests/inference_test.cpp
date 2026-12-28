#include "engine/tensor/encoding/ggml/include/gguf.h"
#include "engine/models/prepare.h"
#include "engine/requests/output.h"
#include "engine/requests/tokenizer.h"
#include "engine/requests/policy.h"
#include "engine/requests/text/chat_runtime.h"
#include "engine/requests/text/tests/parser.h"
#include <cassert>
#include <stdexcept>
#include <utility>
int main() {
    using namespace tyloi::engine;
    using tyloi::models::stop_token_ids;
    InferenceMetrics metrics;
    metrics.mark_token();
    assert(metrics.saw_token && metrics.first_token == metrics.last_token);
    const auto first = metrics.first_token;
    metrics.mark_token();
    assert(metrics.first_token == first && metrics.last_token >= first);
    InferenceRequest request;
    request.prompt = {1, 2, 3};
    request.sampling.max_tokens = 3;
    auto plan = plan_generation(request.prompt, 32, 8, 20, 2);
    assert(plan.generation_tokens == 5 && plan.stable_prefix_tokens == 2);
    auto chunk = next_prefill_chunk(9, 4, 3);
    assert(chunk.count == 3 && !chunk.last);
    InferenceOutput output(request, nullptr, "raw");
    auto delta = output.append({4, 5, 6, 7});
    assert((delta.token_ids == std::vector<int64_t>{4, 5, 6}));
    assert(output.stopped() && output.result.completion_tokens == 3);
    assert(output.metrics.saw_token && output.metrics.last_token >= output.metrics.first_token);
    const auto last = output.metrics.last_token;
    assert(output.append({8}).token_ids.empty());
    assert(output.metrics.last_token == last);
    output.result.cancelled = true;
    output.finish();
    assert(output.result.finish_reason == "cancelled");
    assert(output.metrics.last_token == last);
    assert(output.finish().diffs.empty());
    assert(stop_token_ids(R"({"eos_token_id":[0,7,7,-1,32,"8",true,1.5,18446744073709551615]})", 32) ==
           (std::unordered_set<std::int64_t>{0, 7}));
    assert(stop_token_ids(R"({"eos_token_id":3,"text_config":{"eos_token_id":[4,5]}})", 32) ==
           (std::unordered_set<std::int64_t>{4, 5}));
    assert(stop_token_ids(R"({"eos_token_id":0,"text_config":{}})", 32).contains(0));
    assert(stop_token_ids(R"({"eos_token_id":7,"text_config":{"eos_token_id":[]}})", 32).empty());
    assert(stop_token_ids("{}", 32).empty());
    assert(stop_token_ids("invalid", 32).empty());
    for (const auto eos : {0, 7}) {
        InferenceRequest raw;
        raw.sampling.max_tokens = 64;
        raw.stop_token_ids = {0, 7};
        InferenceOutput stopped(raw, nullptr, "eos");
        assert((stopped.append({4, eos, 5}).token_ids == std::vector<int64_t>{4, eos}));
        assert(stopped.stopped() && stopped.result.completion_tokens == 2);
        stopped.finish();
        assert(stopped.result.finish_reason == "stop" && stopped.result.text.empty());
        assert(stopped.append({5}).token_ids.empty());
    }
    InferenceRequest single;
    single.sampling.max_tokens = 1;
    single.stop_token_ids = {7};
    InferenceOutput first_eos(single, nullptr, "first-eos");
    assert((first_eos.append({7, 8}).token_ids == std::vector<int64_t>{7}));
    first_eos.finish();
    assert(first_eos.result.finish_reason == "stop");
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
    MfqTokenizer tokenizer(bytes);
    assert(tokenizer.is_eog(5));
    assert(tokenizer.is_eog(7));
    InferenceRequest text;
    text.chat = false;
    text.sampling.max_tokens = 64;
    text.stop_token_ids = {4};
    InferenceOutput tokenized(text, &tokenizer, "tokenizer-priority");
    assert((tokenized.append({4}).token_ids == std::vector<int64_t>{4}));
    assert(!tokenized.stopped());
    assert((tokenized.append({5, 7}).token_ids == std::vector<int64_t>{5}));
    assert(tokenized.stopped() && tokenized.result.finish_reason == "stop");
    tokenized.finish();
    auto original = text;
    original.stop_token_ids.clear();
    InferenceOutput unchanged(original, &tokenizer, "tokenizer-original");
    assert((unchanged.append({4, 5, 7}).token_ids == std::vector<int64_t>{4, 5}));
    unchanged.finish();
    assert(tokenized.result.text == unchanged.result.text);
    assert(tokenized.result.finish_reason == unchanged.result.finish_reason);
    assert(tokenized.result.completion_tokens == unchanged.result.completion_tokens);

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
        assert(preview.result.text == "abca" && !grouped.stopped());
        const auto stop = grouped.append({3, 4, 7});
        for (const auto token : {0, 1, 2, 3})
            serial.append({token});
        assert((window.token_ids == std::vector<int64_t>{0, 1, 2}));
        assert((stop.token_ids == std::vector<int64_t>{3}));
        assert(grouped.stopped() && serial.stopped());
        std::string streamed;
        for (const auto& diff : window.diffs)
            streamed += diff.content_delta;
        assert(streamed == "ab" && stop.diffs.empty());
        grouped.finish();
        serial.finish();
        assert(grouped.result.text == "ab" && grouped.result.text == serial.result.text);
        assert(grouped.result.finish_reason == "stop" && grouped.result.completion_tokens == 4);
    };
    check_stream(chat);
    chat.chat_parser = tyloi::test::content_parser();
    check_stream(chat);
    try {
        ChatStream invalid(nullptr);
        assert(false);
    } catch (const std::invalid_argument&) {
    }
    {
        ChatStream stream(chat.chat_parser);
        InferenceResult result;
        TokenOutput output;
        stream.parse("a", true, "retry", result, output);
        try {
            stream.parse("x", true, "retry", result, output);
            assert(false);
        } catch (const std::runtime_error&) {
        }
        stream.parse("ab", true, "retry", result, output);
        assert(result.text == "ab" && output.diffs.size() == 2);
        assert(output.diffs[0].content_delta == "a" && output.diffs[1].content_delta == "b");
    }
    chat.stops.clear();
    chat.chat_parser = tyloi::test::reasoning_parser();
    InferenceOutput reasoning(chat, &tokenizer, "reasoning");
    const auto thought = reasoning.append({0, 1});
    assert(thought.diffs.size() == 2);
    assert(thought.diffs[0].reasoning_content_delta == "a" && thought.diffs[0].content_delta.empty());
    assert(thought.diffs[1].content_delta == "b" && thought.diffs[1].reasoning_content_delta.empty());
    auto continued = std::move(reasoning);
    const auto answer = continued.append({2, 7});
    assert(answer.diffs.size() == 1 && answer.diffs[0].content_delta == "c");
    assert(continued.finish().diffs.empty());
    assert(continued.result.text == "bc" && continued.result.reasoning_text == "a");

    chat.chat_parser = tyloi::test::tool_parser();
    chat.sampling.max_tokens = 1;
    InferenceOutput truncated(chat, &tokenizer, "truncated-tool");
    truncated.append({8});
    truncated.finish();
    assert(truncated.result.finish_reason == "length" && truncated.result.tool_calls.empty());

    chat.sampling.max_tokens = 2;
    for (const auto token : {8, 9}) {
        InferenceOutput cancelled(chat, &tokenizer, "cancelled-tool");
        cancelled.append({token});
        cancelled.result.cancelled = true;
        const auto tail = cancelled.finish();
        assert(cancelled.result.finish_reason == "cancelled");
        assert(cancelled.result.tool_calls.empty() && tail.diffs.empty());
        assert(cancelled.finish().diffs.empty());
    }

    InferenceOutput complete(chat, &tokenizer, "completed-tool");
    assert(complete.append({9, 7}).diffs.empty());
    const auto tail = complete.finish();
    assert(tail.diffs.size() == 1 && tail.diffs.front().tool_call_index == 0);
    const auto& call = tail.diffs.front().tool_call_delta;
    assert(call.name == "record" && call.id == "call_completed-tool_0");
    assert(call.arguments == R"({"body":"complete"})");
    assert(complete.finish().diffs.empty());
    assert(complete.result.finish_reason == "tool_calls" && complete.result.tool_calls.size() == 1);
    assert(complete.result.tool_calls.front().name == "record");
    assert(complete.result.tool_calls.front().arguments == R"({"body":"complete"})");
}
