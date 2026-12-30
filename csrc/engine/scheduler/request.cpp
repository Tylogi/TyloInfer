#include "request.h"
#include "../generation/mtp/policy.h"
#include "../requests/processor.h"
#include "engine/error.h"

#include <algorithm>

namespace tyloi::engine {

void prepare_request(Request& current, const TextProcessor* text, const EngineInfo& info, bool batched,
                     bool mtp_available) {
    if (current.submitted.decision) {
        if (!text || !info.decisions)
            throw InferenceInputError(InferenceInputErrorCode::Unsupported,
                                      "decision reads are unavailable for this model");
        current.decisions =
            text->prepare_decisions(*current.submitted.decision, info.max_context, current.submitted.input.prompt);
        current.input.sampling.max_tokens = 1;
        current.output.emplace(current.input, nullptr, current.submitted.id);
        return;
    }
    auto request = current.submitted;
    const bool raw = !request.token_ids.empty();
    InferenceRequest input;
    const MfqTokenizer* tokenizer = nullptr;
    if (raw) {
        input.prompt = std::move(request.token_ids);
        input.sampling = request.input.sampling;
        input.cache_plan = request.input.cache_plan;
        input.stop_token_ids = info.stop_token_ids;
        input.stop_token_ids.insert(request.input.stop_token_ids.begin(), request.input.stop_token_ids.end());
        if (request.input.stream && text) {
            tokenizer = &text->tokenizer();
            input.chat = false;
            input.stream = true;
            input.stops = std::move(request.input.stops);
        }
    } else {
        if (!text)
            throw std::invalid_argument("text input requires a tokenizer");
        tokenizer = &text->tokenizer();
        input = text->prepare(std::move(request.input), info.max_context);
    }
    const auto plan = plan_generation(input.prompt, info.vocab_size, info.max_context, input.sampling.max_tokens,
                                      input.cache_plan.stable_prefix_tokens);
    if (input.vision && input.cache_plan.minimum_cached_tokens)
        throw InferenceInputError(InferenceInputErrorCode::Invalid, "minimum cached tokens requires text-only input",
                                  "mfq_min_cached_tokens");
    // The configured candidate limit can exceed a small model's vocabulary.
    input.sampling.top_k = std::min(input.sampling.top_k, info.vocab_size);
    input.sampling.max_tokens = plan.generation_tokens;
    input.cache_plan.stable_prefix_tokens = plan.stable_prefix_tokens;
    try {
        current.input = std::move(input);
        current.output.emplace(current.input, tokenizer, current.submitted.id);
    } catch (...) {
        current.input = {};
        throw;
    }
    current.output->metrics.mtp.available = mtp_available;
    current.batched = batched;
}

void finish_request(const RequestId& id, Request& request, bool& healthy, std::vector<EngineEvent>& events) {
    try {
        if (request.error)
            std::rethrow_exception(request.error);
        auto delta = request.output->finish();
        if (!delta.diffs.empty())
            events.push_back({id, std::move(delta)});
        const UsageUpdate usage{request.decisions ? request.output->metrics.prefill_tokens
                                                  : request.input.prompt.size(),
                                static_cast<std::size_t>(request.output->result.completion_tokens)};
        events.push_back({id, usage});
        if (request.output->result.cancelled)
            events.push_back({id, Cancelled{usage, request.output->metrics}});
        else
            events.push_back({id, Completed{request.output->result.finish_reason, usage, request.output->metrics}});
    } catch (const ResourceExhausted& error) {
        events.push_back({id, Failed{healthy ? "resource_exhausted" : "backend_failure", error.what(), healthy}});
    } catch (const InferenceInputError& error) {
        const auto code = !healthy                                                 ? "backend_failure"
                          : error.code == InferenceInputErrorCode::Unsupported     ? "unsupported_input"
                          : error.code == InferenceInputErrorCode::PrefixCacheMiss ? "prefix_cache_miss"
                                                                                   : "invalid_request";
        events.push_back({id, Failed{code, error.what()}});
    } catch (const std::invalid_argument& error) {
        events.push_back({id, Failed{healthy ? "invalid_request" : "backend_failure", error.what()}});
    } catch (const mtp::InvalidLogits& error) {
        // A retired row cannot invalidate its peers. Preserve any earlier cleanup failure.
        events.push_back({id, Failed{"backend_failure", error.what()}});
    } catch (const std::exception& error) {
        healthy = false;
        events.push_back({id, Failed{"backend_failure", error.what()}});
    } catch (...) {
        healthy = false;
        events.push_back({id, Failed{"backend_failure", "unknown execution failure"}});
    }
}

} // namespace tyloi::engine
