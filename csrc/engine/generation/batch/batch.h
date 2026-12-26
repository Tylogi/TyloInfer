#pragma once
#include "../step.h"
#include "../prefill/activity.h"
#include "../../requests/policy.h"
#include "../../config.h"
#include "components/error.h"
#include <chrono>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>

namespace tyloi::engine {

// Use only before numerical decode starts; execution failures remain fatal.
template <class Admit> decltype(auto) batch_decode_admission(Admit&& admit) {
    try {
        return std::forward<Admit>(admit)();
    } catch (const ResourceExhausted& error) {
        throw InferenceInputError(InferenceInputErrorCode::ContextLength,
                                  std::string("insufficient batch decode workspace: ") + error.what());
    }
}

[[noreturn]] inline void rethrow_batch_cleanup(std::exception_ptr original, std::exception_ptr cleanup) {
    std::string message = "batch cleanup failed";
    try {
        std::rethrow_exception(cleanup);
    } catch (const std::exception& error) {
        message += std::string(": ") + error.what();
    } catch (...) {
        message += ": unknown error";
    }
    try {
        std::rethrow_exception(original);
    } catch (const std::exception& error) {
        message += std::string("; initial failure: ") + error.what();
        std::throw_with_nested(std::runtime_error(std::move(message)));
    } catch (...) {
        message += "; initial failure: unknown error";
        std::throw_with_nested(std::runtime_error(std::move(message)));
    }
}

class Budget;
struct EngineRequest;

class Batch {
  public:
    virtual ~Batch() = default;
    // Bind before accepting requests; the budget must outlive the batch.
    virtual void bind(Budget&) = 0;
    virtual std::optional<std::size_t> warmup() { return std::nullopt; }
    virtual Generation generate(std::string id, InferenceRequest&, InferenceOutput&) = 0;
    virtual void step(const std::vector<std::string>& eligible) = 0;
    virtual Metrics metrics() const = 0;
    virtual void release_idle_buffers() = 0;
    virtual bool release_idle_graph(Device) { return false; }
    virtual bool release_weight_graphs() { return false; }
    virtual bool accepts(const EngineRequest&) const { return false; }
};

// Request metadata shared by batch drivers; the scheduler owns lifecycle and output.
struct BatchRequest {
    BatchRequest(std::string id, const InferenceRequest& input)
        : id(std::move(id)), prompt(input.prompt), sampling(input.sampling), token_constraint(input.token_constraint),
          generation_limit(input.sampling.max_tokens), cache_plan(input.cache_plan), history(input.prompt) {}
    std::string id;
    std::vector<int64_t> prompt;
    MfqSamplingParams sampling;
    MfqTokenConstraintPtr token_constraint;
    int32_t generation_limit = 0, produced = 0;
    int64_t pending_token = 0;
    bool eligible = false;
    int64_t prefill_offset = 0, cache_length = 0;
    MfqPromptCachePlan cache_plan;
    std::vector<std::int64_t> history;
    std::size_t prefix = 0, checkpoint = 0;
    bool completed = false;
    std::exception_ptr decode_failure;
    std::function<bool()> prefill_cancelled;
};

template <class Request> struct BatchState {
    std::deque<std::shared_ptr<Request>> prefilling;
    std::vector<std::shared_ptr<Request>> active;
};

template <class Sample> struct PrefillBatchResult {
    Sample sample;
    std::exception_ptr failure;
    std::function<void(bool)> publish_routes;
};

// Groups pending numerical operations and publishes each request's progress.
template <class Ops> class ContinuousBatch : public Batch {
    using Request = typename Ops::Request;
    using Sample = typename Ops::Sample;
    using State = BatchState<Request>;
    struct Work {
        std::shared_ptr<Request> request;
        InferenceOutput* output = nullptr;
        std::optional<PrefillChunk> prefill;
        std::optional<Sample> result;
        std::optional<OutputDelta> delta;
        std::exception_ptr failure;
        bool decode = false, active = false, custom = false;
        void schedule_prefill(PrefillChunk chunk) {
            result.reset();
            delta.reset();
            prefill = chunk;
        }
        void schedule_decode() {
            result.reset();
            delta.reset();
            decode = true;
        }
        bool ready() const { return result.has_value() || delta.has_value() || failure; }
        const Sample& sample() const {
            if (failure)
                std::rethrow_exception(failure);
            return result.value();
        }
    };
    int64_t prefill_chunk_size, prefill_token_budget;
    // Request states return pages to the numerical batch during destruction.
    Ops operations;
    State state;
    std::unordered_map<std::string, std::shared_ptr<Work>> requests;
    bool decode_next = true;
    int64_t admissions = 0, prefill_chunks = 0, prefill_yields = 0;

    int64_t cache_position() const {
        int64_t position = 0;
        for (const auto& request : state.active)
            position = std::max(position, request->cache_length);
        return position;
    }
    void publish(Work& work, bool report_stats = true) {
        if (!work.output)
            throw std::logic_error("batch output is unavailable");
        const auto& sample = work.sample();
        std::vector<std::int64_t> candidates;
        if (!sample.tokens.empty())
            candidates = sample.tokens;
        if (candidates.empty())
            candidates.push_back(sample.token);
        work.delta = work.output->append(candidates);
        auto& request = *work.request;
        request.history.insert(request.history.end(), work.delta->token_ids.begin(), work.delta->token_ids.end());
        operations.accept(work.request, sample,
                          std::span<const std::int64_t>(work.delta->token_ids.data(), work.delta->token_ids.size()));
        if (!work.delta->token_ids.empty())
            request.pending_token = work.delta->token_ids.back();
        request.produced += static_cast<std::int32_t>(work.delta->token_ids.size());
        if (report_stats)
            operations.report(work.request, *work.output);
    }
    void recover(std::exception_ptr error) {
        State failed;
        for (const auto& [id, work] : requests) {
            work->failure = error;
            work->prefill.reset();
            work->decode = work->active = false;
            failed.prefilling.push_back(work->request);
        }
        state = {};
        try {
            operations.recover(failed);
        } catch (...) {
            rethrow_batch_cleanup(error, std::current_exception());
        }
    }
    void release(Work& work) {
        if (!requests.contains(work.request->id))
            return;
        try {
            if (work.active) {
                std::erase(state.active, work.request);
                operations.retire({work.request}, cache_position());
            } else if (!work.failure) {
                operations.suspend_decode();
                operations.discard_prefill(work.request);
                operations.resume_decode(cache_position());
            }
        } catch (...) {
            auto error = std::current_exception();
            try {
                recover(error);
            } catch (...) {
                error = std::current_exception();
            }
            requests.erase(work.request->id);
            std::rethrow_exception(error);
        }
        requests.erase(work.request->id);
    }

  public:
    void bind(Budget& budget) override { operations.bind(budget); }
    std::optional<std::size_t> warmup() override {
        if constexpr (requires { operations.warmup(prefill_chunk_size); })
            return operations.warmup(prefill_chunk_size);
        return std::nullopt;
    }
    bool accepts(const EngineRequest& request) const override {
        if constexpr (requires { operations.accepts(request); })
            return operations.accepts(request);
        return false;
    }
    bool empty() const noexcept { return requests.empty(); }
    void invalidate_runtime_policy() {
        if constexpr (requires { operations.invalidate_runtime_policy(); })
            operations.invalidate_runtime_policy();
    }
    void release_idle_buffers() override {
        if (!empty())
            throw std::runtime_error("cannot release active batch buffers");
        operations.suspend_decode();
    }
    bool release_idle_graph(Device device) override {
        if constexpr (requires { operations.release_idle_graph(device); })
            return operations.release_idle_graph(device);
        return false;
    }
    bool release_weight_graphs() override {
        if constexpr (requires { operations.release_weight_graphs(); })
            return operations.release_weight_graphs();
        return false;
    }
    template <class... Args>
    explicit ContinuousBatch(int64_t chunk_size, int64_t token_budget, Args&&... args)
        : prefill_chunk_size(std::min(chunk_size, token_budget)), prefill_token_budget(token_budget),
          operations(std::forward<Args>(args)...) {
        if (prefill_chunk_size <= 0)
            throw std::invalid_argument("continuous batching requires a positive prefill chunk");
    }

    /** Advance one batch request and retire it after its child generator is destroyed. */
    Generation generate(std::string id, InferenceRequest& input, InferenceOutput& output) override {
        if (output.stopped())
            co_return;
        auto work = std::make_shared<Work>();
        work->request = std::make_shared<Request>(std::move(id), input);
        if (!requests.emplace(work->request->id, work).second)
            throw std::invalid_argument("duplicate batch request id");
        ExecutionCleanup cleanup{output.cleanup_failure, [&] { release(*work); }};
        work->output = &output;
        work->request->prefill_cancelled = [&output] { return output.prefill_cancelled(); };
        const auto reused = operations.prepare(work->request);
        require_cached_prefix(input.cache_plan.minimum_cached_tokens, static_cast<std::size_t>(reused));
        output.metrics.cached_tokens = static_cast<std::size_t>(reused);
        const auto prompt_tokens = static_cast<int64_t>(input.prompt.size());
        const auto prefix = std::clamp(operations.prefix_tokens(work->request), int64_t{0}, prompt_tokens);
        const auto system =
            static_cast<int64_t>(std::min(input.cache_plan.system_prefix_tokens, static_cast<std::size_t>(prefix)));
        constexpr bool has_custom_decode = requires {
            operations.generate_decode(work->request, output, std::function<void()>{}, std::function<bool()>{},
                                       std::function<void()>{});
        };
        double elapsed = 0.0;
        auto offset = reused;
        while (offset < prompt_tokens && !output.stopped()) {
            const auto end = offset < system ? system : offset < prefix ? prefix : prompt_tokens;
            auto chunk = operations.prefill_chunk(work->request, next_prefill_chunk(end, offset, prefill_chunk_size));
            work->schedule_prefill(chunk);
            co_yield StepState::advanced;
            while (!work->ready() && !output.stopped())
                co_yield StepState::waiting;
            if (output.stopped())
                break;
            {
                PrefillActivity activity;
                elapsed += work->sample().timing.llm_ms;
            }
            // Admission may shorten a queued chunk after another lane grows.
            offset = work->request->prefill_offset;
            co_yield PrefillProgress{{static_cast<std::size_t>(offset - reused), elapsed, 0.0, elapsed},
                                     false,
                                     !has_custom_decode && offset == prompt_tokens};
        }
        if (!output.stopped()) {
            bool generated = false;
            if constexpr (has_custom_decode) {
                auto generation = operations.generate_decode(
                    work->request, output, [&work] { work->schedule_decode(); }, [&work] { return work->ready(); },
                    [&work] { (void)work->sample(); });
                if (generation) {
                    generated = true;
                    work->custom = true;
                    while (auto step = generation->next())
                        co_yield std::move(step);
                }
            }
            if (!generated) {
                publish(*work);
                while (work->delta) {
                    auto delta = std::move(*work->delta);
                    work->delta.reset();
                    co_yield std::move(delta);
                    if (output.stopped())
                        break;
                    // The scheduler can execute this newly queued work on its next pass.
                    work->schedule_decode();
                    co_yield StepState::advanced;
                    while (!work->ready() && !output.stopped())
                        co_yield StepState::waiting;
                    // A stopped output still has to publish the delta cached by
                    // step() once. release() handles a row with no delta.
                    if (!work->delta) {
                        if (output.stopped())
                            break;
                        (void)work->sample();
                        throw std::logic_error("batch decode produced no output delta");
                    }
                }
            }
        }
        auto tail = output.finish();
        if (!tail.diffs.empty())
            co_yield std::move(tail);
        work->request->completed = !output.result.cancelled;
        cleanup.finish();
    }

    void step(const std::vector<std::string>& eligible) override {
        using ProfileClock = std::chrono::steady_clock;
        const bool profile = environment_enabled("TYLOINFER_PROFILE_BATCH_STEPS", false);
        auto previous = profile ? ProfileClock::now() : ProfileClock::time_point{};
        const auto started = previous;
        double sync_ms = 0, decode_ms = 0, publish_ms = 0, report_ms = 0;
        std::int64_t emitted = 0, input_tokens = 0;
        const auto active_before = state.active.size();
        const auto elapsed = [&] {
            if (!profile)
                return 0.0;
            const auto now = ProfileClock::now();
            const auto ms = std::chrono::duration<double, std::milli>(now - previous).count();
            previous = now;
            return ms;
        };
        for (const auto& request : state.active) {
            const auto& work = *requests.at(request->id);
            request->eligible =
                work.decode && std::find(eligible.begin(), eligible.end(), request->id) != eligible.end();
        }
        auto prefill = requests.end();
        for (const auto& id : eligible) {
            auto it = requests.find(id);
            if (it != requests.end() && it->second->prefill) {
                prefill = it;
                break;
            }
        }
        const bool rows_ready = std::all_of(state.active.begin(), state.active.end(), [&](const auto& request) {
            return std::find(eligible.begin(), eligible.end(), request->id) == eligible.end() ||
                   requests.at(request->id)->decode;
        });
        // Let eligible peers consume their previous sample and schedule the
        // next decode before executing it. Otherwise staggered coroutines
        // alternate single-row decodes and never form a stable batch.
        const bool has_decode = rows_ready && std::any_of(state.active.begin(), state.active.end(),
                                                          [](const auto& request) { return request->eligible; });
        bool run_decode = has_decode && (prefill == requests.end() || decode_next);
        if constexpr (requires { operations.ready_decode(state, eligible); })
            run_decode = run_decode && operations.ready_decode(state, eligible);
        const auto prefill_limit = [&] {
            if constexpr (requires { operations.prefill_batch_limit(); })
                return operations.prefill_batch_limit();
            else
                return eligible.size();
        };
        // Restored peers and rows that just published progress queue their
        // spans later on this same pass. No sleep or extra admission window.
        if (!run_decode && prefill != requests.end() && eligible.size() > 1 && prefill_limit() > 1) {
            const auto& queued = *prefill->second->prefill;
            const bool joining = std::ranges::any_of(eligible, [&](const auto& id) {
                const auto it = requests.find(id);
                // Let a cold leader publish the shared prefix before followers restore it.
                if (it == requests.end())
                    return queued.offset > 0;
                const auto& work = *it->second;
                return !work.active && work.result && !work.failure && !work.prefill && !work.output->stopped();
            });
            if (joining)
                return;
        }
        bool prefilling_operation = false;
        bool decoding_operation = false;
        std::vector<std::shared_ptr<Work>> prefill_work;
        try {
            if constexpr (requires { operations.release_prefill_workspace(); })
                if (!run_decode && prefill == requests.end())
                    operations.release_prefill_workspace();
            if constexpr (requires { operations.synchronize(state); })
                operations.synchronize(state);
            sync_ms = elapsed();
            if (run_decode) {
                decoding_operation = true;
                auto decoded = operations.decode(state);
                decode_ms = elapsed();
                decoding_operation = false;
                for (const auto& request : state.active)
                    if (request->eligible) {
                        auto& work = *requests.at(request->id);
                        if (request->decode_failure) {
                            work.failure = request->decode_failure;
                            work.decode = false;
                            continue;
                        }
                        const auto produced = request->produced;
                        work.result = operations.sample(request, decoded);
                        if (!work.custom)
                            publish(work, false);
                        emitted += request->produced - produced;
                        request->cache_length = operations.cache_length(request);
                        work.decode = false;
                    }
                publish_ms = elapsed();
                for (const auto& request : state.active)
                    if (request->eligible) {
                        const auto& work = *requests.at(request->id);
                        if (!work.custom)
                            operations.report(request, *work.output);
                    }
                report_ms = elapsed();
            } else if (prefill != requests.end()) {
                prefill_work.push_back(prefill->second);
                using Item = std::pair<std::shared_ptr<Request>, PrefillChunk>;
                std::vector<Item> items{{prefill->second->request, *prefill->second->prefill}};
                auto budget = prefill_chunk_size;
                if constexpr (requires { operations.prefill_batch_limit(); })
                    budget = prefill_token_budget;
                if constexpr (requires { operations.prefill_batch_token_budget(); })
                    budget = std::min(budget, operations.prefill_batch_token_budget());
                auto remaining = budget - items.front().second.count;
                const auto limit = prefill_limit();
                for (const auto& id : eligible) {
                    auto it = requests.find(id);
                    if (it == requests.end() || !it->second->prefill ||
                        std::find(prefill_work.begin(), prefill_work.end(), it->second) != prefill_work.end())
                        continue;
                    const auto chunk = *it->second->prefill;
                    if (items.size() >= limit || chunk.count > remaining)
                        continue;
                    remaining -= chunk.count;
                    prefill_work.push_back(it->second);
                    items.emplace_back(it->second->request, chunk);
                }
                if constexpr (requires { operations.retain_prefill_workspace(false); }) {
                    const bool more_prefill = std::any_of(eligible.begin(), eligible.end(), [&](const auto& id) {
                        const auto it = requests.find(id);
                        return it != requests.end() && it->second->prefill &&
                               std::find(prefill_work.begin(), prefill_work.end(), it->second) == prefill_work.end();
                    });
                    operations.retain_prefill_workspace(more_prefill);
                }
                if constexpr (requires { operations.suspend_prefill(items.front().first); })
                    operations.suspend_prefill(items.size() == 1 ? items.front().first : nullptr);
                else
                    operations.suspend_decode();
                PrefillActivity prefill_activity;
                prefilling_operation = true;
                std::vector<PrefillBatchResult<Sample>> samples;
                const auto append = [&](auto result) {
                    if constexpr (requires {
                                      result.failure;
                                      result.sample;
                                  })
                        samples.push_back(std::move(result));
                    else
                        samples.push_back({std::move(result), {}});
                };
                const bool use_batch = items.size() > 1 || !requires { operations.prefill_batch_limit(); };
                if (use_batch) {
                    auto results = operations.prefill_batch(items);
                    for (auto& result : results)
                        append(std::move(result));
                }
                if (samples.empty()) {
                    auto& [request, chunk] = items.front();
                    append(operations.prefill(request, chunk));
                }
                prefilling_operation = false;
                if (samples.size() != items.size())
                    throw std::runtime_error("invalid packed prefill result count");
                for (std::size_t row = 0; row < items.size(); ++row) {
                    auto& work = *prefill_work[row];
                    auto& request = work.request;
                    auto& result = samples[row];
                    const auto chunk = items[row].second;
                    if (result.failure) {
                        work.failure = result.failure;
                        operations.discard_prefill(request);
                    } else {
                        request->prefill_offset = chunk.offset + chunk.count;
                        ++prefill_chunks;
                        if (request->prefill_offset == static_cast<int64_t>(request->prompt.size())) {
                            request->cache_length = request->prompt.size();
                            operations.activate(request, result.sample);
                            state.active.push_back(request);
                            work.active = true;
                            ++admissions;
                        } else
                            ++prefill_yields;
                        work.result = std::move(result.sample);
                    }
                    work.prefill.reset();
                }
                operations.resume_decode(cache_position());
                for (const auto& item : items)
                    input_tokens += item.second.count;
                for (std::size_t row = 0; row < samples.size(); ++row)
                    if (samples[row].publish_routes) {
                        const auto* output = prefill_work[row]->output;
                        samples[row].publish_routes(!samples[row].failure && output && !output->stopped());
                    }
            }
            decode_next = !decode_next;
        } catch (...) {
            if constexpr (requires { Ops::isolate_context_growth_failures; }) {
                bool capacity_failure = false;
                try {
                    throw;
                } catch (const InferenceInputError& error) {
                    capacity_failure = error.code == InferenceInputErrorCode::ContextLength;
                } catch (...) {
                }
                if (Ops::isolate_context_growth_failures && decoding_operation && capacity_failure) {
                    // Capacity checks run before numerical decode. Release the
                    // newest eligible request while preserving established rows.
                    const auto victim = std::find_if(state.active.rbegin(), state.active.rend(),
                                                     [](const auto& request) { return request->eligible; });
                    if (victim != state.active.rend()) {
                        auto request = *victim;
                        auto& work = *requests.at(request->id);
                        work.failure = std::current_exception();
                        work.decode = false;
                        std::erase(state.active, request);
                        try {
                            operations.retire({request}, cache_position());
                            work.active = false;
                            return;
                        } catch (...) {
                            const auto cleanup = std::current_exception();
                            const auto original = work.failure;
                            recover(original);
                            rethrow_batch_cleanup(original, cleanup);
                        }
                    }
                }
            }
            if constexpr (requires { Ops::isolate_prefill_failures; }) {
                if (Ops::isolate_prefill_failures && prefilling_operation && prefill != requests.end()) {
                    const auto error = std::current_exception();
                    try {
                        for (const auto& work : prefill_work) {
                            work->failure = error;
                            work->prefill.reset();
                            work->decode = false;
                            operations.discard_prefill(work->request);
                        }
                        operations.resume_decode(cache_position());
                        return;
                    } catch (...) {
                        recover(std::current_exception());
                        throw;
                    }
                }
            }
            const auto error = std::current_exception();
            if constexpr (requires { operations.recoverable_failure(error); }) {
                if (operations.recoverable_failure(error)) {
                    if (!run_decode && prefill != requests.end()) {
                        for (const auto& item : prefill_work) {
                            auto& work = *item;
                            work.failure = error;
                            work.prefill.reset();
                            work.decode = work.active = false;
                            std::erase(state.active, work.request);
                            operations.discard_prefill(work.request);
                        }
                        operations.resume_decode(cache_position());
                    } else
                        recover(error);
                    return;
                }
            }
            recover(error);
            throw;
        }
        if (profile && (run_decode || input_tokens)) {
            const auto finished = ProfileClock::now();
            std::fprintf(
                stderr,
                "runtime_batch_step_profile kind=%s active_before=%zu active_after=%zu input=%lld emitted=%lld "
                "start_us=%lld end_us=%lld total_ms=%.6f sync_ms=%.6f decode_ms=%.6f publish_ms=%.6f report_ms=%.6f\n",
                run_decode ? "decode" : "prefill", active_before, state.active.size(),
                static_cast<long long>(input_tokens), static_cast<long long>(emitted),
                static_cast<long long>(
                    std::chrono::duration_cast<std::chrono::microseconds>(started.time_since_epoch()).count()),
                static_cast<long long>(
                    std::chrono::duration_cast<std::chrono::microseconds>(finished.time_since_epoch()).count()),
                std::chrono::duration<double, std::milli>(finished - started).count(), sync_ms, decode_ms, publish_ms,
                report_ms);
        }
    }

    Metrics metrics() const override {
        auto result = operations.metrics();
        result.emplace_back("continuous_batching_active", double(state.active.size()));
        result.emplace_back("continuous_batching_prefilling", double(requests.size() - state.active.size()));
        result.emplace_back("continuous_batching_requests", double(admissions));
        result.emplace_back("continuous_batching_admissions", double(admissions));
        result.emplace_back("continuous_batching_prefill_chunks", double(prefill_chunks));
        result.emplace_back("continuous_batching_prefill_yields", double(prefill_yields));
        return result;
    }
};
} // namespace tyloi::engine
