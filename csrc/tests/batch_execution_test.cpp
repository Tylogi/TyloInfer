#include "tests/support/check.h"
#include "engine/generation/batch/batch.h"
#include "engine/models/batch.h"
#include "engine/generation/mtp/policy.h"
#include "engine/backends/cuda/executor/graph/shared.h"

#include <algorithm>
#include <initializer_list>
#include <utility>

using tyloi::test::require;

namespace {
void check_shared_graph_lifetime() {
    struct Resource {
        explicit Resource(int& retired) : retired(retired) {}
        ~Resource() { ++retired; }
        int& retired;
        struct Window {
            std::shared_ptr<int> packet = std::make_shared<int>();
            void share_pool(Window& other) { packet = other.packet; }
        } window;
    };
    using Owner = tyloi::cuda::SharedGraphOwner<Resource>;
    int retired = 0;
    Owner surviving;
    auto binding = surviving.make_serial_variant(retired);
    std::shared_ptr<Owner::Binding> next;
    const auto packet = binding->resource->window.packet;
    {
        Owner departing;
        surviving.bind(binding);
        departing.bind(binding);
        next = surviving.make_serial_variant(retired);
        require(next->resource->window.packet == packet);
        require(binding->resource && retired == 0);
    }
    require(!binding->resource && retired == 1);
    require(next->resource->window.packet == packet);
    surviving.bind(next);
    auto replacement = surviving.make_serial_variant(retired);
    require(replacement->resource->window.packet == packet);
    surviving.bind(replacement);
    surviving.clear();
    require(!next->resource && !replacement->resource && retired == 3);
    surviving.clear();
    require(retired == 3);
    auto independent = surviving.make_serial_variant(retired);
    require(independent->resource->window.packet != packet);
    surviving.bind(independent);
    surviving.clear();
    require(!independent->resource && retired == 4);
}

using namespace tyloi::engine;
using Row = std::shared_ptr<BatchRequest>;

struct BatchLog {
    enum class Failure { none, prefill_row, prefill_group, decode_growth, raw_growth, invalid_logits, numerical };
    Failure failure = Failure::none;
    bool fail_retire = false, fail_recover = false;
    std::int64_t admission_limit = 0;
    std::vector<std::vector<std::string>> decode;
    std::vector<std::size_t> prefill_widths;
    std::vector<std::pair<std::string, std::int64_t>> prefill;
    std::vector<std::pair<std::string, bool>> published;
    std::vector<std::string> discarded, retired;
};

struct NumericalOps {
    using Request = BatchRequest;
    using Sample = tyloi::models::BatchSample;
    using State = BatchState<Request>;
    static constexpr bool isolate_prefill_failures = true;
    static constexpr bool isolate_context_growth_failures = true;
    explicit NumericalOps(BatchLog& log) : log(log) {}

    BatchLog& log;
    void bind(Budget&) {}
    std::int64_t prepare(const Row& row) { return row->prefill_offset = row->id == "restored" ? 2 : 0; }
    std::int64_t prefix_tokens(const Row& row) const {
        return row->id == "restored" ? 4 : row->cache_plan.stable_prefix_tokens;
    }
    PrefillChunk prefill_chunk(const Row&, PrefillChunk chunk) const { return chunk; }
    void suspend_decode() {}
    void resume_decode(std::int64_t) {}
    void activate(const Row&, const Sample&) {}
    void discard_prefill(const Row& row) { log.discarded.push_back(row->id); }
    void retire(const std::vector<Row>& rows, std::int64_t) {
        if (std::exchange(log.fail_retire, false))
            throw std::runtime_error("injected retire failure");
        for (const auto& row : rows)
            log.retired.push_back(row->id);
    }
    Sample prefill(const Row& row, PrefillChunk& chunk) {
        require(chunk.offset == row->prefill_offset);
        if (row->prefill_cancelled())
            throw std::runtime_error("prefill cancelled");
        if (log.admission_limit && chunk.count > log.admission_limit) {
            chunk.count = log.admission_limit;
            chunk.last = false;
        }
        log.prefill.emplace_back(row->id, chunk.offset);
        return {.token = 10, .timing = {std::size_t(chunk.count), 1, 0, 1}};
    }
    std::vector<PrefillBatchResult<Sample>> prefill_batch(std::vector<std::pair<Row, PrefillChunk>>& chunks) {
        log.prefill_widths.push_back(chunks.size());
        std::vector<PrefillBatchResult<Sample>> results;
        for (auto& [row, chunk] : chunks) {
            auto publish = [this, id = row->id](bool commit) { log.published.emplace_back(id, commit); };
            if (row->id == "pressure" && log.failure == BatchLog::Failure::prefill_group)
                throw InferenceInputError(InferenceInputErrorCode::ContextLength, "prefill limit");
            if (row->id == "pressure" && log.failure == BatchLog::Failure::prefill_row)
                results.push_back({{},
                                   std::make_exception_ptr(
                                       InferenceInputError(InferenceInputErrorCode::ContextLength, "prefill limit")),
                                   std::move(publish)});
            else
                results.push_back({prefill(row, chunk), {}, std::move(publish)});
        }
        return results;
    }
    int decode(State& state) {
        auto& ids = log.decode.emplace_back();
        for (const auto& row : state.active)
            if (row->eligible)
                ids.push_back(row->id);
        if (log.failure == BatchLog::Failure::decode_growth && ids.size() > 1)
            throw InferenceInputError(InferenceInputErrorCode::ContextLength, "decode limit");
        batch_decode_admission([&] {
            if (log.failure == BatchLog::Failure::raw_growth && ids.size() > 1)
                throw tyloi::engine::ResourceExhausted("injected raw capacity");
        });
        if (log.failure == BatchLog::Failure::invalid_logits)
            for (const auto& row : state.active)
                if (row->eligible && row->id == "pressure")
                    row->decode_failure = std::make_exception_ptr(mtp::InvalidLogits("invalid target"));
        if (log.failure == BatchLog::Failure::numerical && ids.size() > 1)
            throw tyloi::engine::ResourceExhausted("injected execution failure");
        return 0;
    }
    Sample sample(const Row& row, int) {
        const auto next = row->pending_token + 1;
        if (row->id == "speculative")
            return {.tokens = {next, next + 1, next + 2}};
        return {.token = next};
    }
    void accept(const Row& row, const Sample&, std::span<const std::int64_t> tokens) {
        require(!tokens.empty());
        require(row->history.back() == tokens.back());
        require(tokens.size() <= std::size_t(row->generation_limit - row->produced));
    }
    void report(const Row&, InferenceOutput&) {}
    std::int64_t cache_length(const Row& row) { return row->prompt.size() + row->produced; }
    void recover(State&) {
        if (std::exchange(log.fail_recover, false))
            throw std::runtime_error("injected recovery failure");
    }
    Metrics metrics() const { return {}; }
};

using BatchHarness = ContinuousBatch<NumericalOps>;

class Lane {
    static InferenceRequest request(int prompt, int max_tokens) {
        InferenceRequest value;
        value.prompt.assign(prompt, 1);
        value.sampling.max_tokens = max_tokens;
        return value;
    }

  public:
    Lane(BatchHarness& batch, std::string id, int prompt = 2, int limit = 5)
        : id(std::move(id)), input(request(prompt, limit)), output(input, nullptr, this->id),
          generation(batch.generate(this->id, input, output)) {}
    void advance() {
        if (done)
            return;
        try {
            auto step = generation.next();
            done = !step;
            if (step.value)
                if (const auto* delta = std::get_if<OutputDelta>(&*step.value))
                    tokens.insert(tokens.end(), delta->token_ids.begin(), delta->token_ids.end());
        } catch (const mtp::InvalidLogits&) {
            failed = done = true;
        } catch (const InferenceInputError& error) {
            require(error.code == InferenceInputErrorCode::ContextLength);
            failed = done = true;
        }
    }
    std::string id;
    InferenceRequest input;
    InferenceOutput output;
    Generation generation;
    std::vector<std::int64_t> tokens;
    bool done = false, failed = false;
};

void tick(BatchHarness& batch, std::initializer_list<Lane*> lanes) {
    std::vector<std::string> eligible;
    for (auto* lane : lanes)
        if (!lane->done)
            eligible.push_back(lane->id);
    batch.step(eligible);
    for (auto* lane : lanes)
        lane->advance();
}

void check_staggered_prefill() {
    BatchLog log;
    BatchHarness batch(8, 8, log);
    Lane a(batch, "cold", 6), b(batch, "second"), c(batch, "third");
    a.input.cache_plan.stable_prefix_tokens = 4;
    tick(batch, {&a});
    tick(batch, {&a, &b, &c});
    for (int step = 0; step < 32 && !batch.empty(); ++step)
        tick(batch, {&a, &b, &c});
    require(a.done && b.done && c.done && batch.empty());
    require((log.prefill_widths == std::vector<std::size_t>{1, 3}));
    require(a.tokens == b.tokens && b.tokens == c.tokens && a.tokens.size() == 5);
}

void check_restored_leader() {
    BatchLog log;
    BatchHarness batch(8, 8, log);
    Lane a(batch, "restored", 4), b(batch, "second"), c(batch, "third");
    tick(batch, {&a});
    for (int step = 0; step < 32 && !batch.empty(); ++step)
        tick(batch, {&a, &b, &c});
    require(a.done && b.done && c.done && batch.empty());
    require((log.prefill_widths == std::vector<std::size_t>{3}));
    require(a.tokens == b.tokens && b.tokens == c.tokens && a.tokens.size() == 5);
}

void check_shortened_admission() {
    BatchLog log{.admission_limit = 3};
    BatchHarness batch(8, 8, log);
    Lane lane(batch, "resized", 8, 3);
    for (int step = 0; step < 30 && !lane.done; ++step)
        tick(batch, {&lane});
    require(lane.done && !lane.failed && batch.empty());
    require((log.prefill == decltype(log.prefill){{"resized", 0}, {"resized", 3}, {"resized", 6}}));
    require((lane.tokens == std::vector<std::int64_t>{10, 11, 12}));
}

void check_staggered_decode() {
    BatchLog log;
    BatchHarness batch(2, 4, log);
    Lane a(batch, "ordinary", 2, 8), b(batch, "speculative", 6, 5);
    for (int step = 0; step < 20 && a.tokens.empty(); ++step)
        tick(batch, {&a});
    require((a.tokens == std::vector<std::int64_t>{10} && b.tokens.empty()));
    const auto began = a.tokens.size();
    for (int step = 0; step < 20 && b.tokens.empty(); ++step)
        tick(batch, {&b});
    require((b.tokens == std::vector<std::int64_t>{10} && a.tokens.size() == began));
    for (int step = 0; step < 40 && !batch.empty(); ++step)
        tick(batch, {&a, &b});
    require(batch.empty() && log.retired.size() == 2);
    require((a.tokens == std::vector<std::int64_t>{10, 11, 12, 13, 14, 15, 16, 17}));
    require((b.tokens == std::vector<std::int64_t>{10, 11, 12, 13, 14}));
    require(std::ranges::count(log.decode, std::vector<std::string>{"ordinary", "speculative"}) == 2);
}

void check_packed_failure(BatchLog::Failure failure) {
    BatchLog log{.failure = failure};
    BatchHarness batch(4, 4, log);
    Lane a(batch, "restored", 5), b(batch, "pressure");
    a.input.cache_plan.minimum_cached_tokens = 2;
    for (int step = 0; step < 40 && (!a.done || !b.done); ++step)
        tick(batch, {&a, &b});
    const bool whole_group = failure == BatchLog::Failure::prefill_group;
    require(batch.empty() && a.failed == whole_group && b.failed);
    require(b.tokens.empty() && a.tokens.size() == (whole_group ? 0 : 5));
    require((log.discarded ==
             (whole_group ? std::vector<std::string>{"restored", "pressure"} : std::vector<std::string>{"pressure"})));
    require((log.prefill.front() == std::pair<std::string, std::int64_t>{"restored", 2}));
    if (whole_group)
        require(log.published.empty());
    else
        require((log.published == std::vector<std::pair<std::string, bool>>{
                                      {"restored", true}, {"pressure", false}, {"restored", true}}));
}

void check_isolated_decode_failure(BatchLog::Failure failure) {
    BatchLog log{.failure = failure};
    BatchHarness batch(2, 4, log);
    Lane a(batch, "survivor"), b(batch, "pressure");
    for (int step = 0; step < 40 && (!a.done || !b.done); ++step)
        tick(batch, {&a, &b});
    require(batch.empty() && !a.failed && b.failed);
    require((a.tokens == std::vector<std::int64_t>{10, 11, 12, 13, 14}));
    require((b.tokens == std::vector<std::int64_t>{10}));
    require((log.retired == std::vector<std::string>{"pressure", "survivor"}));
    log.failure = BatchLog::Failure::none;
    Lane next(batch, "next");
    for (int step = 0; step < 40 && !next.done; ++step)
        tick(batch, {&next});
    require(batch.empty() && !next.failed && next.tokens.size() == 5);
}

void check_decode_failure_boundary(bool cleanup_failure, bool recovery_failure = false) {
    BatchLog log{.failure = cleanup_failure ? BatchLog::Failure::raw_growth : BatchLog::Failure::numerical};
    log.fail_retire = cleanup_failure;
    log.fail_recover = recovery_failure;
    BatchHarness batch(2, 4, log);
    Lane a(batch, "survivor"), b(batch, "pressure");
    bool caught = false;
    for (int step = 0; step < 40 && !caught; ++step) {
        try {
            tick(batch, {&a, &b});
        } catch (const std::exception& error) {
            caught = true;
            if (!cleanup_failure) {
                require(dynamic_cast<const tyloi::engine::ResourceExhausted*>(&error));
                require(std::string(error.what()) == "injected execution failure");
            } else {
                require(std::string(error.what())
                            .find(recovery_failure ? "injected recovery failure" : "injected retire failure") !=
                        std::string::npos);
                require(std::string(error.what()).find("initial failure: ") != std::string::npos);
                require(std::string(error.what()).find("injected raw capacity") != std::string::npos);
                bool original = false;
                try {
                    std::rethrow_if_nested(error);
                } catch (const InferenceInputError& source) {
                    original = source.code == InferenceInputErrorCode::ContextLength &&
                               std::string(source.what()).find("injected raw capacity") != std::string::npos;
                }
                require(original);
            }
        }
    }
    require(caught);
    a.generation = {};
    b.generation = {};
    require(batch.empty());
}

void check_cancel_during_prefill() {
    BatchLog log;
    BatchHarness batch(2, 4, log);
    Lane a(batch, "cancelled", 6), b(batch, "survivor");
    a.output.poll_cancellation = [&] { a.output.result.cancelled = true; };
    for (int step = 0; step < 20 && !a.done; ++step)
        tick(batch, {&a});
    require(a.done && !a.failed && a.tokens.empty() && batch.empty());
    require((log.discarded == std::vector<std::string>{"cancelled"}));
    for (int step = 0; step < 20 && !b.done; ++step)
        tick(batch, {&b});
    require(b.done && !b.failed && !b.tokens.empty() && batch.empty());
}

void check_cancel_paused_lane() {
    BatchLog log;
    BatchHarness batch(2, 4, log);
    Lane a(batch, "cancelled"), b(batch, "survivor");
    for (int step = 0; step < 20 && (a.tokens.empty() || b.tokens.empty()); ++step)
        tick(batch, {&a, &b});
    const auto emitted = a.tokens;
    require(!emitted.empty() && !b.tokens.empty());
    a.output.result.cancelled = true;
    a.advance();
    for (int step = 0; step < 20 && !b.done; ++step)
        tick(batch, {&b});
    require(batch.empty() && a.done && b.done && !b.failed);
    require(a.tokens == emitted && b.tokens.size() == 5);
    require((log.retired == std::vector<std::string>{"cancelled", "survivor"}));
}

void check_graph_capture_runway() {
    using tyloi::models::BatchRow;
    BatchRow rows[]{{.remaining = 5, .eligible = true}, {.remaining = 1, .eligible = false}};
    require(!tyloi::models::batch_graph_has_runway(rows, 16));
    rows[0].short_continuation = true;
    require(tyloi::models::batch_graph_has_runway(rows, 16));
    rows[0].remaining = 1;
    require(!tyloi::models::batch_graph_has_runway(rows, 16));
    rows[0].remaining = 2;
    rows[1].eligible = true;
    require(!tyloi::models::batch_graph_has_runway(rows, 16));
}

void check_compatible_verification_groups() {
    using tyloi::models::verification_group_size;
    using tyloi::models::VerificationRow;
    std::vector<VerificationRow> rows{{{30, 31, 32}, 7}, {{10}, 1}, {{40, 41, 42}, 3}, {{20}, 4}};
    require(verification_group_size(rows) == 1);
    std::stable_sort(rows.begin(), rows.end(),
                     [](const auto& left, const auto& right) { return left.tokens.size() < right.tokens.size(); });
    const std::span<const VerificationRow> packed(rows);
    require(verification_group_size(packed) == 2);
    require(verification_group_size(packed.subspan(2)) == 2);
    require(verification_group_size(packed.last(0)) == 0);
    require(rows[0].tokens.front() == 10 && rows[1].tokens.front() == 20);
    require(rows[2].tokens.front() == 30 && rows[3].tokens.front() == 40);

    rows.erase(rows.begin());
    require(verification_group_size(rows) == 1);
    require(verification_group_size(std::span<const VerificationRow>(rows).subspan(1)) == 2);
    require(rows[1].remaining == 7 && rows[2].remaining == 3);
    rows[2].tokens.resize(2);
    require(verification_group_size(std::span<const VerificationRow>(rows).subspan(1)) == 1);
}
} // namespace

int main() {
    check_shared_graph_lifetime();
    check_staggered_prefill();
    check_restored_leader();
    check_shortened_admission();
    check_staggered_decode();
    check_packed_failure(BatchLog::Failure::prefill_row);
    check_packed_failure(BatchLog::Failure::prefill_group);
    check_isolated_decode_failure(BatchLog::Failure::decode_growth);
    check_isolated_decode_failure(BatchLog::Failure::raw_growth);
    check_isolated_decode_failure(BatchLog::Failure::invalid_logits);
    check_decode_failure_boundary(false);
    check_decode_failure_boundary(true);
    check_decode_failure_boundary(true, true);
    check_cancel_during_prefill();
    check_cancel_paused_lane();
    check_graph_capture_runway();
    check_compatible_verification_groups();
}
