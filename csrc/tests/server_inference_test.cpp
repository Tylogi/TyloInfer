#include "server_inference_fixture.h"

#include "api/http.h"
#include "auth/auth.h"
#include "components/error.h"
#include "engine/models/source/model.h"
#include "engine/requests/hf_tokenizer.h"
#include "engine/requests/tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>

namespace {
using namespace server_test::inference_fixture;

void tokenizer_checks(const fs::path& root) {
    write_file(root / "tokenizer.json", R"({"model":{"type":"BPE","vocab":{"h":0,"i":1,"hi":2},"merges":[["h","i"]]},"added_tokens":[{"id":3,"content":"<eos>","special":true},{"id":4,"content":"<end>","special":true}]})");
    write_file(root / "generation_config.json", R"({"eos_token_id":[3,4]})");
    write_file(root / "chat_template.jinja", "{{ messages[0]['content'] }}");
    const auto read_tokenizer = [&] { return hf_tokenizer_gguf(*tyloi::open_model_source(root)); };
    MfqTokenizer tokenizer(read_tokenizer());
    CHECK(tokenizer.vocab_size() == 8 && tokenizer.eos_token() == 3);
    CHECK(tokenizer.is_eog(3) && tokenizer.is_eog(4));
    CHECK(tokenizer.tokenize("hi", true) == std::vector<std::int64_t>{2});
    CHECK(tokenizer.chat_template() == "{{ messages[0]['content'] }}");
    write_file(root / "generation_config.json", R"({"eos_token_id":[8]})");
    bool invalid = false;
    try { (void)read_tokenizer(); } catch (const std::exception&) { invalid = true; }
    CHECK(invalid);
    write_file(root / "generation_config.json", R"({"eos_token_id":[3,4]})");
    write_file(root / "tokenizer.json", R"({"model":{"type":"BPE","vocab":{"h":2000001},"merges":[]}})");
    invalid = false;
    try { (void)read_tokenizer(); } catch (const std::exception&) { invalid = true; }
    CHECK(invalid);
    fs::remove(root / "generation_config.json");
    fs::remove(root / "chat_template.jinja");
    fixture_model(root);
}

void module_checks() {
    server_test::job_fixture::Directory directory;
    Storage storage(directory.root / "models.sqlite3");
    fixture_model(directory.root / "model");
    write_file(directory.root / "model" / "generation_config.json",
        R"({"eos_token_id":[3,4],"temperature":0.23,"top_k":7,"max_new_tokens":73})");
    ModelCatalog catalog({directory.root});
    const auto artifact = catalog.list(true).at(0);
    CHECK(artifact.complete && artifact.error.empty() && artifact.context_capacity == 8192);
    EngineInstances unavailable(catalog, storage, {});
    CHECK(!unavailable.support(artifact).supported);
    CHECK(catalog.list(false).at(0).complete);

    auto state = std::make_shared<LoadCounters>();
    tyloi::server::LoadOptions received;
    int loads = 0;
    bool reject_support = false;
    std::function<void()> during_load;
    EngineFactory factory;
    factory.backend = "fixture";
    factory.d1_decisions = true;
    factory.unavailable_reason = [&](const tyloi::ModelSource&) -> std::string {
        if (reject_support) throw std::runtime_error("fixture support unavailable");
        return {};
    };
    factory.load = [&](const fs::path&, const tyloi::server::LoadOptions& options) -> std::unique_ptr<Engine> {
        ++loads; received = options;
        auto engine = std::make_unique<LoadFixture>(options.context_size ? options.context_size : 128, state);
        if (options.context_size == 13) throw std::runtime_error("fixture load failure after allocation");
        if (during_load) during_load();
        return engine;
    };
    EngineInstances models(catalog, storage, factory);
    auto d1 = artifact;
    d1.architecture = "lfm3_d1";
    CHECK(d1.format == "hf" && fs::is_regular_file(d1.path / "tokenizer.json"));
    CHECK(!fs::exists(d1.path / "tokenizer.gguf") && models.support(d1).supported);
    auto unsupported_factory = factory;
    unsupported_factory.d1_decisions = false;
    EngineInstances unsupported_decisions(catalog, storage, std::move(unsupported_factory));
    CHECK(!unsupported_decisions.support(d1).supported);
    reject_support = true;
    CHECK(!models.support(artifact).supported);
    CHECK(catalog.list(false).at(0).error.empty());
    reject_support = false;
    CHECK(models.support(artifact).supported);
    model_error("invalid_request", [&] { models.load(artifact.id, {-1}); });
    model_error("invalid_request", [&] { models.load(artifact.id, {8193}); });
    std::atomic<bool> cancelled{true};
    model_error("model_load_cancelled", [&] { models.load(artifact.id, {}, {&cancelled}); });
    CHECK(loads == 0);
    try { models.load(artifact.id, {13}); CHECK(false); }
    catch (const std::runtime_error& error) { CHECK(std::string(error.what()) == "fixture load failure after allocation"); }
    CHECK(state->alive == 0 && state->cleaned == 1 && models.list().empty());

    cancelled = false;
    during_load = [&] { cancelled = true; };
    model_error("model_load_cancelled", [&] { models.load(artifact.id, {}, {&cancelled}); });
    CHECK(state->alive == 0 && state->cleaned == 2 && models.list().empty());
    during_load = {};
    cancelled = false;
    try {
        models.load(artifact.id, {}, {nullptr, [](LoadControl::Phase phase) {
            if (phase == LoadControl::Phase::initializing) throw std::runtime_error("fixture progress failure");
        }});
        CHECK(false);
    } catch (const std::runtime_error& error) { CHECK(std::string(error.what()) == "fixture progress failure"); }
    CHECK(state->alive == 0 && models.list().empty());

    std::promise<void> entered, release;
    auto ready = entered.get_future();
    auto gate = release.get_future().share();
    during_load = [&] { entered.set_value(); CHECK(gate.wait_for(5s) == std::future_status::ready); };
    auto loading = std::async(std::launch::async, [&] {
        model_error("model_load_cancelled", [&] { models.load(artifact.id, {}, {&cancelled}); });
    });
    CHECK(ready.wait_for(5s) == std::future_status::ready);
    model_error("model_operation_busy", [&] { models.load(artifact.id); });
    model_error("model_operation_busy", [&] { models.unload("missing"); });
    CHECK(models.list().empty());
    cancelled = true;
    release.set_value();
    CHECK(loading.wait_for(5s) == std::future_status::ready); loading.get();
    CHECK(state->alive == 0 && models.list().empty());
    during_load = {};
    cancelled = false;

    std::vector<LoadControl::Phase> phases;
    auto loaded = models.load(artifact.id, {}, {&cancelled, [&](LoadControl::Phase phase) { phases.push_back(phase); }});
    CHECK(received.context_size == 0 && phases.size() == 3);
    CHECK(loaded.state == InstanceInfo::State::loaded);
    auto instance = models.get(loaded.id);
    CHECK(std::abs(instance->sampling().temperature - 0.23) < 1e-12);
    CHECK(instance->sampling().top_k == 7 && instance->sampling().max_tokens == 73);
    auto input = [] { InferenceInput value; value.chat = false; value.prompt = "slow"; return value; };
    auto request = instance->submit({"direct-cancel", input()});
    model_error("model_busy", [&] { models.unload(loaded.id); });
    CHECK(instance->cancel("direct-cancel"));
    int terminals = 0;
    const auto deadline = Clock::now() + 5s;
    while (!terminals && Clock::now() < deadline)
        for (const auto& event : request->wait_for(100ms)) {
            CHECK(event.id == "direct-cancel");
            if (terminal(event.data)) { ++terminals; CHECK(std::holds_alternative<Cancelled>(event.data)); }
        }
    CHECK(terminals == 1 && request->done());
    request.reset();
    request = instance->submit({"abandoned", input()});
    request.reset();
    const auto abandoned = Clock::now() + 5s;
    while (instance->snapshot().execution.requests && Clock::now() < abandoned) std::this_thread::sleep_for(1ms);
    CHECK(instance->snapshot().execution.requests == 0);
    instance.reset();
    models.unload(loaded.id);
    CHECK(models.list().empty() && state->alive == 0);

    std::weak_ptr<EngineInstance> retained;
    {
        EngineInstances owner(catalog, storage, factory);
        const auto info = owner.load(artifact.name);
        auto instance = owner.get(info.id);
        retained = instance;
        request = instance->submit({"outlives-owner", input()});
        owner.unload(info.id, true);
        CHECK(owner.list().empty());
    }
    CHECK(!retained.expired());
    const auto events = request->wait_for(100ms);
    CHECK(std::count_if(events.begin(), events.end(), [](const auto& event) { return terminal(event.data); }) == 1);
    CHECK(std::holds_alternative<Cancelled>(events.back().data));
    request.reset();
    CHECK(retained.expired() && state->alive == 0);

    Authentication auth(storage, directory.root / "auth" / "policy.json", "root-key", true);
    const auto created = auth.create_key({{"name", "transaction"}, {"scopes", {"inference"}}});
    const auto key_id = created["key"]["id"].get<std::string>(), token = created["token"].get<std::string>();
    auth.require(token, Scope::inference);
    try { auth.require(token, Scope::admin); CHECK(false); }
    catch (const AuthError& error) { CHECK(error.kind == AuthError::forbidden); }
    {
        auto access = storage.access();
        sqlite::execute(access.database, "UPDATE api_keys SET scopes_json='invalid'");
    }
    try { auth.rotate_key(key_id); CHECK(false); }
    catch (const Json::parse_error&) {}
    {
        auto access = storage.access();
        sqlite::execute(access.database, "UPDATE api_keys SET scopes_json='[\"inference\"]'");
    }
    auth.require(token, Scope::inference);
    CHECK(auth.list_keys()["data"][0]["prefix"] == created["key"]["prefix"]);
}

void multi_instance_checks() {
    server_test::job_fixture::Directory directory;
    Storage storage(directory.root / "models.sqlite3");
    for (const auto* name : {"alpha", "beta", "broken"}) fixture_model(directory.root / name);
    ModelCatalog catalog({directory.root});
    auto alpha_state = std::make_shared<LoadCounters>(), beta_state = std::make_shared<LoadCounters>();
    EngineFactory factory;
    factory.backend = "fixture";
    factory.unavailable_reason = [](const tyloi::ModelSource&) { return std::string(); };
    factory.load = [&](const fs::path& path, const tyloi::server::LoadOptions&) -> std::unique_ptr<Engine> {
        auto engine = std::make_unique<LoadFixture>(128, path.filename() == "alpha" ? alpha_state : beta_state);
        if (path.filename() == "broken") throw MfqResourceExhausted("fixture load budget exhausted");
        return engine;
    };
    EngineInstances models(catalog, storage, factory);
    auto alpha = models.load("alpha"), beta = models.load("beta");
    CHECK(models.list().size() == 2 && alpha.id != beta.id);
    auto a = models.get(alpha.id), b = models.get(beta.id);
    CHECK(a == models.get(alpha.artifact_id) && a == models.get("alpha"));
    CHECK(b == models.get(beta.artifact_id) && b == models.get("beta"));
    const auto input = [](std::string prompt) { InferenceInput value; value.chat = false; value.prompt = std::move(prompt); return value; };
    auto first = a->submit({"same-request-id", input("slow")});
    auto second = b->submit({"same-request-id", input("slow")});
    CHECK(a->cancel("same-request-id"));
    expect_terminal<Cancelled>(first);
    CHECK(b->snapshot().state == InstanceInfo::State::loaded && b->snapshot().execution.requests == 1);
    model_error("model_busy", [&] { models.unload(beta.id); });
    models.unload(alpha.id);
    first.reset(); a.reset();
    CHECK(models.list().size() == 1 && models.get("beta") == b);
    try { models.load("broken"); CHECK(false); }
    catch (const MfqResourceExhausted&) {}
    CHECK(models.list().size() == 1 && b->snapshot().execution.requests == 1);

    alpha = models.load("alpha"); a = models.get(alpha.id);
    first = a->submit({"execution-failure", input("fail")});
    expect_terminal<Failed>(first);
    const auto failed = Clock::now() + 5s;
    while (a->snapshot().state != InstanceInfo::State::failed && Clock::now() < failed) std::this_thread::sleep_for(1ms);
    CHECK(a->snapshot().state == InstanceInfo::State::failed);
    CHECK(b->snapshot().state == InstanceInfo::State::loaded && b->snapshot().execution.requests == 1);
    models.unload(alpha.id, true);
    first.reset(); a.reset();
    alpha = models.load("alpha"); a = models.get(alpha.id);
    first = a->submit({"force-unload", input("slow")});
    models.unload(alpha.id, true);
    expect_terminal<Cancelled>(first);
    CHECK(b->snapshot().state == InstanceInfo::State::loaded && b->snapshot().execution.requests == 1);
    first.reset(); a.reset();
    CHECK(b->cancel("same-request-id"));
    expect_terminal<Cancelled>(second);
    second = b->submit({"still-usable", input("hi")});
    expect_terminal<Completed>(second);
    second = b->submit({"shutdown-survivor", input("slow")});

    alpha = models.load("alpha"); a = models.get(alpha.id);
    models.request_stop();
    CHECK(models.get("alpha") == a && models.get("beta") == b);
    model_error("model_stopping", [&] { b->submit({"after-stop", input("slow")}); });
    models.shutdown();
    CHECK(models.list().empty());
    expect_terminal<Cancelled>(second);
    CHECK(b->snapshot().execution.requests == 0);
    model_error("model_not_loaded", [&] { models.get(beta.id); });
    model_error("server_stopping", [&] { models.load("beta"); });
}

void residency_checks() {
    server_test::job_fixture::Directory directory; fixture_model(directory.root / "idle"); fixture_model(directory.root / "pinned");
    Storage storage(directory.root / "models.sqlite3");
    ModelCatalog catalog({directory.root});
    EngineFactory factory;
    factory.backend = "fixture";
    factory.unavailable_reason = [](const tyloi::ModelSource&) { return std::string(); };
    factory.load = [](const fs::path&, const tyloi::server::LoadOptions&) { return std::make_unique<LoadFixture>(128); };
    EngineInstances instances(catalog, storage, factory);
    const auto idle = instances.load("idle", {}, {}, {false, 1s});
    const auto pinned = instances.load("pinned", {}, {}, {true, {}});
    auto model = instances.get(idle.id);
    InferenceInput input; input.chat = false; input.prompt = "slow";
    auto request = model->submit({"active", input});
    std::this_thread::sleep_for(1100ms);
    instances.reap_idle(); CHECK(instances.list().size() == 2);
    CHECK(model->cancel("active")); expect_terminal<Cancelled>(request);
    std::this_thread::sleep_for(1100ms);
    instances.reap_idle();
    CHECK(instances.list().size() == 1 && instances.list()[0].id == pinned.id);
    model_error("model_not_loaded", [&] { instances.get(idle.id); });
    std::atomic<bool> scanning{true};
    auto scans = std::async(std::launch::async, [&] {
        while (scanning) { instances.reap_idle(); std::this_thread::yield(); }
    });
    try {
        for (int i = 0; i < 100; ++i) {
            const auto loaded = instances.load("idle");
            instances.unload(loaded.id);
        }
    } catch (...) { scanning = false; scans.get(); throw; }
    scanning = false; scans.get();
    instances.unload(pinned.id);
}

Json fresh_instance(Server& server, const std::string& id) {
    const auto after = Clock::now() + 2ms;
    const auto deadline = after + 5s;
    Json snapshot;
    while (Clock::now() < deadline) {
        const auto before_read = Clock::now();
        const auto instances = server.get("/api/runtime/instances").at("data");
        for (const auto& instance : instances) if (instance.at("instance_id") == id) {
            snapshot = instance;
            const auto age = instance.at("metrics_age_ms").get<std::int64_t>();
            CHECK(age >= 0);
            if (before_read - std::chrono::milliseconds(age) >= after) return instance;
        }
        std::this_thread::sleep_for(10ms);
    }
    throw std::runtime_error("native metrics did not refresh: " + snapshot.dump());
}

double byte_metric(const Json& instance, const char* name) {
    for (const auto& metric : instance.at("metrics")) if (metric.at(0) == name) {
        const auto value = metric.at(1).get<double>();
        CHECK(std::isfinite(value) && value >= 0);
        return value;
    }
    throw std::runtime_error(std::string("native resource metric is missing: ") + name);
}

void cuda_resource_checks(const fs::path& executable, const fs::path& model) {
    const auto load = [](Server& server, const std::string& artifact) {
        return server.complete(server.post("/api/models/load", {{"artifact_id", artifact}, {"requirements", {{"context_size", 512}}}}));
    };
    const auto rejected = [](const Json& job) {
        CHECK(job.at("status") == "failed" && job.at("result").is_null());
        CHECK(job.at("error").at("code") == "resource_exhausted");
        CHECK(job.at("error").at("retryable") == true);
    };
    {
        Server server(executable, false, "0.0625");
        const auto artifact = register_checkpoint(server, model, "limited");
        for (int attempt = 0; attempt < 2; ++attempt) {
            rejected(load(server, artifact));
            CHECK(server.get("/api/runtime/instances").at("data").empty());
            CHECK(server.get("/health").at("status") == "ok");
        }
        server.process->close_input(); CHECK(server.process->wait() == 0);
    }
    Server server(executable, false, "2");
    const auto alpha_artifact = register_checkpoint(server, model, "alpha");
    std::vector<std::string> rejected_artifacts;
    for (const auto* name : {"beta", "gamma", "delta"}) rejected_artifacts.push_back(register_checkpoint(server, model, name));
    auto loaded = load(server, alpha_artifact);
    if (loaded.at("status") != "succeeded") throw std::runtime_error(loaded.dump());
    auto id = loaded.at("result").at("instance_id").get<std::string>();
    const auto bounded = [&](const Json& instance) {
        CHECK(instance.at("backend") == "cuda" && instance.at("state") == "loaded");
        CHECK(instance.at("active_requests") == 0);
        const auto allocated = byte_metric(instance, "cuda_allocated_bytes");
        const auto reserved = byte_metric(instance, "cuda_reserved_bytes");
        CHECK(byte_metric(instance, "resident_weight_bytes") > 0);
        CHECK(allocated >= byte_metric(instance, "resident_weight_bytes") && allocated <= 2.0 * (1ULL << 30));
        CHECK(reserved >= allocated);
        CHECK(byte_metric(instance, "resident_memory_used_bytes") == reserved);
        CHECK(byte_metric(instance, "device_free_bytes") <= byte_metric(instance, "device_total_bytes"));
    };
    const auto baseline = fresh_instance(server, id);
    bounded(baseline);
    const auto before = byte_metric(baseline, "cuda_allocated_bytes");
    for (const auto& artifact : rejected_artifacts) {
        rejected(load(server, artifact));
        const auto instances = server.get("/api/runtime/instances").at("data");
        CHECK(instances.size() == 1 && instances.at(0).at("instance_id") == id);
        const auto reclaimed = fresh_instance(server, id);
        bounded(reclaimed);
        if (byte_metric(reclaimed, "cuda_allocated_bytes") != before)
            throw std::runtime_error("rejected load retained tracked CUDA allocations: " + reclaimed.dump());
    }
    const auto generate = [&] {
        const auto response = server.post("/v1/chat/completions", {{"model", id},
            {"messages", Json::array({{{"role", "user"}, {"content", "Say hello."}}})},
            {"max_tokens", 16}, {"temperature", 0}, {"enable_thinking", false}});
        CHECK(response && response->status == 200);
        CHECK(Json::parse(response->body).at("usage").at("completion_tokens") > 0);
    };
    generate(); bounded(fresh_instance(server, id));
    CHECK(server.complete(server.post("/api/models/unload", {{"instance_id", id}})).at("status") == "succeeded");
    CHECK(server.get("/api/runtime/instances").at("data").empty());
    loaded = load(server, rejected_artifacts.front());
    if (loaded.at("status") != "succeeded") throw std::runtime_error(loaded.dump());
    id = loaded.at("result").at("instance_id");
    bounded(fresh_instance(server, id)); generate();
    CHECK(server.complete(server.post("/api/models/unload", {{"instance_id", id}})).at("status") == "succeeded");
    server.process->close_input(); CHECK(server.process->wait() == 0);
    std::cout << "CUDA resource checks passed: 64 MiB refusal; 2 GiB limit; three failed loads reclaimed "
        << "to " << before << " tracked bytes; survivor generation and replacement reload succeeded\n";
}

void multi_model_checks(const fs::path& executable, const fs::path& real_model) {
    const bool fixture = real_model.empty();
    Server server(executable, fixture);
    for (const auto* name : {"alpha", "beta"}) {
        if (!fixture) { register_checkpoint(server, real_model, name); continue; }
        const auto path = server.root / name;
        fixture_model(path);
        const auto response = server.post("/api/models/directories/register", {{"path", path_utf8(path)}});
        CHECK(response && response->status == 200);
    }
    const auto load = [&](const char* model, int context) {
        std::string artifact;
        const auto entries = server.get("/api/models");
        for (const auto& entry : entries["data"]) if (entry["name"] == model) artifact = entry["id"];
        CHECK(!artifact.empty());
        const auto job = server.complete(server.post("/api/models/load", {{"artifact_id", artifact}, {"requirements", {{"context_size", context}}}}));
        if (job["status"] != "succeeded") throw std::runtime_error(job.dump() + server.process->output());
        return job.at("result");
    };
    auto alpha = load("alpha", 512);
    const auto beta = load("beta", 2048);
    CHECK(server.get("/api/runtime/instances")["data"].size() == 2);
    CHECK(server.get("/v1/models")["data"].size() == 2);
    if (!fixture) CHECK(alpha["context_size"] == 512 && beta["context_size"] == 2048);
    const auto input = [](const std::string& model, const std::string& prompt, bool stream = false) {
        return Json{{"model", model}, {"messages", Json::array({{{"role", "user"}, {"content", prompt}}})},
            {"max_tokens", stream ? 256 : 16}, {"temperature", 0}, {"enable_thinking", false}, {"stream", stream}};
    };
    const auto start = [&](const std::string& model, std::promise<std::string>& ready, int tokens = 256) {
        auto body = input(model, fixture ? "slow" : "Print the integers from 1 to 10000, one per line. Do not skip numbers.", true);
        body["max_tokens"] = tokens;
        return std::async(std::launch::async, [&, body = std::move(body)] {
            httplib::Client client("127.0.0.1", server.port); client.set_read_timeout(30);
            httplib::Request request;
            request.method = "POST"; request.path = "/v1/chat/completions"; request.body = body.dump();
            request.set_header("Content-Type", "application/json");
            request.response_handler = [&](const httplib::Response& response) { ready.set_value(response.get_header_value("X-Request-ID")); return true; };
            std::string output;
            request.content_receiver = [&](const char* data, std::size_t size, std::uint64_t, std::uint64_t) { output.append(data, size); return true; };
            client.send(request);
            return output;
        });
    };
    std::promise<std::string> alpha_ready, beta_ready;
    auto first = start(alpha.at("instance_id"), alpha_ready), second = start(beta.at("artifact_id"), beta_ready, 1024);
    auto first_id = alpha_ready.get_future(), second_id = beta_ready.get_future();
    CHECK(first_id.wait_for(10s) == std::future_status::ready && second_id.wait_for(10s) == std::future_status::ready);
    const auto id_a = first_id.get(), id_b = second_id.get();
    CHECK(!id_a.empty() && !id_b.empty());
    auto response = server.post("/api/inference/requests/" + id_a + "/cancel", {{"instance_id", alpha.at("instance_id")}});
    CHECK(response && response->status == 200 && Json::parse(response->body)["cancel_requested"] == true);
    CHECK(first.wait_for(10s) == std::future_status::ready);
    const auto first_output = first.get();
    CHECK(first_output.find("request_cancelled") != std::string::npos && first_output.find("[DONE]") == std::string::npos);
    CHECK(second.wait_for(0ms) == std::future_status::timeout);

    std::string oversized;
    for (int i = 0; i < 1024; ++i) oversized += "hello ";
    response = server.post("/v1/chat/completions", input("alpha", fixture ? "fail" : oversized));
    CHECK(response && response->status == (fixture ? 500 : 400));
    CHECK(second.wait_for(0ms) == std::future_status::timeout);
    response = server.post("/api/models/unload", {{"instance_id", alpha.at("instance_id")}, {"force", true}});
    CHECK(server.complete(response)["status"] == "succeeded");
    const auto remaining = server.get("/api/runtime/instances")["data"];
    CHECK(remaining.size() == 1 && remaining[0]["instance_id"] == beta["instance_id"] && remaining[0]["active_requests"] == 1);
    response = server.post("/api/inference/requests/" + id_b + "/cancel", {{"instance_id", beta.at("instance_id")}});
    CHECK(response && response->status == 200 && Json::parse(response->body)["cancel_requested"] == true);
    CHECK(second.wait_for(10s) == std::future_status::ready);
    const auto second_output = second.get();
    CHECK(second_output.find("request_cancelled") != std::string::npos && second_output.find("[DONE]") == std::string::npos);

    alpha = load("alpha", 256);
    auto query = [&](const std::string& model) {
        const auto response = server.post("/v1/chat/completions", input(model, "Say hello."));
        CHECK(response && response->status == 200);
        CHECK(!Json::parse(response->body)["choices"][0]["message"]["content"].get<std::string>().empty());
    };
    auto parallel = std::async(std::launch::async, [&] { query("alpha"); });
    query("beta"); parallel.get();
    std::promise<std::string> exiting_a, exiting_b;
    first = start("alpha", exiting_a); second = start("beta", exiting_b);
    CHECK(exiting_a.get_future().wait_for(10s) == std::future_status::ready);
    CHECK(exiting_b.get_future().wait_for(10s) == std::future_status::ready);
    server.process->close_input(); CHECK(server.process->wait() == 0);
    CHECK(first.wait_for(10s) == std::future_status::ready && second.wait_for(10s) == std::future_status::ready);
    first.get(); second.get();
}

void run_checks(const fs::path& executable, const fs::path& real_model) {
    const bool fixture = real_model.empty();
    Server server(executable, fixture);
    const auto model_path = fixture ? server.root / "model" : real_model;
    if (fixture) { fixture_model(model_path); tokenizer_checks(model_path); }
    auto registration = server.post("/api/models/directories/register", {{"path", path_utf8(model_path)}});
    CHECK(registration && registration->status == 200);
    const auto artifact = Json::parse(registration->body).at("data").at(0);
    CHECK(artifact.at("loadable"));
    CHECK(artifact.at("error").is_null() && artifact.at("support_error").is_null());
    const auto model = artifact.at("name").get<std::string>();
    CHECK(server.get("/v1/models")["data"].size() == 1);
    const auto artifact_id = artifact.at("id").get<std::string>();
    auto response = server.post("/api/models/load", {{"artifact_id", artifact_id}, {"requirements", {{"context_size", false}}}});
    CHECK(response && response->status == 400);
    for (const auto& option : std::vector<Json>{
            {{"requirements", {{"context_size", 0}}}}, {{"requirements", {{"context_size", nullptr}}}},
            {{"requirements", {{"context_size", 2147483648LL}}}}, {{"requirements", nullptr}},
            {{"prefill_chunk_size", 1}}, {{"continuous_batching", 1}},
            {{"moe_gpu_cache_gb", 1}}, {{"gpu_layers", 1}}, {{"unknown", 1}},
            {{"dflash2_artifact_id", false}},
            {{"requirements", {{"gpu_layers", 1}}}}, {{"policy", {{"pin", true}, {"idle_ttl_seconds", 1}}}}}) {
        auto invalid = option; invalid["artifact_id"] = artifact_id;
        response = server.post("/api/models/load", invalid);
        CHECK(response && response->status == 400);
        const auto error = Json::parse(response->body).at("error");
        CHECK(error.contains("retryable") && error["details"].is_object());
    }
    CHECK(server.get("/api/runtime/instances")["data"].empty());
    if (fixture) {
        response = server.post("/api/models/load", {{"artifact_id", artifact_id}, {"requirements", {{"context_size", 13}}}});
        const auto failed = server.complete(response);
        CHECK(failed["status"] == "failed" && failed["error"]["code"] == "internal_error");
        CHECK(failed["error"]["message"] == "internal server error");
        CHECK(server.process->output().find("fixture load failure after allocation") != std::string::npos);
        CHECK(server.get("/api/runtime/instances")["data"].empty());
        response = server.post("/api/models/load", {{"artifact_id", artifact_id}, {"requirements", {{"context_size", 15}}}});
        CHECK(response && response->status == 202);
        const auto operation = Json::parse(response->body)["operation_id"].get<std::string>();
        const auto operation_path = "/api/jobs/" + operation;
        const auto deadline = Clock::now() + 5s;
        while (!fs::exists(model_path / "entered") && Clock::now() < deadline)
            std::this_thread::sleep_for(1ms);
        const bool entered = fs::exists(model_path / "entered");
        const auto progress = server.get(operation_path.c_str()).at("progress_data");
        const auto cancellation = server.post(operation_path + "/cancel", Json::object());
        write_file(model_path / "release", "");
        CHECK(entered && progress.at("phase") == "loading");
        CHECK(cancellation && cancellation->status == 200 && Json::parse(cancellation->body)["cancel_requested"] == true);
        CHECK(server.complete(response)["status"] == "cancelled");
        CHECK(server.get("/api/runtime/instances")["data"].empty());
    }
    auto load = [&] {
        auto job = server.complete(server.post("/api/models/load", {{"artifact_id", artifact_id}, {"requirements", {{"context_size", 512}}}}));
        if (job["status"] != "succeeded") throw std::runtime_error(job.dump() + server.process->output());
        return job.at("result").at("instance_id").get<std::string>();
    };
    auto instance = load();
    const auto jobs = server.get("/api/jobs").at("data");
    CHECK(!jobs.empty());
    const auto job_id = jobs[0]["id"].get<std::string>();
    httplib::Client event_client("127.0.0.1", server.port);
    const auto event_stream = event_client.Get("/api/jobs/" + job_id + "/events/stream");
    CHECK(event_stream && event_stream->status == 200 && event_stream->body.find("id: 1\n") != std::string::npos);
    CHECK(event_stream->body.find("succeeded") != std::string::npos);
    CHECK(server.get("/v1/models")["data"].at(0).at("id") == model);
    CHECK(fresh_instance(server, instance).at("metrics_age_ms").get<std::int64_t>() >= 0);
    response = server.post("/api/models/load", {{"artifact_id", artifact_id}});
    CHECK(server.complete(response)["error"]["code"] == "model_already_loaded");
    Json body{{"model", model}, {"messages", Json::array({{{"role", "user"}, {"content", "Say hello."}}})},
        {"max_tokens", 16}, {"temperature", 0}, {"enable_thinking", false}};
    response = server.post("/v1/chat/completions", body);
    if (!response || response->status != 200) throw std::runtime_error(response ? response->body + server.process->output() : server.process->output());
    const auto result = Json::parse(response->body);
    CHECK(!result["choices"][0]["message"]["content"].get<std::string>().empty());
    CHECK(result["usage"]["completion_tokens"] > 0);
    const auto statistics = server.get("/api/runtime/serving?scope=session").at("totals");
    CHECK(statistics.at("completed_requests") == 1);
    CHECK(statistics.at("completion_tokens") == result.at("usage").at("completion_tokens"));
    if (fixture) {
        auto inspect = body;
        inspect["messages"][0]["content"] = "inspect";
        httplib::Client client("127.0.0.1", server.port);
        for (const auto& budget : {std::string("default"), std::string("131072")}) {
            const auto response = client.Post("/v1/chat/completions",
                httplib::Headers{{"x-tyloinfer-output-budget", budget}}, inspect.dump(), "application/json");
            CHECK(response && response->status == 200);
            const auto payload = Json::parse(response->body);
            const auto observed = Json::parse(payload["choices"][0]["message"]["content"].get<std::string>());
            CHECK(observed["max_tokens"] == (budget == "default" ? 65536 : 131072));
        }
        const auto invalid = client.Post("/v1/chat/completions",
            httplib::Headers{{"x-tyloinfer-output-budget", "-1"}}, inspect.dump(), "application/json");
        CHECK(invalid && invalid->status == 400);
        const Json decision{{"model", model}, {"state", "test"}, {"questions", {{"approve", {{"type", "noul"}}}}}};
        const auto unavailable = server.post("/v1/systemone", decision);
        CHECK(unavailable && unavailable->status == 501);
        auto private_request = decision;
        private_request["prefix_cache"] = true;
        const auto private_control = server.post("/v1/systemone", private_request);
        CHECK(private_control && private_control->status == 400);
        auto fragmented = body;
        fragmented["messages"][0]["content"] = "fragmented-tool";
        response = server.post("/v1/chat/completions", fragmented);
        CHECK(response && response->status == 200);
        const auto calls = Json::parse(response->body)["choices"][0]["message"]["tool_calls"];
        CHECK(calls[0]["id"] == "call-1" && calls[0]["function"]["name"] == "lookup");
        CHECK(Json::parse(calls[0]["function"]["arguments"].get<std::string>()) == Json({{"x", 1}}));
        fragmented["stream"] = true;
        response = server.post("/v1/chat/completions", fragmented);
        CHECK(response && response->status == 200);
        std::map<std::size_t, common_chat_tool_call> streamed;
        std::istringstream lines(response->body); std::string line;
        while (std::getline(lines, line)) if (line.rfind("data: ", 0) == 0 && line != "data: [DONE]") {
            const auto event = Json::parse(line.substr(6));
            CHECK(!event.contains("error"));
            const auto& delta = event["choices"][0]["delta"];
            if (!delta.contains("tool_calls")) continue;
            for (const auto& part : delta["tool_calls"]) {
                auto& call = streamed[part["index"].get<std::size_t>()];
                call.id += part.value("id", "");
                if (part.contains("function")) {
                    call.name += part["function"].value("name", "");
                    call.arguments += part["function"].value("arguments", "");
                }
            }
        }
        CHECK(streamed.size() == calls.size());
        for (std::size_t index = 0; index < calls.size(); ++index) {
            CHECK(streamed[index].id == calls[index]["id"].get<std::string>());
            CHECK(streamed[index].name == calls[index]["function"]["name"].get<std::string>());
            CHECK(streamed[index].arguments == calls[index]["function"]["arguments"].get<std::string>());
        }
    }
    body["stream"] = true; body["stream_options"] = {{"include_usage", true}};
    response = server.post("/v1/chat/completions", body);
    CHECK(response && response->status == 200 && response->body.find("data: [DONE]\n\n") != std::string::npos);
    CHECK(response->body.find("\"completion_tokens\"") != std::string::npos);
    CHECK(response->body.find("\"role\":\"assistant\"") != std::string::npos);

    body["messages"][0]["content"] = fixture ? "slow" : "Write a long detailed essay about astronomy.";
    body["max_tokens"] = fixture ? 4096 : 128;
    auto start_stream = [&](std::promise<std::string>& ready, bool disconnect = false) {
        return std::async(std::launch::async, [&, disconnect] {
            httplib::Client client("127.0.0.1", server.port); client.set_read_timeout(30);
            httplib::Request request;
            request.method = "POST"; request.path = "/v1/chat/completions"; request.body = body.dump();
            request.set_header("Content-Type", "application/json");
            request.response_handler = [&](const httplib::Response& headers) { ready.set_value(headers.get_header_value("X-Request-ID")); return true; };
            std::string output;
            request.content_receiver = [&](const char* data, std::size_t size, std::uint64_t, std::uint64_t) { output.append(data, size); return !disconnect; };
            client.send(request);
            return output;
        });
    };
    std::promise<std::string> ready;
    auto streaming = start_stream(ready); auto ready_id = ready.get_future();
    CHECK(ready_id.wait_for(10s) == std::future_status::ready);
    const auto id = ready_id.get(); CHECK(!id.empty());
    response = server.post("/api/models/unload", {{"instance_id", instance}});
    CHECK(server.complete(response)["error"]["code"] == "model_busy");
    response = server.post("/api/inference/requests/" + id + "/cancel", {{"instance_id", instance}});
    CHECK(response && response->status == 200 && Json::parse(response->body).at("cancel_requested"));
    CHECK(streaming.wait_for(10s) == std::future_status::ready);
    const auto cancelled_stream = streaming.get();
    CHECK(cancelled_stream.find("request_cancelled") != std::string::npos);
    CHECK(cancelled_stream.find("[DONE]") == std::string::npos);
    std::promise<std::string> disconnected;
    auto dropped = start_stream(disconnected, true); CHECK(dropped.wait_for(10s) == std::future_status::ready); dropped.get();
    const auto deadline = Clock::now() + 5s;
    while (server.get("/api/runtime/instances")["data"][0]["active_requests"] != 0 && Clock::now() < deadline)
        std::this_thread::sleep_for(20ms);
    CHECK(server.get("/api/runtime/instances")["data"][0]["active_requests"] == 0);
    if (fixture) {
        std::array<std::promise<std::string>, http_stream_limit> saturated;
        std::vector<std::future<std::string>> streams;
        std::vector<std::string> ids;
        for (auto& signal : saturated) {
            streams.push_back(start_stream(signal));
            auto started = signal.get_future();
            CHECK(started.wait_for(10s) == std::future_status::ready);
            ids.push_back(started.get());
        }
        response = server.post("/v1/chat/completions", body);
        CHECK(response && response->status == 429);
        for (const auto& request_id : ids) {
            response = server.post("/api/inference/requests/" + request_id + "/cancel", {{"instance_id", instance}});
            CHECK(response && response->status == 200);
        }
        for (auto& stream : streams) { CHECK(stream.wait_for(10s) == std::future_status::ready); stream.get(); }
    }
    std::promise<std::string> forced;
    streaming = start_stream(forced); CHECK(forced.get_future().wait_for(10s) == std::future_status::ready);
    response = server.post("/api/models/unload", {{"instance_id", instance}, {"force", true}});
    CHECK(server.complete(response)["status"] == "succeeded");
    CHECK(streaming.wait_for(10s) == std::future_status::ready); streaming.get();
    CHECK(server.get("/api/runtime/instances")["data"].empty());
    instance = load();
    if (fixture) {
        body["messages"][0]["content"] = "fail";
        response = server.post("/v1/chat/completions", body);
        CHECK(response && response->body.find("fixture execution failure") != std::string::npos);
        const auto failed = server.get("/api/runtime/instances")["data"][0];
        CHECK(failed["state"] == "failed");
        response = server.post("/api/models/unload", {{"instance_id", instance}, {"force", true}});
        CHECK(server.complete(response)["status"] == "succeeded");
        instance = load(); body["messages"][0]["content"] = "slow";
    }
    std::promise<std::string> exiting;
    streaming = start_stream(exiting); CHECK(exiting.get_future().wait_for(10s) == std::future_status::ready);
    server.process->close_input(); CHECK(server.process->wait() == 0);
    CHECK(streaming.wait_for(10s) == std::future_status::ready); streaming.get();
}

int run_tests(const std::vector<fs::path>& args) try {
    if (args.size() == 3 && args[1] == "--fixture-server") return fixture_server(args[2]);
    if (args.size() == 4 && args[1] == "--cuda-resources") {
        cuda_resource_checks(fs::absolute(args[2]), args[3]);
        return 0;
    }
    if (args.size() != 1 && args.size() != 3)
        throw std::runtime_error("usage: server-inference-test [SERVER MODEL | --cuda-resources SERVER MODEL]");
    if (args.size() == 1) {
        module_checks();
        multi_instance_checks();
        residency_checks();
    }
    const auto executable = fs::absolute(args[args.size() == 3 ? 1 : 0]);
    const auto model = args.size() == 3 ? args[2] : fs::path{};
    run_checks(executable, model);
    multi_model_checks(executable, model);
    std::cout << "Native inference checks passed\n";
    return 0;
} catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    return run_tests(std::vector<fs::path>(argv, argv + argc));
}
#else
int main(int argc, char** argv) {
    std::vector<fs::path> args;
    for (int i = 0; i < argc; ++i) args.push_back(fs::u8path(argv[i]));
    return run_tests(args);
}
#endif
