#include "server_inference_fixture.h"

#include "api/http.h"
#include "sessions/sessions.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <set>

namespace {
using namespace server_test::inference_fixture;

void layer_progress_checks() {
    std::vector<std::size_t> completed;
    const auto report = [&](std::size_t count, std::size_t total) {
        CHECK(total == 4);
        completed.push_back(count);
    };
    { const tyloi::weights::LayerLoadProgress progress(report, 0, 4); }
    CHECK((completed == std::vector<std::size_t>{0, 1}));
    try {
        const tyloi::weights::LayerLoadProgress progress(report, 1, 4);
        throw std::runtime_error("fixture load failure");
    } catch (const std::runtime_error&) {}
    CHECK((completed == std::vector<std::size_t>{0, 1, 1}));
    { const tyloi::weights::LayerLoadProgress progress(report, 0, 0); }
    CHECK(completed.size() == 3);
    { const tyloi::weights::LayerLoadProgress progress([](auto, auto) { throw std::runtime_error("reporting unavailable"); }, 0, 4); }
}

void jobs_http_checks(const fs::path& executable) {
    Server server(executable);
    fixture_model(server.root / "source");
    const auto artifact = register_checkpoint(server, server.root / "source", "chat");
    httplib::Client client("127.0.0.1", server.port);
    auto accepted = server.post("/api/models/load", {{"artifact_id", artifact}});
    const auto loaded = server.complete(accepted);
    if (loaded["status"] != "succeeded")
        throw std::runtime_error("fixture load failed: " + loaded.value("error", Json()).dump());
    const auto path = "/api/jobs/" + loaded["id"].get<std::string>();
    auto response = client.Delete(path); CHECK(response && response->status == 204);
    CHECK(server.get("/api/runtime/instances")["data"].size() == 1 && fs::exists(server.root / "chat" / "model.safetensors"));
    for (const auto& suffix : {"", "/events", "/events/stream"}) {
        response = client.Get(path + suffix); CHECK(response && response->status == 404);
    }
    response = client.Post(path + "/cancel"); CHECK(response && response->status == 404);
    response = client.Delete(path); CHECK(response && response->status == 404);
    CHECK(server.complete(server.post("/api/models/unload", {{"instance_id", loaded["result"]["instance_id"]}}))["status"] == "succeeded");
    auto running = server.post("/api/models/load", {{"artifact_id", artifact}, {"requirements", {{"context_size", 15}}}});
    CHECK(running && running->status == 202);
    const auto active = running->get_header_value("Location");
    const auto deadline = Clock::now() + 5s;
    while (!fs::exists(server.root / "chat" / "entered") && Clock::now() < deadline) std::this_thread::sleep_for(1ms);
    CHECK(fs::exists(server.root / "chat" / "entered"));
    auto queued = server.post("/api/models/load", {{"artifact_id", artifact}, {"requirements", {{"context_size", 13}}}});
    CHECK(queued && queued->status == 202);
    for (const auto& id : {active, queued->get_header_value("Location")}) {
        response = client.Delete(id); CHECK(response && response->status == 409 && Json::parse(response->body)["error"]["code"] == "job_state_conflict");
    }
    CHECK(server.get("/api/jobs?status=running&kind=model.load")["data"].size() == 1);
    CHECK(server.get("/api/jobs?status=queued&kind=model.load")["data"].size() == 1);
    const auto all = server.get("/api/jobs")["data"];
    CHECK(all.size() == 3 && server.get("/api/jobs?limit=1&offset=1")["data"][0] == all[1]);
    for (const auto* query : {"limit=0", "limit=1001", "offset=-1", "offset=9223372036854775808", "status=other", "kind=Bad", "limit=", "offset=", "status=", "kind="}) {
        response = client.Get(std::string("/api/jobs?") + query); CHECK(response && response->status == 400);
    }
    response = client.Delete("/api/jobs/completed"); CHECK(response && response->status == 204);
    CHECK(server.get("/api/jobs")["data"].size() == 2);
    response = client.Post(active + "/cancel"); CHECK(response && response->status == 200 && Json::parse(response->body)["status"] == "cancelling");
    response = client.Delete(active); CHECK(response && response->status == 409);
    response = client.Delete("/api/jobs/completed"); CHECK(response && response->status == 204);
    CHECK(server.get("/api/jobs")["data"].size() == 2);
    write_file(server.root / "chat" / "release", "");
    CHECK(server.complete(running)["status"] == "cancelled");
    CHECK(server.complete(queued)["status"] == "failed");
    response = client.Put("/api/auth/policy", R"({"enabled":true,"api_key":"root"})", "application/json");
    CHECK(response && response->status == 200);
    response = client.Delete("/api/jobs/completed"); CHECK(response && response->status == 401);
    for (const auto* scope : {"inference", "jobs"}) {
        const auto key = server.post("/api/auth/keys", {{"name", scope}, {"scopes", {scope}}}, {{"Authorization", "Bearer root"}});
        CHECK(key && key->status == 201);
        const httplib::Headers token{{"Authorization", "Bearer " + Json::parse(key->body)["token"].get<std::string>()}};
        response = client.Delete(queued->get_header_value("Location"), token);
        CHECK(response && response->status == (std::string_view(scope) == "jobs" ? 204 : 403));
        response = client.Delete("/api/jobs/completed", token);
        CHECK(response && response->status == (std::string_view(scope) == "jobs" ? 204 : 403));
        if (std::string_view(scope) == "jobs") {
            response = client.Get("/api/jobs", token); CHECK(response && response->status == 200 && Json::parse(response->body)["data"].empty());
        }
    }
    CHECK(fs::exists(server.root / "chat" / "model.safetensors"));
}

void runtime_observation_checks(const fs::path& executable) {
    Server server(executable);
    fixture_model(server.root / "alpha");
    const auto artifact = register_checkpoint(server, server.root / "alpha", "served");
    CHECK(server.complete(server.post("/api/models/load", {{"artifact_id", artifact}}))["status"] == "succeeded");
    httplib::Client client("127.0.0.1", server.port);
    const auto get = [&](const std::string& path) {
        const auto response = client.Get(path);
        CHECK(response);
        return std::make_pair(response->status, Json::parse(response->body));
    };
    const auto listed = get("/api/runtime/instances").second.at("data");
    CHECK(listed.size() == 1);
    const auto id = listed.at(0).at("instance_id").get<std::string>();
    const auto detail = get("/api/runtime/instances/" + id);
    CHECK(detail.first == 200 && detail.second.at("instance_id") == id &&
        detail.second.at("artifact_id") == listed.at(0).at("artifact_id") &&
        detail.second.at("context_size") == listed.at(0).at("context_size") &&
        detail.second.at("capabilities") == listed.at(0).at("capabilities"));
    CHECK(detail.second.at("state") == "loaded" && detail.second.at("model") == "served" &&
        detail.second.at("backend") == "fixture");
    const auto missing = get("/api/runtime/instances/00000000-0000-4000-8000-000000000001");
    CHECK(missing.first == 404 && missing.second.at("error").at("code") == "runtime_instance_not_found");
    CHECK(get("/api/runtime/instances/not-a-uuid").first == 400);
    const auto patch = [&](const std::string& path, const Json& body) {
        const auto response = client.Patch(path, body.dump(), "application/json");
        CHECK(response);
        return std::make_pair(response->status, Json::parse(response->body));
    };
    const auto pinned = patch("/api/runtime/instances/" + id, {{"pinned", true}});
    CHECK(pinned.first == 200 && pinned.second.at("instance_id") == id &&
        pinned.second.at("policy") == Json({{"pin", true}, {"idle_ttl_seconds", nullptr}}));
    CHECK(get("/api/runtime/instances/" + id).second.at("policy").at("pin") == true);
    // A pin and an idle timeout cannot both be set, as in POST /api/models/load.
    CHECK(patch("/api/runtime/instances/" + id, {{"idle_ttl_seconds", 60}}).first == 400);
    const auto timed = patch("/api/runtime/instances/" + id, {{"pinned", false}, {"idle_ttl_seconds", 3600}});
    CHECK(timed.first == 200 && timed.second.at("policy") == Json({{"pin", false}, {"idle_ttl_seconds", 3600}}));
    CHECK(patch("/api/runtime/instances/" + id, {{"idle_ttl_seconds", nullptr}}).second.at("policy")
        .at("idle_ttl_seconds").is_null());
    for (const auto& body : std::vector<Json>{Json::object(), {{"pinned", "yes"}}, {{"pinned", nullptr}},
            {{"idle_ttl_seconds", -1}}, {{"unexpected", true}}})
        CHECK(patch("/api/runtime/instances/" + id, body).first == 400);
    CHECK(patch("/api/runtime/instances/00000000-0000-4000-8000-000000000001", {{"pinned", true}}).first == 404);
    CHECK(patch("/api/runtime/instances/not-a-uuid", {{"pinned", true}}).first == 400);
    const auto resources = get("/api/runtime/resources").second;
    CHECK(resources.at("weights").size() == 1 && resources.at("weights")[0].at("instance_id") == id &&
        resources.at("weights")[0].at("model") == "served");
    CHECK(resources.at("weights")[0].at("expert_read_bytes_per_second").is_null());
    CHECK(resources.at("gpus").empty() && resources.at("disks").empty());
    CHECK(server.complete(server.post("/api/models/unload", {{"instance_id", id}}))["status"] == "succeeded");
    CHECK(get("/api/runtime/instances/" + id).first == 404);
    CHECK(get("/api/runtime/instances").second.at("data").empty());
    CHECK(get("/api/runtime/resources").second.at("weights").empty());
    server.process->close_input(); CHECK(server.process->wait() == 0);
}

// The runtime policies reach the native load path through the model routes; the fixture factory
// reports the context size it was asked for, so the instance result shows what the server chose.
void policy_load_checks(const fs::path& executable) {
    Server server(executable);
    for (const auto* name : {"sized", "plain"}) fixture_model(server.root / name);
    // "plain" declares no context capacity, so only the policy fallback can supply one.
    write_file(server.root / "plain" / "config.json", R"({"model_type":"qwen3_5","vocab_size":8})");
    const auto registered = server.post("/api/models/directories/register", {{"path", path_utf8(server.root)}});
    CHECK(registered && registered->status == 200);
    const auto listing = Json::parse(registered->body);
    std::map<std::string, std::string> artifacts;
    for (const auto& artifact : listing["data"]) artifacts.emplace(artifact["name"], artifact["id"]);
    httplib::Client client("127.0.0.1", server.port);
    const auto put = [&](const char* path, const Json& body) {
        const auto response = client.Put(path, body.dump(), "application/json");
        CHECK(response && response->status == 200);
        return Json::parse(response->body);
    };
    const auto load = [&](const char* model) {
        const auto job = server.complete(server.post("/api/models/load", {{"artifact_id", artifacts.at(model)}}));
        if (job["status"] != "succeeded") throw std::runtime_error(job.dump() + server.process->output());
        return job.at("result");
    };
    const auto unload = [&] {
        const auto instances = server.get("/api/runtime/instances")["data"];
        for (const auto& instance : instances)
            CHECK(server.complete(server.post("/api/models/unload", {{"instance_id", instance["instance_id"]}}))["status"] == "succeeded");
    };
    const auto mtp_enabled = [&](bool anthropic = false, std::optional<bool> requested = std::nullopt) {
        Json body{{"model", "sized"}, {"messages", {{{"role", "user"}, {"content", "inspect"}}}}, {"max_tokens", 8}};
        if (requested) body["enable_mtp"] = *requested;
        const auto response = server.post(anthropic ? "/v1/messages" : "/v1/chat/completions", body);
        CHECK(response && response->status == 200);
        const auto result = Json::parse(response->body);
        const auto observed = Json::parse((anthropic ? result["content"][0]["text"] :
            result["choices"][0]["message"]["content"]).get<std::string>());
        return observed["enable_mtp"].get<bool>();
    };
    // A declared artifact capacity leaves the context choice to the native factory; the fallback fills a gap.
    CHECK(load("sized")["context_size"] == 128);
    CHECK(load("plain")["context_size"] == 32768);
    CHECK(mtp_enabled());
    unload();
    put("/api/runtime/context-policy", {{"fallback_context_size", 640}, {"model_overrides", {{"sized", 512}}}});
    CHECK(load("sized")["context_size"] == 512 && load("plain")["context_size"] == 640);
    unload();
    put("/api/runtime/inference-policy", {{"mtp_enabled", false}});
    CHECK(load("sized")["context_size"] == 512);
    CHECK(!mtp_enabled() && !mtp_enabled(false, true) && !mtp_enabled(true, true));
    put("/api/runtime/inference-policy", {{"mtp_enabled", true}});
    CHECK(mtp_enabled() && mtp_enabled(true, true) && !mtp_enabled(true, false));
    put("/api/runtime/inference-policy", {{"mtp_enabled", false}});
    CHECK(!mtp_enabled(false, true) && !mtp_enabled(true));
    const auto configure_cache = [&](const Json& policy) {
        const auto response = client.Put("/api/runtime/memory-policy", policy.dump(), "application/json");
        CHECK(response && response->status == 202);
        return server.complete(response);
    };
    CHECK(configure_cache({{"prefix_ram_limit_bytes", 4096}, {"prefix_disk_limit_bytes", 8192}})["status"] == "succeeded");
    const auto cache_limits = [&] {
        Json result = Json::object();
        const auto observed = server.get("/api/runtime/instances");
        for (const auto& metric : observed["data"][0]["session_metrics"])
            result[metric[0].get<std::string>()] = metric[1];
        return result;
    };
    CHECK(cache_limits()["prefix_cache_ram_max_bytes"] == 4096);
    CHECK(cache_limits()["prefix_cache_disk_max_bytes"] == 8192);
    CHECK(server.get("/api/runtime/memory-policy")["effective_prefix_ram_limit_bytes"] == 4096);
    CHECK(configure_cache({{"prefix_directory", path_utf8(server.root / "different-cache")}})["status"] == "failed");
    CHECK(server.get("/api/runtime/memory-policy")["prefix_directory"].is_null());
    unload();
    CHECK(load("sized")["context_size"] == 512);
    CHECK(cache_limits()["prefix_cache_ram_max_bytes"] == 4096);
    CHECK(cache_limits()["prefix_cache_disk_max_bytes"] == 8192);
    CHECK(server.get("/api/runtime/memory-policy")["effective_prefix_disk_limit_bytes"] == 8192);
    unload();
    server.process->close_input(); CHECK(server.process->wait() == 0);
}

Json message_events(const std::string& stream) {
    Json events = Json::array();
    std::istringstream lines(stream); std::string line, type;
    while (std::getline(lines, line)) {
        if (line.rfind("event: ", 0) == 0) type = line.substr(7);
        if (line.rfind("data: ", 0) == 0) {
            auto event = Json::parse(line.substr(6)); CHECK(event["type"] == type);
            events.push_back(std::move(event));
        }
    }
    return events;
}

void compat_checks(const fs::path& executable) {
    Server server(executable);
    fixture_model(server.root / "alpha"); fixture_model(server.root / "beta");
    write_file(server.root / "alpha.runtime.json", R"({"chat":{"top_k":7,"temperature":0.4,"enable_thinking":false}})");
    const auto registered = server.post("/api/models/directories/register", {{"path", path_utf8(server.root)}});
    CHECK(registered && registered->status == 200);
    const auto artifacts = Json::parse(registered->body)["data"];
    for (const auto& artifact : artifacts) CHECK(server.complete(server.post("/api/models/load", {{"artifact_id", artifact["id"]}}))["status"] == "succeeded");
    httplib::Client client("127.0.0.1", server.port);
    const httplib::Headers anthropic{{"Anthropic-Version", "2023-06-01"}};
    CHECK(server.get("/v1")["endpoints"][1] == "/v1/chat/completions");
    auto response = client.Get("/v1", anthropic);
    CHECK(response && Json::parse(response->body)["endpoints"][1] == "/v1/messages");
    CHECK(server.get("/v1/models")["object"] == "list");
    response = client.Get("/v1/models?limit=1", anthropic);
    CHECK(response && response->status == 200);
    auto page = Json::parse(response->body);
    CHECK(page["has_more"] == true && page["first_id"] == "alpha" && page["last_id"] == "alpha");
    response = client.Get("/v1/models?after_id=alpha", {{"X-Api-Key", "unused-local-key"}});
    page = Json::parse(response->body); CHECK(page["data"].size() == 1 && page["first_id"] == "beta" && page["has_more"] == false);
    response = client.Get("/v1/models?before_id=beta", anthropic);
    CHECK(response && Json::parse(response->body)["last_id"] == "alpha");
    CHECK(server.get("/v1/models/alpha")["type"] == "model");
    response = client.Get("/v1/models/missing");
    CHECK(response && response->status == 404 && Json::parse(response->body)["error"]["type"] == "not_found_error");
    for (const auto* query : {"limit=0", "limit=1001", "limit=true", "after_id=missing", "before_id="}) {
        response = client.Get(std::string("/v1/models?") + query, anthropic);
        CHECK(response && response->status == 400 && Json::parse(response->body)["type"] == "error");
    }
    const auto request_body = [](const char* prompt, bool stream = false) {
        return Json{{"model", "alpha"}, {"max_tokens", 32}, {"stream", stream},
            {"messages", Json::array({{{"role", "user"}, {"content", prompt}}})}};
    };
    const auto lookup = Json::array({{{"name", "lookup"}, {"input_schema", {{"type", "object"}}}}});
    auto body = request_body("inspect");
    response = server.post("/v1/messages", body);
    CHECK(response && response->status == 200);
    auto observed = Json::parse(Json::parse(response->body)["content"][0]["text"].get<std::string>());
    CHECK(observed["top_k"] == 7 && std::abs(observed["temperature"].get<double>() - 0.4) < 0.0001);
    CHECK(observed["enable_thinking"] == false);
    body["temperature"] = 0; body["enable_mtp"] = false; body["system"] = "system"; body["tools"] = lookup;
    body["messages"] = Json::array({
        {{"role", "assistant"}, {"content", Json::array({{{"type", "thinking"}, {"thinking", "plan"}, {"signature", ""}},
            {{"type", "tool_use"}, {"id", "call-1"}, {"name", "lookup"}, {"input", {{"x", 1}}}}})}},
        {{"role", "user"}, {"content", Json::array({{{"type", "tool_result"}, {"tool_use_id", "call-1"}, {"content", "failed lookup"}, {"is_error", true}},
            {{"type", "text"}, {"text", "inspect"}}})}}});
    response = server.post("/v1/messages", body);
    CHECK(response && response->status == 200);
    observed = Json::parse(Json::parse(response->body)["content"][0]["text"].get<std::string>());
    CHECK(observed["temperature"] == 0 && observed["enable_mtp"] == false && observed["tools"] == 1);
    CHECK(observed["messages"][0]["role"] == "system" && observed["messages"][1]["reasoning"] == "plan");
    CHECK(observed["messages"][1]["tools"] == 1 && observed["messages"][2]["role"] == "tool");
    CHECK(observed["messages"][2]["content"].get<std::string>().find("Tool execution failed") != std::string::npos);
    body["messages"][1]["content"][0]["content"] = Json::array();
    body["messages"][1]["content"][0]["is_error"] = false;
    body["thinking"] = {{"type", "adaptive"}};
    response = server.post("/v1/messages", body); CHECK(response && response->status == 200);
    observed = Json::parse(Json::parse(response->body)["content"][0]["text"].get<std::string>());
    CHECK(observed["enable_thinking"] == true && observed["messages"][2]["content"] == "");

    for (const auto* prompt : {"hello", "limit", "fragmented-tool"}) {
        body = request_body(prompt); body["tools"] = lookup;
        auto ordinary = server.post("/v1/messages", body); CHECK(ordinary && ordinary->status == 200);
        const auto result = Json::parse(ordinary->body);
        CHECK(result["id"].get<std::string>() == "msg_" + ordinary->get_header_value("request-id"));
        CHECK(result["stop_reason"] == (std::string(prompt) == "limit" ? "max_tokens" : std::string(prompt) == "fragmented-tool" ? "tool_use" : "end_turn"));
        body["stream"] = true;
        response = server.post("/v1/messages", body); CHECK(response && response->status == 200);
        CHECK(response->body.find("[DONE]") == std::string::npos);
        const auto events = message_events(response->body);
        CHECK(events.front()["type"] == "message_start" && events.back()["type"] == "message_stop");
        Json content = Json::array(); std::set<std::size_t> closed; std::map<std::size_t, std::string> arguments;
        int starts = 0, ends = 0, deltas = 0;
        for (const auto& event : events) {
            const auto kind = event["type"];
            if (kind == "message_start") ++starts;
            if (kind == "message_stop") ++ends;
            if (kind == "content_block_start") {
                CHECK(event["index"] == content.size()); content.push_back(event["content_block"]);
            } else if (kind == "content_block_delta") {
                const auto index = event["index"].get<std::size_t>(); CHECK(index < content.size() && !closed.count(index));
                const auto& delta = event["delta"]; const auto type = delta["type"];
                if (type == "input_json_delta") arguments[index] += delta["partial_json"].get<std::string>();
                else {
                    const std::string field = type == "text_delta" ? "text" : type == "thinking_delta" ? "thinking" : "signature";
                    content[index][field] = content[index].value(field, "") + delta[field].get<std::string>();
                }
            } else if (kind == "content_block_stop") {
                const auto index = event["index"].get<std::size_t>(); CHECK(closed.insert(index).second);
                if (content[index]["type"] == "tool_use") content[index]["input"] = Json::parse(arguments[index]);
            } else if (kind == "message_delta") {
                ++deltas; CHECK(event["delta"]["stop_reason"] == result["stop_reason"] && event["usage"] == result["usage"]);
            }
        }
        CHECK(starts == 1 && ends == 1 && deltas == 1 && closed.size() == content.size());
        CHECK(content == result["content"]);
        if (std::string(prompt) == "fragmented-tool") {
            CHECK(content.size() == 4 && content[2]["input"]["x"] == 1 && content[3]["input"]["x"] == 2);
            CHECK(result["usage"]["input_tokens"] == 12 && result["usage"]["output_tokens"] == 4);
        }
    }
    for (const auto& invalid : std::vector<Json>{
        {{"max_tokens", 0}}, {{"max_tokens", true}}, {{"max_tokens", 2147483648LL}}, {{"stream", "yes"}}, {{"temperature", 2}},
        {{"temperature", nullptr}}, {{"top_k", 4294967296LL}}, {{"top_k", nullptr}}, {{"top_p", nullptr}},
        {{"messages", Json::array({{{"role", "system"}, {"content", "invalid"}}})}}, {{"messages", Json::array({{{"role", "user"}, {"content", Json::array({1})}}})}},
        {{"tools", Json::array({{{"name", "lookup"}}})}}, {{"tool_choice", {{"type", "tool"}, {"name", "missing"}}}},
        {{"thinking", {{"type", "enabled"}, {"budget_tokens", 128}}}}, {{"stop_sequences", Json::array({""})}},
        {{"seed", -1}}, {{"unknown", 1}}}) {
        body = request_body("hello"); body.update(invalid);
        response = server.post("/v1/messages", body);
        CHECK(response && response->status == 400 && Json::parse(response->body)["error"]["type"] == "invalid_request_error");
    }
    body = request_body("hello"); body["stop_sequences"] = {"STOP"};
    response = server.post("/v1/messages", body);
    CHECK(response && response->status == 501 && Json::parse(response->body)["error"]["type"] == "api_error");
    body = request_body("hello"); body["max_tokens"] = 4096; body["thinking"] = {{"type", "enabled"}, {"budget_tokens", 1024}};
    response = server.post("/v1/messages", body); CHECK(response && response->status == 501);
    // Inline image bytes have no native decoder, so they must not reach the chat template as image_url.
    const auto image = [](const char* mime) {
        return Json::array({{{"role", "user"}, {"content", Json::array({
            {{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", mime}, {"data", "cG5n"}}}}})}}});
    };
    body = request_body("hello"); body["messages"] = image("image/png");
    response = server.post("/v1/messages", body);
    CHECK(response && response->status == 501 && Json::parse(response->body)["error"]["type"] == "api_error");
    body = request_body("hello"); body["messages"] = image("image/tiff");
    response = server.post("/v1/messages", body); CHECK(response && response->status == 400);
    response = server.post("/v1/messages/count_tokens", request_body("hello")); CHECK(response && response->status == 501);
    response = server.post("/v1/messages", request_body("hello"), {{"Anthropic-Version", "future"}}); CHECK(response && response->status == 400);
    body = request_body("hello"); body["model"] = "missing";
    response = server.post("/v1/messages", body); CHECK(response && response->status == 404 && Json::parse(response->body)["type"] == "error");
    response = client.Post("/v1/messages", "not-json", "application/json");
    CHECK(response && response->status == 400 && Json::parse(response->body)["type"] == "error");
    response = client.Post("/v1/messages", "{}", "text/plain");
    CHECK(response && response->status == 415 && Json::parse(response->body)["type"] == "error");
    for (bool stream : {false, true}) {
        body = request_body("bad-tool", stream); body["tools"] = lookup;
        response = server.post("/v1/messages", body); CHECK(response);
        if (stream) {
            const auto events = message_events(response->body);
            CHECK(events.back()["type"] == "error" && response->body.find("message_stop") == std::string::npos);
        } else CHECK(response->status == 502 && Json::parse(response->body)["error"]["type"] == "api_error");
    }
    const auto instance = server.get("/api/runtime/instances")["data"];
    std::string alpha;
    for (const auto& item : instance) if (item["model"] == "alpha") alpha = item.at("instance_id").get<std::string>();
    CHECK(!alpha.empty());
    const auto start = [&](std::promise<std::string>& signal, bool disconnect = false) {
        return std::async(std::launch::async, [&, disconnect] {
            httplib::Client peer("127.0.0.1", server.port); peer.set_read_timeout(30);
            httplib::Request request; request.method = "POST"; request.path = "/v1/messages";
            request.body = request_body("slow", true).dump(); request.set_header("Content-Type", "application/json");
            request.response_handler = [&](const httplib::Response& headers) { signal.set_value(headers.get_header_value("X-Request-ID")); return true; };
            std::string output;
            request.content_receiver = [&](const char* data, std::size_t size, std::uint64_t, std::uint64_t) { output.append(data, size); return !disconnect; };
            peer.send(request); return output;
        });
    };
    std::array<std::promise<std::string>, http_stream_limit> signals;
    std::vector<std::future<std::string>> streams; std::vector<std::string> ids;
    for (auto& signal : signals) {
        streams.push_back(start(signal)); auto ready = signal.get_future(); CHECK(ready.wait_for(5s) == std::future_status::ready); ids.push_back(ready.get());
    }
    response = server.post("/v1/messages", request_body("hello"));
    CHECK(response && response->status == 429 && Json::parse(response->body)["error"]["type"] == "rate_limit_error");
    CHECK(response->get_header_value("Retry-After") == "1");
    for (const auto& id : ids) {
        response = server.post("/api/inference/requests/" + id + "/cancel", {{"instance_id", alpha}});
        CHECK(response && response->status == 200);
    }
    for (auto& stream : streams) {
        CHECK(stream.wait_for(5s) == std::future_status::ready); const auto output = stream.get();
        CHECK(message_events(output).back()["type"] == "error" && output.find("message_stop") == std::string::npos);
    }
    std::promise<std::string> signal;
    auto dropped = start(signal, true); CHECK(dropped.wait_for(5s) == std::future_status::ready); dropped.get();
    const auto deadline = Clock::now() + 5s;
    bool idle = false;
    do {
        idle = true;
        const auto current = server.get("/api/runtime/instances");
        for (const auto& item : current["data"]) if (item["active_requests"] != 0) idle = false;
        if (!idle) std::this_thread::sleep_for(1ms);
    } while (!idle && Clock::now() < deadline);
    CHECK(idle);
    response = client.Put("/api/auth/policy", R"({"enabled":true,"api_key":"root"})", "application/json"); CHECK(response && response->status == 200);
    response = server.post("/v1/messages", request_body("hello"));
    CHECK(response && response->status == 401 && Json::parse(response->body)["error"]["type"] == "authentication_error");
    const httplib::Headers root{{"X-Api-Key", "root"}, {"Anthropic-Version", "2023-06-01"}};
    response = server.post("/v1/messages", request_body("hello"), root); CHECK(response && response->status == 200);
    response = server.post("/api/auth/keys", {{"name", "models-only"}, {"scopes", {"models"}}}, {{"Authorization", "Bearer root"}});
    CHECK(response && response->status == 201);
    response = server.post("/v1/messages", request_body("hello"), {{"X-Api-Key", Json::parse(response->body)["token"].get<std::string>()}});
    CHECK(response && response->status == 403 && Json::parse(response->body)["error"]["type"] == "permission_error");
    body = {{"model", "alpha"}, {"messages", {{{"role", "user"}, {"content", "hello"}}}}, {"n", 2}};
    response = server.post("/v1/chat/completions", body, {{"Authorization", "Bearer root"}, {"Anthropic-Version", "2023-06-01"}});
    CHECK(response && response->status == 400);
    CHECK(Json::parse(response->body)["error"]["param"] == "n" && !Json::parse(response->body).contains("type"));
    for (bool stream : {false, true}) {
        body = request_body("fail", stream); body["model"] = stream ? "alpha" : "beta";
        response = server.post("/v1/messages", body, root); CHECK(response);
        const auto error = stream ? message_events(response->body).back() : Json::parse(response->body);
        CHECK(response->status == (stream ? 200 : 500));
        CHECK(error["type"] == "error" && error["error"]["message"] == "fixture execution failure");
        CHECK(response->body.find("message_stop") == std::string::npos);
    }
}

void names_checks() {
    server_test::job_fixture::Directory directory;
    fixture_model(directory.root / "alpha"); fixture_model(directory.root / "beta");
    ModelCatalog catalog({directory.root});
    EngineFactory factory; factory.backend = "fixture";
    factory.unavailable_reason = [](const tyloi::ModelSource&) { return std::string(); };
    factory.load = [](const fs::path&, const tyloi::server::LoadOptions& options) {
        return std::make_unique<LoadFixture>(options.context_size ? options.context_size : 128);
    };
    const auto database = directory.root / "models.sqlite3";
    {
        Storage storage(database);
        {
            auto access = storage.access();
            sqlite::execute(access.database, R"(INSERT INTO schema_meta(key,value) VALUES('runtime_model_aliases','{"alpha":"fast"}'))");
        }
        EngineInstances models(catalog, storage, factory);
        CHECK(models.aliases().at("alpha") == "fast" && models.list().empty());
        CHECK(models.names() == (std::vector<std::string>{"beta", "fast"}));
        model_error("model_not_loaded", [&] { models.get("fast"); });
        auto alpha = models.load("alpha"); models.load("beta");
        CHECK(models.names() == (std::vector<std::string>{"beta", "fast"}));
        CHECK(models.get("fast") == models.get("alpha") && models.get("fast") == models.get(alpha.id));
        CHECK(models.get("fast") == models.get(alpha.artifact_id));
        CHECK(models.set_aliases({{"alpha", " fast "}, {"beta", "beta"}}).at("alpha") == "fast");
        model_error("unknown_model", [&] { models.set_aliases({{"missing", "unknown"}}); });
        for (const auto& values : std::vector<EngineInstances::Aliases>{
                {{"alpha", "beta"}}, {{"alpha", "same"}, {"beta", "same"}},
                {{"alpha", alpha.id}}, {{"alpha", alpha.artifact_id}}})
            model_error("model_alias_conflict", [&] { models.set_aliases(values); });
        for (const auto& value : {std::string("bad\nname"), std::string(256, 'x'), std::string("bad\x7f"), std::string("\xff")})
            model_error("invalid_model_alias", [&] { models.set_aliases({{"alpha", value}}); });
        std::string unicode;
        for (int i = 0; i < 255; ++i) unicode += "模";
        models.set_aliases({{"alpha", unicode}}); CHECK(models.get(unicode)->id == alpha.id);
        model_error("invalid_model_alias", [&] { models.set_aliases({{"alpha", unicode + "模"}}); });
        models.set_aliases({{"alpha", "fast"}});
        {
            auto access = storage.access();
            sqlite::execute(access.database, "CREATE TRIGGER reject_alias BEFORE UPDATE ON schema_meta WHEN NEW.key='runtime_model_aliases' "
                "BEGIN SELECT RAISE(ABORT,'fixture alias save failure'); END");
        }
        model_error("model_alias_save_failed", [&] { models.set_aliases({{"alpha", "changed"}}); });
        CHECK(models.aliases().at("alpha") == "fast" && models.get("fast")->id == alpha.id);
        {
            auto access = storage.access();
            sqlite::Statement saved(access.database, "SELECT value FROM schema_meta WHERE key='runtime_model_aliases'");
            CHECK(saved.step() && Json::parse(saved.column(0).get<std::string>())["alpha"] == "fast");
            sqlite::execute(access.database, "DROP TRIGGER reject_alias");
        }
        // A caller holding Storage must still be able to resolve models during an alias write.
        auto access = storage.access();
        const auto deadline = Clock::now() + 5s;
        auto update = std::async(std::launch::async, [&] {
            while (Clock::now() < deadline) {
                try { return models.set_aliases({{"alpha", "fast"}}); }
                catch (const ModelError& error) { if (std::string(error.code) != "model_operation_busy") throw; }
                std::this_thread::yield();
            }
            throw std::runtime_error("alias update never acquired the operation lock");
        });
        bool busy = false;
        do {
            try { models.load(alpha.artifact_id); }
            catch (const ModelError& error) { busy = std::string(error.code) == "model_operation_busy"; }
            if (!busy) std::this_thread::sleep_for(1ms);
        } while (!busy && Clock::now() < deadline);
        auto lookup = std::async(std::launch::async, [&] { return models.get("fast")->id; });
        const bool resolved = lookup.wait_for(1s) == std::future_status::ready;
        access.lock.unlock();
        CHECK(update.get().at("alpha") == "fast" && lookup.get() == alpha.id && busy && resolved);
        auto instance = models.get("fast");
        InferenceInput input; input.chat = false; input.prompt = "slow";
        auto request = instance->submit({"rename", input});
        models.set_aliases({{"alpha", "faster"}});
        model_error("model_not_loaded", [&] { models.get("fast"); });
        CHECK(instance == models.get("faster") && instance->cancel("rename")); expect_terminal<Cancelled>(request);
        request.reset(); models.unload(alpha.id); instance.reset();
        CHECK(models.aliases().at("alpha") == "faster" && models.names() == (std::vector<std::string>{"beta", "faster"}));
        alpha = models.load("alpha"); CHECK(models.get("faster")->id == alpha.id);
        fixture_model(directory.root / "faster"); catalog.list(true);
        model_error("model_alias_conflict", [&] { models.load("faster"); });
        models.set_aliases({{"alpha", ""}}); CHECK(models.aliases().empty());
        const std::string header = R"({"model.embed_tokens.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})";
        {
            std::ofstream weights(directory.root / "alpha" / "model.safetensors", std::ios::binary);
            const std::uint64_t size = header.size(); weights.write(reinterpret_cast<const char*>(&size), sizeof(size));
            weights << header; for (int i = 0; i < 4; ++i) weights.put(0);
        }
        catalog.list(true);
        const auto replacement = models.load("alpha"); CHECK(replacement.artifact_id != alpha.artifact_id);
        model_error("ambiguous_model", [&] { models.get("alpha"); });
        model_error("model_alias_conflict", [&] { models.set_aliases({{"alpha", "fast"}}); });
        const auto names = models.names();
        CHECK(std::find(names.begin(), names.end(), alpha.id) != names.end());
        CHECK(std::find(names.begin(), names.end(), replacement.id) != names.end());
        models.unload(alpha.id); models.set_aliases({{"alpha", "fast"}});
    }
    {
        Storage storage(database); EngineInstances restored(catalog, storage, factory);
        CHECK(restored.aliases().at("alpha") == "fast" && restored.list().empty());
        const auto loaded = restored.load("alpha"); CHECK(restored.get("fast")->id == loaded.id);
    }
    Storage storage(database);
    {
        auto access = storage.access();
        sqlite::execute(access.database, "UPDATE schema_meta SET value='[]' WHERE key='runtime_model_aliases'");
    }
    model_error("invalid_saved_aliases", [&] { EngineInstances invalid(catalog, storage, factory); });
}

void names_http_checks(const fs::path& executable) {
    Server server(executable);
    CHECK(server.get("/api/runtime/model-aliases")["aliases"].is_object());
    fixture_model(server.root / "alpha");
    const auto artifact = register_checkpoint(server, server.root / "alpha", "beta");
    const auto loaded = server.complete(server.post("/api/models/load", {{"artifact_id", artifact}}));
    CHECK(loaded["status"] == "succeeded");
    httplib::Client client("127.0.0.1", server.port);
    const auto configure = [&](const Json& body, const httplib::Headers& headers = {}) {
        return client.Put("/api/runtime/model-aliases", headers, body.dump(), "application/json");
    };
    auto response = configure({{"aliases", {{"beta", "fast"}}}}); CHECK(response && response->status == 200);
    CHECK(server.get("/api/runtime/model-aliases")["aliases"]["beta"] == "fast");
    CHECK(server.get("/v1/models")["data"][0]["id"] == "fast");
    response = client.Get("/v1/models", {{"Anthropic-Version", "2023-06-01"}});
    CHECK(response && Json::parse(response->body)["first_id"] == "fast");
    CHECK(server.get("/v1/models/fast")["id"] == "fast");
    for (const auto* path : {"/v1/chat/completions", "/v1/messages"}) for (bool stream : {false, true}) {
        response = server.post(path, {{"model", "fast"}, {"messages", {{{"role", "user"}, {"content", "hello"}}}},
            {"max_tokens", 8}, {"stream", stream}});
        CHECK(response && response->status == 200);
        if (!stream) CHECK(Json::parse(response->body)["model"] == "fast");
        else {
            std::istringstream lines(response->body); std::string line; int found = 0;
            while (std::getline(lines, line)) if (line.rfind("data: ", 0) == 0 && line != "data: [DONE]") {
                const auto event = Json::parse(line.substr(6));
                if (event.contains("model")) { CHECK(event["model"] == "fast"); ++found; }
                if (event.contains("message")) { CHECK(event["message"]["model"] == "fast"); ++found; }
            }
            CHECK(found > 0);
        }
    }
    for (const auto& body : std::vector<Json>{Json::object(), Json::array(), {{"aliases", nullptr}}, {{"aliases", {1}}},
            {{"aliases", {{"beta", 1}}}}, {{"aliases", {{"beta", "next"}}}, {"unknown", true}}}) {
        response = configure(body); CHECK(response && response->status == 400);
        CHECK(server.get("/api/runtime/model-aliases")["aliases"]["beta"] == "fast");
    }
    response = configure({{"aliases", {{"beta", "team/fast"}}}}); CHECK(response && response->status == 200);
    CHECK(server.get("/v1/models/team%2Ffast")["id"] == "team/fast");
    response = client.Put("/api/auth/policy", R"({"enabled":true,"api_key":"root"})", "application/json");
    CHECK(response && response->status == 200);
    response = configure({{"aliases", Json::object()}}); CHECK(response && response->status == 401);
    response = server.post("/api/auth/keys", {{"name", "infer"}, {"scopes", {"inference"}}}, {{"Authorization", "Bearer root"}});
    CHECK(response && response->status == 201);
    const httplib::Headers token{{"Authorization", "Bearer " + Json::parse(response->body)["token"].get<std::string>()}};
    response = client.Get("/api/runtime/model-aliases", token); CHECK(response && response->status == 200);
    response = configure({{"aliases", Json::object()}}, token); CHECK(response && response->status == 403);
    response = configure({{"aliases", {{"beta", "next"}}}}, {{"Authorization", "Bearer root"}});
    CHECK(response && response->status == 200 && Json::parse(response->body)["aliases"]["beta"] == "next");
    server.process->close_input(); CHECK(server.process->wait() == 0); server.process.reset();
    Storage storage(server.root / "data" / "server.sqlite3");
    ModelCatalog catalog({server.root / "data" / "models"}); EngineInstances restored(catalog, storage, {});
    CHECK(restored.aliases().at("beta") == "next");
}

template<class Action> void session_error(const char* code, Action action) {
    try { action(); }
    catch (const Sessions::Error& error) {
        if (error.code != code) throw std::runtime_error(std::string("expected ") + code + ", got " + error.code + ": " + error.what());
        return;
    }
    throw std::runtime_error(std::string("expected session error: ") + code);
}

Json reply_input(const char* prompt = "hello", std::int64_t revision = 0) {
    return {{"request_id", normalize_uuid({})}, {"expected_revision", revision},
        {"input", Json::array({{{"type", "text"}, {"text", prompt}}})}, {"stream", false}};
}

void acquire_checks() {
    for (int mode = 0; mode < 5; ++mode) {
        server_test::job_fixture::Directory directory; Storage storage(directory.root / "models.sqlite3");
        fixture_model(directory.root / "alpha"); fixture_model(directory.root / "beta");
        ModelCatalog catalog({directory.root});
        std::promise<void> entered, release;
        auto ready = entered.get_future();
        auto gate = release.get_future().share();
        auto state = std::make_shared<LoadCounters>();
        std::atomic<int> loads{0}; std::atomic<bool> fail{mode == 2}, cancelled{false};
        EngineFactory factory; factory.backend = "fixture";
        factory.unavailable_reason = [](const tyloi::ModelSource&) { return std::string(); };
        factory.load = [&](const fs::path&, const tyloi::server::LoadOptions&) -> std::unique_ptr<Engine> {
            auto engine = std::make_unique<LoadFixture>(128, state);
            if (++loads == 1) entered.set_value();
            CHECK(gate.wait_for(10s) == std::future_status::ready);
            if (fail) throw std::runtime_error("shared load failure");
            return engine;
        };
        EngineInstances models(catalog, storage, factory);
        models.set_aliases({{"alpha", "fast"}});
        model_error("request_cancelled", [&] { models.acquire("fast", [] { return true; }); });
        CHECK(loads == 0 && models.names() == (std::vector<std::string>{"beta", "fast"}));
        auto first = std::async(std::launch::async, [&] {
            return mode == 1 ? models.load("alpha").id : models.acquire("fast", [&] { return mode == 4 && cancelled.load(); })->id;
        });
        if (ready.wait_for(5s) != std::future_status::ready) { release.set_value(); CHECK(false); }
        auto second = std::async(std::launch::async, [&] { return models.acquire("alpha")->id; });
        auto third = std::async(std::launch::async, [&] { return models.acquire("fast", [&] { return mode == 0 && cancelled.load(); })->id; });
        const bool waiting = second.wait_for(50ms) == std::future_status::timeout && third.wait_for(50ms) == std::future_status::timeout;
        std::string conflict;
        try { models.acquire("beta"); } catch (const ModelError& error) { conflict = error.code; }
        cancelled = true;
        bool stopped = false;
        if (mode == 0) stopped = third.wait_for(1s) == std::future_status::ready;
        if (mode == 3) {
            models.request_stop();
            stopped = second.wait_for(1s) == std::future_status::ready && third.wait_for(1s) == std::future_status::ready;
        }
        const bool owner_waits = first.wait_for(0ms) == std::future_status::timeout;
        release.set_value();
        CHECK(waiting && owner_waits && conflict == "model_operation_busy" && loads == 1);
        if (mode == 2) {
            for (auto* result : {&first, &second, &third}) {
                try { result->get(); CHECK(false); }
                catch (const std::runtime_error& error) { CHECK(std::string(error.what()) == "shared load failure"); }
            }
            CHECK(models.list().empty() && state->alive == 0);
            fail = false; CHECK(!models.acquire("fast")->id.empty() && loads == 2);
        } else if (mode == 3) {
            CHECK(stopped);
            for (auto* result : {&first, &second, &third}) model_error("server_stopping", [&] { result->get(); });
            CHECK(models.list().empty() && state->alive == 0);
        } else {
            const auto id = second.get();
            if (mode == 4) model_error("request_cancelled", [&] { first.get(); });
            else CHECK(first.get() == id);
            if (mode == 0) { CHECK(stopped); model_error("request_cancelled", [&] { third.get(); }); }
            else CHECK(third.get() == id);
            CHECK(models.list().size() == 1 && models.get("fast")->id == id && loads == 1);
            model_error("model_already_loaded", [&] { models.load("alpha"); });
        }
        models.shutdown(); CHECK(state->alive == 0);
    }
}

void reply_load_checks() {
    for (int mode = 0; mode < 4; ++mode) {
        server_test::job_fixture::Directory directory; Storage storage(directory.root / "db");
        fixture_model(directory.root / "model");
        write_file(directory.root / "model.runtime.json", R"({"chat":{"top_k":7,"temperature":0.4}})");
        ModelCatalog catalog({directory.root});
        std::promise<void> entered, release;
        auto ready = entered.get_future(); auto gate = release.get_future().share();
        std::atomic<int> loads{0}; std::atomic<bool> fail{mode == 2};
        auto state = std::make_shared<LoadCounters>();
        EngineFactory factory; factory.backend = "fixture";
        factory.unavailable_reason = [](const tyloi::ModelSource&) { return std::string(); };
        factory.load = [&](const fs::path&, const tyloi::server::LoadOptions&) -> std::unique_ptr<Engine> {
            auto engine = std::make_unique<LoadFixture>(128, state);
            if (++loads == 1) entered.set_value();
            CHECK(gate.wait_for(10s) == std::future_status::ready); if (fail) throw std::runtime_error("fixture load failed");
            return engine;
        };
        EngineInstances models(catalog, storage, factory); models.set_aliases({{"model", "fast"}});
        Media media(storage, directory.root / "media");
        Sessions sessions(storage, models, media);
        const auto a = sessions.create({{"model", "fast"}})["id"].get<std::string>();
        auto invalid = reply_input(); invalid["sampling"] = {{"top_k", 1025}};
        session_error("invalid_request_error", [&] { sessions.start(a, invalid); });
        CHECK(sessions.get(a)["revision"] == 0 && sessions.messages(a)["data"].empty() && loads == 0);
        const auto abandoned = sessions.create({{"model", "fast"}})["id"].get<std::string>();
        auto pending = sessions.start(abandoned, reply_input());
        sessions.cancel(abandoned);
        CHECK(pending->finish()["status"] == "cancelled" && pending->snapshot()["performance"].is_null() && loads == 0);
        const auto body = reply_input(); auto first = sessions.start(a, body);
        CHECK(loads == 0 && sessions.get(a)["runtime_instance_id"].is_null());
        auto one = std::async(std::launch::async, [&] { return first->finish(); });
        if (ready.wait_for(5s) != std::future_status::ready) { release.set_value(); CHECK(false); }
        const auto b = sessions.create({{"model", "fast"}})["id"].get<std::string>();
        auto second = sessions.start(b, reply_input());
        auto two = std::async(std::launch::async, [&] { return second->finish(); });
        const bool waiting = two.wait_for(100ms) == std::future_status::timeout;
        const bool processing = sessions.get(a)["state"] == "processing" && first->snapshot()["status"] == "running";
        session_error("response_in_progress", [&] { sessions.start(a, body); });
        session_error("response_in_progress", [&] { sessions.erase(a); });
        bool cancelled = false;
        if (mode == 1 || mode == 3) {
            if (mode == 1) { sessions.cancel(a); sessions.cancel(b); }
            else { sessions.request_stop(); models.request_stop(); }
            cancelled = two.wait_for(1s) == std::future_status::ready;
        }
        const bool owner_waits = one.wait_for(0ms) == std::future_status::timeout;
        release.set_value();
        const auto x = one.get(), y = two.get();
        CHECK(waiting && processing && owner_waits && loads == 1);
        const auto status = mode == 0 ? "completed" : mode == 2 ? "failed" : "cancelled";
        CHECK(x["status"] == status && y["status"] == status);
        if (mode == 0) {
            CHECK(state->requests == 2 && x["performance"]["sampling"]["top_k"] == 7);
            CHECK(sessions.get(a)["revision"] == 2 && !sessions.get(a)["runtime_instance_id"].is_null());
        } else {
            CHECK((mode == 2 || cancelled) && state->requests == 0);
            CHECK(x["usage"].is_null() && x["performance"].is_null() && sessions.messages(a)["data"].size() == 1);
        }
        if (mode != 3) {
            CHECK(sessions.start(a, body)->finish() == x && loads == 1);
            session_error("revision_conflict", [&] { sessions.start(a, reply_input()); });
        }
        if (mode == 2) {
            CHECK(models.list().empty() && state->alive == 0 && x["error"]["code"] == "request_start_failed");
            fail = false; CHECK(sessions.start(a, reply_input("hello", 1))->finish()["status"] == "completed" && loads == 2);
        }
        sessions.shutdown(); first.reset(); second.reset(); models.shutdown(); CHECK(state->alive == 0);
    }
}

void load_http_checks(const fs::path& executable) {
    {
        Server server(executable);
        fixture_model(server.root / "source");
        register_checkpoint(server, server.root / "source", "chat");
        write_file(server.root / "chat.runtime.json", R"({"chat":{"top_k":7,"temperature":0.4,"enable_thinking":false}})");
        httplib::Client client("127.0.0.1", server.port);
        auto response = client.Put("/api/runtime/model-aliases", R"({"aliases":{"chat":"fast"}})", "application/json");
        CHECK(response && response->status == 200);
        CHECK(server.get("/v1/models")["data"][0]["id"] == "fast");
        CHECK(server.get("/v1/models/fast")["id"] == "fast");
        const auto path = server.root / "chat";
        Json body{{"model", "fast"}, {"messages", {{{"role", "user"}, {"content", "inspect"}}}}, {"max_tokens", 8}};
        for (const auto* route : {"/v1/chat/completions", "/v1/messages"}) {
            for (const auto& fields : std::vector<Json>{{{"max_tokens", 0}}, {{"top_k", 4294967296LL}}, {{"stream", "yes"}}}) {
                auto invalid = body; invalid.update(fields);
                response = server.post(route, invalid); CHECK(response && response->status == 400);
            }
        }
        auto invalid = body; invalid["mtp_max_draft_tokens"] = 4294967297LL;
        response = server.post("/v1/chat/completions", invalid); CHECK(response && response->status == 400);
        invalid = body; invalid["stop_sequences"] = {"stop"};
        response = server.post("/v1/messages", invalid); CHECK(response && response->status == 501);
        CHECK(!fs::exists(path / "loads") && server.get("/api/runtime/instances")["data"].empty());
        int loads = 0;
        for (const auto* route : {"/v1/chat/completions", "/v1/messages"}) for (bool stream : {false, true}) {
            body["stream"] = stream;
            response = server.post(route, body); CHECK(response && response->status == 200);
            if (!stream) {
                const auto result = Json::parse(response->body);
                const auto content = result.contains("choices") ? result["choices"][0]["message"]["content"] : result["content"][0]["text"];
                const auto observed = Json::parse(content.get<std::string>());
                CHECK(result["model"] == "fast" && observed["top_k"] == 7);
                CHECK(std::abs(observed["temperature"].get<double>() - 0.4) < 0.0001);
            } else CHECK(response->get_header_value("Content-Type").find("text/event-stream") == 0 && response->body.find("fast") != std::string::npos);
            CHECK(fs::file_size(path / "loads") == static_cast<std::uintmax_t>(++loads));
            const auto instances = server.get("/api/runtime/instances")["data"];
            CHECK(instances.size() == 1);
            CHECK(server.complete(server.post("/api/models/unload", {{"instance_id", instances[0]["instance_id"]}}))["status"] == "succeeded");
        }
    }
    for (int mode = 0; mode < 3; ++mode) {
        Server server(executable);
        fixture_model(server.root / "source");
        register_checkpoint(server, server.root / "source", "chat");
        const auto path = server.root / "chat";
        write_file(path / "wait", "");
        if (mode == 1) write_file(path / "fail-load", "");
        Json body{{"model", "chat"}, {"messages", {{{"role", "user"}, {"content", "hello"}}}}, {"max_tokens", 8}, {"stream", true}};
        auto first = std::async(std::launch::async, [&] {
            httplib::Client client("127.0.0.1", server.port);
            client.set_read_timeout(mode == 2 ? 200ms : 10s);
            return client.Post("/v1/chat/completions", body.dump(), "application/json");
        });
        const auto deadline = Clock::now() + 5s;
        while (!fs::exists(path / "entered") && Clock::now() < deadline) std::this_thread::sleep_for(1ms);
        const bool entered = fs::exists(path / "entered");
        auto second = std::async(std::launch::async, [&] { return server.post("/v1/messages", body); });
        const bool waiting = second.wait_for(100ms) == std::future_status::timeout;
        std::vector<std::future<httplib::Result>> additional;
        bool limited = true;
        if (mode == 0) {
            // The first two requests already hold slots. Go one over the shared route limit.
            for (std::size_t i = 0; i < http_stream_limit - 1; ++i) {
                const auto* route = i % 2 == 0 ? "/v1/messages" : "/v1/chat/completions";
                additional.push_back(std::async(std::launch::async, [&, route] { return server.post(route, body); }));
            }
            const auto deadline = Clock::now() + 2s;
            do {
                limited = std::any_of(additional.begin(), additional.end(), [](const auto& request) {
                    return request.wait_for(0ms) == std::future_status::ready;
                });
                if (!limited) std::this_thread::sleep_for(1ms);
            } while (!limited && Clock::now() < deadline);
        }
        const bool empty = server.get("/api/runtime/instances")["data"].empty();
        const bool listed = server.get("/v1/models")["data"].size() == 1;
        const bool disconnected = mode != 2 || first.wait_for(2s) == std::future_status::ready;
        write_file(path / "release", "");
        auto a = first.get(), b = second.get();
        CHECK(entered && waiting && limited && empty && listed && disconnected && fs::file_size(path / "loads") == 1);
        if (mode == 0) {
            std::size_t rejected = 0;
            for (auto& request : additional) {
                auto result = request.get();
                CHECK(result && (result->status == 200 || result->status == 429));
                if (result->status == 429) ++rejected;
            }
            CHECK(rejected == 1);
        }
        if (mode == 1) {
            CHECK(a && b && a->status == 500 && b->status == 500);
            CHECK(a->get_header_value("Content-Type").find("application/json") == 0);
            CHECK(b->get_header_value("Content-Type").find("application/json") == 0 && Json::parse(b->body)["type"] == "error");
            CHECK(server.get("/api/runtime/instances")["data"].empty());
            fs::remove(path / "fail-load");
            auto retry = server.post("/v1/messages", body); CHECK(retry && retry->status == 200);
            CHECK(fs::file_size(path / "loads") == 2);
        } else {
            CHECK(mode == 2 ? !a : a && a->status == 200);
            CHECK(b && b->status == 200 && server.get("/api/runtime/instances")["data"].size() == 1);
        }
    }
}

void reply_load_http(const fs::path& executable) {
    for (int mode = 0; mode < 5; ++mode) {
        Server server(executable);
        fixture_model(server.root / "source"); register_checkpoint(server, server.root / "source", "chat");
        const auto model = server.root / "chat";
        write_file(model / "wait", "");
        if (mode == 4) write_file(model / "fail-load", "");
        const auto created = server.post("/api/sessions", {{"model", "chat"}});
        CHECK(created && created->status == 201);
        const auto path = "/api/sessions/" + Json::parse(created->body)["id"].get<std::string>();
        auto body = reply_input(); body["stream"] = mode == 1 || mode == 3 || mode == 4;
        const bool disconnect = mode == 2 || mode == 3;
        auto running = std::async(std::launch::async, [&] {
            httplib::Client client("127.0.0.1", server.port);
            client.set_read_timeout(disconnect ? 200ms : 10s);
            return client.Post(path + "/responses", body.dump(), "application/json");
        });
        const auto deadline = Clock::now() + 5s;
        while (!fs::exists(model / "entered") && Clock::now() < deadline) std::this_thread::sleep_for(1ms);
        const bool entered = fs::exists(model / "entered");
        const auto pending = server.get(path.c_str());
        bool stopped = true;
        if (mode < 2) {
            auto cancel = server.post(path + "/responses/cancel", Json::object());
            stopped = cancel && cancel->status == 200 && Json::parse(cancel->body)["status"] == "running";
        } else if (disconnect) stopped = running.wait_for(2s) == std::future_status::ready;
        write_file(model / "release", "");
        const auto result = running.get();
        CHECK(entered && stopped && pending["state"] == "processing" && pending["runtime_instance_id"].is_null());
        if (disconnect) CHECK(!result);
        else {
            CHECK(result && result->status == 200);
            if (mode == 0) CHECK(Json::parse(result->body)["status"] == "cancelled");
            else CHECK(result->body.find(mode == 4 ? "event: error" : "event: response.interrupted") != std::string::npos);
        }
        Json saved; const auto finished = Clock::now() + 5s;
        do {
            saved = server.get((path + "/responses").c_str())["data"][0];
            if (saved["status"] != "running") break;
            std::this_thread::sleep_for(1ms);
        } while (Clock::now() < finished);
        CHECK(saved["status"] == (mode == 4 ? "failed" : "cancelled") && saved["performance"].is_null());
        const auto instances = server.get("/api/runtime/instances")["data"];
        if (mode == 4) CHECK(instances.empty());
        else {
            CHECK(instances.size() == 1);
            CHECK(server.complete(server.post("/api/models/unload", {{"instance_id", instances[0]["instance_id"]}}))["status"] == "succeeded");
        }
        body["stream"] = false;
        auto replay = server.post(path + "/responses", body);
        CHECK(replay && replay->status == 200 && Json::parse(replay->body) == saved);
        CHECK(fs::file_size(model / "loads") == 1 && server.get("/api/runtime/instances")["data"].empty());
    }
}

template<class Action> void upload_error(const char* code, Action action) {
    try { action(); }
    catch (const Media::Error& error) {
        if (error.code != code) throw std::runtime_error(std::string("expected ") + code + ", got " + error.code + ": " + error.what());
        return;
    }
    throw std::runtime_error(std::string("expected media error: ") + code);
}

void session_checks() {
    server_test::job_fixture::Directory directory;
    Storage storage(directory.root / "sessions.sqlite3");
    fixture_model(directory.root / "model");
    write_file(directory.root / "model.runtime.json", R"({"chat":{"top_k":7,"temperature":0.4,"enable_thinking":false}})");
    ModelCatalog catalog({directory.root});
    EngineFactory factory; factory.backend = "fixture";
    factory.unavailable_reason = [](const tyloi::ModelSource&) { return std::string(); };
    factory.load = [](const fs::path&, const tyloi::server::LoadOptions& options) {
        return std::make_unique<LoadFixture>(options.context_size ? options.context_size : 128);
    };
    EngineInstances models(catalog, storage, factory);
    Media media(storage, directory.root / "media");
    const auto loaded = models.load(catalog.list(true)[0].id);
    std::string preserved, interrupted;
    {
        Sessions sessions(storage, models, media);
        const auto created = sessions.create({{"model", loaded.id}, {"title", "original"}});
        const auto id = preserved = created.at("id").get<std::string>();
        const auto body = reply_input();
        auto reply = sessions.start(id, body);
        CHECK(reply->snapshot()["status"] == "running");
        CHECK(sessions.get(id)["revision"] == 1 && sessions.messages(id)["data"].size() == 1);
        session_error("response_in_progress", [&] { sessions.start(id, body); });
        session_error("response_in_progress", [&] { sessions.erase(id); });
        const auto result = reply->finish();
        CHECK(result["status"] == "completed" && result["output"][0]["text"] == "hi");
        CHECK(result["output_message_id"] == sessions.messages(id)["data"][1]["id"]);
        CHECK(result["settings"]["sampling"].empty());
        CHECK(result["performance"]["sampling"]["top_k"] == 7);
        CHECK(std::abs(result["performance"]["sampling"]["temperature"].get<double>() - 0.4) < 0.0001);
        CHECK(result["performance"]["sampling"]["enable_thinking"] == false);
        CHECK(sessions.get(id)["revision"] == 2 && sessions.get(id)["state"] == "idle");
        auto streamed = body; streamed["stream"] = true;
        CHECK(sessions.start(id, streamed)->finish() == result);
        auto changed = body; changed["input"][0]["text"] = "different";
        session_error("idempotency_conflict", [&] { sessions.start(id, changed); });
        session_error("revision_conflict", [&] { sessions.start(id, reply_input()); });
        CHECK(sessions.messages(id)["data"].size() == 2);
        const auto chained_id = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        for (int i = 0; i < 10; ++i) {
            auto first = sessions.start(chained_id, reply_input("hello", sessions.get(chained_id)["revision"]));
            auto finishing = std::async(std::launch::async, [&] { return first->finish(); });
            const auto deadline = Clock::now() + 5s;
            while (sessions.get(chained_id)["state"] == "processing" && Clock::now() < deadline) std::this_thread::yield();
            auto second = sessions.start(chained_id, reply_input("slow", sessions.get(chained_id)["revision"]));
            CHECK(finishing.get()["status"] == "completed");
            CHECK(sessions.cancel(chained_id)["status"] == "running");
            CHECK(second->finish()["status"] == "cancelled");
        }
        const auto original_messages = sessions.messages(id)["data"];
        auto forked = sessions.fork(id, {{"at_message_id", original_messages[0]["id"]}});
        CHECK(forked["revision"] == 1);
        CHECK(sessions.messages(forked["id"])["data"][0] == original_messages[0]);
        sessions.rewind(id, {{"expected_revision", 2}, {"at_message_id", original_messages[0]["id"]}, {"include_message", false}});
        CHECK(sessions.get(id)["revision"] == 0 && sessions.responses(id)["data"].empty());
        CHECK(sessions.messages(forked["id"])["data"].size() == 1);
        session_error("message_not_found", [&] { sessions.rewind(id, {{"expected_revision", 0}, {"at_message_id", original_messages[0]["id"]}}); });
        auto appended = sessions.append(id, {{"expected_revision", 0}, {"role", "user"}, {"parts", body["input"]}});
        CHECK(appended["session"]["revision"] == 1);
        auto archive = sessions.export_archive(id);
        const auto imported = sessions.import_archive(archive);
        CHECK(imported["messages_imported"] == 1 && imported["media_imported"] == 0);
        CHECK(sessions.messages(imported["session"]["id"])["data"][0]["parts"] == body["input"]);
        const auto before = sessions.list()["data"].size();
        archive["messages"].push_back({{"role", "invalid"}, {"parts", body["input"]}, {"created_at", "bad"}});
        session_error("invalid_request", [&] { sessions.import_archive(archive); });
        CHECK(sessions.list()["data"].size() == before);
        auto invalid_date = sessions.export_archive(id);
        invalid_date["messages"][0]["created_at"] = "2026-02-30T00:00:00Z";
        session_error("invalid_request", [&] { sessions.import_archive(invalid_date); });
        CHECK(sessions.list()["data"].size() == before);
        auto malformed_media = sessions.export_archive(id); malformed_media["media"] = Json::array({Json::object()});
        session_error("invalid_request", [&] { sessions.import_archive(malformed_media); });
        CHECK(sessions.list()["data"].size() == before);
        // Media uploads are stored and archived, but no native path turns them into tensors.
        const std::string picture{"tyloinfer-media-check"}, sound{"audio"};
        const std::string digest{"2b03e8c6dff53e6694f0f92589500c61062a1789d8e5d5b65714f64cf2c000a7"};
        const auto stored = media.put(picture, "image/png; charset=binary", digest);
        CHECK(stored["media"]["sha256"] == digest && stored["media"]["mime_type"] == "image/png" &&
            stored["media"]["byte_size"] == picture.size() && !stored["created_at"].is_null());
        CHECK(fs::file_size(directory.root / "media" / "2b" / "03" / digest) == picture.size());
        CHECK(media.put(picture, "application/octet-stream", digest)["media"]["id"] == stored["media"]["id"]);
        upload_error("media_digest_mismatch", [&] { media.put(picture, "image/png", std::string(64, '0')); });
        upload_error("unsupported_media_type", [&] { media.put(picture, "application/x-shockwave-flash", digest); });
        upload_error("empty_media", [&] { media.put("", "image/png", digest); });
        const auto& reference = stored["media"];
        const auto attached = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        const auto image = Json::array({{{"type", "image"}, {"media", reference}, {"width", 8}}});
        CHECK(sessions.append(attached, {{"expected_revision", 0}, {"role", "user"}, {"parts", image}})
            ["message"]["parts"][0]["media"]["id"] == reference["id"]);
        auto wrong_digest = reference; wrong_digest["sha256"] = std::string(64, '0');
        session_error("media_reference_mismatch", [&] { sessions.append(attached,
            {{"expected_revision", 1}, {"role", "user"}, {"parts", Json::array({{{"type", "image"}, {"media", wrong_digest}}})}}); });
        auto unknown = reference; unknown["id"] = normalize_uuid({});
        session_error("media_not_found", [&] { sessions.append(attached,
            {{"expected_revision", 1}, {"role", "user"}, {"parts", Json::array({{{"type", "image"}, {"media", unknown}}})}}); });
        const auto clip = media.put(sound, "audio/mpeg", "6ed8919ce20490a5e3ad8630a4fab69475297abd07db73918dd5f36fcfaeb11b");
        session_error("media_type_mismatch", [&] { sessions.append(attached,
            {{"expected_revision", 1}, {"role", "user"}, {"parts", Json::array({{{"type", "image"}, {"media", clip["media"]}}})}}); });
        session_error("invalid_request", [&] { sessions.append(attached,
            {{"expected_revision", 1}, {"role", "user"}, {"parts", Json::array({{{"type", "audio"}, {"media", reference}}})}}); });
        session_error("media_unavailable", [&] { sessions.append(attached,
            {{"expected_revision", 1}, {"role", "user"}, {"parts", Json::array({{{"type", "document"}, {"media", reference}, {"name", "note.txt"}}})}}); });
        CHECK(sessions.get(attached)["revision"] == 1);
        auto attached_input = reply_input("look", 1); attached_input["input"] = image;
        session_error("media_unavailable", [&] { sessions.start(attached, attached_input); });
        CHECK(sessions.get(attached)["revision"] == 1 && sessions.responses(attached)["data"].empty());
        auto with_media = sessions.export_archive(attached);
        CHECK(with_media["media"].size() == 1 && with_media["media"][0]["data_base64"] == base64_encode(picture) &&
            with_media["media"][0]["sha256"] == digest && with_media["media"][0]["document"].is_null());
        const auto reattached = sessions.import_archive(with_media);
        CHECK(reattached["media_imported"] == 1 && reattached["messages_imported"] == 1);
        const auto rebound = sessions.messages(reattached["session"]["id"])["data"][0]["parts"][0]["media"];
        // The archive digest already has a local row, so the import reuses it instead of duplicating the blob.
        CHECK(rebound == reference);
        CHECK(sessions.export_archive(reattached["session"]["id"])["media"][0]["data_base64"] == base64_encode(picture));
        auto without_media = with_media; without_media["media"] = Json::array();
        session_error("archive_media_missing", [&] { sessions.import_archive(without_media); });
        auto tampered = with_media; tampered["media"][0]["data_base64"] = base64_encode("tampered");
        upload_error("media_digest_mismatch", [&] { sessions.import_archive(tampered); });
        auto documented = with_media; documented["media"][0]["document"] = {{"name", "note"}};
        session_error("media_unavailable", [&] { sessions.import_archive(documented); });
        const auto tool_session = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        auto tool_input = reply_input("tool");
        tool_input["tools"] = Json::array({{{"type", "function"}, {"function", {{"name", "lookup"}}}}});
        const auto tool_reply = sessions.start(tool_session, tool_input)->finish();
        CHECK(tool_reply["status"] == "completed" && tool_reply["output"][0]["type"] == "reasoning");
        CHECK(tool_reply["output"][2]["type"] == "tool_call" && tool_reply["output"][2]["arguments"].is_object());
        auto tool_result = reply_input("hello", 2); tool_result["input_role"] = "tool";
        tool_result["input"] = Json::array({{{"type", "tool_result"}, {"call_id", "call-1"}, {"result", "hello"}}});
        CHECK(sessions.start(tool_session, tool_result)->finish()["status"] == "completed");
        const auto fragmented_id = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        auto fragmented_input = tool_input;
        fragmented_input["request_id"] = normalize_uuid({});
        fragmented_input["input"] = Json::array({{{"type", "text"}, {"text", "fragmented-tool"}}});
        const auto fragmented_reply = sessions.start(fragmented_id, fragmented_input)->finish();
        CHECK(fragmented_reply["status"] == "completed");
        const auto& fragmented_call = fragmented_reply["output"][2];
        CHECK(fragmented_call["call_id"] == "call-1" && fragmented_call["name"] == "lookup");
        CHECK(fragmented_call["arguments"] == Json({{"x", 1}}));
        CHECK(sessions.messages(fragmented_id)["data"][1]["parts"][2] == fragmented_call);
        {
            auto access = storage.access();
            sqlite::Statement large(access.database, "UPDATE responses SET output_json=? WHERE session_id=?");
            large.bind(1, Json::array({{{"type", "text"}, {"text", std::string(9 * 1024 * 1024, 'x')}}}).dump());
            large.bind(2, tool_session); large.step();
        }
        session_error("result_limit", [&] { sessions.responses(tool_session); });
        CHECK(sessions.responses(tool_session, 1)["data"].size() == 1);
        auto preset = sessions.put_preset({{"name", "text"}, {"settings", Json::object()}});
        CHECK(preset["settings"]["sampling"].empty());
        session_error("generation_preset_conflict", [&] { sessions.put_preset({{"name", "text"}, {"settings", Json::object()}}); });
        preset = sessions.put_preset({{"name", "renamed"}, {"settings", {{"sampling", {{"top_k", 3}, {"temperature", 0}}}}}}, preset["id"]);
        CHECK(sessions.presets()["data"][0]["name"] == "renamed");
        CHECK(preset["settings"]["sampling"] == Json({{"top_k", 3}, {"temperature", 0}}));
        auto overridden = reply_input(); overridden["sampling"] = preset["settings"]["sampling"];
        const auto overridden_id = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        const auto explicit_result = sessions.start(overridden_id, overridden)->finish();
        CHECK(explicit_result["performance"]["sampling"]["top_k"] == 3);
        CHECK(explicit_result["performance"]["sampling"]["temperature"] == 0);
        CHECK(explicit_result["performance"]["sampling"]["enable_thinking"] == false);
        sessions.erase_preset(preset["id"]);
        CHECK(sessions.presets()["data"].empty());
        const auto cancelled_id = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        auto running = sessions.start(cancelled_id, reply_input("slow"));
        CHECK(sessions.cancel(cancelled_id)["status"] == "running");
        CHECK(running->finish()["status"] == "cancelled");
        CHECK(sessions.get(cancelled_id)["state"] == "interrupted");
        CHECK(sessions.messages(cancelled_id)["data"].size() == 1);
        const auto same_key_a = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        const auto same_key_b = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        const auto shared_key = reply_input("slow");
        auto request_a = sessions.start(same_key_a, shared_key);
        auto request_b = sessions.start(same_key_b, shared_key);
        CHECK(request_a->snapshot()["status"] == "running" && request_b->snapshot()["status"] == "running");
        sessions.cancel(same_key_a); CHECK(request_a->finish()["status"] == "cancelled");
        sessions.cancel(same_key_b); CHECK(request_b->finish()["status"] == "cancelled");
        const auto abandoned = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        sessions.start(abandoned, reply_input("slow")).reset();
        CHECK(sessions.responses(abandoned)["data"][0]["status"] == "cancelled");
        const auto sid = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        {
            auto access = storage.access();
            sqlite::execute(access.database, "CREATE TRIGGER fail_begin BEFORE INSERT ON responses BEGIN SELECT RAISE(ABORT,'begin failure'); END");
        }
        try { sessions.start(sid, reply_input()); CHECK(false); } catch (const sqlite::Error&) {}
        CHECK(sessions.messages(sid)["data"].empty() && sessions.get(sid)["revision"] == 0);
        {
            auto access = storage.access(); sqlite::execute(access.database, "DROP TRIGGER fail_begin");
        }
        auto unsaved = sessions.start(sid, reply_input());
        {
            auto access = storage.access();
            sqlite::execute(access.database, "CREATE TRIGGER fail_save BEFORE UPDATE ON responses WHEN NEW.status='completed' BEGIN SELECT RAISE(ABORT,'save failure'); END");
        }
        session_error("response_save_failed", [&] { unsaved->finish(); });
        CHECK(sessions.messages(sid)["data"].size() == 1);
        CHECK(sessions.responses(sid)["data"][0]["status"] == "running");
        interrupted = sid;
        {
            auto access = storage.access(); sqlite::execute(access.database, "DROP TRIGGER fail_save");
        }
        session_error("response_save_failed", [&] { unsaved->next(); });
        session_error("response_save_failed", [&] { unsaved->snapshot(); });
        try { unsaved->finish(); CHECK(false); }
        catch (const Sessions::Error& error) {
            CHECK(error.code == "response_save_failed" && error.details["execution_status"] == "completed");
            CHECK(error.details["saved"] == false);
        }
        CHECK(sessions.messages(sid)["data"].size() == 1);
        auto active_id = sessions.create({{"model", loaded.id}})["id"].get<std::string>();
        auto active = sessions.start(active_id, reply_input("slow"));
        sessions.request_stop();
        session_error("server_stopping", [&] { sessions.start(active_id, reply_input()); });
        CHECK(sessions.get(active_id)["state"] == "processing");
        sessions.shutdown();
        CHECK(active->snapshot()["status"] == "cancelled");
    }
    {
        Sessions recovered(storage, models, media);
        CHECK(recovered.get(preserved)["revision"] == 1);
        CHECK(recovered.get(interrupted)["state"] == "interrupted");
        CHECK(recovered.responses(interrupted)["data"][0]["error"]["code"] == "response_interrupted");
        CHECK(recovered.start(interrupted, reply_input("hello", 1))->finish()["status"] == "completed");
        const auto failed_id = recovered.create({{"model", loaded.id}})["id"].get<std::string>();
        CHECK(recovered.start(failed_id, reply_input("fail"))->finish()["status"] == "failed");
        CHECK(recovered.get(failed_id)["state"] == "error");
        CHECK(recovered.messages(failed_id)["data"].size() == 1);
    }
    models.shutdown();
}

void session_http_checks(const fs::path& executable) {
    Server server(executable);
    fixture_model(server.root / "model");
    const auto artifact = register_checkpoint(server, server.root / "model", "chat");
    CHECK(server.complete(server.post("/api/models/load", {{"artifact_id", artifact}}))["status"] == "succeeded");
    auto create = server.post("/api/sessions", {{"model", "chat"}});
    CHECK(create && create->status == 201);
    const auto id = Json::parse(create->body)["id"].get<std::string>();
    const auto path = "/api/sessions/" + id;
    const auto input = reply_input();
    auto result = server.post(path + "/responses", input);
    CHECK(result && result->status == 200 && Json::parse(result->body)["status"] == "completed");
    CHECK(server.get((path + "/messages").c_str())["data"].size() == 2);
    auto streaming = reply_input("hello", 2); streaming["stream"] = true;
    result = server.post(path + "/responses", streaming);
    CHECK(result && result->status == 200);
    const auto stream_data = result->body;
    CHECK(stream_data.find("event: response.completed") != std::string::npos);
    CHECK(stream_data.find("event: response.text.delta") != std::string::npos);
    std::istringstream lines(stream_data); std::string line; std::size_t sequence = 0, terminal = 0;
    while (std::getline(lines, line)) if (line.rfind("data: ", 0) == 0) {
        const auto event = Json::parse(line.substr(6));
        CHECK(event["session_id"] == id && event["sequence"] == sequence++);
        if (event["payload"]["type"] == "response.completed") ++terminal;
    }
    CHECK(terminal == 1 && sequence >= 4);
    const auto replay = server.post(path + "/responses", streaming);
    CHECK(replay && replay->status == 200 && replay->body.find("response.completed") != std::string::npos);
    CHECK(server.get((path + "/messages").c_str())["data"].size() == 4);
    auto slow = reply_input("slow", 4); slow["stream"] = true;
    httplib::Client client("127.0.0.1", server.port);
    httplib::Request request; request.method = "POST"; request.path = path + "/responses";
    request.set_header("Content-Type", "application/json"); request.body = slow.dump();
    request.content_receiver = [](const char*, std::size_t, std::uint64_t, std::uint64_t) { return false; };
    client.send(request);
    const auto deadline = Clock::now() + 5s;
    while (Clock::now() < deadline && server.get(path.c_str())["state"] == "processing") std::this_thread::sleep_for(10ms);
    CHECK(server.get(path.c_str())["state"] == "interrupted");
    const auto responses = server.get((path + "/responses").c_str())["data"];
    CHECK(std::any_of(responses.begin(), responses.end(), [](const Json& value) { return value.at("status") == "cancelled"; }));
    result = server.post("/api/presets", {{"name", "chat"}, {"settings", Json::object()}});
    CHECK(result && result->status == 201);
    CHECK(server.get("/api/presets")["data"].size() == 1);
    result = client.Get("/api/sessions?limit=-1"); CHECK(result && result->status == 400);
    result = server.post(path + "/messages", {{"expected_revision", false}, {"role", "user"}, {"parts", input["input"]}});
    CHECK(result && result->status == 400);
    result = server.post(path + "/messages", {{"expected_revision", 0}, {"role", "user"}, {"parts", input["input"]}});
    CHECK(result && result->status == 409 && Json::parse(result->body)["error"]["details"]["actual_revision"] == 5);
    server.process->close_input(); CHECK(server.process->wait() == 0);
    server.process.reset();
    Storage reopened(server.root / "data" / "server.sqlite3");
    ModelCatalog catalog({server.root / "data" / "models"}); EngineInstances models(catalog, reopened, {});
    Media restored_media(reopened, server.root / "data" / "media");
    Sessions restored(reopened, models, restored_media);
    CHECK(restored.messages(id)["data"].size() == 5 && restored.presets()["data"].size() == 1);
    CHECK(restored.start(id, input)->finish()["status"] == "completed");
}

void shutdown_checks(const fs::path& executable) {
    Server server(executable);
    const auto alpha = server.root / "alpha", beta = server.root / "beta";
    fixture_model(alpha); fixture_model(beta);
    auto registered = server.post("/api/models/directories/register", {{"path", path_utf8(server.root)}});
    CHECK(registered && registered->status == 200);
    std::map<std::string, std::string> artifacts;
    const auto listing = Json::parse(registered->body);
    for (const auto& artifact : listing["data"]) artifacts.emplace(artifact["name"], artifact["id"]);
    const auto loaded = server.complete(server.post("/api/models/load", {{"artifact_id", artifacts.at("alpha")}}));
    CHECK(loaded["status"] == "succeeded");
    const auto created = server.post("/api/sessions", {{"model", "alpha"}});
    CHECK(created && created->status == 201);
    const auto session_path = "/api/sessions/" + Json::parse(created->body)["id"].get<std::string>();
    auto reply = std::async(std::launch::async, [&] { return server.post(session_path + "/responses", reply_input("slow")); });
    const auto deadline = Clock::now() + 5s;
    while (server.get(session_path.c_str())["state"] != "processing" && Clock::now() < deadline) std::this_thread::sleep_for(1ms);
    CHECK(server.get(session_path.c_str())["state"] == "processing");
    const auto message = [&](bool stream) {
        return server.post("/v1/messages", {{"model", "alpha"}, {"max_tokens", 32}, {"stream", stream},
            {"messages", {{{"role", "user"}, {"content", "slow"}}}}});
    };
    auto ordinary = std::async(std::launch::async, [&] { return message(false); });
    auto stream = std::async(std::launch::async, [&] { return message(true); });
    while (server.get("/api/runtime/instances")["data"][0]["active_requests"] != 3 && Clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    CHECK(server.get("/api/runtime/instances")["data"][0]["active_requests"] == 3);
    const auto loading = server.post("/api/models/load", {{"artifact_id", artifacts.at("beta")}, {"requirements", {{"context_size", 15}}}});
    CHECK(loading && loading->status == 202);
    while (!fs::exists(beta / "entered") && Clock::now() < deadline) std::this_thread::sleep_for(1ms);
    CHECK(fs::exists(beta / "entered"));
    server.process->close_input();
    httplib::Result rejected;
    do {
        rejected = server.post("/api/sessions", {{"model", "alpha"}});
        if (rejected && rejected->status == 503) break;
        std::this_thread::sleep_for(1ms);
    } while (Clock::now() < deadline);
    CHECK(rejected && rejected->status == 503 && Json::parse(rejected->body)["error"]["code"] == "server_stopping");
    const auto inference = server.post("/v1/chat/completions", {{"model", "alpha"}});
    CHECK(inference && inference->status == 503);
    CHECK(Json::parse(inference->body)["error"]["type"] == "server_stopping");
    const auto refused = server.post("/v1/messages", {{"model", "alpha"}});
    CHECK(refused && refused->status == 503 && Json::parse(refused->body)["error"]["type"] == "overloaded_error");
    CHECK(refused->get_header_value("Retry-After") == "1");
    CHECK(server.get("/health")["status"] == "ok");
    const auto operation = loading->get_header_value("Location");
    const auto cancelled = server.post(operation + "/cancel", Json::object());
    CHECK(cancelled && cancelled->status == 200);
    CHECK(reply.wait_for(2s) == std::future_status::ready);
    const auto response = reply.get();
    CHECK(response && response->status == 200 && Json::parse(response->body)["status"] == "cancelled");
    CHECK(ordinary.wait_for(2s) == std::future_status::ready && stream.wait_for(2s) == std::future_status::ready);
    const auto ended = ordinary.get(), streamed = stream.get();
    CHECK(ended && ended->status == 409);
    const auto error = Json::parse(ended->body)["error"];
    CHECK(error["type"] == "invalid_request_error" && error["message"] == "native generation was cancelled");
    CHECK(streamed && streamed->status == 200 && streamed->body.find("event: error") != std::string::npos);
    CHECK(streamed->body.find("message_stop") == std::string::npos);
    CHECK(server.process->running());
    write_file(beta / "release", "");
    CHECK(server.process->wait() == 0);
}

int run_tests(const std::vector<fs::path>& args) try {
    if (args.size() == 3 && args[1] == "--fixture-server") return fixture_server(args[2]);
    if (args.size() == 1) { layer_progress_checks(); server_test::jobs_checks(); }
    else if (args.size() == 2 && args[1] == "--jobs") jobs_http_checks(fs::absolute(args[0]));
    else if (args.size() == 2 && args[1] == "--runtime-observation") runtime_observation_checks(fs::absolute(args[0]));
    else if (args.size() == 2 && args[1] == "--policies") policy_load_checks(fs::absolute(args[0]));
    else if (args.size() == 2 && args[1] == "--compatibility") compat_checks(fs::absolute(args[0]));
    else if (args.size() == 2 && args[1] == "--names") {
        names_checks();
        names_http_checks(fs::absolute(args[0]));
    } else if (args.size() == 2 && args[1] == "--load") {
        acquire_checks();
        reply_load_checks();
        const auto executable = fs::absolute(args[0]);
        load_http_checks(executable);
        reply_load_http(executable);
    } else if (args.size() == 2 && args[1] == "--sessions") {
        session_checks();
        const auto executable = fs::absolute(args[0]);
        session_http_checks(executable);
        shutdown_checks(executable);
    } else return 2;
    std::cout << "Native server job and observation checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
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
