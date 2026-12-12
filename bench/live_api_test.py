"""Functional acceptance against a running native TyloInfer server.

Use a dedicated instance for prefix checks so per-model counters only include
the test requests. Missing optional models and Agent hosts are reported as skips.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
from threading import Barrier, BrokenBarrierError
import time
from urllib.parse import urlencode
from uuid import uuid4

if __package__ in (None, ""):
    from api_bench import BenchmarkError, Client, number, require, sse_events, token_count
else:
    from .api_bench import BenchmarkError, Client, number, require, sse_events, token_count


DECISION = {
    "state": "A scheduled backup finished successfully and its checksum matched.",
    "questions": {
        "verified": {"type": "noul", "instructions": "Did the backup verify?"},
        "summary": {"type": "choice", "criteria": {"succeeded": None, "failed": None}},
        "confidence": {"type": "score", "criteria": ["low", "high"]},
    },
}
PROMPT = "Explain why reading contiguous blocks is usually faster than reading individual bytes."
PARAGRAPH = (
    "A cache keeps recently accessed data close to its consumers. Each entry can be evicted "
    "when another allocation needs the space. A cache hit avoids reconstructing the stored state. "
)
TERMINAL = {"succeeded", "failed", "cancelled", "interrupted"}


def failure_reason(error):
    message = str(error)
    if message.startswith(("/", "could not read /")):
        status = re.search(r" returned HTTP ([1-5][0-9]{2})$", message)
        return "HTTP " + status[1] if status else "HTTP request or response failed"
    return message


class Results:
    def __init__(self):
        self.checks = []

    def run(self, name, check, *, report_details=True):
        try:
            details = check()
        except BenchmarkError as error:
            self.checks.append({"check": name, "status": "fail", "reason": failure_reason(error)})
        except (KeyError, TypeError, IndexError, ValueError, OSError) as error:
            self.checks.append({"check": name, "status": "fail", "reason": type(error).__name__})
        else:
            self.checks.append({"check": name, "status": "pass", **((details or {}) if report_details else {})})
            return details
        return None

    def skip(self, name, reason):
        self.checks.append({"check": name, "status": "skip", "reason": reason})

    def report(self):
        states = {item["status"] for item in self.checks}
        missing_model = any(item["check"] == "model_fixture" and item["status"] == "skip" for item in self.checks)
        status = "fail" if "fail" in states else "skip" if missing_model or "pass" not in states else "pass"
        return {"status": status, "checks": self.checks}


def client(args, url, key_env):
    return Client({"url": url, "model": args.model, "key_env": key_env}, args.timeout)


def ready(api):
    health = api.json("/health")
    require(health.get("status") == "ok" and health.get("service") == "tyloinfer-server"
            and health.get("protocol_version") == "1.0",
            "native TyloInfer server identity is unavailable")
    return {}


def instances(api, backend):
    status = api.json("/api/runtime/instances")
    require(status.get("backend") == backend, "server selected a different backend")
    require(isinstance(status.get("data"), list), "invalid runtime instance inventory")
    return status["data"]


def locate(rows, selector, fields):
    matches = [item for item in rows if any(item.get(field) == selector for field in fields)]
    require(len(matches) <= 1, "model selector is ambiguous")
    return matches[0] if matches else None


def run_job(api, route, body):
    accepted = api.json(route, body)
    job = accepted.get("operation_id", "")
    require(accepted.get("status") == "accepted" and re.fullmatch(r"[a-f0-9-]{36}", job),
            "model operation was not accepted")
    deadline = time.monotonic() + api.timeout
    while time.monotonic() < deadline:
        current = api.json("/api/jobs/" + job)
        status = current.get("status")
        if status in TERMINAL:
            require(status == "succeeded", "model operation ended in " + status)
            require(isinstance(current.get("result"), dict), "model operation has no result")
            return current["result"]
        time.sleep(0.25)
    raise BenchmarkError("model operation did not reach a terminal state")


def loaded(api, instance, backend, aliases):
    current = api.json("/api/runtime/instances/" + instance["instance_id"])
    require(current.get("state") == "loaded" and current.get("backend") == backend,
            "model instance did not load on the expected backend")
    available = {item.get("id") for item in api.json("/v1/models").get("data", [])}
    identifiers = (aliases.get(current["model"]), current["model"], current["instance_id"])
    current["api_model"] = next((name for name in identifiers if name and name in available), None)
    require(current["api_model"], "loaded model is absent from the inference API")
    return current


def stream(api, route, payload):
    deadline = time.perf_counter_ns() + int(api.timeout * 1e9)
    with api.open(route, payload) as response:
        require(response.headers.get_content_type() == "text/event-stream", "response is not an SSE stream")
        for data, _ in sse_events(response, deadline):
            if data == b"[DONE]":
                yield None
                return
            event = json.loads(data)
            require(isinstance(event, dict) and "error" not in event and event.get("type") != "error",
                    "server returned an SSE error")
            yield event


def usage_counts(usage, maximum, names=("prompt_tokens", "completion_tokens")):
    prompt, completion = (token_count(usage.get(name), name) for name in names)
    require(prompt > 0 and 0 < completion <= maximum, "generation token counts are outside the request")
    return {"prompt_tokens": prompt, "completion_tokens": completion}


def chat(api, model, messages, maximum, *, streaming=False, mtp=False, prefix=False, minimum=0):
    body = {"model": model, "messages": messages, "max_tokens": maximum,
            "temperature": 0, "enable_mtp": mtp, "mfq_prefix_cache_enabled": prefix,
            "stream": streaming}
    if minimum:
        body["mfq_min_cached_tokens"] = minimum
    route = "/v1/chat/completions"
    if not streaming:
        result = api.json(route, body)
        require(result.get("object") == "chat.completion" and result.get("model") == model, "invalid chat response")
        choice = result["choices"][0]
        message = choice["message"]
        require(message.get("role") == "assistant" and choice.get("finish_reason")
                and (message.get("content") or message.get("reasoning_content")), "chat returned no output")
        return usage_counts(result["usage"], maximum)
    body["stream_options"] = {"include_usage": True}
    done = finished = output = False
    usage = None
    for event in stream(api, route, body):
        if event is None:
            done = True
            break
        require(event.get("object") == "chat.completion.chunk" and event.get("model") == model,
                "chat stream returned an invalid model or event type")
        for choice in event.get("choices", []):
            finished |= bool(choice.get("finish_reason"))
            delta = choice.get("delta", {})
            output |= bool(delta.get("content") or delta.get("reasoning_content"))
        if event.get("usage") is not None:
            usage = event["usage"]
    require(done and finished and output and isinstance(usage, dict), "chat stream did not finish with output and usage")
    return usage_counts(usage, maximum)


def anthropic(api, model, maximum):
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": maximum, "stream": True}
    kinds = set()
    usage = None
    for event in stream(api, "/v1/messages", body):
        require(event is not None, "unexpected terminator in an Anthropic stream")
        kind = event.get("type")
        kinds.add(kind)
        if kind == "message_delta":
            usage = event.get("usage")
    require({"message_start", "content_block_delta", "message_delta", "message_stop"} <= kinds
            and isinstance(usage, dict), "Anthropic stream did not finish with output and usage")
    return usage_counts(usage, maximum, ("input_tokens", "output_tokens"))


def serving(api, model):
    return api.json("/api/runtime/serving?" + urlencode({"scope": "session", "model": model}))["totals"]


def verify_prefix(before, after, request, minimum):
    delta = {key: token_count(after[key] - before[key], key) for key in
             ("completed_requests", "prompt_tokens", "cached_tokens", "prefill_tokens")}
    require(delta["completed_requests"] == 1 and delta["prompt_tokens"] == request["prompt_tokens"],
            "serving counters did not isolate exactly one request")
    cached = delta["cached_tokens"]
    require((cached >= minimum if minimum else cached == 0) and cached < delta["prompt_tokens"]
            and cached + delta["prefill_tokens"] == delta["prompt_tokens"],
            "prefix cache token counts do not match the request")
    return {"cached_tokens": cached, "prefill_tokens": delta["prefill_tokens"]}


def concurrent_chat(api, instance, requests, maximum):
    require(token_count(instance.get("max_requests"), "concurrent request capacity") >= requests,
            "loaded instance has insufficient concurrency")
    instance_route = "/api/runtime/instances/" + instance["instance_id"]
    keys = ("continuous_batching_decode_batches", "continuous_batching_decode_tokens")
    def counters():
        metrics = dict(api.json(instance_route)["metrics"])
        return [token_count(metrics.get(key), key) for key in keys]
    before = counters()
    start = Barrier(requests, timeout=api.timeout)
    def generate(row):
        try:
            start.wait()
        except BrokenBarrierError:
            raise BenchmarkError("could not start concurrent requests") from None
        messages = [{"role": "user", "content": f"Example {row}. {PROMPT}"}]
        return chat(api, instance["api_model"], messages, maximum, streaming=True)
    with ThreadPoolExecutor(max_workers=requests) as pool:
        outputs = list(pool.map(generate, range(requests)))
    after = counters()
    batches, tokens = (current - previous for previous, current in zip(before, after))
    require(tokens > batches > 0, "requests did not execute a shared decode batch")
    return {"requests": len(outputs), "decode_batches": batches, "decode_tokens": tokens}


def decisions(api, model, route):
    result = api.json(route, {"model": model, **DECISION})
    require(result.get("object") == "structured_decision", "invalid decision response")
    answers = result["answers"]
    expected = {"verified": ("noul", {"yes", "no"}), "summary": ("choice", {"succeeded", "failed"}),
                "confidence": ("score", {"0", "1"})}
    require(set(answers) == set(expected), "decision question count or IDs changed")
    for key, (kind, labels) in expected.items():
        answer = answers[key]
        probabilities = answer["probabilities"]
        require(answer.get("type") == kind and set(probabilities) == labels, "decision options changed")
        values = [number(value, "decision probability") for value in probabilities.values()]
        require(all(0 <= value <= 1 for value in values) and math.isclose(sum(values), 1, abs_tol=1e-5),
                "decision probabilities do not form a distribution")
        if kind == "choice":
            winner = answer.get("choice")
            require(winner in labels and probabilities[winner] == max(values), "decision winner does not match probabilities")
        elif kind == "noul":
            require(number(answer.get("noul"), "binary result") == probabilities["yes"],
                    "binary decision does not match the yes probability")
        else:
            require(0 <= number(answer.get("score"), "decision score") <= len(labels) - 1,
                    "decision score is outside its levels")
    usage = result["usage"]
    tokens = token_count(usage["input_tokens"], "decision input tokens")
    cached = token_count(usage["input_tokens_details"]["cached_tokens"], "decision cached tokens")
    require(tokens > 0 and cached <= tokens and usage["output_tokens"] == 0, "invalid decision token counts")
    return {"input_tokens": tokens, "cached_tokens": cached, "answers": len(answers)}


def weight_placement(instance, kind):
    require(instance.get("decisions_available") is True, "loaded model does not expose structured decisions")
    metrics = dict(instance["metrics"])
    if "jev_weights_streamed" in metrics:
        require(metrics["jev_weights_streamed"] == 1, "Jev weight streaming did not activate")
    elif kind == "jev":
        raise BenchmarkError("Jev runtime did not report weight streaming")
    ram = number(metrics.get("ram_weight_bytes"), "streamed RAM weight bytes")
    require(ram > 0, "decision weights are not streamed from RAM")
    return {"ram_weight_bytes": int(ram)}


def verify_speculation(api, model, messages, maximum):
    health = api.json("/runtime/health")
    require(health.get("status") == "ok" and health.get("model") == model
            and health.get("mtp_available") is True, "native predictor fixture is unavailable or serves a different model")
    measurements = {}
    for enabled in (False, True):
        result = api.generate({"model": model, "input": {"messages": messages}, "cache": {"enabled": False},
                               "sampling": {"temperature": 0, "max_new_tokens": maximum, "enable_mtp": enabled},
                               "stream": True, "include_usage": True})
        usage_counts(result.usage, maximum)
        metrics = result.metrics
        require(metrics.get("mtp_used", 0) == int(enabled), "requested native decoding mode was not used")
        if enabled:
            drafted = token_count(metrics.get("mtp_drafted_tokens"), "drafted tokens")
            accepted = token_count(metrics.get("mtp_accepted_tokens"), "accepted tokens")
            require(0 <= accepted <= drafted and drafted > 0, "no actual speculative drafts were produced")
            measurements = {"drafted_tokens": drafted, "accepted_tokens": accepted}
    return measurements


def bridge(api):
    deadline = time.monotonic() + min(15, api.timeout)
    while True:
        status = api.json("/tyloinfer/status")
        core = status.get("core", {})
        require(status.get("plugin") == "@tyloinfer/dsh-host"
                and core.get("connected") is True and core.get("protocol_compatible") is True,
                "Agent host is not connected to a compatible TyloInfer core")
        count = token_count(status.get("configured_models"), "Agent provider model count")
        if count:
            return {"configured_models": count}
        require(time.monotonic() < deadline, "Agent provider did not register any loaded model")
        time.sleep(0.5)


def vision(api, model, path, maximum):
    health = api.json("/runtime/health")
    require(health.get("status") == "ok" and health.get("model") == model
            and health.get("vision_available") is True, "native vision fixture is unavailable or serves a different model")
    with path.open("rb") as file:
        data = file.read((8 << 20) + 1)
    require(len(data) <= 8 << 20, "vision fixture exceeds 8 MiB")
    fixture = json.loads(data)
    require(isinstance(fixture, dict) and set(fixture) == {"messages", "media"}
            and isinstance(fixture["media"], dict) and "binary_file" not in fixture["media"],
            "expected native text messages and inline preprocessed media")
    require(isinstance(fixture["messages"], list)
            and len(json.dumps(fixture["messages"], ensure_ascii=False).encode("utf-8")) <= 64 << 10,
            "vision fixture text exceeds 64 KiB")
    result = api.generate({"model": model, "input": {"messages": fixture["messages"]}, "media": fixture["media"],
                           "cache": {"enabled": False}, "sampling": {"max_new_tokens": maximum, "enable_vision": True,
                                                                      "enable_mtp": False},
                           "stream": True, "include_usage": True})
    require(result.first_delta is not None and number(result.metrics.get("multimodal_ms"), "vision time") > 0,
            "native vision processing did not run")
    return usage_counts(result.usage, maximum)


def check_chat(results, api, instance, args):
    model, serving_name = instance["api_model"], instance["model"]
    content = f"Example {uuid4().hex}. " + (PARAGRAPH * args.prefix_paragraphs if args.prefix_min else "") + PROMPT
    messages = [{"role": "user", "content": content}]
    before = results.run("prefix_before", lambda: serving(api, serving_name), report_details=False) if args.prefix_min else None
    cold = results.run("chat_cold", lambda: chat(api, model, messages, args.output_tokens, prefix=bool(args.prefix_min)))
    middle = results.run("prefix_after_cold", lambda: serving(api, serving_name),
                         report_details=False) if before is not None and cold else None
    if middle is not None:
        results.run("prefix_cold_tokens", lambda: verify_prefix(before, middle, cold, 0))
    warm = results.run("chat_warm_sse", lambda: chat(api, model, messages, args.output_tokens,
                       streaming=True, prefix=bool(args.prefix_min), minimum=args.prefix_min))
    if args.prefix_min and middle is not None and warm:
        results.run("prefix_reuses_tokens",
                    lambda: verify_prefix(middle, serving(api, serving_name), warm, args.prefix_min))
    elif args.prefix_min:
        results.skip("prefix_reuses_tokens", "prerequisite request or counters failed")
    elif not args.prefix_min:
        results.skip("prefix_reuses_tokens", "minimum prefix hit was not requested")
    results.run("agent_anthropic_sse", lambda: anthropic(api, model, args.output_tokens))
    if args.concurrent:
        results.run("concurrent_decode", lambda: concurrent_chat(api, instance, args.concurrent, args.output_tokens))
    if args.speculation:
        features = instance.get("capabilities", {}).get("features", {})
        def speculative():
            require(features.get("mtp") is True, "loaded model does not expose speculative decoding")
            return chat(api, model, messages, args.output_tokens, streaming=True, mtp=True)
        results.run("chat_speculation_requested", speculative)
        if args.native_url:
            results.run("native_speculation_executed", lambda: verify_speculation(
                client(args, args.native_url, args.native_key_env), args.native_model or serving_name,
                messages, args.output_tokens))
        else:
            results.skip("native_speculation_executed", "production chat does not expose per-request draft counters")
    else:
        results.skip("chat_speculation_requested", "speculative fixture was not requested")
    if args.vision_fixture:
        results.run("native_vision", lambda: vision(client(args, args.native_url, args.native_key_env),
                    args.native_model or serving_name, args.vision_fixture, args.output_tokens))
    else:
        results.skip("native_vision", "no preprocessed image fixture was supplied")


def run(args):
    results = Results()
    api = client(args, args.url, args.key_env)
    if results.run("native_health", lambda: ready(api)) is None:
        return results.report()
    selected = results.run("backend_inventory", lambda: {"items": instances(api, args.backend)}, report_details=False)
    if selected is None:
        return results.report()
    aliases = api.json("/api/runtime/model-aliases")["aliases"]
    selector = next((original for original, alias in aliases.items() if alias == args.model), args.model)
    current = locate(selected["items"], selector, ("model", "artifact_id", "instance_id"))
    created = None
    if current is None and args.load:
        artifact = locate(api.json("/api/models").get("data", []), selector, ("name", "id"))
        if artifact:
            requirements = dict(args.requirements)
            if args.kind in {"d1", "jev"}:
                requirements["jev_weights"] = "stream"
            created = current = results.run("model_load", lambda: run_job(
                api, "/api/models/load", {"artifact_id": artifact["id"], "requirements": requirements}),
                report_details=False)
    if current is None:
        if args.optional_model and not any(item["status"] == "fail" for item in results.checks):
            results.skip("model_fixture", "requested optional model fixture is unavailable")
        else:
            results.run("model_fixture", lambda: require(False, "requested model fixture is unavailable"))
    else:
        try:
            instance = results.run("model_instance", lambda: loaded(api, current, args.backend, aliases),
                                   report_details=False)
            if instance and args.kind == "chat":
                check_chat(results, api, instance, args)
            elif instance:
                for route in ("/v1/decisions", "/v1/systemone"):
                    results.run("decision_" + route.rsplit("/", 1)[1],
                                lambda: decisions(api, instance["api_model"], route))
                results.run("decision_streamed_weights", lambda: weight_placement(
                    api.json("/api/runtime/instances/" + instance["instance_id"]), args.kind))
            for name, url in (("dsh", args.dsh_url), ("dsbot", args.dsbot_url)):
                if url:
                    results.run(name + "_host_bridge", lambda: bridge(client(args, url, None)))
                else:
                    results.skip(name + "_host_bridge", "Agent host fixture was not supplied")
        finally:
            if created:
                results.run("model_unload", lambda: run_job(
                    api, "/api/models/unload", {"instance_id": created["instance_id"]}), report_details=False)
    return results.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="native server base URL")
    parser.add_argument("--backend", required=True, choices=("cuda", "metal", "hip", "cpu"))
    parser.add_argument("--model", required=True, help="artifact, instance, or model selector")
    parser.add_argument("--kind", default="chat", choices=("chat", "d1", "jev"))
    parser.add_argument("--load", action="store_true", help="load a catalog fixture when absent and unload it after")
    load_options = parser.add_mutually_exclusive_group()
    load_options.add_argument("--requirements", help="load requirements JSON object")
    load_options.add_argument("--requirements-file", type=Path, help="JSON file containing load requirements")
    parser.add_argument("--optional-model", action="store_true", help="skip when the requested fixture is absent")
    parser.add_argument("--key-env", help="environment variable containing the server API key")
    parser.add_argument("--prefix-min", type=int, default=0, help="minimum required warm cached tokens")
    parser.add_argument("--prefix-paragraphs", type=int, default=64)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--concurrent", type=int, choices=range(2, 9), help="require a shared decode batch")
    parser.add_argument("--speculation", action="store_true")
    parser.add_argument("--native-url", help="direct runtime transport URL for speculative execution evidence")
    parser.add_argument("--native-model", help="direct runtime model name")
    parser.add_argument("--native-key-env", help="environment variable containing the direct runtime API key")
    parser.add_argument("--vision-fixture", type=Path, help="prepared native vision message and media JSON")
    parser.add_argument("--dsh-url", help="optional running DSH host base URL")
    parser.add_argument("--dsbot-url", help="optional running DSBot host base URL")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    try:
        requirements = (args.requirements_file.read_text(encoding="utf-8-sig")
                        if args.requirements_file else args.requirements or "{}")
        args.requirements = json.loads(requirements)
        require(isinstance(args.requirements, dict) and 0 <= args.prefix_min <= 8192
                and 1 <= args.prefix_paragraphs <= 128 and 2 <= args.output_tokens <= 256
                and math.isfinite(args.timeout) and args.timeout > 0
                and (not args.vision_fixture or args.native_url), "invalid acceptance settings")
        require(args.kind == "chat" or not any((args.prefix_min, args.speculation,
                                                args.vision_fixture, args.concurrent)),
                "generation checks require a chat model")
        report = run(args)
    except BenchmarkError as error:
        report = {"status": "fail", "checks": [{"check": "configuration", "status": "fail",
                                                "reason": failure_reason(error)}]}
    except (KeyError, TypeError, IndexError, ValueError, OSError) as error:
        report = {"status": "fail", "checks": [{"check": "configuration", "status": "fail", "reason": type(error).__name__}]}
    print(json.dumps(report, ensure_ascii=False))
    return 1 if report["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
