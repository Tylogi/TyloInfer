"""Measure TyloInfer's streaming HTTP API against an already running server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
import uuid


DEFAULT_PROMPT = (
    "Explain how a runtime can choose which data to keep in faster memory. "
    "Give concrete examples, then discuss the impact of simultaneous requests. "
)
# Unprotected requests must fit below the full-prefill limit.
FULL_PREFILL_LIMIT = 1_000_000
MAX_CACHED_INPUT_BYTES = 8 << 20
MAX_LONG_APPEND_TOKENS = 8192
TOKEN_COUNT_LIMIT = 262_144
READ_LIMIT = 1 << 20
NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
SESSION_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")


class BenchmarkError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise BenchmarkError(message)


def integer(value, label, minimum=0, maximum=None):
    require(type(value) is int and value >= minimum
            and (maximum is None or value <= maximum), f"invalid {label}")
    return value


def number(value, label):
    require(type(value) in (int, float) and math.isfinite(value), f"invalid {label}")
    return value


def token_count(value, label):
    value = number(value, label)
    require(value >= 0 and int(value) == value, f"invalid {label}")
    return int(value)


def rules(values, checks):
    """Return machine-readable violations without echoing service payloads."""
    failures = []
    for key, bounds in checks.items():
        actual = values.get(key)
        for op, expected in bounds.items():
            if type(actual) not in (bool, int, float) or not math.isfinite(actual):
                failures.append({"metric": key, "check": op, "expected": expected, "actual": None})
                continue
            satisfied = {"min": actual >= expected, "max": actual <= expected, "eq": actual == expected}
            if not satisfied[op]:
                failures.append({"metric": key, "check": op, "expected": expected, "actual": actual})
    return failures


def validate_checks(checks):
    require(isinstance(checks, dict), "metric checks must be an object")
    for key, limits in checks.items():
        require(isinstance(key, str) and NAME.fullmatch(key), "invalid metric name")
        require(isinstance(limits, dict) and limits and set(limits) <= {"min", "max", "eq"},
                f"invalid checks for {key}")
        for value in limits.values():
            number(value, f"threshold for {key}")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, profile, timeout):
        url = profile["url"]
        parts = urlsplit(url)
        require(parts.scheme in {"http", "https"} and parts.hostname and not
                (parts.username or parts.password or parts.query or parts.fragment),
                "invalid endpoint URL")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.model = profile["model"]
        self.headers = {"Content-Type": "application/json"}
        if env := profile.get("key_env"):
            key = os.environ.get(env)
            require(key and "\n" not in key and "\r" not in key, "API credential unavailable")
            self.headers["Authorization"] = "Bearer " + key

    def open(self, route, body=None, *, allowed_errors=()):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        request = Request(self.url + route, data=data, headers=self.headers)
        try:
            return build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=self.timeout)
        except HTTPError as error:
            if error.code in allowed_errors:
                return error
            error.close()
            raise BenchmarkError(f"{route} returned HTTP {error.code}") from None
        except (URLError, OSError):
            raise BenchmarkError(f"could not read {route}") from None

    def json(self, route, body=None):
        with self.open(route, body) as reply:
            payload = reply.read(READ_LIMIT + 1)
        require(len(payload) <= READ_LIMIT, f"{route} response is too large")
        obj = json.loads(payload)
        require(isinstance(obj, dict), f"{route} did not return an object")
        return obj

    def count(self, prompt):
        return token_count(self.json("/runtime/count_tokens", {"prompt": prompt})
                           .get("prompt_tokens"), "tokenized prompt count")

    def generate(self, request):
        started = time.perf_counter_ns()
        with self.open("/runtime/generate", request) as reply:
            return read_generation(reply, started, self.timeout)

    def verify_prefix_guard(self):
        nonce = uuid.uuid4().hex
        probe = payload(self.model, nonce + "\n" + 4 * DEFAULT_PROMPT, None,
                        "guard-" + nonce, True, 1, "ordinary", {})
        probe["stream"] = False
        probe["cache"]["minimum_cached_tokens"] = 32
        with self.open("/runtime/generate", probe, allowed_errors=(409,)) as reply:
            verdict = json.loads(reply.read(READ_LIMIT))
            require(reply.status == 409 and isinstance(verdict, dict)
                    and isinstance(verdict.get("error"), dict)
                    and verdict["error"].get("type") == "prefix_cache_miss",
                    "server did not enforce the prefix guard on a short cold probe")


def sse_events(reply, deadline_ns):
    data = []
    size = 0
    while True:
        require(time.perf_counter_ns() <= deadline_ns, "generation timed out")
        raw = reply.readline(READ_LIMIT + 1)
        if not raw:
            return
        require(len(raw) <= READ_LIMIT, "SSE line is too large")
        line = raw.rstrip(b"\r\n")
        if not line:
            if data:
                yield b"\n".join(data), time.perf_counter_ns()
                data.clear()
                size = 0
        elif line.startswith(b"data:"):
            data.append(line[5:].lstrip(b" "))
            size += len(line)
            require(size <= READ_LIMIT, "SSE event is too large")


@dataclass
class StreamResult:
    started: int
    first_delta: int | None
    complete: int
    metrics: dict
    usage: dict


def read_generation(reply, started, timeout):
    first = complete = metrics = usage = None
    for data, received in sse_events(reply, started + int(timeout * 1e9)):
        if data == b"[DONE]":
            require(complete is not None and usage is not None, "generation ended without metrics or usage")
            return StreamResult(started, first, complete, metrics, usage)
        event = json.loads(data)
        require(isinstance(event, dict), "invalid SSE event")
        require("error" not in event, "generation returned an error event")
        kind = event.get("event")
        if kind == "delta" and first is None:
            delta = event.get("delta")
            if isinstance(delta, dict) and any(delta.get(key) for key in
                                               ("content", "reasoning_content", "tool_calls")):
                first = received
        elif kind == "complete":
            require(complete is None and event.get("finish_reason") != "cancelled",
                    "generation cancelled or completed twice")
            metrics = event.get("metrics")
            require(isinstance(metrics, dict), "generation complete event lacks metrics")
            complete = received
        elif kind == "usage":
            usage = event.get("usage")
            require(isinstance(usage, dict), "generation usage event is invalid")
    raise BenchmarkError("generation stream closed before completion")


def guard_prompt(text, tokens=None, *, guarded=False):
    require(isinstance(text, str) and text.strip(), "prompt is empty")
    if tokens is not None:
        integer(tokens, "prompt_tokens", 1, FULL_PREFILL_LIMIT - 1)
    limit = MAX_CACHED_INPUT_BYTES if guarded else FULL_PREFILL_LIMIT
    require(len(text.encode("utf-8")) < limit,
            "prompt exceeds the safe full-prefill size; text append requires a guaranteed cached prefix")


def payload(model, text, tokens, session, cache, max_output, mode, case, *, guard=0):
    guard_prompt(text, tokens, guarded=bool(guard))
    inputs = {"preformatted_prompt": text, "messages": [{"role": "user", "content": DEFAULT_PROMPT}]}
    if tokens is not None:
        require(not cache, "exact synthetic prompt sizing requires disabled prefix caching")
        inputs["benchmark_prompt_tokens"] = tokens
    sampling = {"max_new_tokens": max_output, "temperature": case.get("temperature", 0.7),
                "seed": case.get("seed", 1), "enable_mtp": mode == "spec"}
    if mode == "spec" and "max_drafts" in case:
        sampling["mtp_max_draft_tokens"] = case["max_drafts"]
    cache_options = {"enabled": cache}
    if guard:
        cache_options["minimum_cached_tokens"] = guard
    return {"model": model, "input": inputs, "stream": True, "include_usage": True,
            "cache": cache_options, "sampling": sampling, "session_id": session}


def lane_metrics(result, case, requested, measured=True):
    prompt = token_count(result.usage.get("prompt_tokens"), "prompt tokens")
    completion = token_count(result.usage.get("completion_tokens"), "completion tokens")
    prefill = token_count(result.metrics.get("prefill_tokens"), "prefill tokens")
    long_prefix = case.get("prefix") == "preseeded" and measured
    require(0 < prompt and (prompt < FULL_PREFILL_LIMIT or long_prefix)
            and prefill < FULL_PREFILL_LIMIT and prefill <= prompt, "invalid request token counts")
    require(0 < completion <= requested, "unexpected generation length")
    if not measured:
        return {"prompt_tokens": prompt}
    require(completion >= case.get("min_output_tokens", min(16, requested)), "generation ended too early")
    if "prompt_tokens" in case:
        require(prompt == case["prompt_tokens"], "synthetic prompt token count did not match")
    if "expected_prompt_tokens" in case:
        require(abs(prompt - case["expected_prompt_tokens"]) <= case.get("prompt_tolerance", 8),
                "real prompt token count did not match")
    cached = prompt - prefill
    if case.get("prefix", "disabled") == "disabled":
        require(cached == 0, "request reused a prefix with reuse disabled")
    require(cached >= case.get("min_cached_tokens", 0), "prefix reuse did not reach the requested token count")
    require(prefill <= case.get("max_prefill_tokens", prompt), "too many prompt tokens were recomputed")
    first_group = token_count(result.metrics.get("first_step_tokens"), "first generation group")
    require(result.first_delta is not None and 0 < first_group < completion,
            "missing visible output or steady decode interval")
    pp_ms = number(result.metrics.get("prefill_ms"), "prefill_ms")
    decode_ms = number(result.metrics.get("decode_ms"), "decode_ms")
    first_step_ms = number(result.metrics.get("first_step_ms"), "first_step_ms")
    require(decode_ms > 0 and first_step_ms >= 0 and pp_ms >= 0 and (not prefill or pp_ms > 0),
            "invalid request timing")
    drafts = token_count(result.metrics.get("mtp_drafted_tokens", 0), "draft tokens")
    accepted = token_count(result.metrics.get("mtp_accepted_tokens", 0), "accepted drafts")
    require(accepted <= drafts, "accepted drafts exceed proposed drafts")
    used = result.metrics.get("mtp_used", 0)
    require(used in (0, 1) and bool(used) == (case["mode"] == "spec") and bool(drafts) == bool(used),
            "requested decoding mode did not execute")
    return {"prompt_tokens": prompt, "prefill_tokens": prefill, "cached_tokens": cached,
            "completion_tokens": completion, "first_group_tokens": first_group,
            "first_step_ms": first_step_ms, "http_ttft_ms": (result.first_delta - result.started) / 1e6,
            "http_total_ms": (result.complete - result.started) / 1e6,
            "prefill_tps": 1000 * prefill / pp_ms if pp_ms else None,
            "decode_tps": 1000 * (completion - first_group) / decode_ms,
            "drafted_tokens": drafts, "accepted_tokens": accepted,
            "acceptance": accepted / drafts if drafts else None}


def run_group(client, requests):
    # A common release keeps prompt ingestion out of the lane-start skew.
    barrier = threading.Barrier(len(requests))

    def run(request):
        barrier.wait(timeout=client.timeout)
        return client.generate(request)

    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        return list(pool.map(run, requests))


def aggregate(streams, lanes):
    elapsed = (max(stream.complete for stream in streams)
               - min(stream.first_delta for stream in streams)) / 1e9
    require(elapsed > 0, "invalid shared decode interval")
    tokens = sum(row["completion_tokens"] - row["first_group_tokens"] for row in lanes)
    pp = [row["prefill_tps"] for row in lanes if row["prefill_tps"] is not None]
    acceptance = [row["acceptance"] for row in lanes if row["acceptance"] is not None]
    overlap = max(0, min(stream.complete for stream in streams)
                   - max(stream.first_delta for stream in streams))
    return {"decode_window_ms": elapsed * 1000, "steady_tokens": tokens,
            "decode_overlap_ms": overlap / 1e6,
            "aggregate_decode_tps": tokens / elapsed,
            "min_lane_decode_tps": min(row["decode_tps"] for row in lanes),
            "max_http_ttft_ms": max(row["http_ttft_ms"] for row in lanes),
            "min_prefill_tps": min(pp) if pp else None,
            "min_spec_acceptance": min(acceptance) if acceptance else None,
            "min_cached_tokens": min(row["cached_tokens"] for row in lanes)}


PLACEMENTS = {"vram", "ram", "ssd"}


def placement_checks(placement, status):
    ssd_key = "kv_memory_ssd_enabled" if "kv_memory_ssd_enabled" in status else "qsa_kv_offload_enabled"
    checks = {ssd_key: {"eq": int(placement == "ssd")}}
    if placement == "vram":
        ram_key = "qsa_kv_ram_bytes" if "qsa_kv_ram_bytes" in status else "kv_memory_ram_bytes"
        checks[ram_key] = {"eq": 0}
    elif placement == "ram":
        # Compact QSA allocates raw RAM payload as requests grow. It can
        # report zero live bytes between requests while its RAM mode is active.
        ram_key = "qsa_kv_ram_enabled" if "qsa_kv_ram_enabled" in status else "kv_memory_ram_bytes"
        checks[ram_key] = {"min": 1}
    return rules(status, checks)


def validate_case(case, profiles):
    require(NAME.fullmatch(case["name"]), "invalid case name")
    require(case["profile"] in profiles, "unknown endpoint profile")
    require(case["mode"] in {"ordinary", "spec"}, "invalid decoding mode")
    require(case["round"] in {"cold", "hot"}, "invalid round")
    widths = case["concurrency"]
    require(isinstance(widths, list) and widths and len(set(widths)) == len(widths),
            "concurrency must contain distinct lane counts")
    for value in widths:
        integer(value, "concurrency", 1, 32)
    output = integer(case["max_output_tokens"], "max_output_tokens", 2)
    integer(case.get("min_output_tokens", min(16, output)), "min_output_tokens", 2, output)
    temperature = number(case.get("temperature", 0.7), "temperature")
    require(temperature >= 0, "invalid temperature")
    if "max_drafts" in case:
        require(case["mode"] == "spec", "max_drafts requires speculative decoding")
        integer(case["max_drafts"], "max_drafts", 1)
    prefix = case.get("prefix", "disabled")
    require(prefix in {"disabled", "prime", "preseeded"}, "invalid prefix policy")
    if prefix != "disabled":
        require(case["round"] == "hot" and "prompt_tokens" not in case, "prefix reuse requires a hot real prompt")
        require("prompt_text" in case or "prompt_files" in case, "prefix run requires real prompt input")
        integer(case.get("min_cached_tokens"), "min_cached_tokens", 1)
        integer(case.get("max_prefill_tokens"), "max_prefill_tokens", 1, FULL_PREFILL_LIMIT - 1)
    require(not ("prompt_files" in case and "prompt_text" in case), "choose prompt text or files")
    require(not ("append_file" in case and "append_text" in case), "choose append text or file")
    if "prompt_files" in case:
        require(isinstance(case["prompt_files"], list) and len(case["prompt_files"]) >= max(widths),
                "one prompt file per lane is required")
    if prefix == "preseeded":
        ids = case.get("session_ids", [])
        require(isinstance(ids, list) and len(ids) >= max(widths) and len(set(ids)) == len(ids)
                and all(isinstance(item, str) and SESSION_ID.fullmatch(item) for item in ids),
                "preseeded prefixes require distinct session IDs")
    if "prompt_tokens" in case:
        integer(case["prompt_tokens"], "prompt_tokens", 1, FULL_PREFILL_LIMIT - 1)
    elif "prompt_files" not in case:
        guard_prompt(case.get("prompt_text", DEFAULT_PROMPT) + case.get("append_text", ""),
                     guarded=prefix == "preseeded")
    if "expected_prompt_tokens" in case:
        expected = integer(case["expected_prompt_tokens"], "expected_prompt_tokens", 1)
        integer(case.get("prompt_tolerance", 8), "prompt_tolerance", 0)
        if expected >= FULL_PREFILL_LIMIT:
            require(prefix == "preseeded", "1M requires an existing guarded prefix")
    for key in ("accept", "status_delta"):
        validate_checks(case.get(key, {}))


def read_prompt_file(path, ceiling):
    with path.open("rb") as source:
        raw = source.read(ceiling)
    require(len(raw) < ceiling, "prompt file exceeds the safe request size")
    return raw.decode("utf-8")


def build_lanes(case, client, count, directory, context_size):
    prefix = case.get("prefix", "disabled")
    cache = prefix != "disabled"
    text_files = case.get("prompt_files")
    seeds, requests = [], []
    nonce = uuid.uuid4().hex[:12]
    distinct = set()
    suffix = (read_prompt_file(directory / case["append_file"], FULL_PREFILL_LIMIT)
              if "append_file" in case else case.get("append_text", ""))
    for lane in range(count):
        if text_files:
            ceiling = MAX_CACHED_INPUT_BYTES if prefix == "preseeded" else FULL_PREFILL_LIMIT
            text = read_prompt_file(directory / text_files[lane], ceiling)
        else:
            text = case.get("prompt_text", DEFAULT_PROMPT)
        if prefix == "preseeded":
            require(text not in distinct, "preseeded lane prompts must be distinct")
            distinct.add(text)
            session = case["session_ids"][lane]
        else:
            session = f"bench-{nonce}-{lane}"
            text = f"Run {nonce} lane {lane}.\n{text}"
        full = text + suffix
        used_guard = case["min_cached_tokens"] if prefix == "preseeded" else 0
        guard_prompt(full, case.get("prompt_tokens"), guarded=bool(used_guard))
        size = len(full.encode("utf-8"))
        if case.get("prompt_tokens") is not None:
            expected = case["prompt_tokens"]
        elif size <= TOKEN_COUNT_LIMIT:
            expected = client.count(full)
        else:
            expected = integer(case.get("expected_prompt_tokens"), "expected_prompt_tokens", 1)
        if max(expected, size) >= FULL_PREFILL_LIMIT or (
            case.get("prompt_tokens") is None and size > TOKEN_COUNT_LIMIT and context_size >= FULL_PREFILL_LIMIT
        ):
            require(used_guard and suffix.strip(), "1M requires an existing guarded prefix and an append")
            limit = integer(case["max_prefill_tokens"], "long append limit", 1, MAX_LONG_APPEND_TOKENS)
            # A mislabeled prompt still cannot trigger a large prefill. The
            # serving context bounds tokens even if expected is inaccurate.
            require(used_guard >= context_size - case["max_output_tokens"] - limit,
                    "guard and serving context do not bound the uncached append")
        require(expected + case["max_output_tokens"] <= context_size, "request exceeds the served context")
        requests.append(payload(client.model, full, case.get("prompt_tokens"), session, cache,
                                case["max_output_tokens"], case["mode"], case, guard=used_guard))
        if prefix == "prime":
            seeds.append(payload(client.model, text, None, session, True, 1, "ordinary", case))
    return seeds, requests


def run_case(case, client, profile, count, directory):
    health = client.json("/runtime/health")
    require(health.get("status") == "ok" and health.get("model") == client.model, "configured model is unavailable")
    if case["mode"] == "spec":
        require(health.get("mtp_available") in (True, 1), "server has no speculative predictor")
    context = integer(health.get("max_context"), "server context limit", 1)
    seeds, requests = build_lanes(case, client, count, directory, context)
    if case.get("prefix") == "preseeded":
        client.verify_prefix_guard()
    if seeds:
        for result in run_group(client, seeds):
            lane_metrics(result, case, 1, measured=False)
    elif case["round"] == "hot" and case.get("prefix", "disabled") == "disabled":
        for result in run_group(client, requests):
            lane_metrics(result, case, case["max_output_tokens"])
    before = client.json("/runtime/status")
    configuration = profile.get("require", {})
    streams = run_group(client, requests)
    lanes = [lane_metrics(result, case, case["max_output_tokens"]) for result in streams]
    after = client.json("/runtime/status")
    totals = aggregate(streams, lanes)
    deltas = {}
    for key in case.get("status_delta", {}):
        old, new = before.get(key), after.get(key)
        deltas[key] = new - old if type(old) in (int, float) and type(new) in (int, float) else None
    failures = rules(totals, case.get("accept", {})) + rules(deltas, case.get("status_delta", {}))
    failures += placement_checks(profile["kv"], after) + rules(after, configuration)
    return {"status": "fail" if failures else "pass", "metrics": totals,
            "lanes": lanes, "status_delta": deltas, "violations": failures}


def run_manifest(manifest, directory, only=None):
    profiles, cases = manifest["profiles"], manifest["cases"]
    require(isinstance(profiles, dict) and profiles, "missing endpoint profiles")
    require(isinstance(cases, list) and cases, "missing cases")
    names = set()
    # Validate case structure before connecting to an endpoint.
    for profile in profiles.values():
        require(profile["kv"] in PLACEMENTS, "invalid KV placement")
        validate_checks(profile.get("require", {}))
    for case in cases:
        validate_case(case, profiles)
        require(case["name"] not in names, "duplicate case name")
        names.add(case["name"])
    require(only is None or only <= names, "unknown case filter")
    timeout = number(manifest.get("timeout_seconds", 180), "timeout")
    require(timeout > 0, "invalid timeout")
    results = []
    for case in cases:
        if only is not None and case["name"] not in only:
            continue
        profile = profiles[case["profile"]]
        for count in case["concurrency"]:
            row = {"case": case["name"], "concurrency": count, "mode": case["mode"],
                   "round": case["round"], "prefix": case.get("prefix", "disabled"),
                   "kv": profile["kv"]}
            try:
                row.update(run_case(case, Client(profile, timeout), profile, count, directory))
            except BenchmarkError as error:
                row.update(status="error", error=str(error))
            except (OSError, UnicodeError, json.JSONDecodeError, threading.BrokenBarrierError):
                row.update(status="error", error="input or HTTP stream could not be read")
            results.append(row)
    return {"schema": 1, "ok": all(row["status"] == "pass" for row in results), "results": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "'hot' warms the same workload once unless it uses a prepared prefix. "
        "Endpoint profiles select and verify placement; the runner never changes the server. "
        "Acceptance checks take min, max or eq bounds. Long append needs preseeded prompt files, "
        "session IDs, an append, minimum cached tokens and at most 8192 uncached tokens. "
        "See bench/api_bench.example.json."
    ))
    parser.add_argument("manifest", type=Path, help="JSON profiles and scenarios")
    parser.add_argument("--only", action="append", help="run a named case, repeatable")
    parser.add_argument("--output", type=Path, help="write JSON to a file")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        report = run_manifest(manifest, args.manifest.parent, set(args.only) if args.only else None)
    except BenchmarkError as error:
        report = {"schema": 1, "ok": False, "error": str(error), "results": []}
    except (OSError, UnicodeError, ValueError, KeyError, TypeError):
        report = {"schema": 1, "ok": False, "error": "invalid or unreadable manifest", "results": []}
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
