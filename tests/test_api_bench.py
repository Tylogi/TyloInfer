import contextlib
import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import unittest

from bench import api_bench


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, width=1, guard=True):
        super().__init__(("127.0.0.1", 0), Handler)
        self.barrier = threading.Barrier(width)
        self.guard = guard
        self.requests = []
        self.guard_count = 0
        self.status = {"kv_memory_ssd_enabled": 0, "kv_memory_ram_bytes": 0}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def json_reply(self, obj, code=200):
        encoded = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path == "/runtime/health":
            self.json_reply({"status": "ok", "model": "test", "mtp_available": True,
                             "max_context": 1048576})
        elif self.path == "/runtime/status":
            self.json_reply(self.server.status)
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/runtime/count_tokens":
            tokens = 1048512 if "long prefix" in body["prompt"] else 128
            self.json_reply({"prompt_tokens": tokens})
            return
        if self.path != "/runtime/generate":
            self.send_error(404)
            return
        if body["session_id"].startswith("guard-"):
            self.server.guard_count += 1
            if self.server.guard:
                self.json_reply({"error": {"type": "prefix_cache_miss"}}, 409)
            else:
                self.json_reply({"usage": {"prompt_tokens": 128}})
            return
        self.server.requests.append(body)
        sampling = body["sampling"]
        spec = sampling["enable_mtp"]
        guarded = body["cache"].get("minimum_cached_tokens", 0)
        prompt = 1048512 if guarded else body["input"].get("benchmark_prompt_tokens", 128)
        prefill = 32 if guarded else prompt
        self.server.barrier.wait(timeout=3)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        metrics = {"prefill_tokens": prefill, "prefill_ms": 40.0, "decode_ms": 20.0,
                   "first_step_ms": 14.0, "first_step_tokens": 2 if spec else 1,
                   "mtp_used": int(spec), "mtp_drafted_tokens": 8 if spec else 0,
                   "mtp_accepted_tokens": 5 if spec else 0}
        for event in (
            {"event": "delta", "delta": {"role": "assistant"}},
            {"event": "delta", "delta": {"reasoning_content": "start"}},
            {"event": "delta", "delta": {"content": "end"}},
            {"event": "complete", "metrics": metrics, "finish_reason": "length"},
            {"event": "usage", "usage": {"completion_tokens": 8, "prompt_tokens": prompt}},
        ):
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\r\n\r\n")
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\r\n\r\n")


@contextlib.contextmanager
def fixture(width=1, guard=True):
    with Server(width, guard) as server:
        runner = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        runner.start()
        try:
            yield server
        finally:
            server.shutdown()
            runner.join()


def manifest(server, **case):
    return {
        "timeout_seconds": 4,
        "profiles": {"test": {"url": f"http://127.0.0.1:{server.server_port}",
                              "model": "test", "kv": "vram"}},
        "cases": [{"name": "sample", "profile": "test", "round": "cold",
                   "mode": "spec", "concurrency": [3], "prompt_tokens": 4096,
                   "max_output_tokens": 8, **case}],
    }


class ApiBenchTest(unittest.TestCase):
    def test_concurrent_streams_use_shared_wall_and_native_first_group(self):
        with fixture(width=3) as server:
            report = api_bench.run_manifest(manifest(server), Path("."))
        self.assertTrue(report["ok"], report)
        row = report["results"][0]
        self.assertEqual(len({request["session_id"] for request in server.requests}), 3)
        self.assertEqual(len({request["input"]["preformatted_prompt"] for request in server.requests}), 3)
        self.assertEqual(row["metrics"]["steady_tokens"], 18)
        self.assertAlmostEqual(row["metrics"]["aggregate_decode_tps"],
                               18000 / row["metrics"]["decode_window_ms"])
        for lane in row["lanes"]:
            self.assertEqual(lane["decode_tps"], 300)
            self.assertEqual(lane["prefill_tps"], 102400)
            self.assertEqual(lane["acceptance"], 5 / 8)
            self.assertGreater(lane["http_ttft_ms"], 0)

    def test_ordinary_hot_run_warms_and_enforces_thresholds(self):
        with fixture() as server:
            config = manifest(server, mode="ordinary", round="hot", concurrency=[1],
                              accept={"min_lane_decode_tps": {"min": 500}})
            report = api_bench.run_manifest(config, Path("."))
        self.assertFalse(report["ok"])
        self.assertEqual(report["results"][0]["status"], "fail")
        self.assertEqual(report["results"][0]["violations"][0]["actual"], 350)
        self.assertEqual(len(server.requests), 2)
        self.assertTrue(all(not request["sampling"]["enable_mtp"] for request in server.requests))

    def test_full_prefill_is_rejected_before_network(self):
        with fixture() as server:
            for fields in ({"prompt_tokens": 1048576}, {"expected_prompt_tokens": 1048576}):
                config = manifest(server, concurrency=[1], **fields)
                with self.assertRaises(api_bench.BenchmarkError):
                    api_bench.run_manifest(config, Path("."))
            self.assertFalse(server.requests)

    def test_long_append_requires_probed_guard_and_a_bounded_cache_miss(self):
        for guard in (True, False):
            with self.subTest(guard=guard), fixture(guard=guard) as server:
                config = manifest(server, mode="ordinary", round="hot", concurrency=[1],
                                  prefix="preseeded", prompt_text="long prefix",
                                  append_text="\nAppend the remainder.", session_ids=["prepared"],
                                  expected_prompt_tokens=1048512, min_cached_tokens=1048480,
                                  max_prefill_tokens=128)
                del config["cases"][0]["prompt_tokens"]
                report = api_bench.run_manifest(config, Path("."))
                self.assertEqual(report["ok"], guard, report)
                self.assertEqual(server.guard_count, 1)
                self.assertEqual(len(server.requests), int(guard))
                if guard:
                    self.assertEqual(server.requests[0]["cache"]["minimum_cached_tokens"], 1048480)
                    self.assertEqual(report["results"][0]["lanes"][0]["prefill_tokens"], 32)

    def test_long_append_without_enough_guard_never_submits(self):
        with fixture() as server:
            config = manifest(server, mode="ordinary", round="hot", concurrency=[1],
                              prefix="preseeded", prompt_text="long prefix", append_text="\nSuffix",
                              session_ids=["prepared"], expected_prompt_tokens=1048512,
                              min_cached_tokens=1000, max_prefill_tokens=128)
            del config["cases"][0]["prompt_tokens"]
            report = api_bench.run_manifest(config, Path("."))
            self.assertFalse(report["ok"])
            self.assertIn("bound the uncached append", report["results"][0]["error"])
            self.assertFalse(server.requests)
            self.assertEqual(server.guard_count, 0)

    def test_incomplete_or_error_stream_fails(self):
        for raw in (b"data: [DONE]\n\n", b'data: {"error":{"type":"prefix_cache_miss"}}\n\n', b""):
            with self.assertRaises(api_bench.BenchmarkError):
                api_bench.read_generation(io.BytesIO(raw), time.perf_counter_ns(), 1)


if __name__ == "__main__":
    unittest.main()
