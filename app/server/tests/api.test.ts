import type { Listing } from '../../shared/views/directories.ts';
import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, writeFile, rm, mkdir, realpath } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { Database } from "../../shared/inference/db/database.ts";
import { Models } from "../../shared/inference/models/models.ts";
import { Sessions } from "../sessions/sessions.ts";
import { Media } from "../../shared/inference/media/media.ts";
import { Downloads } from "../../shared/inference/models/downloads/index.ts";
import { Hub } from "../../shared/inference/models/hub.ts";
import { Api } from "../api/server.ts";
import { request as httpRequest } from "node:http";
import { createConnection } from "node:net";
import { once } from "node:events";
import { WebSocket } from "ws";

async function fixture(token?: string) {
  const directory = await mkdtemp(join(tmpdir(), "tylo-api-"));
  const database = new Database(join(directory, "server.sqlite"));
  const media = new Media(database, join(directory, "media"));
  await writeFile(join(directory, "fixture.gguf"), "GGUFweights");
  const models = new Models(database, {
    roots: [directory],
    executable: process.execPath,
    runtimeArguments: [
      fileURLToPath(new URL("./fixtures/engine.mjs", import.meta.url)),
    ],
    maxRequests: 2,
    startupTimeoutMs: 3000,
    cancelTimeoutMs: 500,
  });
  const sessions = new Sessions(database, media);
  const downloads = new Downloads(database, join(directory, "downloads"));
  const web = join(directory, "web");
  await mkdir(web);
  await writeFile(join(web, "index.html"), "<html>Studio</html>");
  const hub = new Hub();
  const api = new Api({
    database,
    models,
    sessions,
    media,
    downloads,
    hub,
    token,
    webDirectory: web,
  });
  const address = await api.listen("127.0.0.1", 0);
  const url = `http://127.0.0.1:${address.port}`;
  const call = (path: string, method = "GET", value?: unknown, key = token) =>
    fetch(url + path, {
      method,
      headers: {
        ...(key ? { authorization: `Bearer ${key}` } : {}),
        ...(value !== undefined ? { "content-type": "application/json" } : {}),
      },
      body: value === undefined ? undefined : JSON.stringify(value),
    });
  return {
    directory,
    database,
    models,
    sessions,
    hub,
    api,
    url,
    call,
    async close() {
      await api.close();
      await models.close();
      await downloads.close();
      database.close();
      await rm(directory, { recursive: true, force: true });
    },
  };
}

test("runtime policy validates, persists and protects active allocations", async t => {
  const f = await fixture(); t.after(() => f.close());
  assert.equal((await (await f.call('/api/server/policy')).json()).mtpEnabled, true);
  const update = await f.call('/api/server/policy', 'PUT', { mtpEnabled: false, prefixRamBytes: 8192, prefixDiskBytes: 16384 });
  assert.equal(update.status, 200);
  assert.equal((await update.json()).prefixRamBytes, 8192);
  assert.equal(f.models.policy.mtpEnabled, false);
  assert.equal(f.models.policy.defaults().prefixCacheRamBytes, 8192);
  assert.equal((await f.call('/api/server/policy', 'PUT', { prefixRamBytes: -1 })).status, 400);
  assert.equal((await f.call('/api/server/policy', 'PUT', { arbitrary: true })).status, 400);
  const [model] = (await (await f.call('/api/models')).json()).models;
  assert.equal((await f.call(`/api/models/${model.id}/load`, 'POST', {})).status, 200);
  assert.equal((await f.call('/api/server/policy', 'PUT', { residentBytes: 1024 })).status, 409);
  assert.equal((await (await f.call('/api/server/policy')).json()).residentBytes, null);
  assert.equal((await f.call('/api/server/policy', 'PUT', { mtpEnabled: true })).status, 200);
});

test("directory browsing allows empty folders and reports native model files", async t => {
  const f = await fixture(); t.after(() => f.close());
  const empty = join(f.directory, 'empty'); await mkdir(empty);
  const response = await f.call('/api/directories?path=' + encodeURIComponent(f.directory));
  assert.equal(response.status, 200);
  const catalog: Listing = await response.json();
  assert.ok(catalog.directories.some((d) => d.name === 'empty'));
  assert.ok(catalog.files.some((d) => d.name === 'fixture.gguf'));
  const listing = await (await f.call('/api/directories?path=' + encodeURIComponent(empty))).json();
  assert.equal(listing.modelCount, 0);
  assert.equal(listing.parent, await realpath(f.directory));
  assert.equal((await f.call('/api/directories?path=' + encodeURIComponent(join(empty, 'missing')))).status, 404);
});

test("download storage reports capacity and validates the eviction switch", async t => {
  const f = await fixture(); t.after(() => f.close());
  const d = (await (await f.call('/api/downloads/directory')).json()).directory;
  assert.ok(d.totalBytes >= d.freeBytes);
  assert.ok(d.freeBytes >= d.availableBytes);
  assert.equal(d.evictPrefixCache, false);
  assert.equal((await f.call('/api/downloads/storage', 'PUT', { evictPrefixCache: 'yes' })).status, 400);
  const changed = await f.call('/api/downloads/storage', 'PUT', { evictPrefixCache: true });
  assert.equal(changed.status, 200);
  assert.equal((await changed.json()).directory.evictPrefixCache, true);
});

test("metric totals include more than the recent 100 requests", async t => {
  const f = await fixture(); t.after(() => f.close());
  const [model] = (await (await f.call('/api/models')).json()).models;
  for (let i = 0; i < 120; i++) f.models.recordMetrics(model.id, { prompt_tokens: 8, completion_tokens: 4 }, { prefill_tokens: 8, prefill_ms: 2, decode_ms: 10, ttft_ms: 3 });
  const totals = await (await f.call('/api/metrics/summary')).json();
  assert.equal(totals.requests, 120); assert.equal(totals.completionTokens, 480);
  assert.equal(totals.prefillMs, 240);
  assert.equal((await f.call('/api/metrics/summary?since=invalid')).status, 400);
});

test("decision requests accept up to 16 MiB of JSON", async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const { models } = await (await f.call("/api/models")).json();
  const path = `/api/models/${models[0].id}/decide`;
  const state = "x".repeat(16 * 1024 * 1024 - JSON.stringify({ state: "" }).length);
  assert.equal((await f.call(path, "POST", { state })).status, 200);
  assert.equal((await f.call(path, "POST", { state: state + "x" })).status, 413);
});

test("oversized chunked requests return a structured error and leave the API usable", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const response = await new Promise<{ status?: number; body: string }>((resolve, reject) => {
    const request = httpRequest(f.url + "/v1/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json", "transfer-encoding": "chunked" },
    }, reply => {
      let body = "";
      reply.setEncoding("utf8");
      reply.on("data", chunk => { body += chunk; });
      reply.on("error", reject);
      reply.on("end", () => { resolve({ status: reply.statusCode, body }); });
    });
    request.on("error", reject);
    request.write(Buffer.alloc(8 * 1024 * 1024, 32));
    request.end("{}");
  });
  assert.equal(response.status, 413);
  assert.equal(JSON.parse(response.body).error.code, "body_too_large");
  assert.equal((await f.call("/health")).status, 200);
});

test("decision media accepts only image and video parts", async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const { models } = await (await f.call("/api/models")).json();
  const path = `/api/models/${models[0].id}/decide`;
  for (const input of [
    { media: "not an array" },
    { media: [{ type: "text", text: "spoof" }] },
    { media: [{ type: "video_url", video_url: { url: "file:///tmp/video" } }] },
    { media: [{ type: "image", mediaId: "bad" }] },
    { mfq_multimodal: {}, media_prompt: "fake" },
  ]) assert.equal((await f.call(path, "POST", { state: "x", ...input })).status, 400);
});

test("System One uses the selected model, generate scope and shared decision media", async t => {
  const f = await fixture("root-test");
  t.after(() => f.close());
  const model = await f.models.get("fixture");
  const input = { model: model.name, state: "red", questions: { red: { type: "noul" } } };
  const path = "/v1/systemone";
  const read = f.api.auth.create("reader", ["models:read"]);
  const key = f.api.auth.create("judge", ["generate"]);
  assert.equal((await f.call(path, "POST", input, "")).status, 401);
  assert.equal((await f.call(path, "POST", input, read.token)).status, 403);
  assert.equal((await f.call(path, "POST", { ...input, model: "missing" })).status, 404);
  for (const invalid of [
    { model: undefined }, { questions: undefined }, { questions: {} }, { images: "file" },
    { videos: ["file:///tmp/video"] }, { videos: ["data:video/mp4;base64,AQ=="], media: [] },
    { mfq_multimodal: {}, media_prompt: "fake" }, { prefix_cache: true },
  ]) assert.equal((await f.call(path, "POST", { ...input, ...invalid })).status, 400);

  const answers = { red: { noul: 0.99 } };
  const decide = t.mock.method(model, "decide", async () => ({ model: model.id, answers }));
  const image = "data:image/png;base64,AQ==";
  const video = "data:video/mp4;base64,Ag==";
  const response = await f.call(path, "POST", {
    ...input, state: undefined, images: [image], videos: [video],
  }, key.token);
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { model: input.model, answers });
  const [body, options] = decide.mock.calls[0].arguments;
  assert.deepEqual(body, {
    ...input, state: "", media: [
      { type: "image_url", image_url: { url: image } },
      { type: "video_url", video_url: { url: video } },
    ],
  });
  assert.ok(options?.signal instanceof AbortSignal);
  assert.equal((await f.call("/v1/decisions", "POST", input, key.token)).status, 200);
  assert.deepEqual(decide.mock.calls[1].arguments[0], input);
});

test("public model IDs and pagination use names while native IDs stay stable", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get("fixture");
  const path = join(f.directory, "second.gguf");
  await writeFile(path, "GGUFweights");
  const second = await f.models.register(path, "Qwen4-35B-A3B-Q8_0");
  const names = [model.name, second.name];
  const native = await (await f.call("/api/models")).json();
  assert.deepEqual([native.models[0].id, native.models[1].id], [model.id, second.id]);
  assert.match(model.id, /^[a-f0-9]{24}$/);
  const list = await (await f.call("/v1/models")).json();
  assert.deepEqual(list.data, names.map(id => ({ id, object: "model", created: 0, owned_by: "tyloinfer" })));
  await f.models.setAlias("chat", model.id);
  for (const key of ["fixture", "chat"]) {
    const detail = await (await f.call("/v1/models/" + key)).json();
    assert.deepEqual(detail, list.data[0]);
  }
  const anthropic = async (suffix: string) => (await fetch(f.url + "/v1/models" + suffix, {
    headers: { "anthropic-version": "2023-06-01" },
  })).json();
  const first = await anthropic("?limit=1");
  assert.equal(first.first_id, "fixture");
  assert.equal(first.last_id, "fixture");
  assert.equal(first.has_more, true);
  assert.deepEqual(await anthropic("/fixture"), first.data[0]);
  const next = await anthropic("?after_id=" + first.last_id);
  assert.equal(next.data[0].id, names[1]);
  assert.equal(next.data[0].display_name, names[1]);
  assert.deepEqual((await anthropic("?before_id=" + next.first_id)).data, first.data);

  await f.models.register(path, model.name);
  assert.equal((await f.call("/v1/models/fixture")).status, 409);
  assert.equal((await f.call("/v1/models/chat")).status, 200);
  const ambiguous = await anthropic("?after_id=fixture");
  assert.equal(ambiguous.error.type, "invalid_request_error");
});

test("public endpoints reject native model IDs before inference", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const { id } = await f.models.get("fixture");
  assert.equal((await f.call("/api/models/" + id)).status, 200);
  await assert.rejects(f.models.setAlias(id, id), { code: "alias_conflict" });
  assert.equal((await f.call("/v1/models/" + id)).status, 404);
  // Older installations could store the model's own ID as an alias.
  f.database.connection.prepare("INSERT INTO model_aliases(alias, model_id) VALUES (?, ?)").run(id, id);
  assert.equal((await f.call("/v1/models/" + id)).status, 404);
  for (const cursor of ["before_id", "after_id"]) {
    const response = await fetch(f.url + "/v1/models?" + cursor + "=" + id, {
      headers: { "anthropic-version": "2023-06-01" },
    });
    assert.equal(response.status, 400);
  }
  const chat = { model: id, max_tokens: 8, messages: [{ role: "user", content: "hello" }] };
  for (const path of ["/v1/chat/completions", "/v1/messages"])
    assert.equal((await f.call(path, "POST", chat)).status, 404, path);
  const decision = { model: id, state: "red", questions: { red: { type: "noul" } } };
  for (const path of ["/v1/systemone", "/v1/decisions"])
    assert.equal((await f.call(path, "POST", decision)).status, 404, path);
  assert.equal((await f.models.get(id)).describe().state, "unloaded");
});

test("HTTP uses model objects, native generation and standard chat protocols", async () => {
  const f = await fixture();
  try {
    const { models } = await (await f.call("/api/models")).json();
    const { id, name: model } = models[0];
    assert.equal(
      (await f.call(`/api/models/${id}/load`, "POST", {})).status,
      200,
    );
    const generated = await (
      await f.call(`/api/models/${id}/generate`, "POST", {
        messages: [{ role: "user", content: "hello" }],
      })
    ).json();
    assert.equal(generated.message.content, "hello");
    await f.models.setAlias("chat", id);
    const openai = await (
      await f.call("/v1/chat/completions", "POST", {
        model: "chat",
        messages: [{ role: "user", content: "hello" }],
      })
    ).json();
    assert.equal(openai.model, "fixture");
    assert.equal(openai.choices[0].message.content, "hello");
    assert.equal(openai.usage.total_tokens, 5);
    const stream = await (
      await f.call("/v1/chat/completions", "POST", {
        model,
        messages: [{ role: "user", content: "hello" }],
        stream: true,
        stream_options: { include_usage: true },
      })
    ).text();
    assert.match(stream, /"chat.completion.chunk"/);
    for (const line of stream.split("\n").filter(line => line.startsWith("data: {")))
      assert.equal(JSON.parse(line.slice(6)).model, "fixture");
    assert.match(stream, /data: \[DONE\]/);
    assert.match(stream, /"total_tokens":5/);
    const anthropic = await (
      await f.call("/v1/messages", "POST", {
        model,
        max_tokens: 32,
        messages: [{ role: "user", content: "hello" }],
      })
    ).json();
    assert.equal(anthropic.model, "fixture");
    assert.equal(anthropic.content[0].text, "hello");
    assert.equal(anthropic.usage.output_tokens, 3);
    const anthropicStream = await (
      await f.call("/v1/messages", "POST", {
        model: "chat",
        max_tokens: 32,
        stream: true,
        messages: [{ role: "user", content: "hello" }],
      })
    ).text();
    assert.match(anthropicStream, /event: message_start/);
    assert.match(anthropicStream, /"model":"fixture"/);
    assert.match(anthropicStream, /event: content_block_delta/);
    assert.match(anthropicStream, /event: message_stop/);
  } finally {
    await f.close();
  }
});

test("unknown session models leave the request ID, history and revision available for retry", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const session = f.sessions.create({});
  const send = (model: string) => f.call(`/api/sessions/${session.id}/generate`, "POST", {
    requestId: "retry", expectedRevision: 0, model,
    messages: [{ role: "user", content: "hello" }],
  });
  assert.equal((await send("missing-model")).status, 404);
  assert.equal(session.snapshot().revision, 0);
  assert.deepEqual(session.messages(), []);
  assert.deepEqual(session.requests(), []);
  assert.equal((await send((await f.models.list())[0].id)).status, 200);
  assert.equal(session.messages().length, 2);
});

test("unsupported media on first use does not break the next text turn", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const session = f.sessions.create({});
  const model = (await f.models.list())[0].id;
  const send = (content: unknown) => f.call(`/api/sessions/${session.id}/generate`, "POST", {
    requestId: "retry", expectedRevision: 0, model,
    messages: [{ role: "user", content }],
  });
  const rejected = await send([{ type: "video_url", video_url: { url: "data:video/mp4;base64,YWJj" } }]);
  assert.equal(rejected.status, 422);
  assert.deepEqual(session.messages(), []);
  assert.equal((await send("hello")).status, 200);
  assert.equal(session.messages().length, 2);
});

test("a media request can be cancelled during decoding without attaching the rejected input", { timeout: 5000 }, async t => {
  const f = await fixture();
  t.after(() => f.close());
  const session = f.sessions.create({});
  const model = await f.models.get((await f.models.list())[0].id);
  const started = Promise.withResolvers<void>();
  const generate: typeof model.generate = async function* (_messages, { signal } = {}) {
    assert.ok(signal);
    started.resolve();
    if (!signal.aborted) await once(signal, "abort");
    signal.throwIfAborted();
  };
  t.mock.method(model, "generate", generate);
  const base = "/api/sessions/" + session.id;
  const response = f.call(base + "/generate", "POST", {
    requestId: "media", expectedRevision: 0, model: model.id,
    messages: [{ role: "user", content: [{ type: "video_url", video_url: { url: "data:video/mp4;base64,YWJj" } }] }],
  }).catch(() => undefined);
  await started.promise;
  assert.equal(session.messages().length, 0);
  assert.equal((await f.call(base + "/requests/media/cancel", "POST")).status, 200);
  await response;
  assert.equal(session.request("media").state, "cancelled");
  assert.equal(session.snapshot().revision, 0);
  assert.equal(session.messages().length, 0);
});

test("server close waits for session generation cleanup before releasing the database", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const session = f.sessions.create({});
  const model = await f.models.get((await f.models.list())[0].id);
  let cleaned = false;
  const generate: typeof model.generate = async function* (_messages, { signal } = {}) {
    yield { event: "delta", delta: { content: "partial" } };
    assert.ok(signal);
    if (!signal.aborted) await once(signal, "abort");
    await new Promise(resolve => setTimeout(resolve, 30));
    cleaned = true;
    signal.throwIfAborted();
  };
  t.mock.method(model, "generate", generate);
  const response = await f.call(`/api/sessions/${session.id}/generate`, "POST", {
    requestId: "active", expectedRevision: 0, model: model.id, stream: true,
    messages: [{ role: "user", content: "hello" }],
  });
  const reader = response.body!.getReader();
  await reader.read();
  const drained = reader.read().catch(() => undefined);
  await f.api.close();
  await drained;
  assert.equal(cleaned, true);
  assert.equal(session.request("active").state, "interrupted");
  assert.equal(session.messages().length, 1);
});

test("session generation commits messages and replays without a model lookup", async () => {
  const f = await fixture();
  try {
    const model = (await f.models.list())[0];
    const session = await (
      await f.call("/api/sessions", "POST", { title: "test" })
    ).json();
    const input = {
      requestId: "first",
      expectedRevision: 0,
      model: model.id,
      messages: [{ role: "user", content: "hello" }],
    };
    const first = await (
      await f.call(`/api/sessions/${session.id}/generate`, "POST", input)
    ).json();
    assert.equal(first.request.state, "completed");
    assert.equal(first.messages.length, 2);
    const object = await f.models.get(model.id);
    await object.unload();
    const deletion = (await object.deletion()) as { token: string };
    await object.delete(deletion.token);
    const replay = await (
      await f.call(`/api/sessions/${session.id}/generate`, "POST", input)
    ).json();
    assert.equal(replay.request.state, "completed");
    assert.equal(replay.messages.length, 2);
    const replayStream = await (
      await f.call(`/api/sessions/${session.id}/generate`, "POST", {
        ...input,
        stream: true,
      })
    ).text();
    assert.match(replayStream, /event: complete/);
  } finally {
    await f.close();
  }
});

test("cancel reaches the running engine and never persists a partial assistant message", async () => {
  const f = await fixture();
  try {
    const model = (await f.models.list())[0];
    const session = f.sessions.create({ title: "cancel" });
    const response = await f.call(
      `/api/sessions/${session.id}/generate`,
      "POST",
      {
        requestId: "cancel",
        expectedRevision: 0,
        model: model.id,
        messages: [{ role: "user", content: "wait" }],
        stream: true,
      },
    );
    const reader = response.body!.getReader();
    await reader.read();
    const cancelled = await (
      await fetch(f.url + `/api/sessions/${session.id}/requests/cancel/cancel`, {
        method: "POST", headers: { "content-type": "application/json" },
      })
    ).json();
    assert.equal(cancelled.state, "cancelled");
    while (!(await reader.read()).done) {
      /* Drain cancellation and engine cleanup. */
    }
    assert.equal(session.messages().length, 1);
    assert.equal(session.request("cancel").state, "cancelled");
    assert.equal((await f.models.get(model.id)).describe().activeRequests, 0);
    const deleted = await fetch(f.url + `/api/sessions/${session.id}`, {
      method: "DELETE", headers: { "content-type": "application/json" },
    });
    assert.equal(deleted.status, 200);
  } finally {
    await f.close();
  }
});

test("removed routes and old option names are rejected, even with a web UI", async () => {
  const f = await fixture();
  try {
    assert.equal(await (await f.call("/chat")).text(), "<html>Studio</html>");
    for (const route of [
      "/api/v1/jobs",
      "/api/jobs",
      "/jobs",
      "/api/v1/runtime/instances",
      "/api/v1/sessions",
      "/v1/messages/count_tokens",
      "/api/realtime",
    ])
      assert.equal((await f.call(route)).status, 404, route);
    const model = (await f.models.list())[0];
    assert.equal(
      (
        await f.call(`/api/models/${model.id}/generate`, "POST", {
          messages: [],
          mfq_session_id: "obsolete",
        })
      ).status,
      400,
    );
    assert.equal(
      (
        await f.call(`/api/models/${model.id}/configuration`, "PUT", {
          instance_id: "obsolete",
        })
      ).status,
      400,
    );
    const tableNames = f.database.connection
      .prepare("SELECT name FROM sqlite_master WHERE type='table'")
      .all()
      .map((row) => row.name);
    assert.ok(!tableNames.includes("jobs"));
    assert.ok(!tableNames.includes("job_events"));
  } finally {
    await f.close();
  }
});

test("API hooks preserve preflight, JSON errors and raw uploads", async t => {
  const f = await fixture("root-test");
  t.after(() => f.close());
  const headers = { authorization: "Bearer root-test", "content-type": "application/json" };
  const options = await fetch(f.url + "/v1/systemone", {
    method: "OPTIONS", headers: { origin: f.url },
  });
  assert.equal(options.status, 204);
  assert.equal(options.headers.get("access-control-allow-origin"), f.url);
  const invalid = await fetch(f.url + "/v1/systemone", { method: "POST", headers, body: "{" });
  assert.equal(invalid.status, 400);
  assert.equal((await invalid.json()).error.code, "invalid_json");
  const upload = await fetch(f.url + "/api/media", { method: "POST", headers, body: "{" });
  assert.equal(upload.status, 201);
  const file = await f.call("/api/media/" + (await upload.json()).id);
  assert.equal(await file.text(), "{");
  const badPath = await f.call("/api/models/%zz");
  assert.equal(badPath.status, 400);
  assert.equal((await badPath.json()).error.code, "invalid_path");
});

test("auth scopes, origin checks and uploaded active content stay isolated", async () => {
  const f = await fixture("root-test");
  try {
    assert.equal((await fetch(f.url + "/api/models")).status, 401);
    const key = await (
      await f.call("/api/keys", "POST", {
        name: "read only",
        scopes: ["models:read"],
      })
    ).json();
    assert.equal(
      (await f.call("/api/models", "GET", undefined, key.token)).status,
      200,
    );
    assert.equal(
      (await f.call("/api/sessions", "POST", {}, key.token)).status,
      403,
    );
    assert.equal((await f.call("/api/optimizations", "GET", undefined, key.token)).status, 403);
    assert.equal((await f.call("/api/optimizations/qwen4", "POST", { version: "1" }, key.token)).status, 403);
    assert.deepEqual(await (await f.call("/api/optimizations")).json(), { data: [], backend: "metal" });
    const generate = await (await f.call("/api/keys", "POST", {
      name: "generation only", scopes: ["generate"],
    })).json();
    const denied = await fetch(f.url + "/v1/chat/completions", {
      method: "POST",
      headers: { authorization: "Bearer " + generate.token, "X-TyloInfer-Session-Id": "private" },
      body: "{}",
    });
    assert.equal(denied.status, 403);
    const keys = await (await f.call("/api/keys")).text();
    assert.ok(!keys.includes(key.token));
    assert.ok(!keys.includes("root-test"));
    assert.equal(
      (
        await fetch(f.url + "/api/models", {
          headers: {
            origin: "https://untrusted.example",
            authorization: "Bearer root-test",
          },
        })
      ).status,
      403,
    );
    const media = await (
      await fetch(f.url + "/api/media", {
        method: "POST",
        headers: {
          authorization: "Bearer root-test",
          "content-type": "text/html",
          "x-file-name": encodeURIComponent("测试.html"),
        },
        body: "<script>alert(1)</script>",
      })
    ).json();
    const download = await f.call("/api/media/" + media.id);
    assert.match(download.headers.get("content-disposition")!, /^attachment;/);
    assert.equal(download.headers.get("x-content-type-options"), "nosniff");
    assert.equal(await download.text(), "<script>alert(1)</script>");
    await f.call("/api/keys/" + key.id, "DELETE");
    assert.equal(
      (await f.call("/api/models", "GET", undefined, key.token)).status,
      401,
    );
  } finally {
    await f.close();
  }
});

test("custom root keys protect both inference protocols and can be replaced without disabling auth", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const path = "/api/server/authentication";
  const key = "test-custom-key";
  const set = (apiKey: unknown, previous?: string) => f.call(path, "PUT", { enabled: true, apiKey }, previous);
  for (const invalid of ["", "a b", "a\n", "中", "a".repeat(513), null, 42])
    assert.equal((await set(invalid)).status, 400);
  assert.deepEqual(await (await set(key)).json(), { enabled: true });
  assert.equal((await f.call("/v1/models")).status, 401);
  assert.notEqual(f.database.getSetting("authentication.rootHash", ""), key);
  const body = { model: "fixture", messages: [{ role: "user", content: "hello" }], max_tokens: 32 };
  const openai = (token: string) => f.call("/v1/chat/completions", "POST", body, token);
  const anthropic = (token: string) => fetch(f.url + "/v1/messages", {
    method: "POST", headers: { "content-type": "application/json", "x-api-key": token }, body: JSON.stringify(body),
  });
  assert.equal((await openai("wrong")).status, 401);
  assert.equal((await anthropic("wrong")).status, 401);
  assert.equal((await openai(key)).status, 200);
  assert.equal((await anthropic(key)).status, 200);
  assert.equal((await set("replacement", "wrong")).status, 401);
  assert.equal((await set("replacement", key)).status, 200);
  assert.equal((await openai(key)).status, 401);
  assert.equal((await anthropic("replacement")).status, 200);
});

test("environment-managed authentication cannot be overwritten", async t => {
  const f = await fixture("managed");
  t.after(() => f.close());
  assert.equal((await f.call("/api/server/authentication", "PUT", { enabled: true, apiKey: "new" })).status, 409);
  assert.equal((await f.call("/v1/models")).status, 200);
});

test("authentication configuration and key rotation persist only hashes", async () => {
  const f = await fixture();
  try {
    const enabled = await (
      await f.call("/api/server/authentication", "PUT", { enabled: true })
    ).json();
    assert.equal(enabled.enabled, true);
    assert.equal(typeof enabled.token, "string");
    assert.equal((await f.call("/api/models")).status, 401);
    const issued = await (
      await f.call(
        "/api/keys",
        "POST",
        { name: "sdk", scopes: ["models:read", "generate"] },
        enabled.token,
      )
    ).json();
    const headers = {
      "x-api-key": issued.token,
      "anthropic-version": "2023-06-01",
    };
    const listing = await (
      await fetch(f.url + "/v1/models", { headers })
    ).json();
    assert.equal(listing.data[0].type, "model");
    assert.equal(
      (
        await (
          await fetch(f.url + "/v1/models/" + listing.data[0].id, { headers })
        ).json()
      ).type,
      "model",
    );
    const rotated = await (
      await f.call(
        `/api/keys/${issued.id}/rotate`,
        "POST",
        undefined,
        enabled.token,
      )
    ).json();
    assert.equal(rotated.id, issued.id);
    assert.equal(
      (await f.call("/api/models", "GET", undefined, issued.token)).status,
      401,
    );
    assert.equal(
      (await f.call("/api/models", "GET", undefined, rotated.token)).status,
      200,
    );
    const keys = await (
      await f.call("/api/keys", "GET", undefined, enabled.token)
    ).text();
    assert.ok(!keys.includes(rotated.token));
    assert.ok(!keys.includes("hash"));
    assert.notEqual(
      f.database.getSetting("authentication.rootHash", ""),
      enabled.token,
    );
    assert.equal(
      (
        await f.call(
          "/api/server/authentication",
          "PUT",
          { enabled: false },
          enabled.token,
        )
      ).status,
      200,
    );
    assert.equal((await f.call("/api/models")).status, 200);
  } finally {
    await f.close();
  }
});

test("saving a busy port defers the conflict until the actual bind", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const other = await fixture();
  t.after(() => other.close());
  const path = "/api/server/listener";
  const previous = f.api.address;
  const unchanged = await f.call(path, "PUT", previous);
  assert.equal(unchanged.status, 200);
  assert.deepEqual(await unchanged.json(), previous);
  const next = other.api.address;
  assert.equal((await f.call(path, "PUT", { port: next.port })).status, 200);
  await assert.rejects(f.api.listen(next.host, next.port), { code: "listener_port_in_use" });
  assert.deepEqual(f.database.getSetting("listener", null), next);
  const status = await (await f.call("/api/server")).json();
  assert.deepEqual(status.listener, previous);
  assert.equal(status.configuredPort, next.port);
  assert.deepEqual(f.api.address, previous);
  assert.equal((await f.call("/health")).status, 200);
});

test("the saved host and port are independent and network access requires authentication", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const live = f.api.address;
  const path = "/api/server/listener";
  const auth = "/api/server/authentication";
  const network = { host: "0.0.0.0" };
  const denied = await f.call(path, "PUT", network);
  assert.equal((await denied.json()).error.code, "authentication_required");
  const token = "test-only-listener-key";
  assert.equal((await f.call(auth, "PUT", { enabled: true, apiKey: token })).status, 200);
  for (const invalid of [{}, { host: "http://localhost" }, { host: "999.0.0.1" }, { port: 0 }, { port: 65536 }])
    assert.equal((await f.call(path, "PUT", invalid, token)).status, 400);
  const saved = await f.call(path, "PUT", network, token);
  assert.deepEqual(await saved.json(), { ...network, port: live.port });
  assert.equal((await f.call(auth, "PUT", { enabled: false }, token)).status, 409);
  const port = live.port === 8091 ? 8092 : 8091;
  assert.equal((await f.call(path, "PUT", { port }, token)).status, 200);
  const status = await (await f.call("/api/server", "GET", undefined, token)).json();
  assert.deepEqual(status.listener, live);
  assert.equal(status.configuredHost, network.host);
  assert.equal(status.configuredPort, port);
  const undo = await f.call(path, "PUT", { host: live.host }, token);
  assert.deepEqual(await undo.json(), { host: live.host, port });
  assert.equal((await f.call(auth, "PUT", { enabled: false }, token)).status, 200);
  assert.deepEqual(f.api.address, live);
});

test("shutdown closes partial requests on both current and retiring listeners", { timeout: 5000 }, async t => {
  const f = await fixture();
  t.after(() => f.close());
  const incomplete = async () => {
    const socket = createConnection(f.api.address);
    t.after(() => { socket.destroy(); });
    await once(socket, "connect");
    socket.write("GET /health HTTP/1.1\r\nHost: localhost\r\n");
    socket.on("error", () => {});
    return { closed: new Promise<void>(resolve => socket.once("close", () => { resolve(); })) };
  };
  const previous = await incomplete();
  await f.api.listen("127.0.0.1", 0);
  const current = await incomplete();
  await Promise.all([f.api.close(), f.api.close(), previous.closed, current.closed]);
  await assert.rejects(f.api.listen("127.0.0.1", 0), { code: "server_closing" });
});

test("shutdown cannot leave a replacement listener running", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const pending = f.api.listen("127.0.0.1", 0, true);
  const stopped = f.api.close();
  await Promise.allSettled([pending]);
  await stopped;
  const url = "http://127.0.0.1:" + f.api.address.port + "/health";
  await assert.rejects(fetch(url, { signal: AbortSignal.timeout(2000) }));
});

test("listener persistence failure preserves the current listening socket", async () => {
  const f = await fixture();
  try {
    const previous = f.api.address;
    const original = f.database.setSetting.bind(f.database);
    f.database.setSetting = () => {
      throw new Error("disk full");
    };
    await assert.rejects(f.api.listen("127.0.0.1", 0, true), /disk full/);
    f.database.setSetting = original;
    assert.deepEqual(f.api.address, previous);
    assert.equal((await f.call("/health")).status, 200);
  } finally {
    await f.close();
  }
});

test("malformed request targets do not crash the listener and repository README uses its exact route", async () => {
  const f = await fixture();
  try {
    const status = await new Promise<number | undefined>((resolve, reject) => {
      const call = httpRequest(
        {
          host: f.api.address.host,
          port: f.api.address.port,
          path: "http://[",
        },
        (response) => {
          response.resume();
          resolve(response.statusCode);
        },
      );
      call.on("error", reject);
      call.end();
    });
    assert.equal(status, 400);
    assert.equal((await f.call("/health")).status, 200);
    f.hub.readme = async (provider, repository) => {
      assert.equal(provider, "huggingface");
      assert.equal(repository, "owner/model");
      return "# Model";
    };
    const readme = await f.call("/api/hub/huggingface/owner%2Fmodel/readme");
    assert.equal(readme.status, 200);
    assert.match(await readme.text(), /Model/);
    assert.equal(
      (await f.call("/api/hub/huggingface/owner%2Fmodel/obsolete")).status,
      404,
    );
  } finally {
    await f.close();
  }
});

test("OpenAI reasoning_effort reaches the model template and rejects conflicting settings", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get("fixture");
  const generate = t.mock.method(model, "generate");
  const chat = (fields: Record<string, unknown>) => f.call("/v1/chat/completions", "POST", {
    model: model.name, messages: [{ role: "user", content: "hello" }], ...fields,
  });
  for (const reasoning_effort of ["minimal", "low", "medium", "high", "xhigh", "max"]) {
    const response = await chat({
      reasoning_effort, stream: reasoning_effort === "xhigh",
      chat_template_kwargs: { preserve_thinking: false },
    });
    assert.equal(response.status, 200, await response.text());
    assert.deepEqual(generate.mock.calls.at(-1)?.arguments[1]?.template, {
      enable_thinking: true, reasoning_effort, preserve_thinking: false,
    });
  }
  assert.equal((await chat({ reasoning_effort: "none" })).status, 200);
  assert.deepEqual(generate.mock.calls.at(-1)?.arguments[1]?.template, { enable_thinking: false });
  const template = { reasoning_effort: "high" };
  assert.equal((await chat({ reasoning_effort: null, chat_template_kwargs: template })).status, 200);
  assert.deepEqual(generate.mock.calls.at(-1)?.arguments[1]?.template, template);
  const session = f.sessions.create({});
  const response = await fetch(f.url + "/v1/chat/completions", {
    method: "POST", headers: { "Content-Type": "application/json", "X-TyloInfer-Session-Id": session.id },
    body: JSON.stringify({ model: model.name, messages: [{ role: "user", content: "hello" }],
      stream: true, reasoning_effort: "high", chat_template_kwargs: template }),
  });
  assert.match(await response.text(), /data: \[DONE\]/);
  assert.deepEqual(generate.mock.calls.at(-1)?.arguments[1]?.template, { ...template, enable_thinking: true });
  generate.mock.resetCalls();
  for (const reasoning_effort of ["", "unknown", 1, true, ["high"]])
    assert.equal((await chat({ reasoning_effort })).status, 400);
  for (const chat_template_kwargs of [{ enable_thinking: false }, { reasoning_effort: "low" }, "invalid"])
    assert.equal((await chat({ reasoning_effort: "high", chat_template_kwargs })).status, 400);
  assert.equal(generate.mock.callCount(), 0);
});

test("output budget overrides client defaults and rejects invalid limits", async () => {
  const f = await fixture();
  try {
    const [model] = await f.models.list();
    for (const [budget, expected] of [["default", 200], ["1024", 200], ["0", 400], ["2147483648", 400], ["12x", 400]] as const) {
      const response = await fetch(f.url + "/v1/chat/completions", {
        method: "POST", headers: { "content-type": "application/json", "x-tyloinfer-output-budget": budget },
        body: JSON.stringify({ model: model.name, messages: [{ role: "user", content: "hello" }], max_tokens: 12, max_completion_tokens: 34 }),
      });
      assert.equal(response.status, expected, await response.text());
    }
  } finally { await f.close(); }
});

test("OpenAI and native sessions preserve media across text follow-ups", async t => {
  const f = await fixture();
  t.after(() => f.close());
  const { models: [record] } = await (await f.call("/api/models")).json();
  const model = await f.models.get(record.id);
  const session = f.sessions.create({});
  const video = { type: "video_url", video_url: { url: "data:video/mp4;base64,YWJj" } };
  const chat = (content: unknown, stream = false) => fetch(f.url + "/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-TyloInfer-Session-Id": session.id },
    body: JSON.stringify({ model: record.name, messages: [{ role: "user", content }], stream }),
  });
  const histories: unknown[] = [];
  const generate: typeof model.generate = async function* (messages, options = {}, acceptInput) {
    assert.equal(options.sessionId, session.id);
    await acceptInput?.();
    assert.equal(session.messages().length, messages.length);
    histories.push(messages);
    yield { event: "delta", delta: { content: "red" } };
    yield { event: "complete", finish_reason: "stop" };
  };
  t.mock.method(model, "generate", generate);
  for (const invalid of [
    [{ type: "video_url", video_url: { url: "https://example.invalid/clip.mp4" } }],
    [{ type: "video_url", video_url: { url: "data:video/mp4;base64,abc" } }],
  ]) {
    assert.equal((await chat(invalid)).status, 400);
    assert.equal(session.messages().length, 0);
  }
  const first = await chat([video, { type: "text", text: "What color?" }]);
  assert.equal((await first.json()).choices[0].message.content, "red");
  assert.equal(session.requests()[0]?.model, record.id);
  assert.equal((await chat([video])).status, 200);
  const revision = session.snapshot().revision;
  const duplicate = await f.call(`/api/sessions/${session.id}/generate`, "POST", {
    model: record.id, requestId: "duplicate", expectedRevision: revision,
    messages: [{ role: "user", content: [video] }],
  });
  assert.equal(duplicate.status, 200);
  assert.ok(session.snapshot().revision > revision);
  assert.equal(session.messages().length, 6);
  const followup = await chat("And next?", true);
  const stream = await followup.text();
  assert.match(stream, /chat.completion.chunk/);
  assert.match(stream, /data: \[DONE\]/);
  assert.doesNotMatch(stream, /event: accepted/);
  assert.equal(histories.length, 4);
  assert.deepEqual(histories[3], [
    { role: "user", content: [video, { type: "text", text: "What color?" }] },
    { role: "assistant", content: "red" },
    { role: "user", content: [video] },
    { role: "assistant", content: "red" },
    { role: "user", content: [video] },
    { role: "assistant", content: "red" },
    { role: "user", content: "And next?" },
  ]);
  assert.equal(session.messages().length, 8);
});

test("closing a realtime socket releases its request before cold load finishes", async t => {
  const f = await fixture("root-test");
  t.after(() => f.close());
  const model = await f.models.get("fixture");
  const entered = Promise.withResolvers<void>();
  const release = Promise.withResolvers<void>();
  t.mock.method(model, "load", async () => {
    entered.resolve();
    await release.promise;
    throw new Error("test load ended");
  });
  const base = f.url.replace(/^http/, "ws");
  const auth = ["tyloinfer", `auth.${Buffer.from("root-test").toString("base64url")}`];
  const socket = new WebSocket(`${base}/api/models/${model.id}/realtime`, auth);
  await once(socket, "open");
  await entered.promise;
  const closed = once(socket, "close");
  socket.close();
  await closed;
  for (let i = 0; i < 25 && model.describe().activeRequests; i++)
    await new Promise(resolve => setTimeout(resolve, 10));
  const active = model.describe().activeRequests;
  release.resolve();
  assert.equal(active, 0);
});

test("realtime WebSocket checks origin, query and scope before upgrade", async t => {
  const f = await fixture("root-test");
  t.after(() => f.close());
  const model = await f.models.get("fixture");
  const base = f.url.replace(/^http/, "ws");
  const path = `/api/models/${model.id}/realtime`;
  const protocols = (key: string) => ["tyloinfer", `auth.${Buffer.from(key).toString("base64url")}`];
  const auth = protocols("root-test");
  const read = f.api.auth.create("reader", ["models:read"]);

  const status = (route: string, protocols: string[], origin?: string) =>
    new Promise<number>((resolve, reject) => {
      const socket = new WebSocket(base + route, protocols, { origin });
      socket.once("open", () => {
        socket.close();
        reject(new Error("WebSocket unexpectedly opened"));
      });
      socket.once("unexpected-response", (_request, response) => {
        response.resume();
        resolve(response.statusCode ?? 0);
      });
      socket.once("error", reject);
    });

  assert.equal(await status("/health", auth), 404);
  assert.equal(await status(path + "?unexpected=true", auth), 404);
  assert.equal(await status(path, ["other"]), 400);
  assert.equal(await status(path, ["tyloinfer"]), 401);
  assert.equal(await status(path, auth, "https://untrusted.example"), 403);
  assert.equal(await status(path, protocols(read.token)), 403);

  t.mock.method(model, "realtime", async () => ({
    async *events() { yield { type: "ready" }; },
    async send() {},
    async close() {},
  }));
  const received = await new Promise<unknown>((resolve, reject) => {
    const socket = new WebSocket(base + path, auth);
    socket.once("message", data => { resolve(JSON.parse(data.toString())); });
    socket.once("error", reject);
  });
  assert.deepEqual(received, { type: "ready" });
});
