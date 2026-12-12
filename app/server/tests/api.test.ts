import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, writeFile, rm, mkdir } from "node:fs/promises";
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

test("decision requests accept up to 16 MiB of JSON", async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const { models } = await (await f.call("/api/models")).json();
  const path = `/api/models/${models[0].id}/decide`;
  const state = "x".repeat(16 * 1024 * 1024 - JSON.stringify({ state: "" }).length);
  assert.equal((await f.call(path, "POST", { state })).status, 200);
  assert.equal((await f.call(path, "POST", { state: state + "x" })).status, 413);
});

test("HTTP uses model objects, native generation and standard chat protocols", async () => {
  const f = await fixture();
  try {
    const { models } = await (await f.call("/api/models")).json();
    const model = models[0].id;
    assert.equal(
      (await f.call(`/api/models/${model}/load`, "POST", {})).status,
      200,
    );
    const generated = await (
      await f.call(`/api/models/${model}/generate`, "POST", {
        messages: [{ role: "user", content: "hello" }],
      })
    ).json();
    assert.equal(generated.message.content, "hello");
    const openai = await (
      await f.call("/v1/chat/completions", "POST", {
        model,
        messages: [{ role: "user", content: "hello" }],
      })
    ).json();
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
    assert.match(stream, /data: \[DONE\]/);
    assert.match(stream, /"total_tokens":5/);
    const anthropic = await (
      await f.call("/v1/messages", "POST", {
        model,
        max_tokens: 32,
        messages: [{ role: "user", content: "hello" }],
      })
    ).json();
    assert.equal(anthropic.content[0].text, "hello");
    assert.equal(anthropic.usage.output_tokens, 3);
    const anthropicStream = await (
      await f.call("/v1/messages", "POST", {
        model,
        max_tokens: 32,
        stream: true,
        messages: [{ role: "user", content: "hello" }],
      })
    ).text();
    assert.match(anthropicStream, /event: message_start/);
    assert.match(anthropicStream, /event: content_block_delta/);
    assert.match(anthropicStream, /event: message_stop/);
  } finally {
    await f.close();
  }
});

test("session generation commits messages and replays without a model lookup", async () => {
  const f = await fixture();
  try {
    const model = (await f.models.list())[0]!;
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
    const model = (await f.models.list())[0]!;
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
      await f.call(`/api/sessions/${session.id}/requests/cancel/cancel`, "POST")
    ).json();
    assert.equal(cancelled.state, "cancelled");
    while (!(await reader.read()).done) {
      /* Drain cancellation and engine cleanup. */
    }
    assert.equal(session.messages().length, 1);
    assert.equal(session.request("cancel").state, "cancelled");
    assert.equal((await f.models.get(model.id)).describe().activeRequests, 0);
  } finally {
    await f.close();
  }
});

test("removed routes and old option names are rejected, even with a web UI", async () => {
  const f = await fixture();
  try {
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
    const model = (await f.models.list())[0]!;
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

test("output budget overrides client defaults and rejects invalid limits", async () => {
  const f = await fixture();
  try {
    const [model] = await f.models.list();
    for (const [budget, expected] of [["default", 200], ["1024", 200], ["0", 400], ["2147483648", 400], ["12x", 400]] as const) {
      const response = await fetch(f.url + "/v1/chat/completions", {
        method: "POST", headers: { "content-type": "application/json", "x-tyloinfer-output-budget": budget },
        body: JSON.stringify({ model: model!.id, messages: [{ role: "user", content: "hello" }], max_tokens: 12, max_completion_tokens: 34 }),
      });
      assert.equal(response.status, expected, await response.text());
    }
  } finally { await f.close(); }
});
