import test from "node:test";
import assert from "node:assert/strict";
import { ModelAdapter } from "../../shared/inference/model-adapter.ts";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

test("DeepSeek input and reasoning use the private model adapter without a Python Server", async () => {
  const prepared = await new ModelAdapter().prepare(
    {
      id: "deepseek",
      name: "deepseek",
      source: "local",
      bytes: 0,
      architecture: "deepseek_v4",
    },
    [{ role: "user", content: "hello" }],
    {},
  );
  try {
    assert.match(prepared.prompt!, /hello/);
    assert.equal(prepared.reasoningFormat, "none");
    const first = await prepared.transform!({
      event: "delta",
      delta: { content: "reason</thi" },
    });
    const second = await prepared.transform!({
      event: "delta",
      delta: { content: "nk>answer" },
    });
    assert.equal(
      [...first, ...second]
        .map((event) => event.delta?.reasoning_content ?? "")
        .join(""),
      "reason",
    );
    assert.equal(
      [...first, ...second].map((event) => event.delta?.content ?? "").join(""),
      "answer",
    );
    assert.deepEqual(
      await prepared.transform!({ event: "complete", finish_reason: "stop" }),
      [{ event: "complete", finish_reason: "stop" }],
    );
  } finally {
    await prepared.cleanup();
  }
});

test("model XML output is parsed into structured tool calls", async () => {
  const options = {
    tools: [
      {
        type: "function",
        function: {
          name: "weather",
          parameters: {
            type: "object",
            properties: { city: { type: "string" } },
          },
        },
      },
    ],
    template: { enable_thinking: false },
  };
  const prepared = await new ModelAdapter().prepare(
    {
      id: "qwen",
      name: "qwen",
      source: "local",
      bytes: 0,
      architecture: "qwen3_5",
    },
    [{ role: "user", content: "weather?" }],
    options,
  );
  try {
    await prepared.transform!({
      event: "delta",
      delta: {
        content:
          "<tool_call><function=weather><parameter=city>上海</parameter></function></tool_call>",
      },
    });
    const output = await prepared.transform!({
      event: "complete",
      finish_reason: "stop",
    });
    assert.equal(output[0]!.delta!.tool_calls![0]!.function!.name, "weather");
    assert.equal(
      JSON.parse(output[0]!.delta!.tool_calls![0]!.function!.arguments!).city,
      "上海",
    );
    assert.equal(output.at(-1)!.finish_reason, "tool_calls");
  } finally {
    await prepared.cleanup();
  }
});

test("cache sizing uses the numerical profile and hardware reports unknowns explicitly", async () => {
  const directory = await mkdtemp(join(tmpdir(), "tylo-profile-"));
  try {
    await writeFile(
      join(directory, "config.json"),
      JSON.stringify({
        model_type: "qwen3",
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        hidden_size: 256,
        num_hidden_layers: 2,
        max_position_embeddings: 4096,
      }),
    );
    const adapter = new ModelAdapter();
    const profile = await adapter.profile(
      {
        id: "profile",
        name: "profile",
        path: directory,
        source: "local",
        bytes: 0,
      },
      {},
    );
    assert.equal(profile?.max_context, 4096);
    assert.equal(profile?.components[0]?.bytes_per_row, 1024);
    const gguf = await adapter.profile(
      {
        id: "gguf",
        name: "gguf",
        path: join(directory, "model.gguf"),
        format: "gguf",
        source: "local",
        bytes: 0,
      },
      {
        config: {
          model_type: "qwen3",
          num_attention_heads: 4,
          num_key_value_heads: 2,
          head_dim: 64,
          hidden_size: 256,
          num_hidden_layers: 2,
          max_position_embeddings: 4096,
        },
      },
    );
    assert.equal(
      gguf?.components[0]?.bytes_per_row,
      profile?.components[0]?.bytes_per_row,
    );
    const hardware = await adapter.hardware();
    assert.ok(
      ["unified", "discrete", "unknown"].includes(hardware.memoryArchitecture),
    );
    assert.ok(
      hardware.host.totalBytes === null || hardware.host.totalBytes > 0,
    );
    assert.ok(Array.isArray(hardware.devices));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test("decision profiles reuse the layer streaming estimate for buffers, tables and readout", async () => {
  const adapter = new ModelAdapter();
  const record = { id: "decision", name: "decision", path: "decision.gguf", source: "local" as const, bytes: 0 };
  const inspection = {
    structured_decisions: true,
    decision_vocabulary_readout: false,
    config: { model_type: "qwen3", num_attention_heads: 4, num_key_value_heads: 2,
      head_dim: 64, hidden_size: 256, num_hidden_layers: 2, max_position_embeddings: 65536 },
    tensors: {
      "model.block.0.mlp.up.weight": { dtype: "F8_E4M3", nbytes: 4096 },
      "model.block.1.mlp.up.weight": { dtype: "F8_E4M3", nbytes: 8192 },
      "model.token_embedding.weight": { dtype: "Q4_K", nbytes: 16384 },
      "model.output_norm.weight": { dtype: "F16", shape: [256], nbytes: 512 },
    },
  };
  const trained = await adapter.profile(record, inspection);
  assert.deepEqual(trained?.weight_memory, {
    stream_vram_bytes: 278528, stream_ram_bytes: 28672, resident_vram_bytes: 290816,
  });
  const vocabulary = await adapter.profile(record, { ...inspection, decision_vocabulary_readout: true });
  assert.deepEqual(vocabulary?.weight_memory, {
    stream_vram_bytes: 17408, stream_ram_bytes: 28672, resident_vram_bytes: 29696,
  });
  const ordinary = await adapter.profile(record, { ...inspection, structured_decisions: false });
  assert.equal(ordinary?.weight_memory, undefined);
});

test("realtime PCM and native audio-token frames cross the numerical adapter boundary", async () => {
  const python =
    process.env.TYLOINFER_ADAPTER_PYTHON ??
    fileURLToPath(
      new URL(
        process.platform === "win32"
          ? "../../../tyloinfer/.venv/Scripts/python.exe"
          : "../../../tyloinfer/.venv/bin/python",
        import.meta.url,
      ),
    );
  await promisify(execFile)(python, [
    fileURLToPath(new URL("./fixtures/voice_check.py", import.meta.url)),
  ]);
});

test("a malformed adapter reply rejects instead of stranding its pending command", async () => {
  const directory = await mkdtemp(join(tmpdir(), "tylo-adapter-invalid-"));
  const script = join(directory, "invalid-worker.cjs");
  const environment = {
    NODE_OPTIONS: process.env.NODE_OPTIONS,
    TYLOINFER_MODEL_ADAPTER: process.env.TYLOINFER_MODEL_ADAPTER,
  };
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await writeFile(
      script,
      "process.stdout.write('null\\n', () => process.exit());\n",
    );
    process.env.NODE_OPTIONS = `--require ${JSON.stringify(script)}`;
    process.env.TYLOINFER_MODEL_ADAPTER = process.execPath;
    const result = Promise.race([
      new ModelAdapter().hardware(),
      new Promise<never>((_, reject) => {
        timer = setTimeout(
          () => reject(new Error("Reply remained pending")),
          2000,
        );
      }),
    ]);
    await assert.rejects(result, /Invalid model adapter reply/);
  } finally {
    clearTimeout(timer);
    for (const [key, value] of Object.entries(environment)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    await rm(directory, { recursive: true, force: true });
  }
});
