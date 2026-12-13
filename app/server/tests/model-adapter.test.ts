import test from "node:test";
import assert from "node:assert/strict";
import { ModelAdapter } from "../../shared/inference/model-adapter.ts";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

test("DeepSeek hands messages to the engine and separates streamed reasoning", async () => {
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
    assert.equal(prepared.messages[0]?.content, "hello");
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

test("cache sizing uses the numerical profile", async () => {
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
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
