import type { LoadSpec } from '../../contracts/generated/spec.ts';

function u64(value: bigint): Buffer {
  const result = Buffer.alloc(8);
  result.writeBigUInt64LE(value);
  return result;
}

function u32(value: number): Buffer {
  const result = Buffer.alloc(4);
  result.writeUInt32LE(value);
  return result;
}

function ggufString(value: string): Buffer {
  const data = Buffer.from(value);
  return Buffer.concat([u64(BigInt(data.length)), data]);
}

function ggufValue(type: number, value: string | number | boolean | string[] | number[]): Buffer {
  if (Array.isArray(value)) {
    const itemType = typeof value[0] === 'string' ? 8 : type;
    return Buffer.concat([
      u32(9),
      u32(itemType),
      u64(BigInt(value.length)),
      ...value.map((item) => (itemType === 8 ? ggufString(String(item)) : u32(Number(item)))),
    ]);
  }
  if (type === 8) return Buffer.concat([u32(type), ggufString(String(value))]);
  if (type === 7) return Buffer.concat([u32(type), Buffer.from([value ? 1 : 0])]);
  if (type === 6) {
    const result = Buffer.alloc(4);
    result.writeFloatLE(Number(value));
    return Buffer.concat([u32(type), result]);
  }
  return Buffer.concat([u32(type), u32(Number(value))]);
}

export function gguf(
  metadata: [string, number, string | number | boolean | string[] | number[]][],
  tensors: { name: string; shape: number[]; bytes: number; data?: Buffer }[],
): Buffer {
  const header = Buffer.concat([
    Buffer.from('GGUF'),
    u32(3),
    u64(BigInt(tensors.length)),
    u64(BigInt(metadata.length)),
  ]);
  const metadataBytes = Buffer.concat(
    metadata.map(([key, type, value]) => Buffer.concat([ggufString(key), ggufValue(type, value)])),
  );
  let offset = 0;
  const tensorInfo = Buffer.concat(
    tensors.map((tensor) => {
      const current = Buffer.concat([
        ggufString(tensor.name),
        u32(tensor.shape.length),
        ...tensor.shape.map((dimension) => u64(BigInt(dimension))),
        u32(0),
        u64(BigInt(offset)),
      ]);
      offset += tensor.bytes;
      return current;
    }),
  );
  const preamble = Buffer.concat([header, metadataBytes, tensorInfo]);
  const padding = Buffer.alloc((32 - (preamble.length % 32)) % 32);
  return Buffer.concat([
    preamble,
    padding,
    ...tensors.map((tensor) => tensor.data ?? Buffer.alloc(tensor.bytes)),
  ]);
}

// One Qwen attention layer with a residual path and a single nonzero output row.
// The greedy result is always "b", so the native forward pass is deterministic.
export function tinyQwen() {
  const width = 128;
  const tokens = Array.from(
    { length: 256 },
    (_, i) => ['a', 'b', 'c', 'Ċ'][i] ?? '<token_' + i + '>',
  );
  tokens[255] = '<|endoftext|>';
  function tensor(name: string, shape: number[], ones = 0) {
    const bytes = shape.reduce((product, n) => product * n, 4);
    const data = Buffer.alloc(bytes);
    for (let i = 0; i < ones; i++) data.writeFloatLE(1, i * 4);
    return { name: name + '.weight', shape, bytes, data };
  }
  const output = tensor('output', [width, tokens.length]);
  for (let i = width; i < width * 2; i++) output.data.writeFloatLE(1, i * 4);
  return gguf(
    [
      ['general.architecture', 8, 'qwen35'],
      ['qwen35.block_count', 4, 1],
      ['qwen35.embedding_length', 4, width],
      ['qwen35.feed_forward_length', 4, width * 2],
      ['qwen35.attention.head_count', 4, 1],
      ['qwen35.attention.head_count_kv', 4, 1],
      ['qwen35.full_attention_interval', 4, 1],
      ['qwen35.ssm.group_count', 4, 1],
      ['qwen35.ssm.time_step_rank', 4, 1],
      ['qwen35.context_length', 4, 4096],
      ['qwen35.attention.layer_norm_rms_epsilon', 6, 1e-5],
      ['qwen35.rope.freq_base', 6, 10000],
      ['tokenizer.ggml.model', 8, 'gpt2'],
      ['tokenizer.ggml.pre', 8, 'gpt-2'],
      ['tokenizer.ggml.tokens', 8, tokens],
      ['tokenizer.ggml.merges', 8, []],
      ['tokenizer.ggml.token_type', 5, tokens.map((_, i) => (i === 255 ? 3 : 1))],
      ['tokenizer.ggml.eos_token_id', 4, 255],
      ['tokenizer.ggml.add_bos_token', 7, false],
    ],
    [
      tensor('token_embd', [width, tokens.length], width * tokens.length),
      output,
      tensor('output_norm', [width], width),
      ...['attn_norm', 'attn_q_norm', 'attn_k_norm', 'post_attention_norm'].map((suffix) =>
        tensor('blk.0.' + suffix, [width], width),
      ),
      tensor('blk.0.attn_q', [width, width * 2]),
      ...['attn_k', 'attn_v', 'attn_output'].map((suffix) =>
        tensor('blk.0.' + suffix, [width, width]),
      ),
      tensor('blk.0.ffn_gate', [width, width * 2]),
      tensor('blk.0.ffn_up', [width, width * 2]),
      tensor('blk.0.ffn_down', [width * 2, width]),
    ],
  );
}

export function tinySpec(modelPath: string): LoadSpec {
  return {
    instanceId: 'tiny-qwen',
    source: { modelPath, companionPaths: [], pluginPaths: [] },
    placement: { devices: [{ index: 0 }], splitRatios: [], cpuOffloadLayers: [] },
    context: { maxTokens: 1024 },
    prefixCache: { enabled: false },
    batching: { maxConcurrentRequests: 1, cudaGraph: false },
    labels: {},
  };
}
