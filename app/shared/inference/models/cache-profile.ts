import type { CacheComponent, CacheProfile } from './types.ts';

type Config = Record<string, unknown>;
const rounded = { allocation: 'power_of_two', minimum_rows: 16 } as const;

function object(value: unknown): value is Config {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

export function usesLatentKv(kind: unknown) {
  return kind === 'hy_v4_flash';
}

export function usesRelativeKv(kind: unknown) {
  return kind === 'inkling2_loop';
}

export function nativeKvPrecisions(kind: unknown, decision = false, cuda = false) {
  if (decision && (kind === 'lfm3' || kind === 'lfm3_d1')) return [];
  if (usesRelativeKv(kind)) return cuda ? [8] : [];
  return usesLatentKv(kind) ? [8, 6, 4, 3, 2] : [8, 6, 4, 3.5, 3, 2.5, 2];
}

export function usesQsa(kind: string) {
  return (
    ['qwen4', 'qwen4_text', 'qwen4_moe', 'qwen4_moe_text'].includes(kind) ||
    kind.startsWith('qwen4_exp')
  );
}

function integer(value: unknown, minimum = 1): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < minimum)
    throw new RangeError('Invalid cache geometry');
  return value;
}

function layerCounts(types: unknown, layers: number, allowed: string[]) {
  if (!Array.isArray(types) || types.length !== layers || types.some((t) => !allowed.includes(t)))
    throw new RangeError('Invalid attention layers');
  return (kind: string) => types.filter((t) => t === kind).length;
}

export function decisionWeightMemory(
  config: unknown,
  inspection: Config,
): CacheProfile['weight_memory'] {
  if (!object(config) || !object(inspection.tensors)) return;
  const d1 =
    Array.isArray(config.architectures) &&
    config.architectures.length === 1 &&
    config.architectures[0] === 'D1Model';
  const layers = new Map<string, number>();
  let tables = 0,
    resident = 0;
  for (const [key, tensor] of Object.entries(inspection.tensors)) {
    let name = key;
    if (d1) {
      name = name
        .replace(/^model\.language_model\./, '')
        .replace(/^(?:layers|blk)\.(\d+)\./, 'model.block.$1.');
      if (name === 'embed_tokens.weight' || name === 'token_embd.weight')
        name = 'model.token_embedding.weight';
      if (name === 'embedding_norm.weight' || name === 'output_norm.weight')
        name = 'model.output_norm.weight';
    }
    const layer = /^model\.block\.(\d+)\./.exec(name)?.[1];
    const table = name === 'model.token_embedding.weight' || name === 'model.output.weight';
    const tower = d1 && name.startsWith('model.vision_tower.');
    const residentVision =
      inspection.vision_resident &&
      (name.startsWith('vision.') ||
        tower ||
        (d1 && name.startsWith('model.multi_modal_projector.')));
    if (!layer && !table && !residentVision && name !== 'model.output_norm.weight') continue;
    if (!object(tensor)) return;
    let size = integer(tensor.nbytes, 0);
    const { shape, dtype } = tensor;
    if (
      Array.isArray(shape) &&
      shape.length &&
      (dtype === 'BF16' || dtype === 'F16' || dtype === 'F32')
    ) {
      const fp32 =
        dtype === 'F32' ||
        name.includes('norm') ||
        /\.linear_attention\..*\b(a|dt_bias)$/.test(name);
      size = shape.reduce(
        (count, dim) => integer(count * integer(dim)),
        (!d1 && fp32) || (tower && shape.length === 1) ? 4 : 2,
      );
    }
    if (layer) layers.set(layer, Math.ceil((layers.get(layer) ?? 0) / 256) * 256 + size);
    else if (table) tables += size;
    else resident += size;
  }
  if (!layers.size) return;
  if (!inspection.decision_vocabulary_readout) {
    const text = object(config.text_config) ? config.text_config : config;
    if (!Number.isSafeInteger(text.hidden_size) || Number(text.hidden_size) <= 0) return;
    resident += 255 * Number(text.hidden_size) * 4; // Trained readout has 255 FP32 rows.
  }
  let largest = 0,
    streamed = tables;
  for (const size of layers.values()) {
    largest = Math.max(largest, size);
    streamed += size;
  }
  return {
    stream_vram_bytes: 2 * largest + resident,
    stream_ram_bytes: streamed,
    resident_vram_bytes: streamed + resident,
  };
}

/** Derive fixed state and per-row storage from the native inspector, without loading weights. */
export function cacheProfile(config: unknown, names: string[], cuda: boolean): CacheProfile | null {
  if (!object(config)) return null;
  const text = 'text_config' in config ? config.text_config : config;
  if (!object(text)) return null;
  const kind = text.model_type ?? config.model_type;
  if (typeof kind !== 'string') return null;
  const n = (key: string, fallback?: number) => integer(key in text ? text[key] : fallback);
  try {
    const maximum = n('max_position_embeddings'),
      layers = n('num_hidden_layers');
    const profile: CacheProfile = {
      max_context: maximum,
      fixed_bytes: 0,
      fixed_components: [],
      components: [],
    };
    function state(group: string, name: string, count: number, bytes: number, int8Bytes?: number) {
      if (!count || !bytes) return;
      profile.fixed_bytes = integer(profile.fixed_bytes + bytes);
      profile.fixed_components.push({
        group,
        name,
        layers: count,
        bytes: integer(bytes),
        ...(int8Bytes !== undefined && { int8_bytes: integer(int8Bytes) }),
      });
    }
    function rows(
      group: string,
      name: string,
      count: number,
      size: number,
      extra: Partial<CacheComponent> = {},
    ) {
      if (!count) return;
      profile.components.push({
        group,
        name,
        layers: count,
        bytes_per_row: integer(count * size),
        tokens_per_row: 1,
        allocation: 'exact',
        minimum_rows: 0,
        row_rounding: 'ceil',
        active_after: 0,
        subgroup: null,
        head_dimension: null,
        kv_heads: null,
        max_read_rows_per_token: null,
        ...extra,
      });
    }
    const windowRows = () =>
      cuda ? Math.min(maximum, n('sliding_window') + 7) : n('sliding_window');
    const qsa = usesQsa(kind);
    if (
      cuda &&
      kind === 'lfm3' &&
      config.model_type === 'lfm3_vl' &&
      Array.isArray(config.architectures) &&
      config.architectures.length === 1 &&
      config.architectures[0] === 'D1Model'
    ) {
      // D1 reuses the same attention scratch across layers and retains no session KV.
      const heads = n('num_attention_heads'),
        dim = n('head_dim'),
        hidden = n('hidden_size');
      const query = heads * dim,
        kv = n('num_key_value_heads') * dim;
      profile.transient_attention = {
        projection: integer(16 * query + 2 * (query + 2 * kv + heads)),
        score: integer(heads * 8),
        tile: 256,
        ffn: integer(8 * hidden + 6 * n('intermediate_size')),
        output: integer(4 * hidden),
      };
    } else if (kind === 'deepseek_v4') {
      const dim = n('head_dim'),
        index = n('index_head_dim');
      const ratios = text.compress_ratios;
      if (!Array.isArray(ratios) || ratios.length < layers) return null;
      const active = ratios.slice(0, layers);
      if (active.some((value) => ![0, 4, 128].includes(value))) return null;
      state('MLA', 'sliding_window', layers, layers * n('sliding_window') * dim * 2);
      for (const ratio of [4, 128]) {
        const count = active.filter((r) => r === ratio).length;
        const width = ratio === 4 ? dim + index : dim;
        state(
          'MLA',
          'compression_state_' + ratio,
          count,
          count * ratio * width * (ratio === 4 ? 12 : 4),
        );
        rows('MLA', 'compressed_kv', count, dim * 2, { tokens_per_row: ratio });
        if (ratio === 4)
          rows('MLA', 'indexer_key', count, index * 2, {
            subgroup: 'indexer',
            tokens_per_row: ratio,
          });
      }
    } else if (usesLatentKv(kind)) {
      const count = layerCounts(text.layer_types, layers, [
        'sliding_attention',
        'index_pool_attention',
        'full_attention',
      ]);
      const pool = text.index_pool;
      if (!object(pool)) return null;
      const index = integer(pool.key_head_dim),
        group = integer(pool.group_size),
        budget = integer(pool.token_budget);
      const rank = n('kv_lora_rank'),
        width = rank + integer(text.rotary_dim, 0);
      const sliding = count('sliding_attention'),
        indexed = count('index_pool_attention');
      if (cuda) profile.packed_kv_group = group;
      const window = sliding ? Math.min(maximum, n('sliding_window')) : 0;
      state('MLA', 'sliding_window', sliding, sliding * window * width * 2);
      if (sliding && cuda) profile.fixed_components.at(-1)!.max_rows = window;
      state('MLA', 'index_pool_pending', indexed, indexed * (cuda ? group : group - 1) * index * 8);
      if (!cuda) state('MLA', 'indexer_selection', indexed, indexed * budget * 4);
      const allocation = cuda ? {} : rounded;
      rows('MLA', 'latent_kv', indexed, width * 2, {
        ...allocation,
        head_dimension: rank,
        max_read_rows_per_token: budget,
      });
      rows('MLA', 'latent_kv', count('full_attention'), width * 2, {
        ...allocation,
        head_dimension: rank,
      });
      rows('MLA', 'index_pool', indexed, cuda ? (index + 2) * 2 : index * 4, {
        ...allocation,
        subgroup: 'indexer',
        tokens_per_row: group,
        row_rounding: cuda ? 'ceil' : 'floor',
      });
    } else if (usesRelativeKv(kind)) {
      const count = layerCounts(text.layer_types, layers, ['sliding_attention', 'full_attention']);
      const heads = n('num_key_value_heads'),
        dim = n('head_dim'),
        size = heads * dim * 4;
      // Each relative INT8 key and value carries a 16-byte scale/padding tail.
      const int8Row = cuda && dim % 16 === 0 ? heads * (dim + 16) * 2 : undefined;
      const sliding = count('sliding_attention'),
        window = sliding ? sliding * windowRows() : 0;
      state('GQA', 'sliding_window', sliding, window * size, int8Row && window * int8Row);
      if (!cuda)
        state(
          'GQA',
          'short_convolution',
          layers,
          integer(text.shortconv_state_elements ?? 0, 0) * 2,
        );
      const full = count('full_attention');
      rows('GQA', 'raw_kv', full, size, {
        ...(int8Row && { int8_bytes_per_row: full * int8Row }),
        ...(!cuda ? rounded : {}),
        head_dimension: dim,
        kv_heads: heads,
      });
    } else if (
      qsa ||
      [
        'qwen3_5',
        'qwen3_5_text',
        'qwen3_5_moe',
        'qwen3_5_moe_text',
        'qwen3_next',
        'sensenova_loop',
      ].includes(kind)
    ) {
      let linear: number;
      if (kind === 'sensenova_loop' && !Array.isArray(text.layer_types)) {
        const pattern = text.recurrent_layer_pattern;
        if (
          !Array.isArray(pattern) ||
          pattern.length !== layers ||
          pattern.some((x) => typeof x !== 'boolean')
        )
          return null;
        linear = pattern.filter(Boolean).length;
      } else if (Array.isArray(text.layer_types)) {
        const allowed = ['linear_attention', 'full_attention'];
        if (qsa) allowed.push('indexed_attention');
        linear = layerCounts(text.layer_types, layers, allowed)('linear_attention');
      } else {
        linear = layers - Math.floor(layers / n('full_attention_interval', 4));
      }
      if (linear) {
        const heads = n('linear_num_value_heads'),
          dim = n('linear_value_head_dim');
        if (dim !== n('linear_key_head_dim')) return null;
        const channels = (2 * n('linear_num_key_heads') + heads) * dim;
        const recurrent = linear * 4 * heads * dim * dim;
        const convolution = linear * 4 * (n('linear_conv_kernel_dim') - 1) * channels;
        state('GDN', 'recurrent_state', linear, recurrent);
        state('GDN', 'convolution_state', linear, convolution);
        if (!qsa) state('GDN', 'reset_template', linear, recurrent + convolution);
      }
      const predictor = names.some(
        (name) => name.startsWith('predictor.block.') || name.startsWith('mtp.'),
      )
        ? integer('mtp_num_hidden_layers' in text ? text.mtp_num_hidden_layers : 1, 0)
        : 0;
      const full = layers - linear + predictor;
      if (full) {
        const heads = n('num_key_value_heads'),
          dim = n('head_dim');
        rows(qsa ? 'QSA' : 'GQA', 'raw_kv', full, heads * dim * 4, {
          ...rounded,
          head_dimension: dim,
          kv_heads: heads,
          max_read_rows_per_token: qsa && 'indexer_budget' in text ? n('indexer_budget') : null,
        });
      }
      if (qsa) {
        const index = n('indexer_head_dim'),
          ratio = n('indexer_compress_ratio');
        if (cuda) rows('QSA', 'indexer_key', full, index * 2, { subgroup: 'indexer' });
        else state('QSA', 'indexer_tail', full, full * ((ratio + 5) * index * 2 + 2));
        rows('QSA', 'indexer_pooled', full, index * (cuda ? 2 : 4), {
          subgroup: 'indexer',
          tokens_per_row: ratio,
          ...(cuda ? {} : rounded),
          row_rounding: cuda ? 'ceil' : 'floor',
        });
        const ple = 'ple_layer_ids' in text ? text.ple_layer_ids : [];
        if (!Array.isArray(ple)) return null;
        if (ple.length)
          state(
            'PLE',
            'convolution_state',
            ple.length,
            ple.length *
              4 *
              (n('ple_conv_kernel_size') - 1) *
              n('ngram_size') *
              n('hc_count') *
              n('hidden_size'),
          );
      }
    } else if (
      ['qwen2', 'qwen3', 'qwen3_moe', 'llama', 'mistral', 'minicpm', 'minicpmo'].includes(kind)
    ) {
      if (text.sliding_window) return null;
      const query = n('num_attention_heads'),
        heads = n('num_key_value_heads', query);
      const dim = n('head_dim', Math.floor(n('hidden_size') / query));
      rows(query > heads ? 'GQA' : 'MHA', 'raw_kv', layers, heads * dim * 4, {
        ...rounded,
        head_dimension: dim,
        kv_heads: heads,
      });
    } else return null;
    return profile;
  } catch (error) {
    if (error instanceof RangeError) return null;
    throw error;
  }
}
