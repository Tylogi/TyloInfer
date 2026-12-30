import {
  nativeCacheProfile,
  storedTensors,
  record as fields,
  type ObjectValue as Fields,
} from '../../contracts/format/native.ts';
import { defaultContextSize } from '../../contracts/rules/load-context.ts';
import type { ModelSummary } from '../../contracts/api/native.ts';
import { modelComponents } from './components.ts';

// The native inspector resolves canonical names and measures quantized rows.
const LAYER = /^model\.block\.(\d+)\./;
const EXPERT = /\.experts\.(?:(\d+)\.)?(gate_up|gate|up|down)(?:_proj)?(?:\.weight)?$/;
const INTEGER = new Set(['I32', 'I64', 'U32', 'U64', 'U8', 'I8', 'BOOL']);

function tensorCategory(name: string) {
  let category: string;
  if (name.startsWith('predictor.')) category = 'predictor';
  else if (!name.startsWith('model.')) category = name.split('.', 1)[0] ?? '';
  else if (name.includes('.mlp.experts.')) category = 'routed_experts';
  else if (name.includes('.mlp.shared_expert.')) category = 'shared_expert';
  else if (name.includes('.linear_attention.')) category = 'gdn';
  else if (name.includes('.attention.')) category = 'attention';
  else if (
    ['.position_embedding.', '.associative_memory.', '.engram.'].some((part) => name.includes(part))
  )
    category = 'ple';
  else if (name.includes('.mlp.router.')) category = 'router';
  else if (name.includes('.mlp.')) category = 'ffn';
  else if (name.includes('embedding') || name.includes('embed_tokens')) category = 'embedding';
  else if (name.includes('output.weight') || name.includes('lm_head')) category = 'output';
  else category = 'other';
  return category;
}

function labels(name: string): [string, string, number | null] {
  const match = LAYER.exec(name);
  const layer = match ? Number(match[1]) : null;
  const suffix = match ? name.slice(match[0].length) : name;
  const category = tensorCategory(name);
  const expert = EXPERT.exec(name);
  let projection =
    category === 'routed_experts' && expert?.[2]
      ? expert[2]
      : suffix.replace(/\.weight$/, '').replace(/\.bias$/, '');
  for (const prefix of [
    'linear_attention.',
    'attention.',
    'mlp.shared_expert.',
    'mlp.',
    'model.',
  ]) {
    if (projection.startsWith(prefix)) {
      projection = projection.slice(prefix.length);
      break;
    }
  }
  return [category, projection, layer];
}

// Registration only needs storage totals, never per-expert rows or a graph.
export function summarizeInspection(inspection: Fields, format?: string): ModelSummary {
  const config = fields(inspection.config);
  const text = fields(config.text_config ?? config);
  const architecture = text.model_type ?? inspection.architecture;
  const yarn = fields(inspection.yarn);
  const target = inspection.dflash2_target ?? config.target_model_name ?? config.target_model;
  const tensors = storedTensors(inspection);
  const components = format === 'gguf' ? undefined : modelComponents(inspection);
  const dtypes = new Set<string>();
  const weights = { dense: 0, experts: 0, embedding: 0 };
  let pleBytes = 0,
    tensorCount = 0;
  for (const [name, tensor] of tensors) {
    // Match the native MFQ analyzer's exclusion of non-weight records.
    if (
      format === 'tq' &&
      (tensor.dtype === 'I32' || tensor.dtype === 'I64' || tensor.dtype === 'BLOB')
    )
      continue;
    tensorCount++;
    if (typeof tensor.dtype === 'string') dtypes.add(tensor.dtype);
    const bytes = typeof tensor.nbytes === 'number' ? tensor.nbytes : 0;
    switch (tensorCategory(name)) {
      case 'ple':
        pleBytes += bytes;
        break;
      case 'routed_experts':
        weights.experts += bytes;
        break;
      case 'embedding':
        weights.embedding += bytes;
        break;
      case 'predictor':
        break;
      default:
        weights.dense += bytes;
    }
  }
  return {
    architecture: typeof architecture === 'string' ? architecture : '',
    contextCapacity:
      typeof text.max_position_embeddings === 'number' ? text.max_position_embeddings : null,
    yarn: {
      supported: yarn.supported === true,
      native: typeof yarn.native === 'number' ? yarn.native : null,
      maximum: typeof yarn.maximum === 'number' ? yarn.maximum : null,
      factor: typeof yarn.factor === 'number' ? yarn.factor : 1,
    },
    defaultContextSize:
      typeof inspection.default_context_size === 'number'
        ? inspection.default_context_size
        : defaultContextSize(inspection.sparse_attention === true),
    sparseAttention: inspection.sparse_attention === true,
    qsaCacheSupported: fields(inspection.qsa_cache_layout).tokens_per_block === 4,
    structuredDecisions: inspection.structured_decisions === true,
    ...(architecture === 'lfm3' ? { decisionInspected: true } : {}),
    decisionMemory: nativeCacheProfile(inspection)?.weight_memory,
    assetKind:
      components?.component ??
      (typeof inspection.asset_kind === 'string' ? inspection.asset_kind : undefined),
    hasNativeMtp: components?.hasNativeMtp,
    draftTarget: typeof target === 'string' ? target : undefined,
    companionRequired: inspection.gguf_companion_required === true,
    shards: Array.isArray(inspection.paths) ? inspection.paths.length : 1,
    tensorCount,
    dtypes: [...dtypes],
    weights: tensorCount ? weights : undefined,
    pleBytes: tensorCount ? pleBytes : null,
  };
}

function metadata(name: string, record: Record<string, unknown>) {
  const shape: number[] =
    Array.isArray(record.shape) && record.shape.every((n: unknown) => typeof n === 'number')
      ? record.shape
      : [];
  const valid = shape.length > 0 && shape.every((axis) => Number.isSafeInteger(axis) && axis > 0);
  const dtype = typeof record.dtype === 'string' ? record.dtype : undefined;
  const parameters =
    valid && !(dtype && INTEGER.has(dtype)) ? shape.reduce((total, axis) => total * axis, 1) : 0;
  const nbytes = typeof record.nbytes === 'number' ? record.nbytes : 0;
  const [category, projection, layer] = labels(name);
  const { expertBytes: _expertBytes, granularity: _granularity, ...rest } = record;
  return {
    ...rest,
    shape: valid ? [...shape] : [],
    canonicalName: name,
    category,
    layer,
    projection,
    parameters,
    bitsPerWeight: parameters ? (8 * nbytes) / parameters : null,
    family: record.family ?? dtype ?? 'unknown',
  };
}

type AnalysisTensor = ReturnType<typeof metadata>;

function expertsFor(
  source: string,
  item: AnalysisTensor,
  record: Record<string, unknown>,
): Record<string, unknown>[] {
  const match = EXPERT.exec(item.canonicalName);
  const shape = item.shape;
  if (item.category !== 'routed_experts' || item.layer == null || !match) return [];
  let ids: number[];
  let outputs: number;
  let width: number;
  if (match[1] !== undefined && shape.length === 2) {
    ids = [Number(match[1])];
    outputs = shape[0]!;
    width = shape[1]!;
  } else if (match[1] === undefined && shape.length === 3) {
    if (shape[0]! > 65536) throw new Error('Too many experts');
    ids = Array.from({ length: shape[0]! }, (_, index) => index);
    outputs = shape[1]!;
    width = shape[2]!;
  } else return [];
  let parts: [string, number, number][] = [[item.projection, 0, outputs]];
  if (item.projection === 'gate_up') {
    if (outputs % 2) throw new Error('Fused Gate/Up has an odd output size');
    parts = [
      ['gate', 0, outputs / 2],
      ['up', outputs / 2, outputs],
    ];
  }
  const nbytes = typeof record.nbytes === 'number' ? record.nbytes : 0;
  // Native TQ tensors carry per-expert stored bytes (gate_up: gate then up, per expert).
  const bytes =
    Array.isArray(record.expertBytes) && record.expertBytes.length === ids.length * parts.length
      ? (record.expertBytes as number[])
      : null;
  const granularity = typeof record.granularity === 'string' ? record.granularity : 'tensor';
  const result: Record<string, unknown>[] = [];
  for (let index = 0; index < ids.length; index++) {
    for (const [part, [projection, begin, end]] of parts.entries()) {
      const parameters = (end - begin) * width;
      const storedBytes = bytes
        ? bytes[index * parts.length + part]!
        : (nbytes * (end - begin)) / (ids.length * outputs);
      result.push({
        tensor: source,
        layer: item.layer,
        expert: ids[index],
        projection,
        parameters,
        storedBytes,
        bitsPerWeight: (8 * storedBytes) / parameters,
        granularity,
      });
    }
  }
  return result;
}

export function analyzeInspection(inspection: Record<string, unknown>) {
  const config = inspection.config ?? {};
  if (typeof config !== 'object' || config === null || Array.isArray(config))
    throw new Error('Model configuration must be an object');
  const source = (inspection.tensors ?? {}) as Record<string, Record<string, unknown>>;
  const tensors = Object.create(null) as Record<string, AnalysisTensor>;
  const experts: Record<string, unknown>[] = [];
  const warnings = Array.isArray(inspection.warnings) ? [...(inspection.warnings as string[])] : [];
  for (const [name, record] of Object.entries(source)) {
    const item = metadata(name, record);
    tensors[name] = item;
    if (typeof record.dtype === 'string' && INTEGER.has(record.dtype))
      warnings.push(`${name}: integer storage is not a logical parameter shape`);
    if (item.parameters > 0) {
      try {
        for (const expert of expertsFor(name, item, record)) experts.push(expert);
      } catch (error) {
        warnings.push(`${name}: ${(error as Error).message}`);
      }
    }
  }
  return { ...inspection, config, tensors, graph: inspection.graph ?? {}, experts, warnings };
}
