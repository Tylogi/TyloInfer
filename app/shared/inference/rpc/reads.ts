import { isRecord } from '../../contracts/api/protocol.ts';
import type { ModelInspection } from '../../contracts/generated/plan.ts';
import type { LoadPlan, ModelPlanInput } from '../../contracts/api/native.ts';
import { ServerError } from '../errors.ts';
import type { HostRpcClient, InspectModelOptions } from './client.ts';
import { inspectCacheProfile, loadPlanFromResult, planRequest } from './plan.ts';

export interface ModelReads {
  getHardware(
    signal?: AbortSignal,
  ): Promise<{ backend: string; pluginAbi: number; cudaRuntimeMajor: number }>;
  decodeTokens(path: string, tokens: number[], signal?: AbortSignal): Promise<string>;
  inspectModel(
    path: string,
    options: Omit<InspectModelOptions, 'pageSize' | 'pageToken'>,
  ): Promise<Record<string, unknown>>;
  planModel(input: ModelPlanInput, signal?: AbortSignal): Promise<LoadPlan>;
}

function safeNumber(value: number | bigint): number | null {
  return typeof value === 'number'
    ? Number.isFinite(value)
      ? value
      : null
    : value <= BigInt(Number.MAX_SAFE_INTEGER)
      ? Number(value)
      : null;
}

function jsonObject(source: string, field: string): Record<string, unknown> {
  if (!source) return {};
  try {
    const value: unknown = JSON.parse(source);
    if (isRecord(value)) return value;
  } catch {
    // Report malformed wire metadata below as a protocol error.
  }
  throw new ServerError(502, 'runtime_protocol', `Invalid ${field} metadata`);
}

function inspectionFromRpc(value: ModelInspection): Record<string, unknown> {
  const config = jsonObject(value.configJson, 'config');
  const graph = jsonObject(value.graphJson, 'graph');
  const tensors = Object.fromEntries(
    value.tensors.map((tensor) => [
      tensor.name,
      {
        dtype: tensor.dtype,
        shape: tensor.shape.map((axis) => safeNumber(axis)),
        nbytes: safeNumber(tensor.nbytes),
        ...(tensor.expertBytes.length
          ? { expertBytes: tensor.expertBytes.map((bytes) => safeNumber(bytes)) }
          : {}),
        ...(tensor.granularity ? { granularity: tensor.granularity } : {}),
      },
    ]),
  );
  const capabilities = value.capabilities;
  return {
    architecture: value.architecture,
    format: value.format,
    total_weight_bytes: safeNumber(value.totalWeightBytes),
    num_layers: value.numLayers,
    hidden_size: value.hiddenSize,
    vocab_size: value.vocabSize,
    native_context_length: value.nativeContextLength,
    capabilities,
    metadata: value.metadata,
    structured_decisions: capabilities?.decision ?? false,
    graph,
    tensors,
    paths: value.paths,
    warnings: value.warnings,
    tensor_count: safeNumber(value.tensorCount),
    config,
    default_context_size: value.defaultContextSize,
    sparse_attention: value.sparseAttention,
    qsa_cache_layout: Object.fromEntries(
      Object.entries(value.qsaCacheLayout).map(([key, size]) => [key, safeNumber(size)]),
    ),
    ...(value.cacheProfile ? { cache_profile: inspectCacheProfile(value.cacheProfile) } : {}),
    ...(value.yarn
      ? {
          yarn: {
            supported: value.yarn.supported,
            native: value.yarn.native ?? null,
            maximum: value.yarn.maximum ?? null,
            factor: value.yarn.factor,
          },
        }
      : {}),
    ...(value.decisionVocabularyReadout === undefined
      ? {}
      : { decision_vocabulary_readout: value.decisionVocabularyReadout }),
    ...(value.visionResident === undefined ? {} : { vision_resident: value.visionResident }),
  };
}

type ReadClient = Pick<HostRpcClient, keyof ModelReads>;

export function modelReads(client: ReadClient): ModelReads {
  return {
    getHardware: (signal) => client.getHardware(signal),
    decodeTokens: (path, tokens, signal) => client.decodeTokens(path, tokens, signal),
    async inspectModel(path, options) {
      const request = { ...options, pageSize: 1024 };
      const first = await client.inspectModel(path, request);
      const seen = new Set<string>();
      let token = first.nextPageToken;
      while (token) {
        if (seen.has(token))
          throw new ServerError(502, 'runtime_protocol', 'Repeated model inspection page token');
        seen.add(token);
        const page = await client.inspectModel(path, { ...request, pageToken: token });
        first.tensors.push(...page.tensors);
        first.warnings.push(...page.warnings);
        token = page.nextPageToken;
      }
      return inspectionFromRpc(first);
    },
    async planModel(input: ModelPlanInput, signal?: AbortSignal) {
      const result = await client.planModel(planRequest(input), signal);
      return loadPlanFromResult(result, input);
    },
  };
}
