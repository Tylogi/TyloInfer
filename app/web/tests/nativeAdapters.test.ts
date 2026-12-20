import { beforeEach, expect, it, vi } from 'vitest';
import { setApiBaseUrl, setApiToken, setApiServerInstance } from '../shared/api/client';
import { invalidateNativeState } from '../shared/api/nativeState';
import { modelsApi } from '../shared/api/resources/models';
import { runtimeApi } from '../shared/api/resources/runtime';
import { jobsApi, selectDownloadFiles } from '../shared/api/resources/jobs';
import { sessionsApi } from '../shared/api/resources/sessions';
import { presetsApi } from '../shared/api/resources/presets';
import { modelObjects } from '../shared/api/resources/modelObjects';
import { hubApi } from '../shared/api/resources/hub';
import { recommendedCatalog, groupRecommendations, repositoryLabel } from '@shared/features/models/recommendedModels';
import { summarizeInspection } from '@shared/inference/models/analysis';
import { analysisView, artifactView } from '../shared/api/nativeViews';
import type { ModelDescription } from '../shared/api/resources/modelObjects';

const model: ModelDescription = { id: 'model-a', name: 'Sample', format: 'gguf', source: 'local', bytes: 1000,
  state: 'unloaded', activeRequests: 0, settings: {} };
const inspection = { architecture: 'example', config: { model_type: 'qwen4_exp', num_hidden_layers: 1 },
  qsa_cache_layout: { tokens_per_block: 4 }, sparse_attention: true, tensors: {}, experts: [], graph: {} };
const calls: { path: string; method: string; body: any }[] = [];
let handler: (path: string, method: string, body: any) => unknown | Promise<unknown>;
beforeEach(() => {
  vi.restoreAllMocks(); calls.length = 0;
  setApiBaseUrl(''); setApiToken(''); setApiServerInstance(''); invalidateNativeState();
  handler = path => {
    if (path === '/api/models' || path === '/api/models?refresh=true') return { models: [model] };
    if (path === '/api/models/model-a') return model;
    if (path === '/api/models/model-a/analysis') return inspection;
    if (path === '/api/server/policy') return { mtpEnabled: true };
    throw new Error(`Unexpected API route: ${path}`);
  };
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ path: url, method: init.method ?? 'GET', body });
    const result = await handler(url, init.method ?? 'GET', body);
    return result instanceof Response ? result : new Response(JSON.stringify(result), { headers: { 'Content-Type': 'application/json' } });
  }));
});

it('renders the registered summaries without scanning the directory or requesting analysis', async () => {
  const summary = summarizeInspection({ ...inspection, tensors: {
    'model.block.0.mlp.experts.down.weight': { nbytes: 64, dtype: 'Q8_0' },
    'model.block.0.position_embedding.weight': { nbytes: 32 },
  } });
  handler = () => ({ models: ['a', 'b', 'c'].map(id => ({ ...model, id, summary })) });
  const artifacts = await modelsApi.modelArtifacts(false, true);
  expect(calls.map(call => call.path)).toEqual(['/api/models?components=true']);
  expect(artifacts.filter(m => m.loadable).map(m => m.id)).toEqual(['a', 'b', 'c']);
  expect(artifacts[0]).toMatchObject({ architecture: 'qwen4_exp', sparse_attention: true, qsa_cache_supported: true,
    estimated_resident_weight_bytes: 64, ssd_ple_bytes: 32, dtypes: ['Q8_0'] });
});

it('shares one load operation for simultaneous requests for the same model', async () => {
  const load = vi.spyOn(modelObjects, 'load').mockResolvedValue({ ...model, state: 'loaded' });
  const [first, second] = await Promise.all([modelsApi.loadModel(model.id), modelsApi.loadModel(model.name)]);
  expect(second.operation_id).toBe(first.operation_id);
  await vi.waitFor(async () => { expect((await jobsApi.getJob(first.operation_id)).status).toBe('succeeded'); });
  expect(load).toHaveBeenCalledTimes(1);
});

it('uses the same encoded QSA precision for the load preview and actual loading', async () => {
  const base = handler;
  handler = (path, method, body) => {
    if (path.endsWith('/load-plan')) return { contextSize: 262144, maxContext: 1048576, precision: 8, usable: true, cacheMode: 'affine8' };
    if (path.endsWith('/load')) return { ...model, state: 'loaded' };
    return base(path, method, body);
  };
  const preview = await modelsApi.modelLoadPlan('model-a', { context_size: 262144, precision: 8, preallocate: true, reserve: 10, streamed_jev: false });
  expect(preview).toMatchObject({ context_size: 262144, precision: 8 });
  const accepted = await modelsApi.loadModel('Sample', 262144, 'auto', { context_management: { precision: 8, vram_preallocated: false } });
  await vi.waitFor(async () => { expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded'); });
  const writes = calls.filter(c => c.path.endsWith('/load') || c.path.endsWith('/load-plan'));
  expect(writes).toHaveLength(2);
  for (const { body } of writes) {
    expect(body).toMatchObject({ contextSize: 262144, qsaMode: 'affine8' });
    expect(body).not.toHaveProperty('kvQuantizationBits');
  }
});

it.each(['head-a', null])('loads a selected native MTP head (%s) and clears the external draft', async headId => {
  const base = handler;
  handler = (path, method, body) => {
    if (path === '/api/models') return { models: [{ ...model, settings: { draftModelId: 'old-draft', draftEnabled: false } }] };
    if (path.endsWith('/load')) return { ...model, state: 'loaded' };
    return base(path, method, body);
  };
  const accepted = await modelsApi.loadModel('Sample', 32768, 'auto', { mtp_artifact_id: headId, dflash2_artifact_id: null });
  await vi.waitFor(async () => { expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded'); });
  expect(calls.find(c => c.path.endsWith('/load'))?.body).toMatchObject({ mtpModelId: headId, draftModelId: null, draftEnabled: true });
  const artifact = artifactView({ ...model, settings: { mtpModelId: headId }, gguf: { shards: 1, hasNativeMtp: true } });
  expect(artifact.native_mtp_draft).toBe(headId);
  expect(artifact.has_native_mtp).toBe(headId === null);
});

it.each(['save', 'load'])('preserves no-head selection for %s without restoring an old draft', async action => {
  const saved = { ...model, settings: { mtpModelId: 'old-head', draftEnabled: true, loadNativeMtp: true } };
  const base = handler;
  handler = (path, method, body) => {
    if (path === '/api/models') return { models: [saved] };
    if (path.endsWith('/load') || path.endsWith('/configuration')) return { ...saved, settings: body };
    return base(path, method, body);
  };
  const policy = { mtp_artifact_id: null, dflash2_artifact_id: null, mtp_enabled: false, load_native_mtp: false };
  if (action === 'save') await modelsApi.saveModelSettings('Sample', 32768, policy);
  else {
    const accepted = await modelsApi.loadModel('Sample', 32768, 'auto', policy);
    await vi.waitFor(async () => { expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded'); });
  }
  const writes = calls.filter(c => c.method !== 'GET');
  expect(writes).toHaveLength(1);
  expect(writes[0].path).toBe(`/api/models/model-a/${action === 'save' ? 'configuration' : 'load'}`);
  expect(writes[0].body).toMatchObject({ mtpModelId: null, draftModelId: null, draftEnabled: false, loadNativeMtp: false });
});

it('shows native loading progress and preserves a rejected load without retrying it', async () => {
  let rejectLoad!: (response: Response) => void;
  const base = handler;
  handler = (path, method, body) => {
    if (path.endsWith('/load')) return new Promise(resolve => { rejectLoad = resolve; });
    if (path === '/api/models/model-a') return { ...model, state: 'loading', loadProgress: { completed: 3, total: 8 } };
    return base(path, method, body);
  };
  const accepted = await modelsApi.loadModel('Sample');
  await vi.waitFor(() => { expect(rejectLoad).toBeTypeOf('function'); });
  expect((await jobsApi.getJob(accepted.operation_id)).progress).toBe(3 / 8);
  rejectLoad(new Response(JSON.stringify({ error: { code: 'capacity', message: 'Insufficient capacity' } }), { status: 422 }));
  await vi.waitFor(async () => { expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('failed'); });
  expect((await jobsApi.getJob(accepted.operation_id)).error?.message).toBe('Insufficient capacity');
  expect(calls.filter(c => c.path.endsWith('/load'))).toHaveLength(1);
});

it('preserves a configured context default and uses INT8 when no precision is selected', async () => {
  const saved = { ...model, settings: { contextSize: 4096, kvQuantizationBits: 4 } };
  const base = handler;
  handler = (path, method, body) => {
    if (path === '/api/models') return { models: [saved] };
    if (path.endsWith('/load-plan')) return { contextSize: 65536, precision: 8, usable: true, cacheMode: 'affine8' };
    if (path.endsWith('/load')) return { ...saved, state: 'loaded' };
    return base(path, method, body);
  };
  await modelsApi.modelLoadPlan('model-a', { reserve: 10, preallocate: true, streamed_jev: true });
  const accepted = await modelsApi.loadModel('Sample', null, 'auto', { jev_weights: 'stream',
    context_management: { precision: null, reserve_percent: 10, vram_preallocated: true } });
  await vi.waitFor(async () => { expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded'); });
  const writes = calls.filter(c => c.path.endsWith('/load') || c.path.endsWith('/load-plan'));
  expect(writes).toHaveLength(2);
  for (const { body } of writes) {
    expect(body).toMatchObject({ automaticContext: true, qsaMode: 'affine8', streamLayerWeights: true });
    if (body.contextSize !== undefined) expect(body.contextSize).toBe(4096);
    expect(body).not.toHaveProperty('kvQuantizationBits');
  }
});

it('keeps ordinary KV quantization on the ordinary native option', async () => {
  vi.spyOn(modelObjects, 'analysis').mockResolvedValue({ ...inspection, qsa_cache_layout: undefined } as any);
  vi.spyOn(modelObjects, 'loadPlan').mockResolvedValue({ precision: 8, cacheMode: 'legacy', usable: true } as any);
  await modelsApi.modelLoadPlan('model-a', { precision: 8, preallocate: false, reserve: 10, streamed_jev: false });
  expect(modelObjects.loadPlan).toHaveBeenCalledWith('model-a', expect.objectContaining({ kvQuantizationBits: 8 }));
  expect(vi.mocked(modelObjects.loadPlan).mock.calls[0][1]).not.toHaveProperty('qsaMode');
});

it.each([[true, 262144], [false, 32768]])('uses the displayed default context for sparse=%s', async (sparse, contextSize) => {
  const base = handler;
  handler = (path, method, body) => {
    if (path === '/api/models/model-a/analysis') return { ...inspection, sparse_attention: sparse,
      qsa_cache_layout: sparse ? { tokens_per_block: 4 } : undefined };
    if (path.endsWith('/load')) return { ...model, state: 'loaded' };
    return base(path, method, body);
  };
  const accepted = await modelsApi.loadModel('Sample');
  await vi.waitFor(async () => { expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded'); });
  expect(calls.find(c => c.path.endsWith('/load'))?.body).toMatchObject({ contextSize,
    ...(sparse ? { qsaMode: 'affine8', kvPlacement: 'auto_ssd' } : { kvQuantizationBits: 8 }) });
});

it('keeps every recommended repository and its mirrors selectable through the native adapter', async () => {
  vi.spyOn(hubApi, 'officialLocal').mockResolvedValue({ models: [] } as any);
  vi.spyOn(hubApi, 'get').mockResolvedValue({ files: [], tags: [] } as any);
  handler = () => ({ host: { totalBytes: 64 * 2 ** 30 }, devices: [], memoryArchitecture: 'discrete' });
  const catalog = await modelsApi.officialHubModels();
  const groups = groupRecommendations(recommendedCatalog(catalog.data));
  const flash = groups.find(g => g.name === 'Qwen3.8-Flash-Next')!;
  expect(flash.gguf.map(repositoryLabel)).toEqual(['GSQ-RCO', 'Gyro', 'Unsloth']);
  expect(flash.tq).toHaveLength(1);
  for (const repository of [...flash.gguf, ...flash.tq]) {
    expect(new Set(repository.sources.map(s => s.repo_id)).size).toBe(1);
    expect(repository.sources.map(s => s.provider)).toEqual(['huggingface', 'modelscope']);
  }
});

it('expands only the selected weight files and matching support files', async () => {
  const files = ['Q4/part-1.gguf', 'Q4/part-2.gguf', 'Q8/model.gguf', 'config.json', 'tokenizer.model'];
  handler = path => path.startsWith('/api/hub/')
    ? { files: files.map(path => ({ path })) }
    : { id: 'download', source: { provider: 'modelscope', repository: 'example/model' }, files: [], status: 'queued' };
  await jobsApi.createJob('download.modelscope', { repo_id: 'example/model', destination: 'model', include: ['Q4/*.gguf', '*.json', '*.model'] });
  expect(calls.find(c => c.path === '/api/downloads')?.body.files).toEqual(['Q4/part-1.gguf', 'Q4/part-2.gguf', 'config.json', 'tokenizer.model']);
  expect(selectDownloadFiles(['model[1].gguf', 'model1.gguf'], ['model[1].gguf'])).toEqual(['model[1].gguf']);
});

it('uses real native cache actions with the selected model', async () => {
  const base = handler;
  handler = (path, method, body) => {
    if (path === '/api/models/model-a/cache') return { released_bytes: 12 };
    if (path === '/api/models/model-a/status') return { ...model, state: 'loaded', runtime: { backend: 'cuda' } };
    if (path === '/api/models/model-a/capabilities') return { backend: 'cuda' };
    if (path === '/api/hardware') return { host: {}, devices: [], memoryArchitecture: 'discrete' };
    return base(path, method, body);
  };
  expect(await runtimeApi.trimRuntimeCache(64, 'model-a')).toMatchObject({ released_bytes: 12, target_bytes: 64 });
  expect(calls.find(c => c.method === 'POST')?.body).toEqual({ action: 'trim', parameters: { target_bytes: 64 } });
});

it('does not count packed expert tensors and their virtual members twice', () => {
  const tensor = { shape: [4, 8], nbytes: 16, category: 'routed_experts', layer: 0, projection: 'down' };
  const result = analysisView(model, { ...inspection, tensors: { 'model.block.0.mlp.experts.down.weight': tensor, 'model.block.0.mlp.experts.0.down.weight': tensor } });
  expect(result.stored_bytes).toBe(16);
  expect(result.tensors).toHaveLength(1);
});

it('keeps malformed optional model data out of analysis views', () => {
  const result = analysisView(model, { config: {
    hidden_size: 'unknown', num_attention_heads: 16, max_position_embeddings: {}, ple_layer_ids: [1, '2', 3],
  } });
  expect(result.hidden_size).toBeNull();
  expect(result.attention_heads).toBe(16);
  expect(result.advanced?.max_context).toBeUndefined();
  expect(result.advanced?.ple_layer_ids).toEqual([1, 3]);
});

it('keeps draft checkpoints and companion tables out of standalone model loading', () => {
  const draft = artifactView({ ...model, name: 'Sample-DFlash2' });
  expect(draft).toMatchObject({ asset_kind: 'dflash2', dflash2_target: 'Sample', loadable: false });
  expect(artifactView({ ...model, name: 'engram-table' })).toMatchObject({ asset_kind: 'engram', loadable: false });
});

it('preserves session model selection and multimodal references in the native schema', async () => {
  handler = (_path, _method, body) => ({ id: 'session', title: 'Chat', revision: 0, metadata: body.metadata, createdAt: '', updatedAt: '' });
  const session = await sessionsApi.createSession('Sample', 'text', 'Chat');
  expect(session.model).toBe('Sample');
  expect(calls[0].body).toEqual({ title: 'Chat', metadata: { model: 'Sample', mode: 'text' } });
});

it('converts saved sampling presets both ways without losing MTP or zero temperature', async () => {
  handler = (_path, _method, body) => ({ id: 'preset', ...body, createdAt: '', updatedAt: '' });
  const preset = await presetsApi.createGenerationPreset({ name: 'Test', model: 'Sample', mode: 'text', metadata: {}, context_size: null,
    settings: { sampling: { max_tokens: 256, temperature: 0, top_p: 1, top_k: 0, presence_penalty: 0, frequency_penalty: 0,
      repetition_penalty: 1, enable_thinking: true, enable_vision: false, enable_mtp: true }, system_prompt: null, include_reasoning_history: false } } as any);
  expect(calls[0].body.options).toMatchObject({ enableMtp: true, temperature: 0, maxTokens: 256 });
  expect(calls[0].body.options).not.toHaveProperty('max_tokens');
  expect(preset.settings.sampling).toMatchObject({ enable_mtp: true, temperature: 0, max_tokens: 256 });
});
