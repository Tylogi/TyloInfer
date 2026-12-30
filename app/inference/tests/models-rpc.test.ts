import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { ModelInspection } from '../../contracts/generated/plan.ts';
import type { Hardware, ModelPlanInput } from '../../contracts/api/native.ts';
import { QsaMode } from '../rpc/generated/spec.ts';
import type { PlanModelRequest, PlanResult } from '../rpc/generated/plan.ts';
import { modelReads } from '../rpc/reads.ts';
import { Database } from '../db/database.ts';
import { Models, type ModelRecord } from '../models/models.ts';

void test('model inspection converts and drains paged gRPC metadata', async () => {
  const database = new Database(':memory:');
  const calls: { pageToken?: string }[] = [];
  const page = (token: string): ModelInspection => ({
    architecture: 'fixture',
    format: 'gguf',
    totalWeightBytes: 9n,
    numLayers: 2,
    hiddenSize: 16,
    vocabSize: 32,
    nativeContextLength: 4096,
    capabilities: {
      chat: true,
      tools: false,
      thinking: true,
      vision: false,
      video: false,
      audioIn: false,
      audioDuplex: false,
      decision: true,
      mtp: false,
      prefixCache: true,
    },
    graphJson: '{"kind":"fixture"}',
    tensors: [
      {
        name: token ? 'second' : 'first',
        dtype: 'Q4_K',
        shape: [2n, 2n],
        nbytes: 4n,
        expertBytes: [1.5],
        granularity: 'row',
      },
    ],
    nextPageToken: token ? '' : '1',
    metadata: { asset_kind: 'weights' },
    paths: ['/fixture.gguf'],
    warnings: ['fixture warning'],
    tensorCount: 2n,
    configJson: '{"model_type":"fixture"}',
    defaultContextSize: 4096,
    sparseAttention: false,
    decisionVocabularyReadout: true,
    visionResident: false,
    qsaCacheLayout: { tokens_per_block: 4n },
    cacheProfile: { maxContext: 4096, fixedBytes: 1n, fixedComponents: [], components: [] },
    yarn: { supported: true, native: 4096, maximum: 8192, factor: 2 },
  });
  const models = new Models(database, {
    roots: [],
    rpc: modelReads({
      getHardware: () => Promise.reject(new Error('unused')),
      decodeTokens: () => Promise.resolve('unused'),
      planModel: () => Promise.reject(new Error('unused')),
      inspectModel: (_path, options) => {
        calls.push({ pageToken: options?.pageToken });
        return Promise.resolve(page(options?.pageToken ?? ''));
      },
    }),
  });
  const record: ModelRecord = {
    id: 'fixture',
    name: 'fixture',
    path: '/fixture.gguf',
    source: 'local',
    format: 'gguf',
    bytes: 9,
  };
  try {
    const inspection = await models.inspect(record, false, {});
    assert.deepEqual(calls, [{ pageToken: undefined }, { pageToken: '1' }]);
    assert.ok(inspection.tensors && typeof inspection.tensors === 'object');
    assert.deepEqual(Object.keys(inspection.tensors), ['first', 'second']);
    assert.equal((inspection.config as { model_type: string }).model_type, 'fixture');
    assert.equal((inspection.graph as { kind: string }).kind, 'fixture');
    assert.deepEqual(inspection.qsa_cache_layout, { tokens_per_block: 4 });
    assert.equal((inspection.cache_profile as { fixed_bytes: number }).fixed_bytes, 1);
    assert.deepEqual(inspection.yarn, { supported: true, native: 4096, maximum: 8192, factor: 2 });
    assert.equal(inspection.structured_decisions, true);
    assert.equal(inspection.decision_vocabulary_readout, true);
    assert.deepEqual(inspection.metadata, { asset_kind: 'weights' });
  } finally {
    await models.close();
    database.close();
  }
});

void test('model reads maps a native plan request and response at the RPC seam', async () => {
  const hardware: Hardware = {
    backend: 'cuda',
    cpuName: null,
    cpuCores: 4,
    memoryArchitecture: 'discrete',
    host: { totalBytes: 16_000, availableBytes: 12_000 },
    devices: [
      {
        id: '0',
        name: 'fixture',
        totalBytes: 8_000,
        availableBytes: 7_000,
        reservedBytes: 80,
        unified: false,
      },
    ],
  };
  const input: ModelPlanInput = {
    modelPath: '/fixture.gguf',
    companionPaths: ['/fixture.mmproj'],
    settings: { contextSize: 2048, maxContextSize: 8192, qsaMode: 'auto' },
    hardware,
    diskAvailableBytes: 10_000,
    reservations: {
      inflight: {
        requiredRamBytes: 32,
        ssdRequiredBytes: 8,
        perDevice: [
          {
            id: '0',
            totalRequiredBytes: 120,
            weightBytes: 120,
            kvBytes: 0,
            qsaBytes: 0,
            workspaceBytes: 0,
            overheadBytes: 0,
            availableBytes: 7000,
          },
        ],
      },
    },
  };
  let request: PlanModelRequest | undefined;
  const result: PlanResult = {
    feasible: true,
    blockingReasons: [],
    warnings: [],
    perDevice: [],
    requiredRamBytes: 12n,
    requiredSsdBytes: 13n,
    maxFeasibleContext: 8192,
    bytesPerKvToken: 2,
    contextSize: 2048,
    precision: 8,
    cacheMode: QsaMode.QSA_MODE_AUTOMATIC,
    weightsBytes: 100n,
    kvBytes: 200n,
    ramBudgetBytes: 300n,
    ssdAvailableBytes: 10_000n,
    residentBytes: 400n,
    availableBytes: 500n,
    components: [{ name: 'kv', bytes: 200n }],
    tier: {
      indexerBytes: 1n,
      rawBytes: 2n,
      gpuBudgetBytes: 3n,
      ramRequiredBytes: 4n,
      fraction: 1,
      ramWorkingSetBytes: 5n,
      ssdCapacityBytes: 6n,
    },
    relative: false,
  };
  const reads = modelReads({
    getHardware: () => Promise.reject(new Error('unused')),
    decodeTokens: () => Promise.resolve('unused'),
    inspectModel: () => Promise.reject(new Error('unused')),
    planModel: (value) => {
      request = value;
      return Promise.resolve(result);
    },
  });
  const plan = await reads.planModel(input);
  assert.equal(request?.loadSpec?.source?.modelPath, '/fixture.gguf');
  assert.deepEqual(request?.loadSpec?.source?.companionPaths, ['/fixture.mmproj']);
  assert.equal(request?.loadSpec?.context?.maxTokens, 2048);
  assert.equal(request?.loadSpec?.context?.maxContextSize, 8192);
  assert.equal(request?.loadSpec?.kv?.qsaMode, QsaMode.QSA_MODE_AUTOMATIC);
  assert.equal(request?.hardware?.devices[0]?.reservedByHostBytes, 200n);
  assert.equal(plan.ramWorkingSetBytes, 5);
  assert.equal(plan.tier?.ssdCapacityBytes, 6);
});
