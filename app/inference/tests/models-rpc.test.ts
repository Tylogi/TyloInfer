import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { ModelInspection } from '../../contracts/generated/plan.ts';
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
  });
  const models = new Models(database, {
    roots: [],
    rpc: modelReads({
      getHardware: () => Promise.reject(new Error('unused')),
      decodeTokens: () => Promise.resolve('unused'),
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
    assert.equal(inspection.structured_decisions, true);
    assert.equal(inspection.decision_vocabulary_readout, true);
    assert.deepEqual(inspection.metadata, { asset_kind: 'weights' });
  } finally {
    await models.close();
    database.close();
  }
});
