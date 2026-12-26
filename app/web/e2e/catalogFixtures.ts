import type { Page } from '@playwright/test';
import { analysisArtifacts, analysisFixture } from '../../shared/tests/fixtures/checkpointAnalysis';
import { localModel } from './mockServer';
import type { DownloadSnapshot } from '../../shared/inference/models/downloads/types';

export function analysisModels() {
  return analysisArtifacts.map((a) => ({
    ...localModel(a.name, a.id, a.total_bytes, a.architecture),
    ...(!a.complete && { inspectionError: 'Model shards are incomplete' }),
  }));
}

export function nativeAnalysis(a = analysisFixture()) {
  const v = a.advanced!;
  return {
    architecture: a.architecture,
    graph: a.graph,
    sparse_attention: !!a.expert_count,
    config: {
      model_type: a.architecture,
      max_position_embeddings: v.max_context,
      num_hidden_layers: a.layer_count,
      num_attention_heads: a.attention_heads,
      num_key_value_heads: a.kv_heads,
      head_dim: a.head_dim,
      hidden_size: a.hidden_size,
      num_experts: a.expert_count,
      num_experts_per_tok: a.experts_per_token,
      hc_count: v.hc_count,
      hc_lowrank: v.hc_lowrank,
      moe_intermediate_size: v.expert_hidden_size,
      intermediate_size: v.ffn_hidden_size,
      hidden_act: v.ffn_activation,
      vocab_size: v.vocab_size,
      rope_theta: v.rope_theta,
      linear_num_key_heads: 16,
      linear_num_value_heads: 48,
      linear_conv_kernel_dim: 4,
      linear_key_head_dim: 128,
      linear_value_head_dim: 128,
      indexer_n_heads: 4,
      indexer_kv_heads: 1,
      indexer_head_dim: 128,
      indexer_compress_ratio: 4,
      indexer_budget: 2048,
      ple_conv_kernel_size: 4,
      ngram_size: 3,
      ple_layer_ids: v.ple_layer_ids,
    },
    tensors: Object.fromEntries(
      a.tensors.map((t) => [t.name, { ...t, nbytes: t.stored_bytes, dtype: t.format }]),
    ),
    experts: a.experts.map((e) => ({ ...e, bitsPerWeight: e.bpw, storedBytes: e.stored_bytes })),
  };
}

export function download(id = 'transfer'): DownloadSnapshot {
  const time = '2026-10-15T00:00:00Z';
  return {
    id,
    status: 'downloading',
    directory: '/downloads',
    createdAt: time,
    updatedAt: time,
    source: { provider: 'modelscope', repository: 'Tylogi/test-MFQ', revision: 'main' },
    totalBytes: 8192,
    bytesDownloaded: 1024,
    bytesPerSecond: 1024,
    error: null,
    files: [{ path: 'weight.gguf', size: 8192, downloaded: 1024, complete: false }],
  };
}

export async function mockTransfer(page: Page, job: DownloadSnapshot) {
  await page.route('**/api/downloads', (route) =>
    route.request().method() === 'GET'
      ? route.fulfill({ json: { downloads: [job] } })
      : route.fallback(),
  );
  await page.route('**/api/downloads/' + job.id, (route) => route.fulfill({ json: job }));
  await page.route('**/api/downloads/' + job.id + '/events*', (route) =>
    route.fulfill({ status: 503, json: {} }),
  );
}

export async function mockRepository(page: Page, names: string[]) {
  await page.route(/\/api\/hub\/(huggingface|modelscope)\/[^/?]+(?:\?.*)?$/, (route) => {
    const [, , , provider, encoded] = new URL(route.request().url()).pathname.split('/');
    if (!encoded) throw new Error('Missing repository in mock request');
    const repository = decodeURIComponent(encoded);
    return route.fulfill({
      json: {
        provider,
        repository,
        revision: 'main',
        tags: ['gguf'],
        downloads: 1,
        likes: 1,
        description: 'Repository fixture',
        files: names.map((path) => ({
          path,
          size: 2 ** 30,
          url: 'https://example.invalid/' + path,
        })),
      },
    });
  });
}
