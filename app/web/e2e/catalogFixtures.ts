import type { ModelDescription } from '@contracts/api/native';
import type { Page } from '@playwright/test';
import { localModel } from './mockServer';
import type { DownloadSnapshot } from '@contracts/api/downloads';

export function analysisModels(): [ModelDescription, ModelDescription, ModelDescription] {
  return [
    localModel('Qwen3.8-Flash-Next-EWQ-MFQ-S4-L', 'a'.repeat(32), 110e9, 'qwen4_exp', true),
    localModel('Dense checkpoint', 'b'.repeat(32), 18e9),
    {
      ...localModel('Incomplete checkpoint', 'c'.repeat(32), 90e9, 'unknown'),
      inspectionError: 'Model shards are incomplete',
    },
  ];
}

export function nativeAnalysis(dense = false) {
  const architecture = dense ? 'qwen3_5' : 'qwen4_exp';
  const tensors: Record<string, unknown> = {};
  const experts = [];
  const projections = ['gate', 'up', 'down'];
  for (let layer = 0; layer < 12; layer++) {
    const qsa = layer % 4 === 3;
    tensors[`model.block.${layer}.${qsa ? 'attention.query' : 'linear_attention.qkv'}.weight`] = {
      layer,
      shape: [128, 256],
      category: qsa ? 'attention' : 'gdn',
      projection: qsa ? 'query' : 'qkv',
      nbytes: (qsa ? 6.4 : 5.2) * 4096,
      dtype: 'NINTv2',
    };
    if (dense) {
      for (const projection of projections)
        tensors[`model.block.${layer}.mlp.${projection}.weight`] = {
          layer,
          projection,
          shape: [4, 8],
          category: 'ffn',
          nbytes: 16,
          dtype: 'NINTv2',
        };
    } else {
      for (let expert = 0; expert < 32; expert++)
        for (const [index, projection] of projections.entries()) {
          const bitsPerWeight = 2 + ((layer + expert + index) % 6);
          experts.push({
            layer,
            expert,
            projection,
            parameters: 1000,
            storedBytes: bitsPerWeight * 125,
            bitsPerWeight,
            format: bitsPerWeight < 3 ? 'NVQ3J-L' : 'NINTv2',
            granularity: 'row',
          });
        }
    }
  }
  if (!dense) {
    for (const projection of projections)
      tensors[`model.block.0.mlp.shared_expert.${projection}.weight`] = {
        layer: 0,
        projection,
        shape: [4, 8],
        category: 'shared_expert',
        nbytes: 24,
        dtype: 'NINTv2',
      };
    for (const category of ['router', 'shared_expert'])
      tensors[`model.block.0.${category}.router.weight`] = {
        layer: 0,
        category,
        projection: 'router',
        shape: [1, 8],
        nbytes: category === 'router' ? 8 : 16,
        dtype: category === 'router' ? 'NINTv2' : 'BF16',
      };
    tensors['model.block.0.linear_attention.conv.weight'] = {
      layer: 0,
      category: 'gdn',
      projection: 'conv',
      shape: [8, 4],
      nbytes: 128,
      dtype: 'F32',
    };
  }
  return {
    architecture,
    tensors,
    experts,
    graph: {
      hc_count: dense ? null : 4,
      has_ple: !dense,
      has_shared_expert: !dense,
      optional_components: { predictor: !dense },
    },
    sparse_attention: !dense,
    config: {
      model_type: architecture,
      max_position_embeddings: 262144,
      num_hidden_layers: 12,
      num_attention_heads: 24,
      num_key_value_heads: 2,
      head_dim: 256,
      hidden_size: 2560,
      num_experts: dense ? 0 : 32,
      num_experts_per_tok: dense ? null : 4,
      hc_count: dense ? null : 4,
      hc_lowrank: dense ? null : 320,
      moe_intermediate_size: dense ? null : 640,
      intermediate_size: dense ? 17408 : null,
      hidden_act: 'silu',
      vocab_size: 248320,
      rope_theta: 10000000,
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
      ple_layer_ids: dense ? [] : [1],
    },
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
