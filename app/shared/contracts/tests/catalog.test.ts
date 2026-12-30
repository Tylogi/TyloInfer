import { downloadTarget, matchingDownloadFiles } from '../catalog/downloads.ts';
import { browseParams, browseResults, reuseInput, reuseView } from '../catalog/repository.ts';
import type { BrowseHubOptions } from '../services.ts';
import { expect, it } from 'vitest';
import type { Recommendation } from '../catalog/recommended.ts';
import { groupRecommendations, recommendedCatalog } from '../catalog/recommended.ts';

it('keeps known recommendations unchanged', () => {
  const groups = groupRecommendations(recommendedCatalog([]));
  const qwen = groups.find((group) => group.name === 'Qwen4-35B-A3B');
  expect(qwen).toMatchObject({
    manufacturer: 'qwen',
    parameters: 35,
    description: [
      '35B MoE 模型，每 token 激活约 3B 参数。',
      'A 35B MoE model with about 3B active parameters per token.',
    ],
  });
});

it('groups an unknown recommendation under the other manufacturer', () => {
  const unknown: Recommendation = {
    name: 'Unknown Model',
    repository: 'example/unknown',
    provider: 'huggingface',
    mirrored: false,
  };
  expect(groupRecommendations([unknown])).toEqual([
    {
      key: 'unknown-model',
      name: 'Unknown Model',
      gguf: [unknown],
      tq: [],
      manufacturer: 'other',
      parameters: 0,
      description: ['Unknown Model', 'Unknown Model'],
    },
  ]);
});

it('filters dual-format results by tag or repository suffix before reversing the page', () => {
  const options: BrowseHubOptions<unknown> = {
    formats: ['tq', 'gguf'],
    direction: 'asc',
    sort: 'relevance',
    cursor: 'next',
  };
  const base = {
    provider: 'huggingface' as const,
    description: '',
    downloads: 0,
    likes: 0,
    tags: [],
  };
  const models = [
    { ...base, repository: 'org/first', tags: ['gguf'] },
    { ...base, repository: 'org/second-TQ' },
    { ...base, repository: 'org/other' },
  ];
  expect(browseParams(options)).toEqual({ cursor: 'next' });
  expect(browseParams({ ...options, formats: ['mlx'], sort: 'likes' })).toEqual({
    cursor: 'next',
    format: 'mlx',
    sort: 'likes',
  });
  const result = browseResults({ models, next: 'last' }, options);
  expect(result.next_cursor).toBe('last');
  expect(result.data.map((m) => m.repo_id)).toEqual(['org/second-TQ', 'org/first']);
  expect(models[0]?.repository).toBe('org/first');
});

it('omits absent revisions and exposes byte counts only for reusable files', () => {
  expect(
    reuseInput({ provider: 'modelscope', repo_id: 'org/m', destination: 'local', revision: null }),
  ).toEqual({ provider: 'modelscope', repository: 'org/m', directory: 'local' });
  expect(
    reuseView([
      { path: 'a', bytes: 10, reusable: true },
      { path: 'b', bytes: 20, reusable: false },
    ]),
  ).toEqual({ reusable_files: { a: 10 } });
});

it('rejects unknown providers, malformed filters and empty selections before submitting downloads', () => {
  const payload = { repo_id: 'org/repo' };
  expect(() => downloadTarget('download.other', payload)).toThrow('Unknown download source');
  expect(() => downloadTarget('download.huggingface', { ...payload, include: [3] })).toThrow(
    'Invalid download file patterns',
  );
  expect(() => matchingDownloadFiles([{ path: 'test.gguf' }], ['*.tq'])).toThrow(
    'No matching files',
  );
});
