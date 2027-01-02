// @vitest-environment node
import { afterEach, expect, it, vi } from 'vitest';
import type { HubModelInfo, OfficialModelSource } from '@contracts/api';
import { RepositoryMetadata } from '@contracts/services/repositoryMetadata';

const source = (name: string): OfficialModelSource => ({
  provider: 'huggingface',
  repo_id: `example/${name}`,
  available: true,
  url: '',
});
const info = (name: string) =>
  ({
    provider: 'huggingface',
    repo_id: `example/${name}`,
    revision: 'resolved',
    files: [],
    variants: [],
  }) as unknown as HubModelInfo;
type MetadataLoad = (
  provider: OfficialModelSource['provider'],
  repo: string,
  revision?: string,
  signal?: AbortSignal,
) => Promise<HubModelInfo>;
afterEach(() => vi.useRealTimers());

it('limits background reads, prioritizes selection, and shares pending requests', async () => {
  const finish = new Map<string, (info: HubModelInfo) => void>();
  const load = vi.fn<MetadataLoad>(
    (_provider, repo) => new Promise<HubModelInfo>((resolve) => finish.set(repo, resolve)),
  );
  const cache = new RepositoryMetadata(AbortController, load);
  cache.preload(['a', 'b', 'c'].map(source));
  expect(load).toHaveBeenCalledTimes(2);
  const selected = cache.read(source('c'));
  expect(load).toHaveBeenCalledTimes(3);
  expect(cache.read(source('c'))).toBe(selected);
  const a = cache.read(source('a'));
  for (const name of ['a', 'b', 'c']) finish.get(`example/${name}`)!(info(name));
  await Promise.all([selected, a]);
  expect(cache.peek(source('c'))).toEqual(info('c'));
  await cache.read(source('a'));
  expect(load).toHaveBeenCalledTimes(3);
});

it('cancels queued work and excludes aborted responses from the cache', async () => {
  const finish: ((info: HubModelInfo) => void)[] = [];
  const load = vi.fn<MetadataLoad>(
    (_provider, _repo, _revision, _signal) =>
      new Promise<HubModelInfo>((resolve) => finish.push(resolve)),
  );
  const cache = new RepositoryMetadata(AbortController, load);
  cache.preload(['a', 'b', 'c'].map(source));
  const selected = cache.read(source('a'));
  const cancelled = expect(selected).rejects.toMatchObject({ name: 'AbortError' });
  cache.cancelPending();
  await cancelled;
  expect(load.mock.calls.every((call) => call[3]?.aborted === true)).toBe(true);
  finish.forEach((resolve) => {
    resolve(info('a'));
  });
  await Promise.resolve();
  expect(cache.peek(source('a'))).toBeUndefined();
  expect(load).toHaveBeenCalledTimes(2);
  load.mockResolvedValue(info('a'));
  expect(await cache.read(source('a'))).toEqual(info('a'));
});

it('refreshes expired metadata and allows an explicit retry after background failure', async () => {
  vi.useFakeTimers();
  const load = vi.fn().mockResolvedValue(info('a'));
  const cache = new RepositoryMetadata(AbortController, load);
  await cache.read(source('a'));
  await cache.read(source('a'));
  expect(load).toHaveBeenCalledTimes(1);
  vi.advanceTimersByTime(5 * 60_000 + 1);
  load.mockRejectedValueOnce(new Error('Unavailable'));
  cache.preload([source('a')]);
  await Promise.resolve();
  cache.preload([source('a')]);
  expect(load).toHaveBeenCalledTimes(2);
  expect(await cache.read(source('a'))).toEqual(info('a'));
});
