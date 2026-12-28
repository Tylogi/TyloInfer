import { readPrefixPages } from '@ui/services/readPrefixPages';
import { prefixInventory } from '@contracts/format/cache';
import type {
  PrefixCacheInventory,
  PrefixCacheFilters,
  PrefixCacheText,
} from '@contracts/api/runtime-settings';
import { modelObjects } from './resources/modelObjects';
import { nativeModels } from './nativeState';
import { apiConnectionRevision, assertApiConnection } from './client';
import { serverPolicy } from './nativePolicy';

const owners = new Map<string, string>();
let scope = -1;
function checkScope() {
  const current = apiConnectionRevision();
  if (scope !== current) {
    owners.clear();
    scope = current;
  }
  return current;
}

export async function prefixCacheEntries(
  namespace?: string,
  offset = 0,
  signal?: AbortSignal,
  filters?: PrefixCacheFilters,
): Promise<PrefixCacheInventory> {
  const revision = checkScope();
  signal?.throwIfAborted();
  const models = (await nativeModels()).filter((m) => m.source === 'local');
  assertApiConnection(revision, signal);
  const pages = await readPrefixPages(
    models,
    namespace,
    filters,
    (id, query, token) => {
      assertApiConnection(revision, token);
      return modelObjects.cacheEntries(id, query, token);
    },
    signal,
  );
  assertApiConnection(revision, signal);
  const policy = await serverPolicy();
  assertApiConnection(revision, signal);
  if (namespace) owners.delete(namespace);
  else owners.clear();
  for (const { model, page } of pages) for (const ns of page.namespaces) owners.set(ns, model.id);
  return prefixInventory(pages, policy.effectiveCacheDirectory ?? '', offset, filters);
}
export async function prefixCacheText(
  namespace: string,
  block: string,
  offset = 0,
  signal?: AbortSignal,
): Promise<PrefixCacheText> {
  const revision = checkScope();
  if (!owners.has(namespace)) await prefixCacheEntries(namespace, 0, signal);
  assertApiConnection(revision, signal);
  const owner = owners.get(namespace);
  if (!owner) return { available: false, reason: 'Cached prefix not found.' };
  const result = await modelObjects.cacheText(owner, namespace, block, offset, 16384, signal);
  assertApiConnection(revision, signal);
  return {
    available: true,
    text: result.text,
    total_tokens: result.tokens,
    offset,
    next_offset:
      offset + result.text.length < result.characters ? offset + result.text.length : null,
  };
}
export async function purgePrefixCache(namespace?: string) {
  const revision = checkScope();
  if (namespace && !owners.has(namespace)) await prefixCacheEntries(namespace);
  assertApiConnection(revision);
  const list = (await nativeModels()).filter(
    (m) => m.source === 'local' && (!namespace || owners.get(namespace) === m.id),
  );
  let released_bytes = 0,
    removed_blocks = 0,
    failed_blocks = 0;
  for (const m of list) {
    assertApiConnection(revision);
    const r = await modelObjects.purgeCache(m.id, namespace);
    released_bytes += r.releasedBytes;
    removed_blocks += r.removed;
    failed_blocks += r.failed;
  }
  return { released_bytes, removed_blocks, failed_blocks };
}
