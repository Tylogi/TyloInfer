import { prefixInventory } from '@shared/views/cacheViews';
import type { PrefixCacheInventory, PrefixCacheFilters, PrefixCacheGroup, PrefixCacheText } from '@shared/types/runtime';
import { modelObjects, type CacheQuery } from './resources/modelObjects';
import { nativeModels } from './nativeState';
import { getApiBaseUrl, getApiToken } from './client';
import { serverPolicy } from './nativePolicy';

const owners = new Map<string, string>();
let scope = '';
function checkScope() {
  const current = `${getApiBaseUrl()}\0${getApiToken()}`;
  if (scope !== current) { owners.clear(); scope = current; }
}
export async function prefixCacheEntries(namespace?: string, offset = 0, signal?: AbortSignal, filters?: PrefixCacheFilters): Promise<PrefixCacheInventory> {
  checkScope();
  const models = (await nativeModels()).filter(m => m.source === 'local');
  const all = await Promise.all(models.map(async m => {
    const query: CacheQuery = { namespace, limit: 500, query: filters?.query, searchIn: filters?.search_in, text: filters?.text_filter, chain: filters?.chain_filter, sort: filters?.sort };
    const page = await modelObjects.cacheEntries(m.id, query);
    const entries = [...page.entries];
    while (entries.length < page.matched) { signal?.throwIfAborted(); const more = await modelObjects.cacheEntries(m.id, { ...query, offset: entries.length }); if (!more.entries.length) break; entries.push(...more.entries); }
    for (const ns of page.namespaces) owners.set(ns, m.id);
    return { model: m, page, entries };
  }));
  return prefixInventory(all, (await serverPolicy()).effectiveCacheDirectory ?? '', offset, filters);
}
export async function prefixCacheText(namespace: string, block: string, offset = 0): Promise<PrefixCacheText> {
  checkScope();
  if (!owners.has(namespace)) await prefixCacheEntries(namespace);
  const owner = owners.get(namespace);
  if (!owner) return { available: false, reason: 'Cached prefix not found.' };
  const result = await modelObjects.cacheText(owner, namespace, block, offset, 16384);
  return { available: true, text: result.text, total_tokens: result.tokens, offset, next_offset: offset + result.text.length < result.characters ? offset + result.text.length : null };
}
export async function purgePrefixCache(namespace?: string) {
  checkScope();
  if (namespace && !owners.has(namespace)) await prefixCacheEntries(namespace);
  const list = (await nativeModels()).filter(m => m.source === 'local' && (!namespace || owners.get(namespace) === m.id));
  let released_bytes = 0, removed_blocks = 0, failed_blocks = 0;
  for (const m of list) { const r = await modelObjects.purgeCache(m.id, namespace); released_bytes += r.releasedBytes; removed_blocks += r.removed; failed_blocks += r.failed; }
  return { released_bytes, removed_blocks, failed_blocks };
}
