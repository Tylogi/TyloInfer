import type {
  CacheEntry,
  CacheInventory,
  CacheQuery,
  ModelDescription,
} from '../inference/models/types';
import type { PrefixCacheGroup, PrefixCacheInventory, PrefixCacheFilters } from '../types/runtime';

type PrefixPage = { model: ModelDescription; page: CacheInventory; entries: CacheEntry[] };

export async function readPrefixPages(
  models: ModelDescription[],
  namespace: string | undefined,
  filters: PrefixCacheFilters | undefined,
  read: (id: string, query: CacheQuery, signal: AbortSignal) => Promise<CacheInventory>,
  signal?: AbortSignal,
): Promise<PrefixPage[]> {
  const pages: PrefixPage[] = [];
  const group = new AbortController();
  const stop = () => group.abort(signal?.reason);
  signal?.throwIfAborted();
  signal?.addEventListener('abort', stop, { once: true });
  const query: CacheQuery = {
    namespace,
    limit: 500,
    query: filters?.query,
    searchIn: filters?.search_in,
    text: filters?.text_filter,
    chain: filters?.chain_filter,
    sort: filters?.sort,
  };
  let cursor = 0;
  async function scan() {
    while (cursor < models.length) {
      group.signal.throwIfAborted();
      const index = cursor++;
      const model = models[index]!;
      const page = await read(model.id, query, group.signal);
      const entries = [...page.entries];
      while (entries.length < page.matched) {
        group.signal.throwIfAborted();
        const next = await read(model.id, { ...query, offset: entries.length }, group.signal);
        if (!next.entries.length) break;
        entries.push(...next.entries);
      }
      pages[index] = { model, page, entries };
    }
  }
  try {
    // Each model may scan the same cache directory and invoke its tokenizer.
    await Promise.all(Array.from({ length: Math.min(models.length, 4) }, scan));
    group.signal.throwIfAborted();
    return pages;
  } catch (error) {
    group.abort();
    throw error;
  } finally {
    signal?.removeEventListener('abort', stop);
  }
}

export function prefixInventory(
  pages: PrefixPage[],
  directory = '',
  offset = 0,
  filters?: PrefixCacheFilters,
): PrefixCacheInventory {
  const groups = new Map<string, PrefixCacheGroup>();
  for (const { model, entries } of pages)
    for (const e of entries) {
      const g = groups.get(e.namespace) ?? {
        id: e.namespace,
        model_name: model.name,
        architecture: null,
        codec: null,
        context_size: null,
        bytes: 0,
        blocks: 0,
        prefixes: 0,
        block_tokens: e.tokens,
        max_prefix_tokens: 0,
        incomplete_prefixes: 0,
        text_blocks: 0,
        last_used_at: '',
      };
      g.bytes += e.bytes;
      g.blocks++;
      g.prefixes += Number(e.completeChain);
      g.text_blocks += Number(e.textAvailable);
      g.incomplete_prefixes += Number(!e.completeChain);
      g.max_prefix_tokens = Math.max(g.max_prefix_tokens, e.prefixTokens);
      if (e.lastUsedAt > g.last_used_at) g.last_used_at = e.lastUsedAt;
      groups.set(e.namespace, g);
    }
  const entries = pages
    .flatMap((p) => p.entries)
    .sort((a, b) =>
      filters?.sort === 'size'
        ? b.bytes - a.bytes
        : filters?.sort === 'length'
          ? b.prefixTokens - a.prefixTokens
          : filters?.sort === 'oldest'
            ? a.lastUsedAt.localeCompare(b.lastUsedAt)
            : b.lastUsedAt.localeCompare(a.lastUsedAt),
    );
  return {
    directory,
    total_bytes: pages.reduce((n, v) => n + v.page.bytes, 0),
    total_blocks: pages.reduce((n, v) => n + v.page.count, 0),
    can_clear: pages.every((p) => ['unloaded', 'failed'].includes(p.model.state)),
    data: [...groups.values()],
    blocks: entries.slice(offset, offset + 100).map((e) => ({
      id: e.id,
      parent: e.parent,
      tokens: e.tokens,
      prefix_tokens: e.prefixTokens,
      complete_chain: e.completeChain,
      text_available: e.textAvailable,
      bytes: e.bytes,
      last_used_at: e.lastUsedAt,
    })),
    offset,
    limit: 100,
    matched_blocks: entries.length,
    search_text_unavailable: pages.some((p) => p.page.textSearchUnavailable),
  };
}
