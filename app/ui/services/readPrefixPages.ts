import type { CacheInventory, CacheQuery, ModelDescription } from '@contracts/api/native';
import type { PrefixCacheFilters } from '@contracts/api/runtime-settings';
import type { PrefixPage } from '@contracts/format/cache';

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
