import type { CacheInventory, CacheQuery, ModelDescription } from '../api/native.ts';
import type { PrefixCacheFilters } from '../api/runtime-settings.ts';
import type { PrefixPage } from '../format/cache.ts';

export async function readPrefixPages<
  Signal extends {
    reason: unknown;
    throwIfAborted(): void;
    addEventListener(event: 'abort', handler: () => void, options: { once: boolean }): void;
    removeEventListener(event: 'abort', handler: () => void): void;
  },
>(
  group: { signal: Signal; abort(reason?: unknown): void },
  models: ModelDescription[],
  namespace: string | undefined,
  filters: PrefixCacheFilters | undefined,
  read: (id: string, query: CacheQuery, signal: Signal) => Promise<CacheInventory>,
  signal?: Signal,
): Promise<PrefixPage[]> {
  const pages: PrefixPage[] = [];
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
