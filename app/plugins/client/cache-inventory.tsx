import type { PageProps } from './client';
import type { PrefixCacheInventory } from '@contracts/api/runtime-settings';
import type { SharedRuntimeApi } from '@contracts/services';
import { useRef } from 'react';
import { PrefixCacheInventoryPanel } from '@ui/features/runtime/PrefixCacheInventoryPanel';
import { readPrefixPages } from '@ui/services/readPrefixPages';
import { prefixInventory } from '@contracts/format/cache';

export function CacheBrowser({ api, models, write, tr, refreshKey }: PageProps) {
  const localModels = models.filter((item) => item.source === 'local');
  const identity = JSON.stringify(localModels.map((item) => [item.id, item.state]).sort());
  const owners = useRef(new Map<string, string>());
  const reads: Pick<SharedRuntimeApi<AbortSignal>, 'prefixCacheEntries' | 'prefixCacheText'> = {
    async prefixCacheEntries(namespace, offset, signal, filters) {
      const pages = await readPrefixPages(
        localModels,
        namespace,
        filters,
        api.cacheEntries,
        signal,
      );
      const policy = await api.read('policy', {}, signal);
      signal?.throwIfAborted();
      if (!namespace) {
        owners.current.clear();
        for (const { model, entries } of pages)
          for (const entry of entries) owners.current.set(entry.namespace, model.id);
      }
      return prefixInventory(pages, policy.effectiveCacheDirectory ?? '', offset, filters);
    },
    async prefixCacheText(namespace, block, offset = 0, signal) {
      const owner = owners.current.get(namespace);
      if (!owner) throw new Error('Cached prefix not found');
      const result = await api.cacheText(owner, namespace, block, offset, signal);
      const next = offset + result.text.length;
      return {
        available: true,
        text: result.text,
        total_tokens: result.tokens,
        offset,
        next_offset: next < result.characters ? next : null,
      };
    },
  };
  async function clear(_inventory: PrefixCacheInventory, namespace?: string) {
    const selected = localModels.filter(
      (item) => !namespace || owners.current.get(namespace) === item.id,
    );
    if (!selected.length) throw new Error('Cached prefix not found');
    return Boolean(
      await write.run(async () => {
        for (const item of selected) await api.purgeCache(item.id, namespace);
        return true;
      }),
    );
  }
  return (
    <PrefixCacheInventoryPanel
      key={identity + refreshKey}
      tr={tr}
      api={reads}
      onClear={clear}
      blocked={write.busy || write.unknown}
      confirmInPanel
    />
  );
}
