import type { PageProps } from './client';
import type { PrefixCacheInventory } from '@contracts/api/runtime-settings';
import type { SharedRuntimeApi } from '@contracts/services';
import { useRef } from 'react';
import { PrefixCacheInventoryPanel } from '@ui/features/runtime/PrefixCacheInventoryPanel';
import { readPrefixPages } from '@contracts/services/readPrefixPages';
import { prefixInventory, prefixText, updatePrefixOwners } from '@contracts/format/cache';

export function CacheBrowser({ api, models, write, tr, refreshKey }: PageProps) {
  const localModels = models.filter((item) => item.source === 'local');
  const identity = JSON.stringify(localModels.map((item) => [item.id, item.state]).sort());
  const owners = useRef(new Map<string, string>());
  const reads: Pick<SharedRuntimeApi<AbortSignal>, 'prefixCacheEntries' | 'prefixCacheText'> = {
    async prefixCacheEntries(namespace, offset, signal, filters) {
      const pages = await readPrefixPages(
        new AbortController(),
        localModels,
        namespace,
        filters,
        api.cacheEntries,
        signal,
      );
      const policy = await api.read('policy', {}, signal);
      signal?.throwIfAborted();
      updatePrefixOwners(owners.current, pages, namespace);
      return prefixInventory(pages, policy.effectiveCacheDirectory ?? '', offset, filters);
    },
    async prefixCacheText(namespace, block, offset = 0, signal) {
      const owner = owners.current.get(namespace);
      if (!owner) return { available: false, reason: 'Cached prefix not found.' };
      const result = await api.cacheText(owner, namespace, block, offset, signal);
      return prefixText(result, offset);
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
