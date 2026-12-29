import type { CacheEntry, CacheInventory, ModelDescription } from '../api/native.ts';
import type {
  PrefixCacheGroup,
  PrefixCacheText,
  PrefixCacheInventory,
  PrefixCacheFilters,
} from '../api/runtime-settings.ts';

export type PrefixPage = { model: ModelDescription; page: CacheInventory; entries: CacheEntry[] };

export function updatePrefixOwners(
  owners: Map<string, string>,
  pages: PrefixPage[],
  namespace?: string,
) {
  if (namespace) owners.delete(namespace);
  else owners.clear();
  for (const { model, page } of pages) for (const ns of page.namespaces) owners.set(ns, model.id);
}

export function prefixText(
  result: { text: string; tokens: number; characters: number },
  offset: number,
): PrefixCacheText {
  const next = offset + result.text.length;
  return {
    available: true,
    text: result.text,
    total_tokens: result.tokens,
    offset,
    next_offset: next < result.characters ? next : null,
  };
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
