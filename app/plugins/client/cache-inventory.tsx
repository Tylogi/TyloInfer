import type { PageProps } from './client';
import type { PrefixCacheInventory, PrefixCacheText } from '@shared/types/runtime';
import { useEffect, useRef, useState } from 'react';
import { defaultCacheFilters, PrefixCacheInventoryView } from '@shared/features/runtime/PrefixCacheInventoryView';
import { prefixInventory } from '@shared/views/cacheViews';
import { ConfirmationDialog } from './shared-primitives';

export function CacheBrowser({ api, models, write, tr, refreshKey }: PageProps) {
  const localModels = models.filter(item => item.source === 'local');
  const identity = localModels.map(item => `${item.id}:${item.state}`).join(',');
  const owners = useRef(new Map<string, string>());
  const [filters, setFilters] = useState(defaultCacheFilters);
  const [selected, setSelected] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const [inventory, setInventory] = useState<PrefixCacheInventory | null>(null);
  const [detail, setDetail] = useState<PrefixCacheInventory | null>(null);
  const [error, setError] = useState('');
  const [reading, setReading] = useState(false);
  const [text, setText] = useState<PrefixCacheText | null>(null);
  const [textBlock, setTextBlock] = useState<string | null>(null);
  const [confirmation, setConfirmation] = useState<
    { kind: 'text'; block: string; offset: number } | { kind: 'clear'; namespace?: string } | null
  >(null);
  const [revision, setRevision] = useState(0);
  const key = JSON.stringify(filters);
  useEffect(() => {
    const controller = new AbortController();
    async function list(namespace: string | undefined, filter: typeof defaultCacheFilters) {
      const query = { namespace, limit: 500, query: filter.query, searchIn: filter.search_in, text: filter.text_filter, chain: filter.chain_filter, sort: filter.sort };
      const pages = await Promise.all(localModels.map(async model => {
        const page = await api.cacheEntries(model.id, query, controller.signal), entries = [...page.entries];
        while (entries.length < page.matched) { controller.signal.throwIfAborted(); const next = await api.cacheEntries(model.id, { ...query, offset: entries.length }, controller.signal); if (!next.entries.length) break; entries.push(...next.entries); }
        if (!controller.signal.aborted) for (const entry of entries) owners.current.set(entry.namespace, model.id);
        return { model, page, entries };
      }));
      const policy = await api.read('policy', {}, controller.signal);
      return prefixInventory(pages, policy.effectiveCacheDirectory ?? '', namespace ? offset : 0, filter);
    }
    setReading(true);
    setError('');
    Promise.all([list(undefined, defaultCacheFilters), selected ? list(selected, filters) : null])
      .then(([inventory, detail]) => {
        if (controller.signal.aborted) return;
        setInventory(inventory);
        setDetail(detail);
      })
      .catch(error => {
        if (!controller.signal.aborted) setError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => { if (!controller.signal.aborted) setReading(false); });
    return () => { controller.abort(); };
  }, [api, identity, selected, offset, key, refreshKey, revision]);
  async function confirm() {
    const target = confirmation; if (!target) return;
    setConfirmation(null);
    if (target.kind === 'clear') {
      const selectedModels = localModels.filter(item => !target.namespace || owners.current.get(target.namespace) === item.id);
      if (await write.run(async () => { for (const item of selectedModels) await api.purgeCache(item.id, target.namespace); return { cleared: true }; })) setRevision(v => v + 1);
      return;
    }
    setReading(true);
    setError('');
    try { const owner = selected && owners.current.get(selected); if (!owner || !selected) throw new Error('Cached prefix not found'); const result = await api.cacheText(owner, selected, target.block, target.offset); setText({ available: true, text: result.text, total_tokens: result.tokens, offset: target.offset, next_offset: target.offset + result.text.length < result.characters ? target.offset + result.text.length : null }); setTextBlock(target.block); }
    catch (error) { setError(error instanceof Error ? error.message : String(error)); }
    finally { setReading(false); }
  }
  return <><PrefixCacheInventoryView inventory={inventory} detail={detail} selected={selected} text={text} textBlock={textBlock}
    error={error} busy={write.busy || write.unknown} reading={reading} filters={filters} refresh={() => { setRevision(v => v + 1); }}
    inspect={(namespace, position = 0) => { setSelected(namespace); setOffset(position); setText(null); }}
    read={(block, position = 0) => { setConfirmation({ kind: 'text', block, offset: position }); }}
    clear={namespace => { setConfirmation({ kind: 'clear', namespace }); }} updateFilters={value => { setFilters(value); setOffset(0); setText(null); }}
    onClose={() => { setSelected(null); setText(null); setTextBlock(null); }} />
    <ConfirmationDialog open={!!confirmation} tr={tr} title={confirmation?.kind === 'clear' ? tr('清理 SSD 前缀缓存', 'Clear SSD prefix cache') : tr('查看缓存文本', 'View cached text')}
      confirmLabel={tr('确认', 'Confirm')} onCancel={() => { setConfirmation(null); }} onConfirm={confirm} disabled={write.busy || write.unknown} danger={confirmation?.kind === 'clear'}>
      <p>{confirmation?.kind === 'clear' && confirmation.namespace ? localModels.find(item => item.id === owners.current.get(confirmation.namespace ?? ''))?.name : tr('全部本地模型', 'All local models')}</p><p>{confirmation?.kind === 'clear' ? tr('删除所选模型的缓存文件，保留模型文件。', 'Delete cached prefixes and keep the model files.') : tr('缓存可能包含之前请求中的私人文本。', 'The cache can contain private text from previous requests.')}</p>
    </ConfirmationDialog></>;
}
