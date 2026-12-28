import type { PageProps } from './client';
import type { PrefixCacheInventory, PrefixCacheText } from '@contracts/api/runtime-settings';
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  defaultCacheFilters,
  PrefixCacheInventoryView,
} from '@ui/features/runtime/PrefixCacheInventoryView';
import { readPrefixPages } from '@ui/services/readPrefixPages';
import { prefixInventory } from '@contracts/format/cache';
import { ConfirmationDialog } from './ConfirmationDialog';

export function CacheBrowser({ api, models, write, tr, refreshKey }: PageProps) {
  const localModels = useMemo(() => models.filter((item) => item.source === 'local'), [models]);
  const identity = JSON.stringify(localModels.map((item) => `${item.id}:${item.state}`).sort());
  const owners = useRef(new Map<string, string>());
  const [filters, setFilters] = useState(defaultCacheFilters);
  const [selected, setSelected] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const textRequest = useRef<AbortController | null>(null);
  const [snapshot, setSnapshot] = useState<{
    inventory: PrefixCacheInventory | null;
    detail: PrefixCacheInventory | null;
    error: string;
    reading: boolean;
  }>({ inventory: null, detail: null, error: '', reading: false });
  const { inventory, detail, error, reading } = snapshot;
  const [text, setText] = useState<PrefixCacheText | null>(null);
  const [textBlock, setTextBlock] = useState<string | null>(null);
  const [confirmation, setConfirmation] = useState<
    { kind: 'text'; block: string; offset: number } | { kind: 'clear'; namespace?: string } | null
  >(null);
  const [revision, setRevision] = useState(0);
  const key = JSON.stringify(filters);
  const latest = useRef({ localModels, filters });
  useLayoutEffect(() => {
    latest.current = { localModels, filters };
  }, [localModels, filters]);
  useEffect(() => {
    const controller = new AbortController();
    const { localModels, filters } = latest.current;
    async function list(namespace: string | undefined, filter: typeof defaultCacheFilters) {
      const pages = await readPrefixPages(
        localModels,
        namespace,
        filter,
        api.cacheEntries,
        controller.signal,
      );
      if (!namespace && !controller.signal.aborted) {
        owners.current.clear();
        for (const { model, entries } of pages) {
          for (const entry of entries) owners.current.set(entry.namespace, model.id);
        }
      }
      const policy = await api.read('policy', {}, controller.signal);
      return prefixInventory(
        pages,
        policy.effectiveCacheDirectory ?? '',
        namespace ? offset : 0,
        filter,
      );
    }
    setSnapshot((previous) => ({ ...previous, reading: true, error: '' }));
    Promise.all([list(undefined, defaultCacheFilters), selected ? list(selected, filters) : null])
      .then(([inventory, detail]) => {
        if (!controller.signal.aborted)
          setSnapshot({ inventory, detail, reading: false, error: '' });
      })
      .catch((error) => {
        if (!controller.signal.aborted)
          setSnapshot((previous) => ({
            ...previous,
            reading: false,
            error: error instanceof Error ? error.message : String(error),
          }));
      });
    return () => {
      controller.abort();
      textRequest.current?.abort();
    };
  }, [api, identity, selected, offset, key, refreshKey, revision]);
  async function confirm() {
    const target = confirmation;
    if (!target) return;
    setConfirmation(null);
    if (target.kind === 'clear') {
      const selectedModels = localModels.filter(
        (item) => !target.namespace || owners.current.get(target.namespace) === item.id,
      );
      if (
        await write.run(async () => {
          for (const item of selectedModels) await api.purgeCache(item.id, target.namespace);
          return { cleared: true };
        })
      )
        setRevision((v) => v + 1);
      return;
    }
    setSnapshot((previous) => ({ ...previous, reading: true, error: '' }));
    textRequest.current?.abort();
    const controller = new AbortController();
    textRequest.current = controller;
    try {
      const owner = selected && owners.current.get(selected);
      if (!owner || !selected) throw new Error('Cached prefix not found');
      const result = await api.cacheText(
        owner,
        selected,
        target.block,
        target.offset,
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setText({
        available: true,
        text: result.text,
        total_tokens: result.tokens,
        offset: target.offset,
        next_offset:
          target.offset + result.text.length < result.characters
            ? target.offset + result.text.length
            : null,
      });
      setTextBlock(target.block);
    } catch (error) {
      if (!controller.signal.aborted)
        setSnapshot((previous) => ({
          ...previous,
          error: error instanceof Error ? error.message : String(error),
        }));
    } finally {
      if (!controller.signal.aborted) setSnapshot((previous) => ({ ...previous, reading: false }));
    }
  }
  return (
    <>
      <PrefixCacheInventoryView
        inventory={inventory}
        detail={detail}
        selected={selected}
        text={text}
        textBlock={textBlock}
        error={error}
        busy={write.busy || write.unknown}
        reading={reading}
        filters={filters}
        refresh={() => {
          setRevision((v) => v + 1);
        }}
        inspect={(namespace, position = 0) => {
          setSelected(namespace);
          setOffset(position);
          setText(null);
        }}
        read={(block, position = 0) => {
          setConfirmation({ kind: 'text', block, offset: position });
        }}
        clear={(namespace) => {
          setConfirmation({ kind: 'clear', namespace });
        }}
        updateFilters={(value) => {
          setFilters(value);
          setOffset(0);
          setText(null);
        }}
        onClose={() => {
          setSelected(null);
          setText(null);
          setTextBlock(null);
        }}
      />
      <ConfirmationDialog
        open={!!confirmation}
        tr={tr}
        title={
          confirmation?.kind === 'clear'
            ? tr('清理 SSD 前缀缓存', 'Clear SSD prefix cache')
            : tr('查看缓存文本', 'View cached text')
        }
        confirmLabel={tr('确认', 'Confirm')}
        onCancel={() => {
          setConfirmation(null);
        }}
        onConfirm={confirm}
        disabled={write.busy || write.unknown}
        danger={confirmation?.kind === 'clear'}
      >
        <p>
          {confirmation?.kind === 'clear' && confirmation.namespace
            ? localModels.find(
                (item) => item.id === owners.current.get(confirmation.namespace ?? ''),
              )?.name
            : tr('全部本地模型', 'All local models')}
        </p>
        <p>
          {confirmation?.kind === 'clear'
            ? tr(
                '删除所选模型的缓存文件，保留模型文件。',
                'Delete cached prefixes and keep the model files.',
              )
            : tr(
                '缓存可能包含之前请求中的私人文本。',
                'The cache can contain private text from previous requests.',
              )}
        </p>
      </ConfirmationDialog>
    </>
  );
}
