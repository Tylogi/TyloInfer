import { useEffectEvent, useEffect, useRef, useState } from 'react';
import type {
  PrefixCacheInventory,
  PrefixCacheText,
  PrefixCacheFilters,
} from '@contracts/api/runtime-settings';
import type { SharedRuntimeApi } from '@contracts/services';
import { errorMessage } from '@contracts/format/numbers';
import { ConfirmationDialog } from '../../primitives/ConfirmationDialog';
import type { Translate } from '../../primitives/presentation';
import {
  PrefixCacheInventoryView,
  defaultCacheFilters as defaultFilters,
} from './PrefixCacheInventoryView';

interface PanelProps {
  tr: Translate;
  api: Pick<SharedRuntimeApi<AbortSignal>, 'prefixCacheEntries' | 'prefixCacheText'>;
  onClear: (inventory: PrefixCacheInventory, namespace?: string) => Promise<boolean>;
  onError?: (message: string) => void;
  blocked?: boolean;
  confirmInPanel?: boolean;
  autoRefresh?: boolean;
}
export function PrefixCacheInventoryPanel({
  tr,
  api,
  onClear,
  onError,
  blocked = false,
  confirmInPanel,
  autoRefresh,
}: PanelProps) {
  const [confirmation, setConfirmation] = useState<
    { kind: 'text'; block: string; offset: number } | { kind: 'clear'; namespace?: string } | null
  >(null);
  const [inventory, setInventory] = useState<PrefixCacheInventory | null>(null);
  const [detail, setDetail] = useState<PrefixCacheInventory | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [text, setText] = useState<PrefixCacheText | null>(null);
  const [textBlock, setTextBlock] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [reading, setReading] = useState(false);
  const [filters, setFilters] = useState<PrefixCacheFilters>(defaultFilters);
  const searchTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const detailRequest = useRef<AbortController | null>(null);
  const clearing = useRef(false);
  const listRequest = useRef<AbortController | null>(null);
  async function refresh() {
    listRequest.current?.abort();
    const controller = new AbortController();
    listRequest.current = controller;
    const { signal } = controller;

    try {
      const value = await api.prefixCacheEntries(undefined, 0, signal);
      if (signal.aborted) return;
      setInventory(value);
      setError('');
    } catch (cause) {
      if (!signal.aborted) setError(errorMessage(cause, tr));
    }
  }
  const pollInventory = useEffectEvent(refresh);
  useEffect(() => {
    let pending = false;
    async function update() {
      if (pending || (autoRefresh && document.hidden)) return;
      pending = true;
      try {
        await pollInventory();
      } finally {
        pending = false;
      }
    }
    const poll = () => void update();
    poll();
    const timer = autoRefresh ? window.setInterval(poll, 5000) : undefined;
    if (autoRefresh) document.addEventListener('visibilitychange', poll);
    return () => {
      listRequest.current?.abort();
      detailRequest.current?.abort();
      clearTimeout(searchTimer.current);
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', poll);
    };
  }, [autoRefresh]);
  async function inspect(
    namespace: string,
    offset = 0,
    nextFilters = namespace === selected ? filters : defaultFilters,
  ) {
    clearTimeout(searchTimer.current);
    detailRequest.current?.abort();
    const controller = new AbortController();
    detailRequest.current = controller;
    setSelected(namespace);
    setFilters(nextFilters);
    setDetail(null);
    setText(null);
    setTextBlock(null);
    setReading(true);
    try {
      const value = await api.prefixCacheEntries(namespace, offset, controller.signal, nextFilters);
      if (!controller.signal.aborted) setDetail(value);
    } catch (cause) {
      if (!controller.signal.aborted) (onError ?? setError)(errorMessage(cause, tr));
    } finally {
      if (!controller.signal.aborted) setReading(false);
    }
  }
  function updateFilters(next: PrefixCacheFilters) {
    setFilters(next);
    clearTimeout(searchTimer.current);
    detailRequest.current?.abort();
    setDetail(null);
    setText(null);
    setTextBlock(null);
    if (selected) {
      setReading(true);
      searchTimer.current = setTimeout(() => void inspect(selected, 0, next), 250);
    }
  }
  async function read(block: string, offset = 0) {
    if (!selected) return;
    detailRequest.current?.abort();
    const controller = new AbortController();
    detailRequest.current = controller;
    setTextBlock(block);
    setText(null);
    setReading(true);
    try {
      const value = await api.prefixCacheText(selected, block, offset, controller.signal);
      if (!controller.signal.aborted) setText(value);
    } catch (cause) {
      if (!controller.signal.aborted) (onError ?? setError)(errorMessage(cause, tr));
    } finally {
      if (!controller.signal.aborted) setReading(false);
    }
  }

  function closeDetail() {
    clearTimeout(searchTimer.current);
    detailRequest.current?.abort();
    setSelected(null);
    setDetail(null);
    setText(null);
    setTextBlock(null);
    setReading(false);
    setConfirmation(null);
  }
  async function clear(namespace?: string) {
    if (!inventory?.can_clear || clearing.current || blocked) return;
    clearing.current = true;
    setBusy(true);
    try {
      if (await onClear(inventory, namespace)) {
        closeDetail();
        if (autoRefresh) await refresh();
      }
    } catch (cause) {
      (onError ?? setError)(errorMessage(cause, tr));
    } finally {
      clearing.current = false;
      setBusy(false);
    }
  }
  async function confirm() {
    if (!confirmation) return;
    setConfirmation(null);
    if (confirmation.kind === 'text') await read(confirmation.block, confirmation.offset);
    else await clear(confirmation.namespace);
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
        busy={busy || blocked}
        reading={reading}
        filters={filters}
        refresh={() => void refresh()}
        inspect={(namespace, offset) => void inspect(namespace, offset)}
        read={(block, offset = 0) =>
          confirmInPanel
            ? setConfirmation({ kind: 'text', block, offset })
            : void read(block, offset)
        }
        clear={(namespace) =>
          confirmInPanel ? setConfirmation({ kind: 'clear', namespace }) : void clear(namespace)
        }
        updateFilters={updateFilters}
        onClose={closeDetail}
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
        disabled={busy || blocked || (confirmation?.kind === 'clear' && !inventory?.can_clear)}
        danger={confirmation?.kind === 'clear'}
      >
        <p>
          {confirmation?.kind === 'clear' && confirmation.namespace
            ? inventory?.data.find((item) => item.id === confirmation.namespace)?.model_name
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
