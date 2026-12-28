import { useEffect, useState } from 'react';
import type { ModelStatus } from '@contracts/api/native';
import { formatBytes } from '@contracts/format/numbers';
import { useSharedDisplay } from '../../primitives/presentation';
import { ExpertHeatmap } from './ExpertHeatmap';
import { LiveThroughputPanel } from './LiveThroughputPanel';

type Read = (id: string, signal: AbortSignal) => Promise<ModelStatus>;

interface ModelActivityProps {
  id: string;
  read: Read;
  loading?: boolean;
}

export function ModelActivity({ id, read, loading = false }: ModelActivityProps) {
  const { tr } = useSharedDisplay();
  const [status, setStatus] = useState<ModelStatus>();
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const value = await read(id, controller.signal);
        if (!controller.signal.aborted) {
          setStatus(value);
          setError('');
        }
      } catch (cause) {
        if (!controller.signal.aborted) setError(String(cause));
      }
      if (!controller.signal.aborted) timer = setTimeout(() => void poll(), 500);
    }
    void poll();
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [id, read]);
  if (status?.id !== id) return null;
  if (loading) {
    const layers = status.loadProgress;
    return layers ? (
      <div role="status">
        <progress
          aria-label={tr('加载进度', 'Load progress')}
          value={layers.completed}
          max={layers.total}
        />
        {layers.completed === layers.total
          ? tr('初始化中', 'Initializing')
          : tr('正在加载层', 'Loading layers')}{' '}
        {layers.completed}/{layers.total}
      </div>
    ) : null;
  }
  const runtime = status.runtime;
  if (!runtime?.activity) return null;
  const data = { started_at: runtime.started_at ?? 0, activity: [runtime.activity] };
  const memory = [
    [tr('常驻权重', 'Resident weights'), runtime.resident_weight_bytes],
    [tr('常驻缓冲区', 'Resident buffers'), runtime.resident_buffer_bytes],
    [tr('活动 KV 缓存', 'Active KV cache'), runtime.kv_cache_bytes],
    [tr('前缀缓存', 'Prefix cache'), runtime.prefix_cache_hot_bytes ?? runtime.prefix_cache_bytes],
    [
      tr('内存中的 KV', 'KV in RAM'),
      [
        'kv_memory_ram_bytes',
        'qsa_kv_ram_bytes',
        'qsa_indexer_ram_bytes',
        'qsa_kv_metadata_ram_bytes',
      ].reduce<number>(
        (sum, key) => sum + (typeof runtime[key] === 'number' ? runtime[key] : 0),
        0,
      ),
    ],
    [tr('磁盘上的 KV', 'KV on disk'), runtime.qsa_kv_ssd_bytes],
  ] as const;
  return (
    <>
      <LiveThroughputPanel data={data} error={error} />
      <ExpertHeatmap data={data} />
      <dl className="summary-grid">
        {memory.map(
          ([name, bytes]) =>
            typeof bytes === 'number' &&
            bytes >= 0 && (
              <div key={name}>
                <dt>{name}</dt>
                <dd>{formatBytes(bytes)}</dd>
              </div>
            ),
        )}
      </dl>
    </>
  );
}
