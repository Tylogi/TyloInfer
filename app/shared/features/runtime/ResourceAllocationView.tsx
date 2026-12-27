import type { RuntimeStatus, RuntimeInstance } from '@contracts/api';
import { formatBytes } from '@contracts/format/numbers';
import { SectionLabel } from '@shared/ui/display';
import { MemoryHierarchy } from '@shared/features/runtime/MemoryHierarchy';
import {
  hasSeparateVram,
  residentMemoryCapacity,
  memoryPoolUsage,
  residentWeightsAndBuffers,
} from '@shared/features/runtime/memoryArchitecture';
interface ResourceAllocationViewProps {
  runtime?: RuntimeStatus | null;
  instances: RuntimeInstance[];
  connectionRevision?: number;
  refreshError?: string | null;
  tr: (zh: string, en: string) => string;
  samplingNote?: string;
}

export function ResourceAllocationView({
  runtime,
  instances,
  connectionRevision,
  refreshError,
  tr,
  samplingNote,
}: ResourceAllocationViewProps) {
  const bytes = (value: number | null | undefined) =>
    value == null || !Number.isFinite(value)
      ? '--'
      : value < 1024
        ? `${value} B`
        : formatBytes(value).replace(/\b(KB|MB|GB|TB)\b/g, (unit) => `${unit[0]}iB`);
  const ceiling = residentMemoryCapacity(runtime);
  const separate = hasSeparateVram(runtime);
  const loaded = (instances || []).filter(
    (item) => item.state === 'ready' || item.state === 'busy' || item.state === 'unloading',
  );
  const unloading = loaded.filter((item) => item.state === 'unloading').length;
  const pool = memoryPoolUsage(
    ceiling,
    loaded.map((item) => residentWeightsAndBuffers(item.memory, separate)),
    loaded.map((item) => item.memory?.kv_bytes ?? null),
    separate
      ? runtime?.device_free_bytes
      : runtime?.runtime_memory_effective_budget_bytes != null
        ? undefined
        : runtime?.host_memory_available_bytes,
  );
  const capacity = pool.capacity;
  const headroom = runtime?.runtime_memory_headroom_bytes;
  const available =
    headroom != null
      ? separate && pool.available != null
        ? Math.min(headroom, pool.available)
        : headroom
      : pool.available;
  const metrics = [
    {
      label: separate
        ? tr('总显存常驻预算', 'Total resident VRAM budget')
        : tr('总常驻内存预算', 'Total resident memory budget'),
      value: bytes(capacity),
      detail:
        runtime?.runtime_memory_budget_mode === 'automatic'
          ? tr('自动 · 当前可用预算', 'Automatic · current usable budget')
          : runtime?.runtime_memory_budget_mode === 'explicit'
            ? tr('受手动上限与当前可用量限制', 'Limited by manual ceiling and current availability')
            : separate
              ? tr('扣除其它占用后的显存预算', 'VRAM budget excluding other allocations')
              : tr('扣除其它占用后的内存预算', 'Memory budget excluding other allocations'),
    },
    {
      label: tr('已计入预算', 'Budget committed'),
      value: bytes(runtime?.runtime_memory_committed_bytes ?? pool.used),
      detail: separate
        ? runtime?.prefix_cache_hot_tier === 'ram'
          ? tr('显存权重、缓冲区和活跃 KV', 'VRAM weights, buffers and active KV')
          : tr(
              '显存权重、缓冲区、活跃 KV 与前缀显存',
              'VRAM weights, buffers, active KV, and prefix VRAM',
            )
        : tr('权重、活跃 KV 与前缀 RAM', 'Weights, active KV, and prefix RAM'),
    },
    {
      label: tr('当前剩余可用', 'Available headroom'),
      value: bytes(available),
      detail: separate
        ? tr('受显存预算与可用显存共同约束', 'Limited by VRAM budget and available VRAM')
        : tr('受预算与系统可用内存共同约束', 'Limited by budget and available system memory'),
    },
    {
      label: tr('已加载模型', 'Loaded models'),
      value: String(loaded.length),
      detail:
        runtime?.source === 'native-instances' &&
        loaded.some((item) => item.active_sessions == null || item.queued_requests == null)
          ? tr(
              `${loaded.reduce((sum, item) => sum + (item.active_requests ?? 0), 0)} 个活动请求 · 会话数与队列未上报`,
              `${loaded.reduce((sum, item) => sum + (item.active_requests ?? 0), 0)} active requests · sessions and queue not reported`,
            )
          : tr(
              `${loaded.reduce((sum, item) => sum + (item.active_sessions ?? 0), 0)} 个活动会话 · ${loaded.reduce((sum, item) => sum + (item.queued_requests ?? 0), 0)} 个排队请求`,
              `${loaded.reduce((sum, item) => sum + (item.active_sessions ?? 0), 0)} active sessions · ${loaded.reduce((sum, item) => sum + (item.queued_requests ?? 0), 0)} queued requests`,
            ) + (unloading ? tr(` · ${unloading} 个卸载中`, ` · ${unloading} unloading`) : ''),
    },
  ];
  return (
    <>
      <SectionLabel
        title={tr('资源明细', 'Resource breakdown')}
        subtitle={
          samplingNote ??
          tr('所有已加载模型 · 每 5 秒刷新', 'All loaded models · refreshed every 5 seconds')
        }
      />
      <MemoryHierarchy
        instances={instances || []}
        runtime={runtime}
        memoryCapacityBytes={capacity}
        connectionRevision={connectionRevision}
        detailed
        summary={
          <>
            {refreshError && (
              <p className="resource-monitor-error" role="status">
                {refreshError}
                {tr(' · 显示上次获取的资源明细', ' · Showing the previous resource breakdown')}
              </p>
            )}
            <div className="resource-budget-summary">
              {metrics.map((metric) => (
                <div key={metric.label}>
                  <span>{metric.label}</span>
                  <strong>{metric.value}</strong>
                  <small>{metric.detail}</small>
                </div>
              ))}
            </div>
          </>
        }
      />
    </>
  );
}
