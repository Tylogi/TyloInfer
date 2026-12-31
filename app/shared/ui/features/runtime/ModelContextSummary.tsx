import { useSharedDisplay } from '../../primitives/presentation';
import { formatNumber } from '@contracts/format/numbers';
import type { LoadPlan } from '@contracts/api/native';
import type { KvQuantizationSettings, KvMemorySettings } from '@contracts/api/runtime-settings';

interface Props {
  model: string;
  context: number;
  nativeContext?: number | null;
  yarnEnabled: boolean;
  plan?: LoadPlan | null;
  streaming: boolean;
  budget: number;
  separateVram?: boolean;
  ramBudget?: number | null;
  changed: boolean;
  quantization?: KvQuantizationSettings;
  memory?: KvMemorySettings;
}

export function ModelContextSummary({
  model,
  context,
  nativeContext,
  yarnEnabled,
  plan,
  streaming,
  budget,
  separateVram = false,
  ramBudget,
  changed,
  quantization,
  memory,
}: Props) {
  const { tr } = useSharedDisplay();
  const componentBytes = (name: string) =>
    plan?.components
      .filter((item) => item.name.toLowerCase().includes(name))
      .reduce((total, item) => total + item.bytes, 0) ?? null;
  const indexer = plan?.tier?.indexerBytes ?? componentBytes('indexer');
  const raw = plan?.tier?.rawBytes ?? componentBytes('raw');
  const ssd = plan?.tier?.ssdCapacityBytes ?? plan?.ssdRequiredBytes ?? null;
  const capacity = (bytes: number | null | undefined) =>
    bytes == null
      ? '—'
      : bytes >= 2 ** 30
        ? `${formatNumber(bytes / 2 ** 30, 2)} GiB`
        : `${formatNumber(bytes / 2 ** 20, 2)} MiB`;
  const factor =
    Number.isSafeInteger(context) && nativeContext
      ? Math.max(1, context / nativeContext).toFixed(2)
      : '—';
  return (
    <output
      className="model-context-summary"
      aria-label={tr(`${model} 最终状态`, `${model} final state`)}
    >
      <div className="model-context-summary-heading">
        <strong>{tr('最终状态', 'Final state')}</strong>
        {changed && <span>{tr('未保存', 'Unsaved')}</span>}
      </div>
      <div className="model-context-summary-grid">
        <div>
          <span>{tr('上下文', 'Context')}</span>
          <b>
            {Number.isSafeInteger(context) && context >= 512
              ? `${formatNumber(context)} tokens`
              : '—'}
          </b>
        </div>
        <div>
          <span>YaRN</span>
          <b>{yarnEnabled ? `${factor}×` : tr('未启用 · 1.00×', 'Off · 1.00×')}</b>
        </div>
        <div>
          <span>Indexer</span>
          <b>{capacity(indexer)}</b>
          {streaming && (
            <small>
              <span>
                {separateVram ? tr('显存上限', 'VRAM limit') : tr('常驻', 'Resident')}{' '}
                {capacity(plan?.gpuBudgetBytes ?? indexer)}
              </span>
              {' · '}
              <span>
                {separateVram ? 'RAM / SSD' : 'SSD'} {capacity(ssd)}
              </span>
            </small>
          )}
        </div>
        <div>
          <span>{tr('原始 KV', 'Raw KV')}</span>
          <b>{capacity(raw)}</b>
          {streaming && (
            <small>
              <span>
                {separateVram ? tr('显存预算', 'VRAM budget') : tr('常驻', 'Resident')}{' '}
                {capacity(plan?.gpuBudgetBytes ?? raw)}
              </span>
              {' · '}
              <span>
                {separateVram ? 'RAM / SSD' : 'SSD'} {capacity(ssd)}
              </span>
            </small>
          )}
        </div>
      </div>
      {streaming && separateVram && (
        <div className="model-context-summary-reads">
          <span>{tr('KV 分层预算', 'KV tier budgets')}</span>
          <b>
            VRAM {capacity(budget)} · RAM{' '}
            {ramBudget == null ? tr('自动', 'Automatic') : capacity(ramBudget)} → SSD
          </b>
        </div>
      )}
      <div className="model-context-summary-reads">
        <span>{tr('KV量化', 'KV quantization')}</span>
        <b>
          {quantization?.enabled
            ? `TurboQuant · K ${Math.floor(quantization.bits)} / V ${Math.ceil(quantization.bits)} bit`
            : tr('未启用', 'Off')}
        </b>
      </div>
      {memory && (
        <div className="model-context-summary-reads">
          <span>{tr('KV 存储', 'KV storage')}</span>
          <b>
            {memory.placement === 'vram'
              ? 'VRAM'
              : memory.placement === 'ram'
                ? 'RAM'
                : memory.placement === 'auto_ssd'
                  ? 'VRAM → RAM → SSD'
                  : 'VRAM → RAM'}{' '}
            ·{' '}
            {memory.allocation === 'dynamic'
              ? tr('动态（实验性）', 'Dynamic (experimental)')
              : tr('预分配', 'Preallocated')}
          </b>
        </div>
      )}
      {streaming && (
        <div
          className="model-context-summary-reads"
          title={tr(
            '全部 QSA 层合计的最坏情况 SSD 读取量，不是实测流量；原始 KV 按所有检索位置均未命中计算。',
            'Worst-case SSD reads across all QSA layers, not measured traffic; raw KV assumes every selected position misses the resident cache.',
          )}
        >
          <span>{tr('最大读取量/token', 'Maximum reads/token')}</span>
          <span>
            Indexer <b>{capacity(indexer)}</b>
          </span>
          <span>
            {tr('原始 KV', 'Raw KV')} <b>{capacity(raw)}</b>
          </span>
        </div>
      )}
    </output>
  );
}
