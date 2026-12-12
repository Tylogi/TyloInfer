import { useState, type FormEvent, type Dispatch, type SetStateAction } from 'react';
import {
  modelObjects,
  type LoadOptions,
  type ModelDescription,
  type LoadPlan,
} from '../../shared/api/resources/modelObjects';
import { useSettings } from '../settings/SettingsProvider';
import { errorMessage, formatBytes } from '@shared/formatters';

const numericFields: Array<{
  key: keyof LoadOptions;
  label: [string, string];
  minimum: number;
  scale?: number;
}> = [
  { key: 'maxConcurrentRequests', label: ['并发请求上限（1–32）', 'Concurrent requests (1–32)'], minimum: 1 },
  { key: 'contextSize', label: ['上下文长度', 'Context length'], minimum: 1 },
  { key: 'maxContextSize', label: ['上下文上限', 'Context limit'], minimum: 1 },
  { key: 'reservePercent', label: ['预留内存（%）', 'Memory reserve (%)'], minimum: 0 },
  { key: 'prefillChunkSize', label: ['预填充分块', 'Prefill chunk size'], minimum: 1 },
  { key: 'moeGpuCacheGb', label: ['专家 GPU 缓存（GiB）', 'Expert GPU cache (GiB)'], minimum: 0 },
  {
    key: 'residentMemoryBytes',
    label: ['驻留内存预算（MiB）', 'Resident memory budget (MiB)'],
    minimum: 1,
    scale: 1048576,
  },
  {
    key: 'kvGpuBudgetBytes',
    label: ['KV 显存预算（MiB）', 'KV GPU budget (MiB)'],
    minimum: 0,
    scale: 1048576,
  },
  {
    key: 'kvRamBudgetBytes',
    label: ['KV 内存预算（MiB）', 'KV RAM budget (MiB)'],
    minimum: 0,
    scale: 1048576,
  },
  {
    key: 'prefixCacheRamBytes',
    label: ['前缀内存预算（MiB）', 'Prefix RAM budget (MiB)'],
    minimum: 0,
    scale: 1048576,
  },
  {
    key: 'prefixCacheDiskBytes',
    label: ['前缀磁盘预算（MiB）', 'Prefix disk budget (MiB)'],
    minimum: 0,
    scale: 1048576,
  },
  {
    key: 'qsaKvBudgetBytes',
    label: ['QSA KV 预算（MiB）', 'QSA KV budget (MiB)'],
    minimum: 0,
    scale: 1048576,
  },
  {
    key: 'qsaKvRamBudgetBytes',
    label: ['QSA KV 内存预算（MiB）', 'QSA KV RAM budget (MiB)'],
    minimum: 0,
    scale: 1048576,
  },
  {
    key: 'idleTimeoutSeconds',
    label: ['空闲卸载时间（秒）', 'Idle unload timeout (seconds)'],
    minimum: 0,
  },
];
const booleans: Array<{ key: keyof LoadOptions; label: [string, string]; default?: boolean }> = [
  { key: 'automaticContext', label: ['自动选择上下文长度', 'Choose context automatically'] },
  { key: 'prefixCache', label: ['复用前缀缓存', 'Reuse prefix cache'], default: true },
  { key: 'yarn', label: ['YaRN 上下文扩展', 'YaRN context extension'] },
  { key: 'pinned', label: ['保持模型加载', 'Keep model loaded'] },
  { key: 'kvVramPreallocated', label: ['预分配 KV 显存', 'Preallocate KV VRAM'] },
  { key: 'kvRamPreallocated', label: ['预分配 KV 内存', 'Preallocate KV RAM'], default: true },
];

export function LoadSettingsFields({
  draft,
  setDraft,
  models,
  modelId,
  busy,
}: {
  draft: LoadOptions;
  setDraft: Dispatch<SetStateAction<LoadOptions>>;
  models: ModelDescription[];
  modelId?: string;
  busy: boolean;
}) {
  const { tr } = useSettings();
  return (
    <>
      {numericFields.map((field) => (
        <label className="setting-row" key={field.key}>
          <span>{tr(...field.label)}</span>
          <input
            type="number"
            min={field.minimum}
            max={field.key === 'maxConcurrentRequests' ? 32 : undefined}
            step={field.key === 'moeGpuCacheGb' || field.scale ? 'any' : 1}
            disabled={busy}
            placeholder={tr('由引擎决定', 'Engine default')}
            value={
              typeof draft[field.key] === 'number'
                ? Number(draft[field.key]) / (field.scale ?? 1)
                : ''
            }
            onChange={(event) => {
              const value = event.target.value;
              setDraft((current) => ({
                ...current,
                [field.key]: value === '' ? undefined : Number(value) * (field.scale ?? 1),
              }));
            }}
          />
        </label>
      ))}
      <label className="setting-row">
        <span>{tr('伴随表路径（每行一个）', 'Companion table paths (one per line)')}</span>
        <textarea
          value={draft.companionPaths?.join('\n') ?? ''}
          disabled={busy}
          onChange={(event) =>
            setDraft((current) => ({
              ...current,
              companionPaths: event.target.value
                .split('\n')
                .map((path) => path.trim())
                .filter(Boolean),
            }))
          }
        />
      </label>
      <label className="setting-row">
        <span>{tr('GPU 设备', 'GPU devices')}</span>
        <input
          value={draft.deviceIds?.join(',') ?? ''}
          disabled={busy}
          placeholder="0,1"
          onChange={(event) =>
            setDraft((current) => ({
              ...current,
              deviceIds: event.target.value
                ? event.target.value
                    .split(',')
                    .map((value) => value.trim())
                    .filter(Boolean)
                : undefined,
            }))
          }
        />
      </label>
      <label className="setting-row">
        <span>{tr('KV 存放位置', 'KV placement')}</span>
        <select
          value={draft.kvPlacement ?? 'auto'}
          disabled={busy}
          onChange={(event) =>
            setDraft((current) => ({
              ...current,
              kvPlacement: event.target.value as LoadOptions['kvPlacement'],
            }))
          }
        >
          <option value="auto">{tr('自动', 'Automatic')}</option>
          <option value="vram">GPU</option>
          <option value="ram">RAM</option>
          <option value="auto_ssd">SSD</option>
        </select>
      </label>
      <label className="setting-row">
        <span>{tr('KV 分配方式', 'KV allocation')}</span>
        <select
          value={draft.kvAllocation ?? 'preallocated'}
          disabled={busy}
          onChange={(event) =>
            setDraft((current) => ({
              ...current,
              kvAllocation: event.target.value as LoadOptions['kvAllocation'],
            }))
          }
        >
          <option value="preallocated">{tr('预分配', 'Preallocated')}</option>
          <option value="safe">{tr('安全预留（CUDA）', 'Safe reservation (CUDA)')}</option>
          <option value="streaming">{tr('按需增长（CUDA）', 'Streaming (CUDA)')}</option>
          <option value="dynamic">{tr('动态', 'Dynamic')}</option>
        </select>
      </label>
      <label className="setting-row">
        <span>{tr('QSA 缓存格式', 'QSA cache format')}</span>
        <select
          value={draft.qsaMode ?? ''}
          disabled={busy}
          onChange={(event) =>
            setDraft((current) => ({
              ...current,
              qsaMode: (event.target.value as LoadOptions['qsaMode']) || undefined,
            }))
          }
        >
          <option value="">{tr('由引擎决定', 'Engine default')}</option>
          {['auto', 'legacy', 'fp16', 'affine8', 'tq4'].map((mode) => (
            <option key={mode}>{mode}</option>
          ))}
        </select>
      </label>
      <label className="setting-row">
        <span>{tr('KV 量化位数', 'KV quantization bits')}</span>
        <select
          value={draft.kvQuantizationBits ?? 0}
          disabled={busy}
          onChange={(event) =>
            setDraft((current) => ({ ...current, kvQuantizationBits: Number(event.target.value) }))
          }
        >
          {[0, 2, 2.5, 3, 3.5, 4, 6, 8].map((bits) => (
            <option key={bits} value={bits}>
              {bits || tr('关闭', 'Off')}
            </option>
          ))}
        </select>
      </label>
      <label className="setting-row">
        <span>{tr('配对 Jev 决策模型（CUDA）', 'Paired Jev decision model (CUDA)')}</span>
        <select value={draft.jevModelId ?? ''} disabled={busy} onChange={event =>
          setDraft(current => ({ ...current, jevModelId: event.target.value || undefined, jevPriority: undefined }))}>
          <option value="">{tr('无', 'None')}</option>
          {models.filter(item => item.id !== modelId && item.source === 'local').map(item =>
            <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
      </label>
      {draft.jevModelId && <label className="setting-row">
        <span>{tr('优先执行', 'Execution priority')}</span>
        <select value={draft.jevPriority ?? 'primary'} disabled={busy} onChange={event =>
          setDraft(current => ({ ...current, jevPriority: event.target.value === 'jev' ? 'jev' : 'primary' }))}>
          <option value="primary">{tr('主模型', 'Primary model')}</option><option value="jev">Jev</option>
        </select>
      </label>}
      <label className="setting-row">
        <span>{tr('DFlash2 草稿模型', 'DFlash2 draft model')}</span>
        <select
          value={draft.draftModelId ?? ''}
          disabled={busy}
          onChange={(event) =>
            setDraft((current) => ({ ...current, draftModelId: event.target.value || undefined }))
          }
        >
          <option value="">{tr('无', 'None')}</option>
          {models
            .filter((item) => item.id !== modelId && item.source === 'local')
            .map((item) => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
        </select>
      </label>
      {booleans.map(({ key, label, default: defaultValue }) => (
        <label className="setting-row" key={key}>
          <span>{tr(...label)}</span>
          <input
            type="checkbox"
            checked={Boolean(draft[key] ?? defaultValue)}
            disabled={busy}
            onChange={(event) =>
              setDraft((current) => ({ ...current, [key]: event.target.checked }))
            }
          />
        </label>
      ))}
    </>
  );
}

export function ModelConfiguration({
  model,
  models,
  onSaved,
}: {
  model: ModelDescription;
  models: ModelDescription[];
  onSaved: () => void | Promise<unknown>;
}) {
  const { tr } = useSettings();
  const [draft, setDraft] = useState<LoadOptions>({ ...model.settings });
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(''),
    [plan, setPlan] = useState<LoadPlan | null>(null);
  async function save(event: FormEvent) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      await modelObjects.configure(model.id, draft);
      await onSaved();
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }
  async function estimate() {
    setBusy(true);
    setError('');
    try {
      setPlan(await modelObjects.loadPlan(model.id, draft));
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }
  return (
    <form onSubmit={(event) => void save(event)} className="setting-list">
      <LoadSettingsFields
        draft={draft}
        setDraft={setDraft}
        models={models}
        modelId={model.id}
        busy={busy}
      />
      {error && <p role="alert">{error}</p>}
      <div className="setting-row">
        <button type="button" disabled={busy} onClick={() => void estimate()}>
          {tr('估算加载资源', 'Estimate load resources')}
        </button>
        <button className="primary" type="submit" disabled={busy || model.activeRequests > 0}>
          {busy ? tr('正在应用…', 'Applying…') : tr('应用配置', 'Apply configuration')}
        </button>
      </div>
      {plan && (
        <section>
          <p>
            {plan.usable
              ? tr('估算可加载', 'Estimated to fit')
              : tr('未能确认可加载', 'Fit is not confirmed')}
            {plan.reason ? ` · ${plan.reason}` : ''}
          </p>
          <p>
            {tr('上下文上限', 'Context limit')}: {plan.maxContext ?? '—'} · KV:{' '}
            {plan.kvBytes === null ? '—' : formatBytes(plan.kvBytes)} ·{' '}
            {tr('驻留内存估算', 'Estimated resident memory')}:{' '}
            {plan.residentBytes === null ? '—' : formatBytes(plan.residentBytes)}
          </p>
          <dl>
            {[
              [tr('KV 显存预算', 'KV GPU budget'), plan.gpuBudgetBytes],
              [tr('专家权重内存需求', 'Expert weights in RAM'), plan.expertRamBytes],
              [tr('按需读取的专家权重', 'Streamed expert weights'), plan.expertSsdBytes],
              [tr('KV 内存需求', 'KV RAM requirement'), plan.ramRequiredBytes],
              [tr('KV 内存工作集', 'KV RAM working set'), plan.ramWorkingSetBytes],
              [
                tr('KV 磁盘需求（含预留）', 'KV disk requirement with reserve'),
                plan.ssdRequiredBytes,
              ],
              [tr('磁盘可用空间', 'Available disk space'), plan.ssdAvailableBytes],
            ].map(([name, bytes]) => (
              <div className="setting-row" key={String(name)}>
                <dt>{name}</dt>
                <dd>{typeof bytes === 'number' ? formatBytes(bytes) : '—'}</dd>
              </div>
            ))}
            {plan.components.map((item, index) => (
              <div className="setting-row" key={index}>
                <dt>{item.name}</dt>
                <dd>{formatBytes(item.bytes)}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}
    </form>
  );
}
