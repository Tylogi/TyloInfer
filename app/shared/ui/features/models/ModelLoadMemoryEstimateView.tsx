import { useEffect, useState } from 'react';
import type { ModelArtifact } from '@contracts/api';
import type { CacheProfile } from '@contracts/api/native';
import type { LoadOptions, LoadPlan } from '@contracts/api/native';
import { formatNumber } from '@contracts/format/numbers';
import { useSharedDisplay } from '../../primitives/presentation';
import type { LoadContextDefaults } from '@contracts/rules/load-context';
import { nativeCacheOptions } from '@contracts/format/native';
import type { KvBackend } from '@contracts/rules/kv';

function gib(bytes: number | null) {
  return bytes == null ? '—' : `${formatNumber(bytes / 2 ** 30, 1)} GiB`;
}

/** Estimate memory only when the service supplies a cache profile and memory budget. */
interface ModelLoadMemoryEstimateViewProps {
  models: ModelArtifact[];
  deviceIds: string[];
  value: LoadContextDefaults;
  valid: boolean;
  disabled: boolean;
  backend: KvBackend;
  onSparseChange?: (sparse: boolean | null) => void;
  readProfile: (id: string, signal: AbortSignal) => Promise<CacheProfile | null>;
  readPlan: (id: string, options: LoadOptions, signal: AbortSignal) => Promise<LoadPlan>;
}

function planOptions(
  value: LoadContextDefaults,
  model: ModelArtifact,
  deviceIds: string[],
  backend: KvBackend,
): LoadOptions {
  const options: LoadOptions = {
    automaticContext: value.context_size == null,
    ...(value.context_size == null ? {} : { contextSize: value.context_size }),
    deviceIds,
    kvPlacement: value.ssd_kv ? 'auto_ssd' : 'auto',
    kvQuantizationBits: value.kv_quantization.enabled ? value.kv_quantization.bits : 0,
    kvRamPreallocated: value.ram_preallocated,
    kvVramPreallocated: value.vram_preallocated,
    qsaMode:
      value.qsa_mode === 'adaptive'
        ? 'auto'
        : value.qsa_mode === 'automatic'
          ? 'affine8'
          : value.qsa_mode,
    reservePercent: value.reserve_percent,
    streamLayerWeights: value.jev_weights === 'stream',
    yarn: value.yarn_enabled,
  };
  return nativeCacheOptions(
    options,
    !!model.qsa_cache_supported,
    model.architecture,
    model.structured_decisions,
    backend,
  );
}

export function ModelLoadMemoryEstimateView({
  models,
  deviceIds,
  value,
  valid,
  disabled,
  backend,
  onSparseChange,
  readProfile,
  readPlan,
}: ModelLoadMemoryEstimateViewProps) {
  const { tr } = useSharedDisplay();
  const [selectedId, setSelectedId] = useState('');
  const [planData, setPlanData] = useState<{ key: string; plan: LoadPlan | null } | null>(null);
  const choices = models.filter((model) => model.complete && model.loadable);
  const selected =
    choices.length === 1 ? choices[0] : choices.find((model) => model.id === selectedId);
  const key = selected ? `${selected.id}:${selected.modified_at}:${selected.total_bytes}` : '';
  useEffect(() => {
    onSparseChange?.(null);
    if (!selected) return;
    const controller = new AbortController();
    let active = true;
    void readProfile(selected.id, controller.signal)
      .then((profile) => {
        if (active) {
          onSparseChange?.(
            profile ? profile.components.some((component) => component.group === 'QSA') : null,
          );
        }
      })
      .catch(() => {
        if (active) onSparseChange?.(null);
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [key, onSparseChange, readProfile, selected]);
  const planKey = `${key}:${JSON.stringify([value, deviceIds])}`;
  useEffect(() => {
    if (!selected || !valid) return;
    const controller = new AbortController();
    let active = true;
    void readPlan(selected.id, planOptions(value, selected, deviceIds, backend), controller.signal)
      .then((plan) => {
        if (active) setPlanData({ key: planKey, plan });
      })
      .catch(() => {
        if (active) setPlanData({ key: planKey, plan: null });
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [backend, deviceIds, planKey, readPlan, selected, valid, value]);
  const available = planData?.key === planKey ? (planData.plan?.availableBytes ?? null) : null;
  const loading = !!selected && planData?.key !== planKey;
  const native = planData?.key === planKey ? planData.plan : null;
  const estimate =
    native?.residentBytes == null
      ? null
      : {
          total: native.residentBytes,
          weights: native.weightsBytes,
          caches: native.kvBytes,
          context: native.contextSize ?? value.context_size ?? 0,
        };
  const exceeded = estimate != null && available != null && estimate.total > available;
  const blocked = native != null && !native.usable;
  return (
    <div className="model-load-memory-estimate">
      {models.length !== 1 && (
        <p>
          {tr(
            '选择模型，比较预计占用与剩余推理预算。自动预算已考虑系统预留和可回收内存。',
            'Select a model to compare estimated usage with the remaining inference budget. The automatic budget accounts for system headroom and reclaimable memory.',
          )}
        </p>
      )}
      <div className="model-load-estimate-row">
        <strong>{tr('预计总占用（显存 + 内存）', 'Estimated total (VRAM + RAM)')}</strong>
        <div className="model-load-estimate-values">
          <span className="model-load-memory-available">
            {tr('当前剩余', 'Available now')} <strong>{gib(available)}</strong>
          </span>
          <output
            aria-label={tr('预计总占用', 'Estimated total memory')}
            aria-live="polite"
            className={exceeded ? 'model-load-memory-exceeded' : undefined}
            title={
              estimate
                ? tr(
                    `权重与预留 ${gib(estimate.weights)}，上下文缓存与递推状态 ${gib(estimate.caches)}（${estimate.context.toLocaleString()} tokens）。实际运行占用会随工作区变化。`,
                    `Weights and reserve ${gib(estimate.weights)}, context caches and recurrent state ${gib(estimate.caches)} (${estimate.context.toLocaleString()} tokens). Runtime usage varies with workspaces.`,
                  )
                : undefined
            }
          >
            {!selected
              ? '—'
              : loading
                ? tr('估算中…', 'Estimating…')
                : !valid
                  ? '—'
                  : estimate
                    ? gib(estimate.total)
                    : tr('暂无法估算', 'Estimate unavailable')}
          </output>
          {blocked && (
            <small role="alert">
              {native.reason ??
                tr('原生计划无法满足当前设置。', 'Native plan cannot satisfy these settings.')}
            </small>
          )}
          {models.length !== 1 && (
            <select
              aria-label={tr('估算模型', 'Model to estimate')}
              value={selected?.id ?? ''}
              disabled={disabled}
              onChange={(event) => {
                setSelectedId(event.target.value);
              }}
            >
              <option value="">{tr('无', 'None')}</option>
              {choices.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.name}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>
    </div>
  );
}
