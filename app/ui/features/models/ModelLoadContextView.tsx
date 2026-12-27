import { Switch } from '../../primitives/Switch';
import {
  MAX_CONTEXT,
  isQsaChoice,
  MIN_MANUAL_CONTEXT,
  defaultContextSize,
} from '@contracts/rules/load-context';
import {
  nativeKvPrecisions,
  isKvBits,
  kvBackend,
  supportsKvPlacement,
  supportsQsa,
  usesRelativeKv,
} from '@contracts/rules/kv';
import { useEffect, useState, type ReactNode } from 'react';
import { SettingRow } from '../../primitives/display';
import { useSharedDisplay } from '../../primitives/presentation';
import type { LoadContextDefaults } from '@contracts/rules/load-context';
import type { RuntimeContextPolicy } from '@contracts/api/runtime-settings';
import type { ModelArtifact, RuntimeStatus } from '@contracts/api';

import './model-load-context.css';

/** Shared load controls; allocation and workspace planning stay in the runtime. */
interface ModelLoadContextViewProps {
  value: LoadContextDefaults;
  onChange: (value: LoadContextDefaults) => void;
  disabled?: boolean;
  models?: ModelArtifact[];
  runtime?: RuntimeStatus | null;
  policy?: RuntimeContextPolicy | null;
  renderEstimate?: (
    value: LoadContextDefaults,
    valid: boolean,
    onSparseChange: (sparse: boolean | null) => void,
  ) => ReactNode;
  onReadyChange?: (ready: boolean) => void;
}

export function ModelLoadContextView({
  value,
  onChange,
  disabled = false,
  models = [],
  runtime,
  policy,
  renderEstimate,
  onReadyChange,
}: ModelLoadContextViewProps) {
  const { tr } = useSharedDisplay();
  const [contextDraft, setContextDraft] = useState<string | null>(null);
  const [detectedSparse, setDetectedSparse] = useState<boolean | null>(null);
  const model = models.length === 1 ? models[0] : undefined;
  const sparse = model?.sparse_attention ?? detectedSparse === true;
  const native = runtime?.source === 'native-instances';
  const backend = kvBackend(runtime?.backend, true);
  const spill = native && sparse && supportsKvPlacement(backend, 'auto_ssd');
  const qsa = native && supportsQsa(backend) && (model?.qsa_cache_supported ?? sparse);
  const manual = !native || model?.manual_kv_settings === true;
  const context = contextDraft ?? (value.context_size == null ? '' : String(value.context_size));
  const yarn = value.yarn_enabled ?? policy?.model_yarn_enabled?.[model?.name ?? ''] === true;
  const maximum =
    (model?.yarn_context_capacity &&
      (yarn ? model.yarn_context_capacity : model.context_capacity)) ||
    MAX_CONTEXT;
  const valid =
    context === '' ||
    (Number.isSafeInteger(Number(context)) &&
      Number(context) >= MIN_MANUAL_CONTEXT &&
      Number(context) <= maximum);
  useEffect(() => {
    onReadyChange?.(valid);
  }, [valid, onReadyChange]);
  const patch = (change: Partial<LoadContextDefaults>) => {
    onChange({ ...value, ...change });
  };
  const capacity = model?.context_capacity;
  const configuredLimit = policy?.max_context_size;
  const modelDefault = model?.default_context_size ?? defaultContextSize(sparse);
  const automaticContext = model
    ? (policy?.model_overrides?.[model.name] ??
      (native
        ? capacity
          ? configuredLimit != null && configuredLimit < capacity
            ? configuredLimit
            : modelDefault
          : sparse
            ? modelDefault
            : (policy?.fallback_context_size ?? modelDefault)
        : capacity
          ? Math.min(capacity, configuredLimit ?? Infinity)
          : policy?.fallback_context_size))
    : undefined;
  const precision = value.automatic
    ? 'automatic'
    : qsa
      ? (value.qsa_mode ?? 'automatic')
      : value.kv_quantization.enabled
        ? String(value.kv_quantization.bits)
        : 'automatic';

  return (
    <section
      className="model-load-context model-load-simple"
      aria-label={tr('加载选项', 'Load options')}
    >
      <div className="model-load-summary">
        <span className="model-load-summary-mark" aria-hidden="true">
          ↗
        </span>
        <div>
          <strong>{tr('按设备自动分配', 'Sized for your device')}</strong>
          <p>
            {tr(
              '权重、缓存和计算空间由引擎统一管理。',
              'The engine manages weights, caches and compute workspace together.',
            )}
          </p>
        </div>
      </div>
      <div className="setting-list model-load-primary">
        <SettingRow
          title={tr('上下文长度', 'Context length')}
          detail={tr(
            '不手动填写则使用默认值；输入数值可覆盖默认值。',
            'Leave empty to use the default; enter a value to override it.',
          )}
          trailing={
            <input
              type="number"
              min={MIN_MANUAL_CONTEXT}
              max={maximum}
              step={1}
              placeholder={
                automaticContext
                  ? tr(`默认 ${automaticContext}`, `Default ${automaticContext}`)
                  : tr('默认 · 自动', 'Default · Auto')
              }
              value={context}
              aria-label={tr('上下文长度', 'Context length')}
              aria-invalid={!valid}
              disabled={disabled}
              onChange={(event) => {
                const text = event.target.value;
                setContextDraft(text);
                if (
                  text === '' ||
                  (Number.isSafeInteger(Number(text)) &&
                    Number(text) >= MIN_MANUAL_CONTEXT &&
                    Number(text) <= maximum)
                )
                  patch({ context_size: text === '' ? null : Number(text) });
              }}
              onBlur={() => {
                if (!valid) setContextDraft(null);
              }}
            />
          }
        />
        {manual &&
          !model?.structured_decisions &&
          !(native && usesRelativeKv(model?.architecture)) && (
            <SettingRow
              title={tr('KV 精度', 'KV precision')}
              detail={tr(
                '默认 INT8；更低精度可容纳更长的上下文。',
                'INT8 by default. Lower precision makes room for longer contexts.',
              )}
              trailing={
                <select
                  aria-label={tr('KV 精度', 'KV precision')}
                  disabled={disabled}
                  value={precision}
                  onChange={(event) => {
                    const selected = event.target.value;
                    const bits = Number(selected);
                    if (selected === 'automatic') {
                      patch({
                        automatic: spill ? value.automatic : true,
                        kv_allocation: spill ? value.kv_allocation : undefined,
                        qsa_mode: qsa ? 'affine8' : undefined,
                        kv_quantization: { enabled: true, bits: 8, algorithm: 'turboquant' },
                      });
                      return;
                    }
                    patch({
                      automatic: false,
                      ssd_kv: spill && (value.automatic || value.ssd_kv),
                      ram_preallocated: true,
                      ...(qsa && isQsaChoice(selected)
                        ? { qsa_mode: selected }
                        : isKvBits(bits)
                          ? {
                              qsa_mode: undefined,
                              kv_quantization: { enabled: true, bits, algorithm: 'turboquant' },
                            }
                          : {}),
                    });
                  }}
                >
                  <option value="automatic">{tr('默认 · INT8', 'Default · INT8')}</option>
                  {qsa ? (
                    <>
                      <option value="affine8">INT8</option>
                      <option value="tq4">TQ4</option>
                      <option value="adaptive">{tr('自适应精度', 'Adaptive precision')}</option>
                    </>
                  ) : (
                    nativeKvPrecisions(
                      native ? model?.architecture : undefined,
                      false,
                      backend,
                    ).map((bits) => (
                      <option key={bits} value={bits}>
                        {bits} bit
                      </option>
                    ))
                  )}
                </select>
              }
            />
          )}
        {manual && spill && (
          <SettingRow
            title={tr('允许使用 SSD', 'Allow SSD spill')}
            detail={tr(
              '内存不足时，将冷 KV 保存到 SSD。',
              'Store cold KV on SSD when memory is full.',
            )}
            trailing={
              <Switch
                label={tr('允许使用 SSD', 'Allow SSD spill')}
                disabled={disabled}
                checked={value.automatic || value.ssd_kv}
                onCheckedChange={(ssd_kv) =>
                  patch({
                    automatic: false,
                    ssd_kv,
                    ram_preallocated: true,
                    qsa_mode: qsa
                      ? value.automatic
                        ? 'affine8'
                        : (value.qsa_mode ?? 'affine8')
                      : undefined,
                  })
                }
              />
            }
          />
        )}
        {model?.yarn_context_capacity && (
          <SettingRow
            title={tr('扩展上下文', 'Extended context')}
            detail={'YaRN · ' + model.yarn_context_capacity.toLocaleString() + ' tokens'}
            trailing={
              <Switch
                label={tr('扩展上下文', 'Extended context')}
                disabled={disabled}
                checked={yarn}
                onCheckedChange={(yarn_enabled) => {
                  const limit = yarn_enabled ? model.yarn_context_capacity : capacity;
                  setContextDraft(null);
                  patch({
                    yarn_enabled,
                    ...(limit && value.context_size && value.context_size > limit
                      ? { context_size: limit }
                      : {}),
                  });
                }}
              />
            }
          />
        )}
      </div>
      {!valid && (
        <p role="alert">
          {Number(context) > maximum
            ? tr(`上下文长度不能超过 ${maximum}。`, `Context length cannot exceed ${maximum}.`)
            : tr(
                '上下文长度至少为 512，或留空使用自动设置。',
                'Enter at least 512 tokens, or leave empty for automatic sizing.',
              )}
        </p>
      )}
      {renderEstimate?.(
        { ...value, context_size: value.context_size ?? automaticContext ?? null },
        valid,
        setDetectedSparse,
      )}
    </section>
  );
}
