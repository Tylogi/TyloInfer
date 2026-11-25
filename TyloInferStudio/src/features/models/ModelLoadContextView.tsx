import { useEffect, useId, useState, type ReactNode } from 'react';
import { CaretRightIcon } from '@phosphor-icons/react';
import { SettingRow } from '../../app/display';
import { useSettings } from '../settings/SettingsProvider';
import type { LoadContextDefaults } from './loadContextDefaults';
import type { KvQuantizationSettings } from '../../shared/api/resources/runtime';
import type { ModelArtifact, RuntimeStatus } from '../../shared/api/types';
import './model-load-context.css';
import type { RuntimeContextPolicy } from '../../shared/api/resources/runtime';
import type { QsaCacheMode } from '../../shared/api/resources/models';

/** Edit context and the settings the model's backend applies at its next load. */
export function ModelLoadContextView({ value, onChange, disabled = false, models = [], runtime, policy, renderEstimate, onReadyChange }: {
  value: LoadContextDefaults; onChange: (value: LoadContextDefaults) => void; disabled?: boolean;
  models?: ModelArtifact[]; runtime?: RuntimeStatus | null; policy?: RuntimeContextPolicy | null;
  renderEstimate?: (value: LoadContextDefaults, valid: boolean, onSparseChange: (sparse: boolean | null) => void) => ReactNode;
  onReadyChange?: (ready: boolean) => void;
}) {
  const { tr } = useSettings();
  const native = runtime?.source === 'native-instances';
  const id = useId();
  const [expanded, setExpanded] = useState(false);
  const [kind, setKind] = useState<'sparse' | 'full'>('sparse');
  const [detectedSparse, setDetectedSparse] = useState<boolean | null>(null);
  const model = models.length === 1 ? models[0] : undefined;
  const [contextDraft, setContextDraft] = useState<string | null>(null);
  const context = contextDraft ?? (value.context_size == null ? '' : String(value.context_size));
  const valid = context === '' || Number.isSafeInteger(Number(context)) && Number(context) >= 512 && Number(context) <= 2147483647;
  useEffect(() => { onReadyChange?.(valid); }, [valid, onReadyChange]);
  const patch = (change: Partial<LoadContextDefaults>) => onChange({ ...value, ...change });
  const supportsManual = !native || model?.manual_kv_settings === true;
  const locked = disabled || value.automatic || !supportsManual;
  const sparse = model ? model.sparse_attention ?? detectedSparse === true : kind === 'sparse';
  const automaticContext = model ? policy?.model_overrides?.[model.name]
    ?? (model.context_capacity ? Math.min(model.context_capacity, policy?.max_context_size ?? Infinity) : policy?.fallback_context_size) : undefined;
  return <section className="model-load-context" aria-label={tr('上下文管理', 'Context management')}>
    <h3>{tr('上下文管理', 'Context management')}</h3>
    <SettingRow title={tr('加载上下文', 'Load context')}
      detail={tr('留空使用服务端设置。此选项仅用于下次加载。', 'Leave empty to use server settings. Applies on the next load.')}
      trailing={<input type="number" min={512} max={2147483647} step={1} placeholder={tr('自动', 'Automatic')} value={context}
        aria-label={tr('加载上下文', 'Load context')} aria-invalid={!valid} disabled={disabled}
        onChange={event => {
          const text = event.target.value;
          setContextDraft(text);
          if (text === '' || Number.isSafeInteger(Number(text)) && Number(text) >= 512 && Number(text) <= 2147483647)
            patch({ context_size: text === '' ? null : Number(text) });
        }} onBlur={() => { if (!valid) setContextDraft(null); }} />} />
    {!valid && <p role="alert">{tr('请输入不小于 512 的有效整数，或留空使用服务端设置。', 'Enter a valid integer of at least 512, or leave empty to follow server settings.')}</p>}
    {renderEstimate?.({ ...value, context_size: value.context_size ?? automaticContext ?? null }, valid, setDetectedSparse)}
    {model?.yarn_context_capacity && <SettingRow title="YaRN"
      detail={tr(`允许将上下文扩展至 ${model.yarn_context_capacity.toLocaleString()} tokens。`,
        `Allows up to ${model.yarn_context_capacity.toLocaleString()} tokens.`)}
      trailing={<input type="checkbox" aria-label="YaRN" disabled={disabled}
        checked={value.yarn_enabled ?? (policy?.model_yarn_enabled?.[model.name] === true)}
        onChange={event => patch({ yarn_enabled: event.target.checked })} />} />}
    {!supportsManual && !value.automatic && <p role="status">{tr('此模型的后端无法应用已保存的手动 KV 设置。请选择自动。', 'This backend cannot apply the saved manual KV settings. Select Automatic.')}</p>}
    {(supportsManual || !value.automatic) && <div className="model-load-advanced-heading">
      <button type="button" className="model-load-advanced-toggle" aria-expanded={expanded} aria-controls={id}
        onClick={() => setExpanded(open => !open)}>
        <CaretRightIcon size={15} aria-hidden="true" />{tr('高级', 'Advanced')}
      </button>
      <label><input type="checkbox" checked={value.automatic} disabled={disabled}
        onChange={event => { patch({ automatic: event.target.checked }); if (!event.target.checked) setExpanded(true); }} />{tr('自动', 'Automatic')}</label>
    </div>}
    {supportsManual && <div id={id} hidden={!expanded} className="model-load-advanced-body">
      <p>{native && sparse
        ? tr('兼容的 CUDA QSA 模型默认使用 INT8 KV，并允许冷 KV 写入 SSD。', 'Compatible CUDA QSA models default to INT8 KV with SSD spill for cold KV.')
        : tr('自动时使用服务端 KV 设置。', 'Automatic uses the server’s KV settings.')}</p>
      {!model && <div className="model-load-context-kinds" role="group" aria-label={tr('模型类型', 'Model type')}>
        <button type="button" aria-pressed={sparse} onClick={() => setKind('sparse')}>{tr('稀疏注意力模型', 'Sparse-attention models')}</button>
        <button type="button" aria-pressed={!sparse} onClick={() => setKind('full')}>{tr('非稀疏注意力模型', 'Other models')}</button>
      </div>}
      {sparse && <SettingRow title="SSD KV"
        detail={tr('显存和内存容纳不下的冷 KV 写入 SSD；长上下文可能变慢，并占用磁盘空间。',
          'Cold KV spills to SSD when VRAM and RAM are full; this can slow long contexts and use disk space.')}
        trailing={<input type="checkbox" aria-label="SSD KV" disabled={locked}
          checked={!value.automatic && value.ssd_kv}
          onChange={event => patch({ ssd_kv: event.target.checked, ...(event.target.checked ? {} : { ram_preallocated: true }) })} />} />}
      <SettingRow title={sparse ? tr('RAM 预分配', 'RAM preallocation') : tr('VRAM 预分配', 'VRAM preallocation')}
        detail={sparse
          ? tr('为显存预算之外的 KV 预留内存。关闭时会同时开启 SSD KV，以便内存不足时继续增长；SSD 空间不足会明确报错。',
            'Reserve RAM for KV beyond the VRAM budget. Turning this off also enables SSD KV for further growth; insufficient disk space produces an error.')
          : tr('加载时为目标上下文预留 KV 显存，关闭后按需分配。',
            'Reserve KV VRAM for the target context at load time. When off, allocate on demand.')}
        trailing={<input type="checkbox" aria-label={sparse ? tr('RAM 预分配', 'RAM preallocation') : tr('VRAM 预分配', 'VRAM preallocation')}
          disabled={locked} checked={value.automatic || (sparse ? value.ram_preallocated : value.vram_preallocated)}
          onChange={event => patch(sparse ? { ram_preallocated: event.target.checked, ...(!event.target.checked ? { ssd_kv: true } : {}) }
            : { vram_preallocated: event.target.checked })} />} />
      {native && sparse && <SettingRow title={tr('QSA KV 精度', 'QSA KV precision')}
        detail={tr('选择稀疏注意力原始 KV 的存储精度。', 'Choose the storage precision for sparse-attention KV.')}
        trailing={<select aria-label={tr('QSA KV 精度', 'QSA KV precision')} disabled={locked}
          value={value.automatic ? 'automatic' : value.qsa_mode ?? 'automatic'}
          onChange={event => patch({ qsa_mode: event.target.value as QsaCacheMode })}>
          <option value="automatic">{tr('自动', 'Automatic')}</option><option value="affine8">INT8</option>
          <option value="tq4">TQ4</option><option value="adaptive">{tr('自适应', 'Adaptive')}</option>
        </select>} />}
      {(!native || !sparse) && <SettingRow title={tr('默认 KV 量化档位', 'Default KV quantization')}
        detail={tr('适用于支持 TurboQuant 的模型。低精度节省 KV 空间，可能影响输出质量；Indexer Cache 和线性注意力递推状态保持原精度。不支持的模型使用原精度。',
          'Applies to models supporting TurboQuant. Lower precision saves KV space and may affect quality. Indexer caches and recurrent states retain their precision; unsupported models use native precision.')}
        trailing={<select aria-label={tr('默认 KV 量化档位', 'Default KV quantization')} disabled={locked}
          value={value.automatic ? 'automatic' : !value.kv_quantization.enabled ? 'off' : String(value.kv_quantization.bits)}
          onChange={event => patch({ kv_quantization: { algorithm: 'turboquant', enabled: event.target.value !== 'off',
            bits: event.target.value === 'off' ? value.kv_quantization.bits : Number(event.target.value) as KvQuantizationSettings['bits'] } })}>
          {value.automatic && <option value="automatic">{tr('自动', 'Automatic')}</option>}
          <option value="off">{tr('关闭（原精度）', 'Off (native precision)')}</option>
          {[2, 2.5, 3, 3.5, 4, 6, 8].map(bits => <option key={bits} value={bits}>{bits} bit</option>)}
        </select>} />}
    </div>}
  </section>;
}
