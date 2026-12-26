import { useState } from 'react';
import { useSharedDisplay } from '@shared/presentation';
import { SectionLabel, SettingRow, TMPanel } from '@shared/ui/display';
import type { ModelArtifact, RuntimeInstance } from '@shared/types/api';
import type { ModelDraftSelection } from '@shared/types/catalog';
import { draftSelectionFromValue, draftSelectionValue } from './draftSelection';

export const flashNextDraft = {
  repo_id: 'incoai/Qwen3.8-Flash-Next-DFlash2',
  revision: 'a22a1744e85c17364dcc54a6a420af7135d4c7f6',
  destination: 'huggingface/incoai/Qwen3.8-Flash-Next-DFlash2',
  include: ['config.json', 'model.safetensors'],
};

function draftTarget(architecture: string, backend?: string) {
  if (backend && backend !== 'cuda' && backend !== 'metal') return;
  if (architecture.startsWith('qwen4_exp')) return 'Qwen3.8-Flash-Next';
  if (backend === 'cuda' && architecture === 'inkling2_loop') return 'Inkling 2 Mini';
  if (backend === 'cuda' && architecture === 'hy_v4_flash') return 'Hy4 Flash';
}

interface MtpAccelerationControlsProps {
  model: ModelArtifact;
  artifacts: ModelArtifact[];
  instance?: RuntimeInstance;
  selection: ModelDraftSelection;
  disabled?: boolean;
  downloadPending?: boolean;
  backend?: string;
  serviceEnabled?: boolean;
  onDownload: () => Promise<unknown>;
  onChange: (selection: ModelDraftSelection) => void;
  onToggle?: (enabled: boolean) => Promise<unknown>;
  tr: (zh: string, en: string) => string;
}

export function MtpAccelerationControls({
  model,
  artifacts,
  instance,
  selection,
  disabled,
  downloadPending,
  backend,
  serviceEnabled,
  onDownload,
  onChange,
  onToggle,
  tr,
}: MtpAccelerationControlsProps) {
  const { Switch } = useSharedDisplay();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  if (model.structured_decisions || (model.asset_kind && model.asset_kind !== 'model')) return null;
  const target = draftTarget(model.architecture, backend);
  const heads = artifacts.filter(
    (item) =>
      item.complete &&
      ((item.asset_kind === 'mtp' &&
        model.format === 'gguf' &&
        !model.has_native_mtp &&
        (!artifacts.some((owner) => owner.mtp_ids?.includes(item.id)) ||
          model.mtp_ids?.includes(item.id))) ||
        (item.asset_kind === 'dflash2' &&
          (!target || item.dflash2_target?.toLowerCase() === target.toLowerCase()))),
  );
  const value = draftSelectionValue(selection);
  const busy = Boolean(disabled || pending || downloadPending);
  async function run(action: () => Promise<unknown>) {
    if (busy) return;
    setPending(true);
    setError('');
    try {
      await action();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setPending(false);
    }
  }
  return (
    <>
      <SectionLabel title={tr('MTP 加速', 'MTP acceleration')} />
      <TMPanel className="mtp-acceleration-panel">
        <SettingRow
          title={tr('草稿头', 'Draft head')}
          detail={
            value === 'none'
              ? tr('不加载草稿头，使用普通解码。', 'No draft head; use ordinary decoding.')
              : value === 'builtin'
                ? tr(
                    '使用主模型自带的草稿头；没有则使用普通解码。',
                    'Use the model’s built-in head, or ordinary decoding if absent.',
                  )
                : tr('与主模型一起加载。', 'Loads together with the model.')
          }
          trailing={
            <div className="mtp-head-selection">
              <select
                aria-label={tr('草稿头', 'Draft head')}
                value={value}
                disabled={busy || Boolean(instance)}
                onChange={(event) => {
                  onChange(draftSelectionFromValue(event.target.value));
                }}
              >
                <option value="builtin">{tr('模型内置（默认）', 'Built-in (default)')}</option>
                <option value="none">{tr('无', 'None')}</option>
                {heads.map((head) => (
                  <option
                    key={head.id}
                    value={`${head.asset_kind === 'mtp' ? 'mtp' : 'draft'}:${head.id}`}
                  >
                    {head.name}
                  </option>
                ))}
              </select>
              {target === 'Qwen3.8-Flash-Next' && (
                <button
                  type="button"
                  className="mtp-download-link"
                  disabled={busy}
                  onClick={() => void run(onDownload)}
                >
                  {tr('下载 DFlash2', 'Download DFlash2')}
                </button>
              )}
            </div>
          }
        />
        {instance?.mtp_available && onToggle && (
          <SettingRow
            title={tr('启用 MTP 加速', 'Enable MTP acceleration')}
            detail={
              serviceEnabled === false ? tr('服务 MTP 总开关已关闭。', 'Service MTP is off.') : ''
            }
            trailing={
              <Switch
                label={tr('启用 MTP 加速', 'Enable MTP acceleration')}
                checked={instance.mtp_enabled !== false}
                disabled={busy}
                onCheckedChange={(enabled) => void run(() => onToggle(enabled))}
              />
            }
          />
        )}
        {error && <p role="alert">{error}</p>}
      </TMPanel>
    </>
  );
}
