import type { AliasServices } from '@contracts/services';
import { useEffectEvent, useEffect, useRef, useState, type ReactNode } from 'react';
import { useSharedDisplay } from '../../primitives/presentation';
import { modelAliasPattern } from '@contracts/format/model-aliases';
import { errorMessage } from '@contracts/format/numbers';

interface ModelAliasMappingViewProps {
  models: string[];
  selectedModel: string;
  services: AliasServices;
  connectionScope: () => () => boolean;
  notify: (message: string) => void;
  writeBlocked?: boolean;
  externalError?: ReactNode;
}

export function ModelAliasMappingView({
  models,
  selectedModel,
  services,
  connectionScope,
  notify,
  writeBlocked = false,
  externalError,
}: ModelAliasMappingViewProps) {
  const { tr, Dialog } = useSharedDisplay();
  const [open, setOpen] = useState(false);
  const [aliases, setAliases] = useState<Record<string, string>>({});
  const [ready, setReady] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [applied, setApplied] = useState<Record<string, string>>({});
  const trigger = useRef<HTMLButtonElement>(null);
  function accept(result: { aliases: Record<string, string> }) {
    setApplied(result.aliases);
    setAliases(result.aliases);
    setReady(true);
  }
  const modelKey = JSON.stringify(models);
  const [source, setSource] = useState(modelKey);
  if (source !== modelKey) {
    setSource(modelKey);
    setReady(false);
    setError('');
  }
  const readAliases = useEffectEvent(() => services.modelAliases());
  const failed = useEffectEvent((cause: unknown) => setError(errorMessage(cause, tr)));
  useEffect(() => {
    let disposed = false;
    void readAliases()
      .then((result) => {
        if (!disposed) accept(result);
      })
      .catch((cause) => {
        if (!disposed) failed(cause);
      });
    return () => {
      disposed = true;
    };
  }, [modelKey]);
  async function save() {
    const normalized = Object.entries(aliases)
      .filter(([name, alias]) => alias.trim() && alias.trim() !== name)
      .map(([name, alias]) => [name, alias.trim()] as const);
    const invalid = normalized.some(([, alias]) => !modelAliasPattern.test(alias));
    const duplicate =
      new Set(normalized.map(([, alias]) => alias)).size !== normalized.length ||
      normalized.some(([, alias]) => models.includes(alias));
    if (invalid || duplicate) {
      setAliases(applied);
      setError(
        invalid
          ? tr(
              '模型别名最多 128 个字符，以字母、数字或下划线开头，还可包含 . / : -。',
              'Use up to 128 letters, numbers or underscores. After the first character you can also use . / : -',
            )
          : tr(
              '模型别名不能重复，也不能与其它模型的名称相同。',
              'Model aliases must be unique and cannot match another model’s name.',
            ),
      );
      return;
    }
    const current = connectionScope();
    setSaving(true);
    setError('');
    try {
      let message = '';
      try {
        const result = await services.configureModelAliases(aliases);
        if (!current()) return;
        if (result) {
          accept(result);
          setOpen(false);
          notify(tr('别名映射已保存', 'Alias mapping saved'));
          return;
        }
      } catch (cause) {
        if (!current()) return;
        message = errorMessage(cause, tr);
      }
      // A failed save can have already removed or reassigned some keys.
      try {
        const fresh = await services.modelAliases();
        if (current()) accept(fresh);
      } catch (cause) {
        message = [message, errorMessage(cause, tr)].filter(Boolean).join(' ');
      }
      if (current()) setError(message);
    } finally {
      if (current()) setSaving(false);
    }
  }
  const names = [...new Set([...models, ...Object.keys(aliases)])];
  return (
    <>
      <strong title={selectedModel}>
        {applied[selectedModel] || selectedModel || tr('尚未加载', 'Not loaded')}
      </strong>
      <button
        ref={trigger}
        disabled={!ready || writeBlocked}
        onClick={() => {
          setOpen(true);
        }}
        type="button"
      >
        {tr('别名映射', 'Alias mapping')}
      </button>
      {!open && error && <p role="alert">{error}</p>}
      <Dialog
        open={open}
        onOpenChange={setOpen}
        title={tr('别名映射', 'Alias mapping')}
        closeLabel={tr('关闭', 'Close')}
        description={tr(
          '为 OpenAI 兼容端点设置模型 ID，留空使用原模型名。',
          'Set model IDs for OpenAI-compatible endpoints. Leave blank to use the original name.',
        )}
        className="model-alias-dialog"
        returnFocusRef={trigger}
      >
        <div className="model-alias-list">
          {names.map((name) => (
            <label key={name}>
              <span title={name}>{name}</span>
              <input
                aria-label={`${name} ${tr('别名', 'alias')}`}
                placeholder={name}
                disabled={saving || writeBlocked}
                maxLength={128}
                value={aliases[name] || ''}
                onChange={(event) => {
                  setAliases((current) => ({ ...current, [name]: event.target.value }));
                }}
              />
            </label>
          ))}
        </div>
        {externalError}
        {error && (
          <p className="server-apply-state" role="alert">
            {error}
          </p>
        )}
        <footer>
          <button
            disabled={saving || writeBlocked || !names.length}
            onClick={() => void save()}
            type="button"
          >
            {saving ? tr('保存中…', 'Saving…') : tr('保存', 'Save')}
          </button>
        </footer>
      </Dialog>
    </>
  );
}
