import { useRef, useState } from 'react';
import { SettingRow } from '../../primitives/display';
import { errorMessage } from '@contracts/format/numbers';
import type { Translate } from '../../primitives/presentation';

interface Props {
  policy?: { enabled: boolean; environment?: boolean } | null;
  disabled?: boolean;
  configure: (
    enabled: boolean,
    apiKey?: string,
  ) => Promise<{ enabled: boolean; token?: string } | null>;
  tr: Translate;
}

export function ApiAuthenticationControls({ policy, disabled, configure, tr }: Props) {
  const [selection, setSelection] = useState<boolean>();
  const enabled = selection ?? policy?.enabled ?? false;
  const [key, setKey] = useState('');
  const [issued, setIssued] = useState('');
  const [visible, setVisible] = useState(false);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const pending = useRef(false);
  const [saved, setSaved] = useState(policy?.enabled);
  if (saved !== policy?.enabled) {
    setSaved(policy?.enabled);
    setSelection(undefined);
  }
  const blocked = disabled || !policy || policy.environment || saving;
  const changed = enabled !== policy?.enabled || (enabled && key !== '' && key !== issued);

  async function apply() {
    if (blocked || pending.current || !changed) return;
    pending.current = true;
    setSaving(true);
    setError('');
    setMessage('');
    try {
      const result = await configure(enabled, enabled && key ? key : undefined);
      if (!result) {
        setSelection(undefined);
        return;
      }
      setSelection(result.enabled);
      setKey(result.token ?? '');
      setIssued(result.token ?? '');
      setVisible(false);
      setMessage(
        result.token
          ? tr(
              '密钥已生成，离开页面前请显示并保存密钥。',
              'Key generated. Reveal and save it before leaving this page.',
            )
          : tr('鉴权已应用，无需重载模型。', 'Authentication applied without reloading models.'),
      );
    } catch (cause) {
      setSelection(undefined);
      setError(errorMessage(cause, tr));
    } finally {
      pending.current = false;
      setSaving(false);
    }
  }

  return (
    <>
      <SettingRow
        title={tr('鉴权', 'Authentication')}
        detail={
          policy?.environment
            ? tr('密钥由服务环境变量管理。', 'The server environment manages this key.')
            : tr(
                'OpenAI 与 Anthropic API 共用，应用后立即生效。',
                'Shared by the OpenAI and Anthropic APIs. Changes take effect immediately.',
              )
        }
        trailing={
          <div className="server-row-actions">
            <select
              aria-label={tr('鉴权', 'Authentication')}
              disabled={blocked}
              value={enabled ? 'api-key' : 'none'}
              onChange={(event) => {
                setSelection(event.target.value === 'api-key');
                setKey('');
                setIssued('');
                setVisible(false);
                setError('');
                setMessage('');
              }}
            >
              <option value="none">{tr('无', 'None')}</option>
              <option value="api-key">API Key</option>
            </select>
            <button type="button" disabled={blocked || !changed} onClick={() => void apply()}>
              {saving ? tr('应用中…', 'Applying…') : tr('应用鉴权', 'Apply authentication')}
            </button>
          </div>
        }
      />
      {enabled && !policy?.environment && (
        <SettingRow
          title="API Key"
          detail={
            policy?.enabled
              ? tr(
                  '输入新密钥并应用后，旧密钥立即失效。',
                  'Applying a new key invalidates the previous key immediately.',
                )
              : tr(
                  '输入自定义密钥，留空则自动生成。',
                  'Enter your own key or leave blank to generate one.',
                )
          }
          trailing={
            <div className="server-row-actions">
              <input
                aria-label="API Key"
                className="server-wide-input"
                type={visible ? 'text' : 'password'}
                autoComplete="new-password"
                spellCheck={false}
                disabled={blocked}
                value={key}
                placeholder={
                  policy?.enabled
                    ? tr('已设置', 'Configured')
                    : tr('留空自动生成', 'Generate automatically')
                }
                onChange={(event) => {
                  setKey(event.target.value);
                  setMessage('');
                  setError('');
                }}
                onFocus={(event) => {
                  event.target.select();
                }}
              />
              <button
                type="button"
                disabled={!key}
                onClick={() => {
                  setVisible(!visible);
                }}
              >
                {visible ? tr('隐藏密钥', 'Hide key') : tr('显示密钥', 'Show key')}
              </button>
            </div>
          }
        />
      )}
      {message && (
        <p className="server-apply-state" role="status">
          {message}
        </p>
      )}
      {error && (
        <p className="server-apply-state" role="alert">
          {error}
        </p>
      )}
    </>
  );
}
