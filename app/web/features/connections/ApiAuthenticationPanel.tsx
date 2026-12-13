import { useEffect, useRef, useState } from 'react';
import { SettingRow } from '@shared/ui/display';
import { errorMessage } from '@shared/formatters';
import { useRuntime } from '../../app/RuntimeProvider';
import { getApiBaseUrl, getApiToken, setApiToken } from '../../shared/api/client';
import { runtimeApi, type RuntimeAuthenticationPolicy } from '../../shared/api/resources/runtime';
import { saveStudioCredential } from '../../studio';
import { useSettings } from '../settings/SettingsProvider';

export function ApiAuthenticationPanel() {
  const { tr } = useSettings();
  const { connectionRevision } = useRuntime();
  const [policy, setPolicy] = useState<RuntimeAuthenticationPolicy | null>(null);
  const [enabled, setEnabled] = useState(false);
  const [key, setKey] = useState('');
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState<{ error: boolean; text: string } | null>(null);
  const mounted = useRef(false);
  const pending = useRef(false);
  useEffect(() => {
    mounted.current = true;
    let disposed = false;
    setPolicy(null); setEnabled(false); setKey(''); setStatus(null);
    void runtimeApi.authenticationPolicy().then(value => {
      if (!disposed) { setPolicy(value); setEnabled(value.enabled); }
    }).catch(cause => {
      if (!disposed) setStatus({ error: true, text: errorMessage(cause, tr) });
    });
    return () => { disposed = true; mounted.current = false; };
  }, [connectionRevision]);

  async function apply() {
    if (pending.current || !policy || enabled === policy.enabled) return;
    const endpoint = getApiBaseUrl();
    const previous = getApiToken();
    const current = () => endpoint === getApiBaseUrl() && previous === getApiToken();
    let applied = false;
    pending.current = true; setSaving(true); setStatus(null);
    try {
      const accepted = await runtimeApi.configureAuthenticationPolicy(enabled);
      if (!current()) return;
      const next = accepted.enabled ? accepted.token || previous : '';
      setApiToken(next);
      applied = true;
      if (mounted.current) {
        setPolicy(accepted); setEnabled(accepted.enabled); setKey(accepted.token ?? '');
        setStatus({ error: false, text: tr('鉴权已应用，无需重载模型。', 'Authentication applied without reloading models.') });
      }
      await saveStudioCredential(next);
    } catch (cause) {
      if (mounted.current && endpoint === getApiBaseUrl() && (applied || current())) {
        if (!applied) { setEnabled(policy.enabled); setKey(''); }
        setStatus({ error: true, text: applied
          ? tr('鉴权已生效，但凭据未能保存。请保存下方密钥以便下次连接。', 'Authentication is enabled, but the credential could not be saved. Keep the key below for your next connection.')
          : errorMessage(cause, tr) });
      }
    } finally {
      pending.current = false;
      if (mounted.current) setSaving(false);
    }
  }

  return <>
    <SettingRow title={tr('鉴权', 'Authentication')}
      detail={tr('OpenAI 与 Anthropic API 共用；应用后立即生效，无需重载模型。', 'Shared by the OpenAI and Anthropic APIs; applies immediately without reloading models.')}
      trailing={<div className="server-row-actions">
        <select aria-label={tr('鉴权', 'Authentication')} disabled={!policy || saving} value={enabled ? 'api-key' : 'none'}
          onChange={event => { setEnabled(event.target.value === 'api-key'); setKey(''); setStatus(null); }}>
          <option value="none">{tr('无', 'None')}</option><option value="api-key">API Key</option>
        </select>
        <button type="button" disabled={!policy || saving || enabled === policy.enabled} onClick={() => void apply()}>
          {saving ? tr('应用中…', 'Applying…') : tr('应用鉴权', 'Apply authentication')}
        </button>
      </div>} />
    {enabled && <SettingRow title="API Key"
      detail={tr('启用后由服务生成密钥，仅显示一次，请妥善保存。', 'The service generates a key when enabled. It is shown once; keep it somewhere safe.')}
      trailing={<input aria-label="API Key" className="server-wide-input" type="password" autoComplete="new-password" spellCheck={false}
        readOnly value={key}
        placeholder={policy?.enabled && policy.has_key ? tr('已设置', 'Configured') : tr('启用后生成', 'Generated when enabled')}
        onFocus={event => event.target.select()} />} />}
    {status && <p className="server-apply-state" role={status.error ? 'alert' : 'status'}>{status.text}</p>}
  </>;
}
