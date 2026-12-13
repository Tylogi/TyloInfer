import { useEffect, useState } from 'react';
import { SettingRow } from '@shared/ui/display';

export function ApiListenerControls({ value, disabled, configureListener, configureAuthentication, tr }: {
  value?: { port: number; openai_base_url: string; authentication: { enabled: boolean; environment?: boolean } };
  disabled: boolean; configureListener(port: number): Promise<unknown>;
  configureAuthentication(enabled: boolean): Promise<{ enabled: boolean; token?: string } | null>;
  tr(zh: string, en: string): string;
}) {
  const [port, setPort] = useState(''), [enabled, setEnabled] = useState(false), [key, setKey] = useState('');
  const [busy, setBusy] = useState(false), [message, setMessage] = useState(''), [error, setError] = useState('');
  useEffect(() => { setPort(value ? String(value.port) : ''); }, [value?.port]);
  useEffect(() => { setEnabled(value?.authentication.enabled ?? false); }, [value?.authentication.enabled]);
  const blocked = disabled || busy || !value;
  const valid = Number.isInteger(Number(port)) && Number(port) >= 1 && Number(port) <= 65535;
  async function apply(kind: 'port' | 'authentication') {
    if (blocked) return;
    setBusy(true); setError(''); setMessage('');
    try {
      const result = kind === 'port' ? await configureListener(Number(port)) : await configureAuthentication(enabled);
      if (!result) return;
      if (kind === 'authentication') setKey((result as { token?: string }).token ?? '');
      setMessage(tr('已应用，无需重载模型。', 'Applied without reloading models.'));
    } catch (cause) { setError(cause instanceof Error ? cause.message : String(cause)); }
    finally { setBusy(false); }
  }
  return <>
    <SettingRow title={tr('OpenAI 端口', 'OpenAI port')} detail={value?.openai_base_url ?? ''}
      trailing={<form className="server-row-actions" onSubmit={event => { event.preventDefault(); if (valid && Number(port) !== value?.port) void apply('port'); }}>
        <input className="server-number-input" aria-label={tr('OpenAI 端口', 'OpenAI port')} type="number" min={1} max={65535} value={port} disabled={blocked} onChange={event => setPort(event.target.value)} />
        <button type="submit" disabled={blocked || !valid || Number(port) === value?.port}>{tr('应用', 'Apply')}</button>
      </form>} />
    <SettingRow title={tr('Anthropic 端口', 'Anthropic port')}
      detail={tr('与 OpenAI 共用端口，接口为 /v1/messages。', 'Shares the OpenAI port at /v1/messages.')} trailing={null} />
    <SettingRow title={tr('鉴权', 'Authentication')} detail={tr('OpenAI 与 Anthropic API 共用；不影响 Agent 内部连接。', 'Shared by the OpenAI and Anthropic APIs; the Agent connection stays active.')}
      trailing={<div className="server-row-actions"><select aria-label={tr('鉴权', 'Authentication')} disabled={blocked || value?.authentication.environment} value={enabled ? 'api-key' : 'none'}
        onChange={event => { setEnabled(event.target.value === 'api-key'); setKey(''); }}>
        <option value="none">{tr('无', 'None')}</option><option value="api-key">API Key</option></select>
        <button disabled={blocked || value?.authentication.environment || enabled === value?.authentication.enabled} onClick={() => void apply('authentication')}>{tr('应用鉴权', 'Apply authentication')}</button></div>} />
    {enabled && <SettingRow title="API Key" detail={tr('启用后生成密钥，仅显示一次，请保存。', 'A key is generated when enabled and shown once. Keep it safe.')}
      trailing={<input aria-label="API Key" className="server-wide-input" type="password" readOnly autoComplete="off" value={key} placeholder={tr('已设置', 'Configured')} onFocus={event => event.target.select()} />} />}
    {message && <p className="server-apply-state" role="status">{message}</p>}{error && <p className="server-apply-state" role="alert">{error}</p>}
  </>;
}
