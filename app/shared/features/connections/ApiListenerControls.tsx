import { useEffect, useState } from 'react';
import { SettingRow } from '@shared/ui/display';
import { ApiAuthenticationControls } from './ApiAuthenticationControls';

interface ApiListenerControlsProps {
  value?: {
    port: number;
    configuredPort?: number;
    openai_base_url: string;
    authentication: { enabled: boolean; environment?: boolean };
  };
  disabled: boolean;
  configureListener(port: number): Promise<unknown>;
  configureAuthentication(enabled: boolean, apiKey?: string): Promise<{ enabled: boolean; token?: string } | null>;
  tr(zh: string, en: string): string;
}

export function ApiListenerControls({
  value, disabled, configureListener, configureAuthentication, tr,
}: ApiListenerControlsProps) {
  const saved = value?.configuredPort ?? value?.port;
  const [port, setPort] = useState('');
  const [busy, setBusy] = useState(false), [message, setMessage] = useState(''), [error, setError] = useState('');
  useEffect(() => { setPort(String(saved ?? '')); }, [saved]);
  const blocked = disabled || busy || !value;
  const valid = Number.isInteger(Number(port)) && Number(port) >= 1 && Number(port) <= 65535;
  async function apply() {
    if (blocked || !valid || Number(port) === saved) return;
    setBusy(true); setError(''); setMessage('');
    try {
      if (await configureListener(Number(port))) setMessage(tr('端口已保存。', 'Port saved.'));
    } catch (cause) { setError(cause instanceof Error ? cause.message : String(cause)); }
    finally { setBusy(false); }
  }
  return <>
    <SettingRow title={tr('OpenAI 端口', 'OpenAI port')} detail={value?.openai_base_url ?? ''}
      trailing={<form className="server-row-actions" onSubmit={event => { event.preventDefault(); void apply(); }}>
        <input className="server-number-input" aria-label={tr('OpenAI 端口', 'OpenAI port')} type="number" min={1} max={65535} value={port} disabled={blocked} onChange={event => { setPort(event.target.value); setMessage(''); }} />
        <button type="submit" disabled={blocked || !valid || Number(port) === saved}>{tr('保存', 'Save')}</button>
      </form>} />
    <SettingRow title={tr('Anthropic 端口', 'Anthropic port')}
      detail={tr('与 OpenAI 共用端口。手动重启服务后新端口生效。', 'Shares the OpenAI port. Restart the service manually to use a new port.')} trailing={null} />
    {message && <p className="server-apply-state" role="status">{message}</p>}{error && <p className="server-apply-state" role="alert">{error}</p>}
    <ApiAuthenticationControls policy={value?.authentication} disabled={blocked} configure={configureAuthentication} tr={tr} />
  </>;
}
