import { Switch } from '../../primitives/Switch';
import { isLoopbackHost, LISTENER_HOSTS, type ListenerHost } from '@contracts/rules/network';
import type { Translate } from '../../primitives/presentation';
import type { ListenerChange } from '@contracts/services';
import { useState } from 'react';
import { SettingRow } from '../../primitives/display';
import { ApiAuthenticationControls } from './ApiAuthenticationControls';

interface HostProps {
  listener: { host: string; configuredHost?: string; hostOverride?: string };
  disabled: boolean;
  changeHost: (host: ListenerHost) => void;
  tr: Translate;
}

export function ApiHostControl({ listener, disabled, changeHost, tr }: HostProps) {
  const host = listener.configuredHost ?? listener.host;
  const label = tr('允许其他设备访问', 'Allow access from other devices');
  const external = !isLoopbackHost(host);
  const detail =
    host !== listener.host
      ? tr(
          `已保存 ${host}，手动重启服务后生效。`,
          `Saved ${host}. Restart the service manually to use it.`,
        )
      : tr(
          '开启后监听所有 IPv4 网卡 (0.0.0.0)，需要 API Key 鉴权。',
          'Listening on all IPv4 interfaces (0.0.0.0) requires API key authentication.',
        );
  const override = listener.hostOverride
    ? tr('重启时请移除 --host 参数。', ' Remove --host on restart to use this setting.')
    : '';
  return (
    <SettingRow
      title={label}
      detail={
        tr(`当前监听 ${listener.host}。`, `Listening on ${listener.host}. `) + detail + override
      }
      trailing={
        <Switch
          label={label}
          checked={external}
          disabled={disabled}
          onCheckedChange={(checked) => {
            changeHost(checked ? LISTENER_HOSTS[1] : LISTENER_HOSTS[0]);
          }}
        />
      }
    />
  );
}

interface ApiListenerControlsProps {
  value?: {
    host: string;
    configuredHost: string;
    port: number;
    configuredPort?: number;
    openai_base_url: string;
    authentication: { enabled: boolean; environment?: boolean };
  };
  disabled: boolean;
  configureListener: (change: ListenerChange) => Promise<unknown>;
  configureAuthentication: (
    enabled: boolean,
    apiKey?: string,
  ) => Promise<{ enabled: boolean; token?: string } | null>;
  tr: Translate;
}

export function ApiListenerControls({
  value,
  disabled,
  configureListener,
  configureAuthentication,
  tr,
}: ApiListenerControlsProps) {
  const saved = value?.configuredPort ?? value?.port;
  const [port, setPort] = useState(String(saved ?? ''));
  const [busy, setBusy] = useState(false),
    [message, setMessage] = useState(''),
    [error, setError] = useState('');
  const [previous, setPrevious] = useState(saved);
  if (previous !== saved) {
    setPrevious(saved);
    setPort(String(saved ?? ''));
  }
  const blocked = disabled || busy || !value;
  const valid = Number.isInteger(Number(port)) && Number(port) >= 1 && Number(port) <= 65535;
  async function apply(change: ListenerChange, retained: string | undefined) {
    if (blocked) return;
    setBusy(true);
    setError('');
    setMessage('');
    try {
      if (await configureListener(change))
        setMessage(
          retained ??
            tr(
              '设置已保存，手动重启服务后生效。',
              'Settings saved. Restart the service manually to use them.',
            ),
        );
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  }
  function applyHost(host: ListenerHost) {
    void apply(
      { host },
      host === value?.host
        ? tr('已保留当前监听地址。', 'The current address is retained.')
        : undefined,
    );
  }
  function applyPort(next: number) {
    if (!valid || next === saved) return;
    return apply(
      next,
      next === value?.port ? tr('已保留当前端口。', 'The current port is retained.') : undefined,
    );
  }
  return (
    <>
      <SettingRow
        title={tr('OpenAI 端口', 'OpenAI port')}
        detail={value?.openai_base_url ?? ''}
        trailing={
          <form
            className="server-row-actions"
            onSubmit={(event) => {
              event.preventDefault();
              void applyPort(Number(port));
            }}
          >
            <input
              className="server-number-input"
              aria-label={tr('OpenAI 端口', 'OpenAI port')}
              type="number"
              min={1}
              max={65535}
              value={port}
              disabled={blocked}
              onChange={(event) => {
                setPort(event.target.value);
                setMessage('');
              }}
            />
            <button type="submit" disabled={blocked || !valid || Number(port) === saved}>
              {tr('保存', 'Save')}
            </button>
          </form>
        }
      />
      <SettingRow
        title={tr('Anthropic 端口', 'Anthropic port')}
        detail={tr(
          '与 OpenAI 共用端口。手动重启服务后新端口生效。',
          'Shares the OpenAI port. Restart the service manually to use a new port.',
        )}
        trailing={null}
      />
      {value && (
        <ApiHostControl listener={value} disabled={blocked} changeHost={applyHost} tr={tr} />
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
      <ApiAuthenticationControls
        policy={value?.authentication}
        disabled={blocked}
        configure={configureAuthentication}
        tr={tr}
      />
    </>
  );
}
