import type { StudioConfig } from '@contracts/desktop/studio';
import {
  type ListenerHost,
  LOOPBACK_HOST,
  isHttpUrl,
  clientOriginForListener,
  DEFAULT_STUDIO_PORT,
  isLoopbackHost,
} from '@contracts/rules/network';
import { useEffect, useRef, useState } from 'react';
import { Icon, ScreenHeader, SectionLabel, SettingRow, TMPanel } from '@ui/primitives/display';
import type { RuntimeListener } from '@contracts/api';
import { errorMessage } from '@contracts/format/numbers';
import {
  configureStudio,
  isStudio,
  saveStudioCredential,
  studioCredential,
} from '../../platform/studio';
import { useRuntime } from '../../app/RuntimeProvider';
import { runtimeModelNames } from '@ui/features/runtime/modelSelection';
import { runtimeApi } from '../../api/resources/runtime';
import { getApiBaseUrl, getApiToken, setApiToken, setBrowserServiceUrl } from '../../api/client';
import { useSettings } from '../settings/SettingsProvider';
import { RemoteRoutingPanel } from './RemoteRoutingPanel';
import { PrefixCacheSettingsPanel } from './PrefixCacheSettingsPanel';
import { ModelAliasMapping } from './ModelAliasMapping';
import { InferencePolicyPanel } from './InferencePolicyPanel';
import { OptimizationPackages } from './OptimizationPackages';
import { ApiHostControl } from '@ui/features/connections/ApiListenerControls';
import { ApiAuthenticationPanel } from './ApiAuthenticationPanel';
import { toast } from '../../stores/toastStore';
import { ServerConnectionPage } from '../../app/ServerConnectionPage';
import { serverCapabilities } from '@contracts/api/capabilities';
import '@ui/styles/configuration-layout.css';

function browserConfig(): StudioConfig {
  const address = getApiBaseUrl() || window.location.origin;
  const url = new URL(address);
  return {
    mode: isLoopbackHost(url.hostname) ? 'local' : 'remote',
    remote_url: address,
    local_service_port: Number(url.port) || (url.protocol === 'https:' ? 443 : 80),
  };
}

/** Configure supported authentication and connections without probing unavailable native settings. */
export function ConnectionsPage() {
  const { tr } = useSettings();
  const {
    runtime,
    connectionRevision,
    models,
    instances,
    selectedModel,
    studio,
    setStudio,
    reloadService,
  } = useRuntime();
  const capabilities = serverCapabilities();
  const localEditable =
    isStudio() &&
    studio?.config.mode === 'local' &&
    studio.connection !== 'external' &&
    studio.connection !== 'confirmation_required';
  const [draft, setDraft] = useState<StudioConfig>(() => studio?.config ?? browserConfig());
  const [listener, setListener] = useState<RuntimeListener>();
  const [listenerRevision, setListenerRevision] = useState(connectionRevision);
  if (listenerRevision !== connectionRevision) {
    setListenerRevision(connectionRevision);
    setListener(undefined);
  }
  const listeningPort = listener?.port;
  const configurable = studio ? localEditable : listener?.configurable;
  const [token, setToken] = useState('');
  const [credentialWritable, setCredentialWritable] = useState(false);
  const [busy, setBusy] = useState(false);
  const [applyState, setApplyState] = useState<{ error: boolean; text: string } | null>(null);
  const [section, setSection] = useState('general');
  const [visited, setVisited] = useState(['general']);
  const applying = useRef(false);
  const applied = useRef(draft);
  const reconnectFailed = useRef(false);
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  useEffect(() => {
    if (studio && !applying.current) {
      setDraft(studio.config);
      applied.current = studio.config;
      if (studio.reachable) reconnectFailed.current = false;
    }
    let active = true;
    void runtimeApi
      .runtimeListener()
      .then((listener) => {
        if (!active) return;
        setListener(listener);
        if (!studio && applied.current.mode === 'local') {
          applied.current = { ...applied.current, local_service_port: listener.configuredPort };
          setDraft(applied.current);
        }
      })
      .catch(() => {
        if (active) setListener(undefined);
      });
    return () => {
      active = false;
    };
  }, [studio, connectionRevision]);
  useEffect(() => {
    let disposed = false;
    void studioCredential()
      .then((value) => {
        if (!disposed) setToken(value ?? '');
      })
      .catch((cause) => {
        if (!disposed) {
          toast.error(errorMessage(cause, tr));
        }
      });
    return () => {
      disposed = true;
    };
  }, [tr]);
  const active = Boolean(studio?.reachable ?? runtime);
  const modelNames = runtimeModelNames(models, instances);

  /** Apply connection settings through the launcher or native listener API. */
  async function apply(draft: StudioConfig, host?: ListenerHost) {
    if (applying.current) return;
    if (
      !host &&
      JSON.stringify(draft) === JSON.stringify(applied.current) &&
      !credentialWritable &&
      !reconnectFailed.current
    )
      return;
    const endpoint = getApiBaseUrl();
    let credential = getApiToken();
    const current = () => getApiBaseUrl() === endpoint && getApiToken() === credential;
    applying.current = true;
    setBusy(true);
    setApplyState({ error: false, text: tr('正在应用…', 'Applying…') });
    try {
      if (host) {
        const saved = await runtimeApi.configureRuntimeListener({ host });
        if (!mounted.current || !current()) return;
        setListener((current) => current && { ...current, configuredHost: saved.host });
        setApplyState({
          error: false,
          text:
            saved.host === listener?.host
              ? tr('已保留当前监听地址。', 'The current address is retained.')
              : tr(
                  '监听地址已保存，手动重启服务后生效。',
                  'Address saved. Restart the service manually to use it.',
                ),
        });
        return;
      }
      if (
        draft.mode === 'local' &&
        (!Number.isInteger(draft.local_service_port) ||
          draft.local_service_port < 1 ||
          draft.local_service_port > 65535)
      ) {
        throw new Error(
          tr('端口必须为 1–65535 的整数', 'Port must be an integer between 1 and 65535'),
        );
      }
      if (draft.mode === 'local' && applied.current.mode === 'local') {
        if (draft.local_service_port !== applied.current.local_service_port) {
          if (isStudio()) {
            const status = await configureStudio(draft);
            if (!current()) return;
            setStudio(status);
            if (
              status.connection !== 'managed' ||
              status.service_url !== studio?.service_url ||
              status.server?.server !== studio?.server?.server
            ) {
              applied.current = status.config;
              setDraft(status.config);
              setApplyState(
                status.connection_error ? { error: true, text: status.connection_error } : null,
              );
              if (status.reachable) await reloadService();
              return;
            }
          } else {
            const saved = await runtimeApi.configureRuntimeListener(draft.local_service_port);
            if (!current()) return;
            setListener((previous) => previous && { ...previous, configuredPort: saved.port });
            draft = { ...draft, local_service_port: saved.port };
            setDraft(draft);
          }
        }
        applied.current = draft;
        setApplyState({
          error: false,
          text:
            draft.local_service_port === listeningPort
              ? tr('已保留当前端口。', 'The current port is retained.')
              : tr(
                  '端口已保存，手动重启服务后生效。',
                  'Port saved. Restart the service manually to use it.',
                ),
        });
        return;
      }
      if (isStudio()) {
        const status = await configureStudio(draft);
        if (!current()) return;
        if (status.connection === 'incompatible' || status.config.mode !== draft.mode) {
          setStudio(status);
          applied.current = status.config;
          setDraft(status.config);
          reconnectFailed.current = false;
          setApplyState(
            status.connection_error ? { error: true, text: status.connection_error } : null,
          );
          return;
        }
        if (credentialWritable) {
          await saveStudioCredential(token);
          if (!current()) return;
        }
      } else {
        let address = draft.remote_url.trim().replace(/\/+$/, '').replace(/\/v1$/, '');
        if (draft.mode === 'local') {
          address = clientOriginForListener(LOOPBACK_HOST, draft.local_service_port);
        } else {
          if (!URL.canParse(address)) {
            const example = clientOriginForListener(LOOPBACK_HOST, DEFAULT_STUDIO_PORT);
            throw new Error(
              tr(
                `请输入完整的 HTTP 或 HTTPS 服务地址，例如 ${example}。`,
                `Enter a full HTTP or HTTPS service URL, such as ${example}.`,
              ),
            );
          }
          if (!isHttpUrl(address)) {
            throw new Error(
              tr(
                '请输入不含凭据的 HTTP 或 HTTPS 服务地址',
                'Enter an HTTP or HTTPS service URL without credentials',
              ),
            );
          }
        }
        if (!capabilities.runtimeConfiguration) {
          const page = new URL(address);
          if (page.pathname !== '/') {
            throw new Error(
              tr(
                '网页连接仅支持服务根地址（可带 /v1），当前不支持路径前缀。',
                'Web connections require a server root URL (optionally ending in /v1). Path prefixes are not supported.',
              ),
            );
          }
          if (page.origin !== window.location.origin) {
            page.pathname = window.location.pathname;
            window.location.assign(page.toString());
          } else {
            applied.current = draft;
            setApplyState(null);
          }
          return;
        }
        setBrowserServiceUrl(address);
        if (credentialWritable) {
          setApiToken(token);
          credential = token.trim();
        }
      }
      const reconnected = await reloadService();
      if (mounted.current && reconnected) {
        applied.current = draft;
        reconnectFailed.current = false;
        setCredentialWritable(false);
        setApplyState({
          error: false,
          text: tr('已应用，无需重载模型', 'Applied without reloading models'),
        });
      } else if (mounted.current) {
        reconnectFailed.current = true;
        setApplyState({
          error: true,
          text: tr(
            '设置已应用，但连接失败，请检查地址和凭据',
            'Settings applied, but reconnection failed. Check the address and credentials.',
          ),
        });
      }
    } catch (cause) {
      if (mounted.current && current()) {
        setDraft(applied.current);
        setApplyState({ error: true, text: errorMessage(cause, tr) });
      }
    } finally {
      applying.current = false;
      if (mounted.current) setBusy(false);
    }
  }

  const sections: [string, string][] = [
    ['general', tr('常用', 'General')],
    ['cache', tr('缓存', 'Cache')],
    ['optimizations', tr('优化包', 'Optimizations')],
  ];
  if (capabilities.remoteRouting) sections.push(['advanced', tr('高级', 'Advanced')]);

  return (
    <section className="dashboard-view service-view">
      <ScreenHeader
        title={tr('服务', 'Service')}
        subtitle={tr(
          '运行服务、连接与模型默认值。',
          'Runtime service, connections, and model defaults.',
        )}
      />
      <div
        className="configuration-tabs"
        role="tablist"
        aria-label={tr('服务设置分类', 'Service settings sections')}
      >
        {sections.map(([value, label], index) => (
          <button
            key={value}
            type="button"
            role="tab"
            id={`service-tab-${value}`}
            aria-selected={section === value}
            aria-controls={`service-section-${value}`}
            tabIndex={section === value ? 0 : -1}
            onClick={() => {
              setSection(value);
              setVisited((current) => (current.includes(value) ? current : [...current, value]));
            }}
            onKeyDown={(event) => {
              const next =
                event.key === 'ArrowRight'
                  ? (index + 1) % sections.length
                  : event.key === 'ArrowLeft'
                    ? (index + sections.length - 1) % sections.length
                    : event.key === 'Home'
                      ? 0
                      : event.key === 'End'
                        ? sections.length - 1
                        : null;
              if (next == null) return;
              event.preventDefault();
              const target = sections[next]?.[0];
              if (!target) return;
              setSection(target);
              setVisited((current) => (current.includes(target) ? current : [...current, target]));
              document.getElementById(`service-tab-${target}`)?.focus();
            }}
          >
            {label}
          </button>
        ))}
      </div>
      <div
        className="server-page"
        role="tabpanel"
        id="service-section-general"
        aria-labelledby="service-tab-general"
        hidden={section !== 'general'}
      >
        {(studio?.connection === 'confirmation_required' ||
          studio?.connection === 'incompatible') && <ServerConnectionPage />}
        {active && (
          <div className="server-active-notice">
            <Icon name="info" size={15} />
            <span>
              {tr(
                '端口在输入框失焦或按回车时保存，手动重启服务后生效。',
                'Port changes are saved on blur or Enter and take effect after you manually restart the service.',
              )}
            </span>
          </div>
        )}
        <SectionLabel title={tr('API参数', 'API parameters')} />
        <TMPanel className="server-settings-panel server-api-panel">
          <div className="setting-list">
            {studio?.reachable && (
              <SettingRow
                title={tr('服务归属', 'Server ownership')}
                detail={
                  studio.connection === 'managed'
                    ? tr(
                        '由 App 管理；退出 App 时停止服务。',
                        'Managed by this app; stopped when the app quits.',
                      )
                    : tr(
                        '独立服务；退出 App 不会停止它。',
                        'Independent server; quitting the app leaves it running.',
                      )
                }
                trailing={
                  <span>
                    {studio.server &&
                      `TyloInfer Server ${studio.server.version} · PID ${studio.server.pid}`}
                  </span>
                }
              />
            )}
            <SettingRow
              title={tr('模型 ID', 'Model ID')}
              detail={tr(
                '由 /v1/models 公布，并用于对话补全请求。',
                'Advertised by /v1/models and accepted by chat completions.',
              )}
              trailing={
                <div className="server-row-actions server-model-control">
                  <ModelAliasMapping models={modelNames} selectedModel={selectedModel} />
                </div>
              }
            />
            <SettingRow
              title={tr('服务连接', 'Service connection')}
              detail={tr(
                '选择本机服务或连接另一台 TyloInfer Server。',
                'Use the local server or connect to another TyloInfer Server.',
              )}
              trailing={
                <select
                  aria-label={tr('服务连接', 'Service connection')}
                  disabled={busy || !draft}
                  onChange={(event) => {
                    const next = { ...draft, mode: event.target.value as StudioConfig['mode'] };
                    setDraft(next);
                    void apply(next);
                  }}
                  value={draft?.mode ?? 'local'}
                >
                  <option value="local">{tr('本机服务', 'Local server')}</option>
                  <option value="remote">
                    {tr('远程 TyloInfer Server', 'Remote TyloInfer Server')}
                  </option>
                </select>
              }
            />
            {draft?.mode === 'remote' ? (
              <>
                <SettingRow
                  title={tr('远程端点', 'Remote endpoint')}
                  detail={tr(
                    !isStudio() && !capabilities.runtimeConfiguration
                      ? '打开远程服务根地址，不支持路径前缀；如需鉴权，请在新页面登录。'
                      : '远程 TyloInfer Server 的 OpenAI 兼容基础 URL。',
                    !isStudio() && !capabilities.runtimeConfiguration
                      ? 'Open the remote server root URL; path prefixes are unsupported. Sign in on the destination page if required.'
                      : 'OpenAI-compatible base URL for the remote TyloInfer Server.',
                  )}
                  trailing={
                    <input
                      aria-label={tr('远程端点', 'Remote endpoint')}
                      className="server-wide-input"
                      disabled={busy}
                      onBlur={() => void apply(draft)}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter') {
                          event.preventDefault();
                          void apply(draft);
                        }
                      }}
                      onChange={(event) => {
                        setDraft(
                          (current) => current && { ...current, remote_url: event.target.value },
                        );
                      }}
                      placeholder="https://host:port"
                      type="url"
                      value={draft.remote_url}
                    />
                  }
                />
                {(isStudio() || capabilities.runtimeConfiguration) && (
                  <SettingRow
                    title={tr('API 密钥', 'API key')}
                    detail={tr(
                      isStudio() ? '凭据只保存在系统凭据库中。' : '凭据仅保留在当前页面内存中。',
                      isStudio()
                        ? 'The credential is stored only in the system credential vault.'
                        : 'The credential stays only in this page’s memory.',
                    )}
                    trailing={
                      <input
                        aria-label={tr('API 密钥', 'API key')}
                        autoComplete="off"
                        className="server-wide-input"
                        disabled={busy}
                        onBlur={() => void apply(draft)}
                        onKeyDown={(event) => {
                          if (event.key === 'Enter') {
                            event.preventDefault();
                            void apply(draft);
                          }
                        }}
                        onChange={(event) => {
                          setToken(event.target.value);
                          setCredentialWritable(true);
                        }}
                        placeholder={tr('可选', 'Optional')}
                        type="password"
                        value={token}
                      />
                    }
                  />
                )}
              </>
            ) : (
              <>
                <SettingRow
                  title={tr('OpenAI 端口', 'OpenAI port')}
                  detail={
                    !listener
                      ? tr('OpenAI 兼容 HTTP 服务端口。', 'OpenAI-compatible HTTP server port.')
                      : `${clientOriginForListener(listener.host, listener.port)}/v1`
                  }
                  trailing={
                    <input
                      aria-label={tr('OpenAI 端口', 'OpenAI port')}
                      className="server-number-input"
                      disabled={busy || !configurable}
                      max={65535}
                      min={1}
                      onBlur={() => void apply(draft)}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter') {
                          event.preventDefault();
                          void apply(draft);
                        }
                      }}
                      onChange={(event) => {
                        setDraft(
                          (current) =>
                            current && {
                              ...current,
                              local_service_port: Number(event.target.value),
                            },
                        );
                      }}
                      type="number"
                      value={draft?.local_service_port ?? DEFAULT_STUDIO_PORT}
                    />
                  }
                />
                <SettingRow
                  title={tr('Anthropic 端口', 'Anthropic port')}
                  trailing={null}
                  detail={tr(
                    '与 OpenAI 共用服务端口 /v1/messages；不能单独配置。',
                    'Uses the same server port at /v1/messages; a separate port cannot be configured.',
                  )}
                />
                {configurable && listener && (
                  <ApiHostControl
                    listener={listener}
                    disabled={busy}
                    changeHost={(host) => void apply(draft, host)}
                    tr={tr}
                  />
                )}
              </>
            )}
            <ApiAuthenticationPanel key={connectionRevision} />
          </div>
          {applyState && applyState.text !== studio?.connection_error && (
            <p className="server-apply-state" role={applyState.error ? 'alert' : 'status'}>
              {applyState.text}
            </p>
          )}
        </TMPanel>
        <InferencePolicyPanel />
      </div>
      <div
        className="server-page"
        role="tabpanel"
        id="service-section-cache"
        aria-labelledby="service-tab-cache"
        hidden={section !== 'cache'}
      >
        {visited.includes('cache') && <PrefixCacheSettingsPanel />}
      </div>
      <div
        className="server-page"
        role="tabpanel"
        id="service-section-optimizations"
        aria-labelledby="service-tab-optimizations"
        hidden={section !== 'optimizations'}
      >
        {visited.includes('optimizations') && <OptimizationPackages />}
      </div>
      {capabilities.remoteRouting && (
        <div
          className="server-page"
          role="tabpanel"
          id="service-section-advanced"
          aria-labelledby="service-tab-advanced"
          hidden={section !== 'advanced'}
        >
          {visited.includes('advanced') && <RemoteRoutingPanel />}
        </div>
      )}
    </section>
  );
}
