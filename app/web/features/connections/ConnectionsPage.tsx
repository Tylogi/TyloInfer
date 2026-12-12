import { useEffect, useState } from 'react';
import { optimizationApi } from '../../shared/api/resources/optimizations';
import { OptimizationPackagesView } from '@shared/features/connections/OptimizationPackagesView';
import { ScreenHeader } from '@shared/ui/display';
import { errorMessage } from '@shared/formatters';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import {
  getApiBaseUrl,
  getApiToken,
  request,
  setApiToken,
  setBrowserServiceUrl,
} from '../../shared/api/client';
import {
  modelObjects,
  type RemoteNode,
  type ModelProfile,
} from '../../shared/api/resources/modelObjects';
import { useSettings } from '../settings/SettingsProvider';
import { ModelConfiguration } from '../models/ModelConfiguration';
import { configureStudio, saveStudioCredential } from '../../shared/platform/studio';

interface AccessKey {
  id: string;
  name: string;
  scopes: string[];
  expiresAt?: string | null;
}
interface ServerInfo {
  id: string;
  version: string;
  authentication: boolean;
  authenticationEnvironment?: boolean;
  listener: { host: string; port: number };
}

export function ConnectionsPage() {
  const { tr } = useSettings();
  const capture = useConnectionScope();
  const {
    models,
    selected,
    selectedModel,
    setSelectedModel,
    reloadService,
    refreshRuntime,
    connectionRevision,
    studio,
  } = useRuntime();
  const [mode, setMode] = useState<'local' | 'remote'>(studio?.config.mode ?? 'remote');
  const [url, setUrl] = useState(getApiBaseUrl() || window.location.origin);
  const [token, setToken] = useState(getApiToken());
  const [nodes, setNodes] = useState<RemoteNode[]>([]);
  const [aliases, setAliases] = useState<Array<{ alias: string; modelId: string }>>([]);
  const [profiles, setProfiles] = useState<ModelProfile[]>([]);
  const [keys, setKeys] = useState<AccessKey[]>([]);
  const [server, setServer] = useState<ServerInfo | null>(null);
  const [host, setHost] = useState('127.0.0.1');
  const [port, setPort] = useState('8090');
  const [nodeName, setNodeName] = useState('');
  const [nodeUrl, setNodeUrl] = useState('');
  const [nodeKey, setNodeKey] = useState('');
  const [alias, setAlias] = useState('');
  const [profileName, setProfileName] = useState('');
  const [keyName, setKeyName] = useState('');
  const [keyScopes, setKeyScopes] = useState('models:read,generate,sessions,media');
  const [keyExpires, setKeyExpires] = useState('');
  async function saveCredential(value: string) {
    if (studio) await saveStudioCredential(value);
    setApiToken(value);
    setToken(value);
  }
  const [newKey, setNewKey] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  async function refresh() {
    const current = capture();
    const [nextServer, nextNodes, nextAliases, nextProfiles, nextKeys] = await Promise.all([
      request<ServerInfo>('/api/server'),
      modelObjects.nodes(),
      modelObjects.aliases(),
      modelObjects.profiles(),
      request<{ keys: AccessKey[] }>('/api/keys'),
    ]);
    if (!current()) return;
    setServer(nextServer);
    setHost(nextServer.listener.host);
    setPort(String(nextServer.listener.port));
    setNodes(nextNodes);
    setAliases(nextAliases);
    setProfiles(nextProfiles);
    setKeys(nextKeys.keys);
  }
  useEffect(() => {
    let current = true;
    setBusy(false);
    setError('');
    setServer(null);
    setNodes([]);
    setAliases([]);
    setProfiles([]);
    setKeys([]);
    void refresh().catch((cause) => {
      if (current) setError(errorMessage(cause));
    });
    return () => {
      current = false;
    };
  }, [connectionRevision]);
  async function perform(action: () => Promise<unknown>) {
    if (busy) return;
    const current = capture();
    setBusy(true);
    setError('');
    try {
      await action();
      if (current()) {
        await refresh();
        await refreshRuntime();
      }
    } catch (cause) {
      if (current()) setError(errorMessage(cause));
    } finally {
      if (current()) setBusy(false);
    }
  }
  return (
    <section className="dashboard-view">
      <ScreenHeader
        title={tr('服务', 'Service')}
        subtitle={tr(
          '连接服务，管理模型名称、远端节点和访问密钥。',
          'Connect to a server and manage model names, remote nodes, and access keys.',
        )}
      />
      {error && <p role="alert">{error}</p>}
      <h2>{tr('服务连接', 'Server connection')}</h2>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void perform(async () => {
            if (studio) {
              await saveStudioCredential(token);
              await configureStudio({ ...studio.config, mode, remote_url: url });
            } else {
              setBrowserServiceUrl(url);
              setApiToken(token);
            }
            await reloadService();
          });
        }}
      >
        <>
          {studio && (
            <label>
              {tr('连接模式', 'Connection mode')}
              <select
                value={mode}
                onChange={(event) => setMode(event.target.value as 'local' | 'remote')}
              >
                <option value="local">{tr('本机', 'Local')}</option>
                <option value="remote">{tr('远端', 'Remote')}</option>
              </select>
            </label>
          )}
        </>
        <label className="setting-row">
          {tr('服务地址', 'Server URL')}
          <input type="url" value={url} required onChange={(event) => setUrl(event.target.value)} />
        </label>
        <label className="setting-row">
          {tr('访问密钥', 'Access key')}
          <input
            type="password"
            value={token}
            onChange={(event) => setToken(event.target.value)}
            autoComplete="off"
          />
        </label>
        <button disabled={busy}>{tr('连接', 'Connect')}</button>
      </form>
      {server && (
        <>
          <h2>{tr('监听地址', 'Listener')}</h2>
          <form
            onSubmit={(event) => {
              event.preventDefault();
              void perform(async () => {
                if (studio?.config.mode === 'local') {
                  await configureStudio({ ...studio.config, local_service_port: Number(port) });
                  if (host !== '127.0.0.1') {
                    await reloadService();
                    await request('/api/server/listener', {
                      method: 'PUT',
                      body: JSON.stringify({ host, port: Number(port) }),
                    });
                  }
                } else {
                  await request('/api/server/listener', {
                    method: 'PUT',
                    body: JSON.stringify({ host, port: Number(port) }),
                  });
                }
                const endpoint = new URL(url);
                endpoint.hostname = host === '0.0.0.0' || host === '::' ? endpoint.hostname : host;
                endpoint.port = port;
                setUrl(endpoint.origin);
                if (studio?.config.mode === 'remote')
                  await configureStudio({ ...studio.config, remote_url: endpoint.origin });
                else if (!studio) setBrowserServiceUrl(endpoint.origin);
                await reloadService();
              });
            }}
          >
            <label>
              {tr('地址', 'Host')}
              <input value={host} onChange={(event) => setHost(event.target.value)} />
            </label>
            <label>
              {tr('端口', 'Port')}
              <input
                type="number"
                min="1"
                max="65535"
                value={port}
                onChange={(event) => setPort(event.target.value)}
              />
            </label>
            <button disabled={busy}>{tr('应用监听地址', 'Apply listener')}</button>
          </form>
        </>
      )}
      <h2>{tr('模型', 'Models')}</h2>
      <label>
        {tr('当前模型', 'Current model')}
        <select value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)}>
          {models.map((model) => (
            <option key={model.id} value={model.id}>
              {model.name}
            </option>
          ))}
        </select>
      </label>
      {selected?.source === 'local' && (
        <details>
          <summary>{tr('模型默认配置', 'Model defaults')}</summary>
          <ModelConfiguration
            key={`${connectionRevision}:${selected.id}`}
            model={selected}
            models={models}
            onSaved={() => refreshRuntime(false)}
          />
        </details>
      )}
      <h3>{tr('模型别名', 'Model aliases')}</h3>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void perform(async () => {
            await modelObjects.setAlias(alias, selectedModel);
            setAlias('');
          });
        }}
      >
        <label>
          {tr('别名', 'Alias')}
          <input value={alias} onChange={(event) => setAlias(event.target.value)} required />
        </label>
        <button disabled={busy || !selectedModel}>{tr('添加别名', 'Add alias')}</button>
      </form>
      <ul>
        {aliases.map((item) => (
          <li key={item.alias}>
            {item.alias} → {models.find((model) => model.id === item.modelId)?.name ?? item.modelId}
            <button
              disabled={busy}
              onClick={() => void perform(() => modelObjects.removeAlias(item.alias))}
            >
              {tr('移除', 'Remove')}
            </button>
          </li>
        ))}
      </ul>
      <h3>{tr('加载配置模板', 'Loading profiles')}</h3>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (selected)
            void perform(async () => {
              await modelObjects.saveProfile({
                name: profileName,
                modelId: selected.id,
                options: selected.settings,
              });
              setProfileName('');
            });
        }}
      >
        <label>
          {tr('模板名称', 'Profile name')}
          <input
            value={profileName}
            required
            onChange={(event) => setProfileName(event.target.value)}
          />
        </label>
        <button disabled={busy || !selected}>
          {tr('保存当前配置', 'Save current configuration')}
        </button>
      </form>
      <ul>
        {profiles.map((profile) => (
          <li key={profile.id}>
            {profile.name}
            <button
              disabled={busy}
              onClick={() =>
                void perform(() => modelObjects.load(profile.modelId, profile.options))
              }
            >
              {tr('按模板加载', 'Load profile')}
            </button>
            <button
              disabled={busy}
              onClick={() => void perform(() => modelObjects.removeProfile(profile.id))}
            >
              {tr('删除', 'Delete')}
            </button>
          </li>
        ))}
      </ul>
      <h2>{tr('远端节点', 'Remote nodes')}</h2>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void perform(async () => {
            await modelObjects.saveNode({
              id: crypto.randomUUID(),
              name: nodeName,
              url: nodeUrl,
              enabled: true,
              ...(nodeKey ? { keyEnvironment: nodeKey } : {}),
            });
            setNodeName('');
            setNodeUrl('');
          });
        }}
      >
        <label>
          {tr('名称', 'Name')}
          <input value={nodeName} required onChange={(event) => setNodeName(event.target.value)} />
        </label>
        <label>
          URL
          <input
            type="url"
            value={nodeUrl}
            required
            onChange={(event) => setNodeUrl(event.target.value)}
          />
        </label>
        <label>
          {tr('密钥环境变量', 'Key environment variable')}
          <input value={nodeKey} onChange={(event) => setNodeKey(event.target.value)} />
        </label>
        <button disabled={busy}>{tr('添加节点', 'Add node')}</button>
      </form>
      <button
        disabled={busy}
        onClick={() =>
          void perform(async () => {
            setNodes(await modelObjects.nodes(true));
          })
        }
      >
        {tr('探测节点和模型', 'Probe nodes and models')}
      </button>
      <ul>
        {nodes.map((node) => (
          <li key={node.id}>
            {node.name} · {node.url} ·{' '}
            {node.health?.healthy
              ? tr('可用', 'Available')
              : (node.health?.error ?? tr('尚未探测', 'Not probed'))}
            <details>
              <summary>{tr('模型映射', 'Model mapping')}</summary>
              <form
                onSubmit={(event) => {
                  event.preventDefault();
                  const text = String(new FormData(event.currentTarget).get('mapping'));
                  void perform(() => modelObjects.saveNode({ ...node, models: JSON.parse(text) }));
                }}
              >
                <label>
                  {tr('本机模型 ID 到远端模型 ID', 'Local model ID to remote model ID')}
                  <textarea
                    name="mapping"
                    defaultValue={JSON.stringify(node.models ?? {}, null, 2)}
                  />
                </label>
                <button disabled={busy}>{tr('保存映射', 'Save mapping')}</button>
              </form>
            </details>
            <button
              disabled={busy}
              onClick={() =>
                void perform(() => modelObjects.saveNode({ ...node, enabled: !node.enabled }))
              }
            >
              {node.enabled ? tr('停用', 'Disable') : tr('启用', 'Enable')}
            </button>
            <button
              disabled={busy}
              onClick={() => void perform(() => modelObjects.removeNode(node.id))}
            >
              {tr('删除', 'Delete')}
            </button>
          </li>
        ))}
      </ul>
      <h2>{tr('访问密钥', 'Access keys')}</h2>
      {server && (
        <button
          disabled={busy || server.authenticationEnvironment}
          onClick={() =>
            void perform(async () => {
              const result = await request<{ enabled: boolean; token?: string }>(
                '/api/server/authentication',
                { method: 'PUT', body: JSON.stringify({ enabled: !server.authentication }) },
              );
              await saveCredential(result.token ?? '');
              setNewKey(result.token ?? '');
              await reloadService();
            })
          }
        >
          {server.authentication
            ? tr('停用身份验证', 'Disable authentication')
            : tr('启用身份验证', 'Enable authentication')}
        </button>
      )}
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void perform(async () => {
            const result = await request<{ token: string }>('/api/keys', {
              method: 'POST',
              body: JSON.stringify({
                name: keyName,
                scopes: keyScopes
                  .split(',')
                  .map((value) => value.trim())
                  .filter(Boolean),
                ...(keyExpires ? { expiresAt: new Date(keyExpires).toISOString() } : {}),
              }),
            });
            setNewKey(result.token);
            setKeyName('');
          });
        }}
      >
        <label>
          {tr('密钥名称', 'Key name')}
          <input value={keyName} required onChange={(event) => setKeyName(event.target.value)} />
        </label>
        <label>
          {tr('权限范围（逗号分隔）', 'Scopes (comma separated)')}
          <input value={keyScopes} onChange={(event) => setKeyScopes(event.target.value)} />
        </label>
        <label>
          {tr('到期时间', 'Expiry')}
          <input
            type="datetime-local"
            value={keyExpires}
            onChange={(event) => setKeyExpires(event.target.value)}
          />
        </label>
        <button disabled={busy || !server?.authentication}>
          {tr('创建推理密钥', 'Create inference key')}
        </button>
      </form>
      {newKey && (
        <p role="status">
          {tr('保存此密钥。关闭后不再显示。', 'Save this key. It is only shown once.')}{' '}
          <code>{newKey}</code>
          <button onClick={() => setNewKey('')}>{tr('关闭', 'Dismiss')}</button>
        </p>
      )}
      <ul>
        {keys.map((key) => (
          <li key={key.id}>
            {key.name} · {key.scopes.join(', ')} {key.expiresAt ?? ''}
            <button
              disabled={busy}
              onClick={() =>
                void perform(async () => {
                  const result = await request<{ token: string }>(
                    `/api/keys/${encodeURIComponent(key.id)}/rotate`,
                    { method: 'POST', body: '{}' },
                  );
                  setNewKey(result.token);
                })
              }
            >
              {tr('轮换', 'Rotate')}
            </button>
            <button
              disabled={busy}
              onClick={() =>
                void perform(() =>
                  request(`/api/keys/${encodeURIComponent(key.id)}`, { method: 'DELETE' }),
                )
              }
            >
              {tr('撤销', 'Revoke')}
            </button>
          </li>
        ))}
      </ul>
      <OptimizationPackagesView key={connectionRevision} services={optimizationApi} tr={tr} disabled={busy} />
    </section>
  );
}
