import type { RemoteNodeServices } from '@contracts/services';

import { useSharedDisplay } from '../../primitives/presentation';
import { useEffectEvent, useEffect, useState, type FormEvent } from 'react';
import type { RemoteNode } from '@contracts/api';
import { SectionLabel, TMPanel } from '../../primitives/display';
import { errorMessage, formatNumber } from '@contracts/format/numbers';

interface RemoteRoutingViewProps {
  ready: boolean;
  connectionRevision: number;
  connectionScope: () => () => boolean;
  services: RemoteNodeServices;
  reportError: (message: string) => void;
  autoRefresh?: boolean;
  writeBlocked?: boolean;
}

export function RemoteRoutingView({
  ready,
  connectionRevision,
  connectionScope,
  services,
  reportError,
  autoRefresh = true,
  writeBlocked = false,
}: RemoteRoutingViewProps) {
  const { tr } = useSharedDisplay();
  const [nodes, setNodes] = useState<RemoteNode[]>([]);
  const [nodeDraft, setNodeDraft] = useState({ name: '', url: '', api_key_env: '' });
  const [busy, setBusy] = useState(false);
  const [revision, setRevision] = useState(connectionRevision);
  if (revision !== connectionRevision) {
    setRevision(connectionRevision);
    setBusy(false);
    setNodes([]);
  }
  const readNodes = useEffectEvent(() => services.remoteNodes(autoRefresh));
  const report = useEffectEvent((cause: unknown) => reportError(errorMessage(cause, tr)));
  useEffect(() => {
    if (!ready) return;
    let disposed = false;
    void readNodes()
      .then((nodes) => {
        if (!disposed) setNodes(nodes);
      })
      .catch((cause) => {
        if (!disposed) report(cause);
      });
    return () => {
      disposed = true;
    };
  }, [ready, connectionRevision, autoRefresh]);

  async function mutate(
    operation: (current: () => boolean) => Promise<unknown>,
    refresh = autoRefresh,
  ) {
    const current = connectionScope();
    if (busy || writeBlocked) return;
    setBusy(true);
    try {
      await operation(current);
      if (!current()) return;
      const nextNodes = await services.remoteNodes(refresh);
      if (!current()) return;
      setNodes(nextNodes);
    } catch (cause) {
      if (current()) reportError(errorMessage(cause, tr));
    } finally {
      if (current()) setBusy(false);
    }
  }
  function registerRemoteNode(event: FormEvent) {
    event.preventDefault();
    if (!nodeDraft.name.trim() || !nodeDraft.url.trim()) return;
    void mutate(async (current) => {
      const result = await services.createRemoteNode({
        name: nodeDraft.name.trim(),
        url: nodeDraft.url.trim(),
        api_key_env: nodeDraft.api_key_env.trim() || null,
        enabled: true,
      });
      if (current() && result !== null) setNodeDraft({ name: '', url: '', api_key_env: '' });
    });
  }
  return (
    <>
      <SectionLabel
        title={tr('远程路由', 'Remote routing')}
        subtitle={tr('可选的远程推理节点', 'Optional remote inference nodes')}
      />
      <div className="dashboard-grid remote-routing-grid">
        <TMPanel className="cluster-panel">
          <div className="panel-heading">
            <div>
              <h2>{tr('远程节点', 'Remote nodes')}</h2>
              <p>
                {tr(
                  '按模型和负载路由到健康的 TyloInfer Server',
                  'Route by model and load across healthy TyloInfer Server nodes',
                )}
              </p>
            </div>
            {!autoRefresh && (
              <button
                type="button"
                disabled={!ready || busy || writeBlocked}
                onClick={() => void mutate(() => Promise.resolve(), true)}
              >
                {tr('刷新节点状态', 'Refresh node status')}
              </button>
            )}
            <b>
              {nodes.filter((node) => node.healthy).length} / {nodes.length}
            </b>
          </div>
          <form className="node-form" onSubmit={registerRemoteNode}>
            <input
              aria-label={tr('节点名称', 'Node name')}
              onChange={(event) => {
                setNodeDraft((current) => ({ ...current, name: event.target.value }));
              }}
              placeholder={tr('节点名称', 'Node name')}
              value={nodeDraft.name}
            />
            <input
              aria-label={tr('节点地址', 'Node URL')}
              onChange={(event) => {
                setNodeDraft((current) => ({ ...current, url: event.target.value }));
              }}
              placeholder="https://worker.example"
              type="url"
              value={nodeDraft.url}
            />
            <input
              aria-label={tr('密钥环境变量', 'Credential environment variable')}
              onChange={(event) => {
                setNodeDraft((current) => ({ ...current, api_key_env: event.target.value }));
              }}
              placeholder={tr('密钥环境变量（可选）', 'Credential environment variable (optional)')}
              value={nodeDraft.api_key_env}
            />
            <button disabled={!ready || busy || writeBlocked} type="submit">
              {tr('添加', 'Add')}
            </button>
          </form>
          <div className="node-list">
            {nodes.map((node) => (
              <div key={node.id}>
                <span className={node.healthy ? 'model-state active' : 'model-state failed'} />
                <div>
                  <strong>{node.name}</strong>
                  <small>
                    {node.url} ·{' '}
                    {tr(`${node.models.length} 个模型`, `${node.models.length} models`)} ·{' '}
                    {tr(`${node.active_requests} 个活动请求`, `${node.active_requests} active`)}
                    {typeof node.metrics.total_requests === 'number'
                      ? tr(
                          ` · ${formatNumber(node.metrics.total_requests)} 个请求`,
                          ` · ${formatNumber(node.metrics.total_requests)} requests`,
                        )
                      : ''}
                    {node.error ? ` · ${node.error}` : ''}
                  </small>
                </div>
                <button
                  disabled={busy || writeBlocked}
                  onClick={() => void mutate(() => services.deleteRemoteNode(node.id))}
                  type="button"
                >
                  {tr('删除', 'Delete')}
                </button>
              </div>
            ))}
          </div>
        </TMPanel>
      </div>
    </>
  );
}
