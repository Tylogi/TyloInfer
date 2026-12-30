import type { RemoteNode, RemoteNodeInput } from '../api/connections.ts';
import type { RemoteNode as NodeRecord } from '../api/native.ts';

export function remoteNodeView(node: NodeRecord): RemoteNode {
  return {
    ...node,
    api_key_env: node.keyEnvironment,
    healthy: node.health?.healthy ?? false,
    models: Object.keys(node.models ?? {}),
    active_requests: 0,
    metrics: {},
    last_checked_at: node.health?.checkedAt,
    error: node.health?.error,
    created_at: '',
    updated_at: '',
  };
}
export function remoteNodeInput(node: RemoteNodeInput, id: string) {
  return {
    id,
    name: node.name,
    url: node.url,
    enabled: node.enabled,
    keyEnvironment: node.api_key_env || undefined,
  };
}
