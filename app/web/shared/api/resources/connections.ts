import type { RemoteNode } from '@shared/types/api';
import { modelObjects, type RemoteNode as NativeNode } from './modelObjects';
const view = (n: NativeNode): RemoteNode => ({ ...n, api_key_env: n.keyEnvironment, healthy: n.health?.healthy ?? false,
  models: Object.keys(n.models ?? {}), active_requests: 0, metrics: {}, last_checked_at: n.health?.checkedAt,
  error: n.health?.error, created_at: '', updated_at: '' });
export const connectionsApi = {
  async remoteNodes(refresh = false) { return (await modelObjects.nodes(refresh)).map(view); },
  async createRemoteNode(n: { name: string; url: string; api_key_env?: string | null; enabled: boolean }) {
    return view(await modelObjects.saveNode({ id: crypto.randomUUID(), name: n.name, url: n.url, enabled: n.enabled, keyEnvironment: n.api_key_env || undefined }));
  },
  async deleteRemoteNode(id: string) { await modelObjects.removeNode(id); },
};
