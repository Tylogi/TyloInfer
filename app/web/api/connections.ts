import type { OptimizationServices, RemoteNodeServices } from '@contracts/services';
import { request } from './client';
import type { RemoteNode } from '@contracts/api/native';
import { remoteNodeView, remoteNodeInput } from '@contracts/format/connections';

const endpoint = (id: string) => `/api/optimizations/${encodeURIComponent(id)}`;

export const optimizationApi = {
  optimizations: (refresh, signal) => request(`/api/optimizations?refresh=${refresh}`, { signal }),
  optimizationJob: (id, signal) => request(endpoint(id), { signal }),
  configureOptimization: (id, enabled, signal) =>
    request(endpoint(id), { method: 'PUT', body: JSON.stringify({ enabled }), signal }),
  installOptimization: (id, version, signal) =>
    request(endpoint(id), { method: 'POST', body: JSON.stringify({ version }), signal }),
} satisfies OptimizationServices<AbortSignal>;
export const connectionsApi = {
  remoteNodes: async (refresh = false) => {
    const result = await request<{ nodes: RemoteNode[] }>(
      `/api/nodes${refresh ? '?refresh=true' : ''}`,
    );
    return result.nodes.map(remoteNodeView);
  },
  createRemoteNode: async (input) => {
    const { id, ...node } = remoteNodeInput(input, crypto.randomUUID());
    return remoteNodeView(
      await request<RemoteNode>(`/api/nodes/${encodeURIComponent(id)}`, {
        method: 'PUT',
        body: JSON.stringify(node),
      }),
    );
  },
  deleteRemoteNode: (id) => {
    return request(`/api/nodes/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },
} satisfies RemoteNodeServices;
