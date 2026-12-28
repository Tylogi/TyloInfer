import type { OptimizationServices } from '@contracts/services';
import { request } from '../client';

const endpoint = (id: string) => `/api/optimizations/${encodeURIComponent(id)}`;

export const optimizationApi: OptimizationServices<AbortSignal> = {
  optimizations: (refresh, signal) => request(`/api/optimizations?refresh=${refresh}`, { signal }),
  optimizationJob: (id, signal) => request(endpoint(id), { signal }),
  configureOptimization: (id, enabled, signal) =>
    request(endpoint(id), { method: 'PUT', body: JSON.stringify({ enabled }), signal }),
  installOptimization: (id, version, signal) =>
    request(endpoint(id), { method: 'POST', body: JSON.stringify({ version }), signal }),
};
