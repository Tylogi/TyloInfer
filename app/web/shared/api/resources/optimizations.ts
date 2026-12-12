import type { OptimizationServices } from '@shared/types/contracts/optimizations';
import { request } from '../client';

const endpoint = (id: string) => `/api/optimizations/${encodeURIComponent(id)}`;

export const optimizationApi: OptimizationServices = {
  optimizations: (refresh, signal) => request(`/api/optimizations?refresh=${refresh}`, { signal }),
  optimizationJob: (id, signal) => request(endpoint(id), { signal }),
  configureOptimization: (id, enabled, signal) =>
    request(endpoint(id), { method: 'PUT', body: JSON.stringify({ enabled }), signal }),
  installOptimization: (id, version, signal) =>
    request(endpoint(id), { method: 'POST', body: JSON.stringify({ version }), signal }),
};
