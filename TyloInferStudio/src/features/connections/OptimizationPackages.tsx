import { request } from '../../shared/api/client';
import { useSettings } from '../settings/SettingsProvider';
import { OptimizationPackagesView, type OptimizationServices } from './OptimizationPackagesView';
import { useNavigate } from 'react-router';

const services: OptimizationServices = {
  optimizations: (refresh, signal) => request('/api/runtime/optimizations' + (refresh ? '?refresh=true' : ''), { signal }),
  installOptimization: (id, version, signal) => request('/api/runtime/optimizations/' + encodeURIComponent(id) + '/install',
    { method: 'POST', body: JSON.stringify({ version }), signal }),
  configureOptimization: (id, enabled, signal) => request('/api/runtime/optimizations/' + encodeURIComponent(id),
    { method: 'PUT', body: JSON.stringify({ enabled }), signal }),
  optimizationJob: (id, signal) => request('/api/jobs/' + encodeURIComponent(id), { signal }),
};
export function OptimizationPackages({ mode = 'manage' }: { mode?: 'manage' | 'download' }) {
  const { tr } = useSettings();
  const navigate = useNavigate();
  return <OptimizationPackagesView services={services} tr={tr} mode={mode} onDownload={() => navigate('/model-hub?tab=optimizations')} />;
}
