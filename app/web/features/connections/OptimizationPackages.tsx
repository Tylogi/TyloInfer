import { useNavigate } from 'react-router';
import { OptimizationPackagesView } from '@shared/features/connections/OptimizationPackagesView';
import { optimizationApi } from '../../shared/api/resources/optimizations';
import { useSettings } from '../settings/SettingsProvider';
export function OptimizationPackages({ mode = 'manage' }: { mode?: 'manage' | 'download' }) {
 const { tr } = useSettings(); const navigate = useNavigate();
 return <OptimizationPackagesView services={optimizationApi} tr={tr} mode={mode} onDownload={() => navigate('/model-hub?tab=optimizations')} />;
}
