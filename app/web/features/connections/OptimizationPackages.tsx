import { useNavigate } from 'react-router';
import { OptimizationPackagesView } from '@shared/features/connections/OptimizationPackagesView';
import { optimizationApi } from '../../shared/api/resources/optimizations';
import { useSettings } from '../settings/SettingsProvider';
interface OptimizationPackagesProps {
  mode?: 'manage' | 'download';
}

export function OptimizationPackages({ mode = 'manage' }: OptimizationPackagesProps) {
  const { tr } = useSettings();
  const navigate = useNavigate();
  return (
    <OptimizationPackagesView
      services={optimizationApi}
      tr={tr}
      mode={mode}
      onDownload={() => void navigate('/model-hub?tab=optimizations')}
    />
  );
}
