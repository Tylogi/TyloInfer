import { Icon, type IconName } from '../../primitives/display';
import type { HubSystemProfile } from '@contracts/api';

const vendors: Partial<Record<HubSystemProfile['backend'], { name: string; icon: IconName }>> = {
  metal: { name: 'Apple', icon: 'apple' },
  cuda: { name: 'NVIDIA', icon: 'nvidia' },
  rocm: { name: 'AMD', icon: 'amd' },
};

interface BackendBadgeProps {
  backend: HubSystemProfile['backend'];
}

export function BackendBadge({ backend }: BackendBadgeProps) {
  if (backend === 'unknown') return null;
  const vendor = vendors[backend];
  return (
    <span
      className="hardware-backend-badge"
      role="img"
      aria-label={vendor ? `${vendor.name} · ${backend.toUpperCase()}` : 'CPU'}
    >
      {vendor && <Icon name={vendor.icon} size={22} />}
      {backend.toUpperCase()}
    </span>
  );
}
