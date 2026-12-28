import { useRuntime } from '../../app/RuntimeProvider';
import { SectionLabel, SettingRow, TMPanel } from '@ui/primitives/display';
import { useSettings } from '../settings/SettingsProvider';
import { PrefixCacheControls } from './PrefixCacheControls';

export function PrefixCacheSettingsPanel() {
  const { runtime } = useRuntime();
  const { tr } = useSettings();
  const diskBudget = Number(
    runtime?.prefix_cache_total_disk_max_bytes ?? runtime?.prefix_cache_disk_max_bytes ?? 0,
  );
  return (
    <>
      <SectionLabel title={tr('持久化前缀缓存', 'Persistent prefix cache')} />
      <TMPanel className="server-settings-panel server-prefix-panel">
        <div className="setting-list">
          <SettingRow
            title={tr('前缀缓存层级', 'Prefix cache hierarchy')}
            detail={tr(
              '前缀缓存在 RAM 中复用，淘汰后可转存 SSD；与当前会话的 KV 分开管理。',
              'Reuse prefixes in RAM and optionally spill evicted entries to SSD. Active-session KV is managed separately.',
            )}
            trailing={<span className="server-managed-value">RAM → SSD</span>}
          />
          <PrefixCacheControls budget={diskBudget} />
        </div>
      </TMPanel>
    </>
  );
}
