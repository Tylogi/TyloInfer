
import { useRuntime } from './RuntimeProvider';
import { useSettings } from '../features/settings/SettingsProvider';
import { Icon } from '@shared/ui/display';


export function RuntimeAlerts({ connectionProblem }: { connectionProblem: string | null }) {
  const { tr } = useSettings();
  const { ready, refreshError, loading: selectedModelLoading,
    reloadService, refreshRuntime } = useRuntime();
  return (
    <div className="runtime-alerts">
      {connectionProblem && (
        <div className="runtime-alert" role="alert">
          <div>
            <strong>{tr('无法连接服务', 'Unable to connect to the service')}</strong>
            <span>{connectionProblem}</span>
          </div>
          <button disabled={selectedModelLoading} onClick={() => void reloadService()} type="button">
            <Icon name="refresh" size={14} />{tr('重试连接', 'Retry connection')}
          </button>
        </div>
      )}
      {ready && refreshError && (
        <div className="runtime-alert" role="alert">
          <div>
            <strong>{tr('运行状态更新失败，数据可能不是最新的',
              'Runtime status could not be updated; data may be stale')}</strong>
            <span>{refreshError}</span>
          </div>
          <button disabled={selectedModelLoading}
            onClick={() => void refreshRuntime(false)} type="button">
            <Icon name="refresh" size={14} />{tr('重新刷新', 'Refresh again')}
          </button>
        </div>
      )}

    </div>
  );
}
