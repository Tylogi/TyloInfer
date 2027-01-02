import { PauseIcon } from '@phosphor-icons/react/Pause';
import { PlayIcon } from '@phosphor-icons/react/Play';
interface LogUpdateControlProps {
  paused: boolean;
  disabled?: boolean;
  onChange: (paused: boolean) => void;
  tr: (zh: string, en: string) => string;
}

export function LogUpdateControl({
  paused,
  disabled = false,
  onChange,
  tr,
}: LogUpdateControlProps) {
  return (
    <button
      type="button"
      aria-pressed={paused}
      disabled={disabled}
      onClick={() => {
        onChange(!paused);
      }}
    >
      {paused ? <PlayIcon size={13} /> : <PauseIcon size={13} />}
      {paused ? tr('继续更新', 'Resume updates') : tr('暂停更新', 'Pause updates')}
    </button>
  );
}
