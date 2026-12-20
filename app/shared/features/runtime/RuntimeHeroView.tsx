import { Icon, TMPanel, ModelMonogram } from '@shared/ui/display';
import { formatNumber, formatDuration } from '@shared/formatters';
import { ModelVendorMark } from '@shared/ui/ModelVendorMark';
import { ModelLoadProgress } from '@shared/features/models/ModelLoadProgress';
import type { RuntimeStatus } from '@shared/types/api';

interface RuntimeHeroViewProps {
  artifactNames?: Record<string, string>;
  onConversation?(): void;
  runtime?: RuntimeStatus | null;
  modelHero: { name: string; state: 'idle' | 'loading' | 'ready' | 'failed' };
  modelHeroStatus: string;
  endpoint?: string | null;
  onModels(localCheckpoints?: boolean): void;
  tr(zh: string, en: string): string;
}

export function RuntimeHeroView({
  runtime,
  modelHero,
  modelHeroStatus,
  endpoint,
  onModels,
  onConversation,
  artifactNames,
  tr,
}: RuntimeHeroViewProps) {
  return (
    <TMPanel className="runtime-hero">
      <ModelMonogram name={modelHero.name} state={modelHero.state} />
      <div className="runtime-hero-copy">
        <div>
          <h2>{modelHero.name}</h2>
          <span className={`runtime-status-pill ${modelHero.state}`}>
            <i />
            {modelHeroStatus}
          </span>
        </div>
        <p className="runtime-endpoint">{endpoint}</p>
        <small>
          {runtime?.model
            ? [runtime.weight_format?.toUpperCase() || runtime.model_type, `${formatNumber(runtime.max_context)} ${tr('上下文', 'context')}`,
              runtime.uptime_seconds == null ? null : formatDuration(runtime.uptime_seconds)].filter(Boolean).join(' · ')
            : tr('加载本地模型后即可开始推理。', 'Load a local model to begin inference.')}
        </small>
        {modelHero.state === 'loading' && <ModelLoadProgress model={modelHero.name} artifactNames={artifactNames} />}
      </div>
      <div className="runtime-hero-actions">
        <ModelVendorMark name={modelHero.name} size={34}
          architecture={modelHero.name === runtime?.model ? runtime.model_capabilities?.architecture_family || runtime.model_type : undefined} />
        <button className={modelHero.state === 'ready' ? undefined : 'primary'} onClick={() => { onModels(modelHero.state === 'idle'); }} type="button">
          <Icon name="folder" size={15} />
          {modelHero.state === 'idle' ? tr('加载', 'Load') : tr('模型', 'Models')}
        </button>
        {onConversation && <button className={modelHero.state === 'ready' ? 'primary runtime-hero-chat' : undefined} onClick={onConversation} type="button">
          <Icon name="chat" size={15} />
          {tr('聊天', 'Chat')}
        </button>}
      </div>
    </TMPanel>
  );
}
