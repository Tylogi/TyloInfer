import { ArrowDownIcon } from '@phosphor-icons/react/ArrowDown';
import { useSettings } from '../../settings/SettingsProvider';
import { useJobStore } from '../../../stores/jobStore';
import { formatNumber, errorMessage } from '@contracts/format/numbers';
import { sessionMode } from '../../../api/sessions';
import { ChatComposer } from './ChatComposer';
import { ChatToolbar } from './ChatToolbar';
import type { ChatPageProps } from '../hooks/useChatPageState';

export function ChatInputArea({ page }: ChatPageProps) {
  const { tr } = useSettings();
  const { chat, active, activeId, scroll } = page;
  const {
    conversation,
    inference,
    generation,
    generationPhase,
    busy,
    recoveryNeeded,
    voiceComponentBusy,
    installOrEnableVoiceOutput,
    send,
  } = chat;
  const voiceComponentJob = useJobStore((state) =>
    state.jobs.find(
      (job) =>
        job.kind === 'component.voice_output.install' &&
        ['queued', 'running', 'cancelling'].includes(job.status),
    ),
  );
  const voiceComponent = inference.voiceComponent;
  const needsVoiceOutputComponent =
    sessionMode(active) === 'full_duplex' &&
    Boolean(inference.capabilities?.model_capabilities.features.audio_output) &&
    !inference.realtimeAvailable;
  return (
    <div className="composer-region">
      {!scroll.following && (
        <button
          className="chat-scroll-bottom"
          onClick={scroll.scrollToBottom}
          aria-label={tr('回到底部', 'Scroll to bottom')}
          title={tr('回到底部', 'Scroll to bottom')}
          type="button"
        >
          <ArrowDownIcon size={16} aria-hidden="true" />
        </button>
      )}
      {needsVoiceOutputComponent && voiceComponent && (
        <div className="voice-component-banner">
          <div>
            <strong>
              {voiceComponent.ready
                ? tr('语音组件已下载', 'Voice component downloaded')
                : tr('此模型还缺少语音输出组件', 'This model needs the voice output component')}
            </strong>
            <span>
              {voiceComponentJob
                ? tr(
                    `正在下载并校验 · ${formatNumber(voiceComponentJob.progress * 100)}%`,
                    `Downloading and verifying · ${formatNumber(voiceComponentJob.progress * 100)}%`,
                  )
                : voiceComponent.error
                  ? voiceComponent.error
                  : tr(
                      'Token2Wav 独立安装，不会重复占用每个模型的空间。',
                      'Token2Wav is installed once and shared by all compatible models.',
                    )}
            </span>
          </div>
          {voiceComponentJob && <progress max={1} value={voiceComponentJob.progress} />}
          <button
            disabled={voiceComponentBusy || Boolean(voiceComponentJob)}
            onClick={() => void installOrEnableVoiceOutput()}
            type="button"
          >
            {voiceComponentJob
              ? tr('正在下载…', 'Downloading…')
              : voiceComponent.ready
                ? tr('启用语音输出', 'Enable voice output')
                : tr(
                    `下载组件 · ${formatNumber(voiceComponent.total_bytes / 1e9, 2)} GB`,
                    `Download · ${formatNumber(voiceComponent.total_bytes / 1e9, 2)} GB`,
                  )}
          </button>
        </div>
      )}
      <ChatComposer
        sessionId={activeId ?? 'new'}
        ready={conversation.conversationReady}
        editable={conversation.historyReady}
        busy={busy}
        recoveryNeeded={recoveryNeeded}
        phase={generationPhase}
        placeholder={
          conversation.conversationReady
            ? tr('向模型发送消息', 'Message the model')
            : conversation.modelAvailable
              ? tr('正在加载会话', 'Loading conversation')
              : tr('加载模型后即可发送消息', 'Load a model to send messages')
        }
        attachmentAccept={inference.attachmentAccept}
        tr={tr}
        onSend={send}
        onStop={generation.stop}
        onError={(cause) => {
          conversation.setError(errorMessage(cause));
        }}
        toolbar={<ChatToolbar />}
      />
      <p>
        {tr(
          '模型输出可能存在错误，请核对重要信息。',
          'Model output may be inaccurate. Verify important information.',
        )}
      </p>
    </div>
  );
}
