
import { ArrowDownIcon } from '@phosphor-icons/react';
import { useSettings } from '../../settings/SettingsProvider';
import { errorMessage } from '@shared/formatters';
import { ChatComposer } from './ChatComposer';
import { ChatToolbar } from './ChatToolbar';
import { VoiceInstallation } from './VoiceInstallation';
import type { ChatPageState } from '../hooks/useChatPageState';


export function ChatInputArea({ page }: { page: ChatPageState }) {
  const { tr } = useSettings();
  const { chat, activeId, scroll } = page;
  const {
    conversation, inference, generation, generationPhase, busy, recoveryNeeded,
    send,
  } = chat;
  return (
    <div className="composer-region">
      {page.active?.metadata.mode === 'full_duplex' && inference.capabilities?.model_capabilities?.features?.audio_output && <VoiceInstallation />}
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
      <ChatComposer
        sessionId={activeId ?? 'new'}
        ready={conversation.conversationReady}
        editable={conversation.historyReady}
        busy={busy}
        recoveryNeeded={recoveryNeeded}
        phase={generationPhase}
        placeholder={conversation.conversationReady
          ? tr('向模型发送消息', 'Message the model')
          : conversation.modelAvailable
            ? tr('正在加载会话', 'Loading conversation')
            : tr('加载模型后即可发送消息', 'Load a model to send messages')}
        attachmentAccept={inference.attachmentAccept}
        tr={tr}
        onSend={send}
        onStop={generation.stop}
        onError={(cause) => conversation.setError(errorMessage(cause))}
        toolbar={<ChatToolbar />}
      />
      <p>{tr('模型输出可能存在错误，请核对重要信息。',
        'Model output may be inaccurate. Verify important information.')}</p>
    </div>
  );
}
