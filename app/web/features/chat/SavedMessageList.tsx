import { memo, type Dispatch, type SetStateAction } from 'react';
import type { GenerationRecord, StoredMessage } from '@contracts/api';
import { Icon } from '@ui/primitives/display';
import { formatNumber } from '@contracts/format/numbers';
import { displayPrefillMetric, preferPositiveMetric } from '@ui/features/runtime/metrics';
import { DocumentPartView, MediaPartView } from './MessageMedia';
import type { useMessageActions } from './hooks/useMessageActions';
import { messageText } from './messageParts';
import { performanceMetrics, tokenUsage } from './metrics';
import { renderMarkdown } from './MessageMarkdown';
import { Tooltip } from '@ui/primitives/Tooltip';

export interface EditDraft {
  messageId: string;
  text: string;
}
interface SavedMessageListProps {
  messages: StoredMessage[];
  requests: Record<string, GenerationRecord>;
  tr: (zh: string, en: string) => string;
  editDraft: EditDraft | null;
  setEditDraft: Dispatch<SetStateAction<EditDraft | null>>;
  actions: ReturnType<typeof useMessageActions>;
}

export const SavedMessageList = memo(function SavedMessageList({
  messages,
  requests,
  tr,
  editDraft,
  setEditDraft,
  actions: { saveEdit, copyMessage, regenerate },
}: SavedMessageListProps) {
  return (
    <>
      {messages.map((message) => {
        const text = messageText(message);
        const editing = editDraft?.messageId === message.id;
        const request = requests[message.id];
        const performance = performanceMetrics(request?.metrics);
        const usage = tokenUsage(request?.metrics);
        const responsePrefill = displayPrefillMetric(performance);
        const responseTtftMs = preferPositiveMetric(
          performance?.ttft_ms,
          performance?.complete_prefill_ms,
        );
        return (
          <article className={`message message-${message.role}`} key={message.id}>
            <div className="message-body">
              <time className="message-time" dateTime={message.createdAt}>
                {new Date(message.createdAt).toLocaleString()}
              </time>
              <div className="message-content">
                {editing ? (
                  <div className="message-editor">
                    <textarea
                      aria-label={tr('消息', 'Message')}
                      onChange={(event) => {
                        setEditDraft(
                          (current) => current && { ...current, text: event.target.value },
                        );
                      }}
                      value={editDraft.text}
                    />
                    <div>
                      <button onClick={() => setEditDraft(null)} type="button">
                        {tr('取消', 'Cancel')}
                      </button>
                      <button
                        className="primary"
                        onClick={() =>
                          void saveEdit(message, editDraft.text, () => {
                            setEditDraft((current) => (current === editDraft ? null : current));
                          })
                        }
                        type="button"
                      >
                        {tr('保存', 'Save')}
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    {message.reasoning_content && (
                      <details className="reasoning">
                        <summary>{tr('思考过程', 'Reasoning')}</summary>
                        {renderMarkdown(
                          message.reasoning_content,
                          false,
                          message.role === 'assistant',
                        )}
                      </details>
                    )}
                    {Array.isArray(message.content) &&
                      message.content.map((part, index) => {
                        if (part.type === 'text') return null;
                        const key = `${'mediaId' in part ? part.mediaId : part.type}-${index}`;
                        return part.type === 'document' ? (
                          <DocumentPartView key={key} part={part} />
                        ) : (
                          <MediaPartView key={key} part={part} />
                        );
                      })}
                    {message.role === 'tool' && message.tool_call_id ? (
                      <div className="tool-call" data-tool-call-id={message.tool_call_id}>
                        <pre>{`${tr('工具结果', 'Tool result')} (${message.tool_call_id})\n${text}`}</pre>
                      </div>
                    ) : (
                      text && renderMarkdown(text, false, message.role === 'assistant')
                    )}
                    {message.tool_calls?.map((call) => (
                      <div className="tool-call" key={call.id}>
                        <pre>{`${call.function.name}(${call.function.arguments})`}</pre>
                      </div>
                    ))}
                  </>
                )}
              </div>
              {performance && (
                <details className="response-metrics">
                  <summary>
                    <span>{formatNumber(performance.decode_tps, 1)} tok/s</span>
                    <span>{formatNumber(responsePrefill.tokensPerSecond, 1)} pp</span>
                    <span>{formatNumber(responseTtftMs, 1)} ms TTFT</span>
                  </summary>
                  <div>
                    <span>{performance.prefill_tokens} prompt tokens</span>
                    <span>{usage?.completion_tokens ?? 0} output tokens</span>
                    {(performance.processor_ms ?? 0) > 0 && (
                      <span>
                        {tr('媒体准备', 'Media preparation')}{' '}
                        {formatNumber(performance.processor_ms, 1)} ms
                      </span>
                    )}
                    {performance.multimodal_ms > 0 && (
                      <span>
                        {tr('多模态编码', 'Multimodal encoding')}{' '}
                        {formatNumber(performance.multimodal_ms, 1)} ms
                      </span>
                    )}
                    {performance.model_prefill_ms > performance.multimodal_ms && (
                      <span>LLM {formatNumber(performance.prefill_ms, 1)} ms</span>
                    )}
                    <span>{request?.state === 'completed' ? 'stop' : request?.state}</span>
                    <span>T {formatNumber(performance.sampling.temperature, 2)}</span>
                    <span>top-p {formatNumber(performance.sampling.top_p, 2)}</span>
                    <span>repeat {formatNumber(performance.sampling.repetition_penalty, 2)}</span>
                    {performance.sampling.reasoning_effort && (
                      <span>{performance.sampling.reasoning_effort}</span>
                    )}
                  </div>
                </details>
              )}
              {!editing && (
                <div className="message-actions">
                  <Tooltip content={tr('复制', 'Copy')}>
                    <button
                      aria-label={tr('复制', 'Copy')}
                      onClick={() => void copyMessage(message)}
                      title={tr('复制', 'Copy')}
                      type="button"
                    >
                      <Icon name="copy" size={14} />
                    </button>
                  </Tooltip>
                  {message.role === 'user' && (
                    <button
                      aria-label={tr('编辑', 'Edit')}
                      onClick={() => setEditDraft({ messageId: message.id, text })}
                      title={tr('编辑', 'Edit')}
                      type="button"
                    >
                      <Icon name="edit" size={14} />
                    </button>
                  )}
                  {message.role === 'assistant' && (
                    <button
                      aria-label={tr('重新生成', 'Regenerate')}
                      onClick={() => void regenerate(message)}
                      title={tr('重新生成', 'Regenerate')}
                      type="button"
                    >
                      <Icon name="refresh" size={14} />
                    </button>
                  )}
                </div>
              )}
            </div>
          </article>
        );
      })}
    </>
  );
});
