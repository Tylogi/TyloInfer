
import { memo, useLayoutEffect, useMemo, useRef, type Dispatch, type SetStateAction } from 'react';
import type { Message, GenerationRecord } from '@shared/types/api';
import { Icon } from '@shared/ui/display';
import { formatNumber } from '@shared/formatters';
import { displayPrefillMetric, preferPositiveMetric } from '@shared/features/runtime/metrics';
import { DocumentPartView, MediaPartView } from './MessageMedia';
import { isMediaPart, textParts, contentParts } from './messageParts';
import { renderMarkdown } from './MessageMarkdown';
import { Tooltip } from '../../shared/ui/Tooltip';

export interface EditDraft { messageId: string; text: string; }
export interface MessageActions {

  saveEdit: (message: Message) => Promise<void>;

  copyMessage: (message: Message) => Promise<void>;

  regenerate: (message: Message) => Promise<void>;
}
interface SavedMessageListProps {
  messages: Message[];
  generations: Record<string, GenerationRecord>;
  busy: boolean;
  tr: (zh: string, en: string) => string;
  editDraft: EditDraft | null;
  setEditDraft: Dispatch<SetStateAction<EditDraft | null>>;
  actions: MessageActions;
}
type MessageRowsProps = Omit<SavedMessageListProps, 'actions'> & MessageActions;


const MessageRows = memo(function MessageRows({ messages, generations, busy, tr, editDraft, setEditDraft, saveEdit, copyMessage, regenerate }: MessageRowsProps) {
  return <>{messages.map((message) => {
                  const parts = textParts(message);
                  const editing = editDraft?.messageId === message.id;
                  const response = generations[message.id];
                  const responsePrefill = displayPrefillMetric(response?.metrics);
                  const responseTtftMs = preferPositiveMetric(
                    response?.metrics?.ttft_ms,
                    response?.metrics?.complete_prefill_ms,
                  );
                  return <article className={`message message-${message.role}`} key={message.id}>
                    <div className="message-body">
                      <time className="message-time" dateTime={message.createdAt}>{new Date(message.createdAt).toLocaleString()}</time>
                      <div className="message-content">
                        {editing ? <div className="message-editor"><textarea aria-label={tr("消息", "Message")} onChange={(event) => setEditDraft((current) => current && ({ ...current, text: event.target.value }))} value={editDraft.text} /><div><button onClick={() => setEditDraft(null)} type="button">{tr("取消", "Cancel")}</button><button className="primary" onClick={() => void saveEdit(message)} type="button">{tr("保存", "Save")}</button></div></div> : <>{parts.reasoning && <details className="reasoning"><summary>{tr("思考过程", "Reasoning")}</summary>{renderMarkdown(parts.reasoning, false, message.role === "assistant")}</details>}{contentParts(message).filter(isMediaPart).map((part, index) => <MediaPartView key={`${part.mediaId}-${index}`} part={part} />)}{contentParts(message).filter((part) => part.type === "document").map((part, index) => <DocumentPartView key={`${part.mediaId}-${index}`} part={part} />)}{parts.text && renderMarkdown(parts.text, false, message.role === "assistant")}{message.tool_calls?.map((call) => <div className="tool-call" key={call.id}><pre>{call.function.name}({call.function.arguments})</pre></div>)}</>}
                      </div>
                      {response?.metrics && <details className="response-metrics"><summary><span>{formatNumber(response.metrics.decode_tps, 1)} tok/s</span><span>{formatNumber(responsePrefill.tokensPerSecond, 1)} pp</span><span>{formatNumber(responseTtftMs, 1)} ms TTFT</span></summary><div><span>{response.metrics.prefill_tokens} prompt tokens</span><span>{response.metrics.usage?.completion_tokens ?? 0} output tokens</span>{(response.metrics.processor_ms ?? 0) > 0 && <span>{tr("媒体准备", "Media preparation")} {formatNumber(response.metrics.processor_ms, 1)} ms</span>}{(response.metrics.multimodal_ms ?? 0) > 0 && <span>{tr("多模态编码", "Multimodal encoding")} {formatNumber(response.metrics.multimodal_ms, 1)} ms</span>}{(response.metrics.model_prefill_ms ?? 0) > (response.metrics.multimodal_ms ?? 0) && <span>LLM {formatNumber(response.metrics.prefill_ms, 1)} ms</span>}<span>{response.state}</span></div></details>}
                      {!editing && <div className="message-actions"><Tooltip content={tr("复制", "Copy")}><button aria-label={tr("复制", "Copy")} onClick={() => void copyMessage(message)} title={tr("复制", "Copy")} type="button"><Icon name="copy" size={14} /></button></Tooltip>{message.role === "user" && <button aria-label={tr("编辑", "Edit")} onClick={() => setEditDraft({ messageId: message.id, text: parts.text })} title={tr("编辑", "Edit")} type="button"><Icon name="edit" size={14} /></button>}{message.role === "assistant" && <button aria-label={tr("重新生成", "Regenerate")} onClick={() => void regenerate(message)} title={tr("重新生成", "Regenerate")} type="button"><Icon name="refresh" size={14} /></button>}</div>}
                    </div>
                  </article>;
                })}</>;
});


export function SavedMessageList({ actions, ...props }: SavedMessageListProps) {
  const latest = useRef(actions);
  useLayoutEffect(() => { latest.current = actions; }, [actions]);
  const handlers = useMemo<MessageActions>(() => ({
    saveEdit: (message) => latest.current.saveEdit(message),
    copyMessage: (message) => latest.current.copyMessage(message),
    regenerate: (message) => latest.current.regenerate(message),
  }), []);
  return <MessageRows {...props} {...handlers} />;
}
