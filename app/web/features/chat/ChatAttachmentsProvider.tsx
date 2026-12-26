import type { ChildrenProps } from '@shared/presentation';

import { createContext, useContext, useEffect, useMemo, useState } from 'react';
import { useRuntime } from '../../app/RuntimeProvider';
import type { PendingAttachment } from './attachments';
import { useChatAttachments } from './hooks/useChatAttachments';
import { useConversationSelector } from './state/conversationStore';

type AttachmentActions = Pick<
  ReturnType<typeof useChatAttachments>,
  | 'getAttachments'
  | 'selectAttachments'
  | 'removeAttachment'
  | 'clearAttachments'
  | 'uploadAttachments'
>;

const ActionsContext = createContext<AttachmentActions | null>(null);
const AttachmentsContext = createContext<PendingAttachment[] | null>(null);
const ErrorContext = createContext<string | null>(null);

export function ChatAttachmentsProvider({ children }: ChildrenProps) {
  const activeId = useConversationSelector((state) => state.activeId);
  const { connectionRevision } = useRuntime();
  const [error, setError] = useState<string | null>(null);
  const {
    attachments,
    getAttachments,
    selectAttachments,
    removeAttachment,
    clearAttachments,
    uploadAttachments,
  } = useChatAttachments(activeId, connectionRevision, setError);
  useEffect(() => {
    setError(null);
  }, [activeId, connectionRevision]);
  const actions = useMemo(
    () => ({
      getAttachments,
      selectAttachments,
      removeAttachment,
      clearAttachments,
      uploadAttachments,
    }),
    [getAttachments, selectAttachments, removeAttachment, clearAttachments, uploadAttachments],
  );

  return (
    <ActionsContext.Provider value={actions}>
      <AttachmentsContext.Provider value={attachments}>
        <ErrorContext.Provider value={error}>{children}</ErrorContext.Provider>
      </AttachmentsContext.Provider>
    </ActionsContext.Provider>
  );
}

export function useChatAttachmentActions(): AttachmentActions {
  const actions = useContext(ActionsContext);
  if (!actions) throw new Error('ChatAttachmentsProvider is missing');
  return actions;
}

export function useChatAttachmentList(): PendingAttachment[] {
  const attachments = useContext(AttachmentsContext);
  if (!attachments) throw new Error('ChatAttachmentsProvider is missing');
  return attachments;
}

export function useChatAttachmentError(): string | null {
  return useContext(ErrorContext);
}
