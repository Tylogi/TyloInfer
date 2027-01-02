import { useEffect, useMemo, useRef } from 'react';
import { apiConnectionRevision } from '../../../api/client';
import { sessionsApi } from '../../../api/sessions';
import type { SessionSummary, StoredMessage } from '@contracts/api';
import type { Message, MessagePart } from '@contracts/api/protocol';
import { messageText } from '../messageParts';
import type { useConversationSessions } from './useConversationSessions';
import { errorMessage } from '@contracts/format/numbers';

interface MessageActionOptions {
  conversation: ReturnType<typeof useConversationSessions>;
  blocked: boolean;
  generate: (session: SessionSummary, message: Message, optimistic: boolean) => Promise<void>;
  setBusy: (busy: boolean) => void;
}

export function useMessageActions({
  conversation,
  blocked,
  generate,
  setBusy,
}: MessageActionOptions) {
  const latest = useRef({ conversation, blocked, generate, setBusy });
  useEffect(() => {
    latest.current = { conversation, blocked, generate, setBusy };
  }, [conversation, blocked, generate, setBusy]);

  return useMemo(() => {
    async function resend(
      user: StoredMessage,
      content: Message['content'],
      onCommitted?: () => void,
    ): Promise<boolean> {
      const { conversation, blocked, generate, setBusy } = latest.current;
      const { active, messages, setMessages, setSessions, setRequests, setError } = conversation;
      if (!active || blocked || user.role !== 'user' || !content?.length) return false;
      const { id, createdAt, ...input } = user;
      const index = messages.findIndex((item) => item.id === id);
      if (index < 0) return false;
      input.content = content;
      const connection = apiConnectionRevision();
      const current = () =>
        connection === apiConnectionRevision() && conversation.isActiveSession(active.id);
      setBusy(true);
      try {
        const rewound = await sessionsApi.rewindSession(
          active.id,
          active.revision,
          messages[index - 1]?.id ?? null,
        );
        if (!current()) return false;
        const previous = messages.slice(0, index);
        setSessions((items) =>
          items.map((session) => (session.id === rewound.id ? rewound : session)),
        );
        setMessages([...previous, { ...input, id, createdAt }]);
        const retained = new Set(previous.map((item) => item.id));
        setRequests((items) =>
          Object.fromEntries(Object.entries(items).filter(([id]) => retained.has(id))),
        );
        onCommitted?.();
        await generate(rewound, input, false);
        return true;
      } catch (cause) {
        if (current()) setError(errorMessage(cause));
        return false;
      } finally {
        setBusy(false);
      }
    }

    function saveEdit(message: StoredMessage, draftText: string, onCommitted: () => void) {
      const text = draftText.trim();
      if (!Array.isArray(message.content)) return resend(message, text, onCommitted);
      const parts: MessagePart[] = message.content.filter((part) => part.type !== 'text');
      if (text) {
        const index = message.content.findIndex((part) => part.type === 'text');
        parts.splice(index < 0 ? parts.length : index, 0, { type: 'text', text });
      }
      return resend(message, parts, onCommitted);
    }

    async function regenerate(message: StoredMessage) {
      if (message.role !== 'assistant') return;
      const { messages } = latest.current.conversation;
      const index = messages.findIndex((item) => item.id === message.id);
      if (index < 0) return;
      const user = messages.slice(0, index).findLast((item) => item.role === 'user');
      if (user) await resend(user, user.content);
    }

    async function copyMessage(message: StoredMessage) {
      const { setError } = latest.current.conversation;
      try {
        await navigator.clipboard.writeText(
          [message.reasoning_content, messageText(message)].filter(Boolean).join('\n\n'),
        );
      } catch (cause) {
        setError(errorMessage(cause));
      }
    }

    return { saveEdit, regenerate, copyMessage };
  }, []);
}
