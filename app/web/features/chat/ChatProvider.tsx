import type { ChildrenProps } from '@ui/primitives/presentation';

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type Context,
} from 'react';
import { useMatch } from 'react-router';
import { STUDIO_PATHS } from '../../navigation';
import { sessionsApi } from '../../api/sessions';
import { runtimeApi } from '../../api/runtime';
import type { ContentPart, Session, SessionMode } from '@contracts/api';
import { studioConfirm } from '../../platform/studio';
import { useRuntime } from '../../app/RuntimeProvider';
import { errorMessage } from '@contracts/format/numbers';
import { useSettings } from '../settings/SettingsProvider';
import { useConversationSessions } from './hooks/useConversationSessions';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useChatGeneration } from './hooks/useChatGeneration';
import {
  ChatAttachmentsProvider,
  useChatAttachmentActions,
  useChatAttachmentError,
} from './ChatAttachmentsProvider';
import { useChatInference } from './hooks/useChatInference';
import { useMessageActions } from './hooks/useMessageActions';
import { useVoiceConversation } from '../voice/useVoiceConversation';
import { isGenerationBusy } from './state/generationController';
import { conversationActions, useConversationStore } from './state/conversationStore';

function useChatDomain() {
  const { controller: generation, phase: generationPhase } = useChatGeneration({
    onSessionState: (id, state, revision) => {
      conversationActions.setSessions((current) =>
        current.map((session) => (session.id === id ? { ...session, state, revision } : session)),
      );
    },
    onSynchronized: ({ session, messages, responses }) => {
      conversationActions.applySynchronized(session, messages, responses);
    },
  });
  const conversation = useConversationSessions(true, isGenerationBusy(generationPhase));
  const { active, activeId, isActiveSession, setSessions, setMessages, setError, setActiveId } =
    conversation;
  const { tr } = useSettings();
  const connectionScope = useConnectionScope();
  const runtimeContext = useRuntime();
  const { connectionRevision, refreshRuntime, voiceComponent } = runtimeContext;
  const voiceOutputReady = voiceComponent?.ready;
  const inference = useChatInference(active?.mode ?? 'text');
  const voice = useVoiceConversation(
    activeId,
    connectionRevision,
    setError,
    inference.selectedModel,
  );
  useEffect(() => {
    const controller = voice.getVoiceController();
    if (controller && !controller.active)
      void controller.setFullDuplex(active?.mode === 'full_duplex');
  }, [active?.mode, connectionRevision, voice]);
  const attachments = useChatAttachmentActions();
  const attachmentError = useChatAttachmentError();
  const operationKey = `${activeId ?? ''}:${connectionRevision}`;
  const [operationState, setOperationState] = useState({ key: operationKey, busy: false });
  const operationBusy = operationState.key === operationKey && operationState.busy;
  const setBusy = useCallback(
    (busy: boolean) => {
      setOperationState({ key: operationKey, busy });
    },
    [operationKey],
  );
  const [voiceComponentBusy, setVoiceComponentBusy] = useState(false);
  const busy = operationBusy || isGenerationBusy(generationPhase);
  const recoveryNeeded = generation.getSnapshot().recoveryNeeded;
  useEffect(() => {
    generation.reset();
  }, [activeId, connectionRevision, generation]);
  useEffect(() => {
    if (attachmentError) setError(attachmentError);
  }, [attachmentError, setError]);

  const getVoiceController = voice.getVoiceController;
  const setVoiceMessages = voice.setVoiceMessages;

  const realtimeSessionConfig = useCallback(
    (sessionId: string) => {
      const value = inference.effectiveSettings;
      return {
        sessionId,
        model: inference.selectedModel,
        systemPrompt: value.systemPrompt.trim(),
        temperature: value.temperature,
        topP: value.topP,
        topK: value.topK,
        repetitionPenalty: value.repetitionPenalty,
      };
    },
    [inference],
  );

  const generate = useCallback(
    async (
      session: Session,
      input: ContentPart[],
      optimistic = true,
      role: 'user' | 'tool' = 'user',
      onAccepted?: () => void,
    ) => {
      if (
        !isActiveSession(session.id) ||
        isGenerationBusy(generation.getPhase()) ||
        generation.getSnapshot().recoveryNeeded
      )
        return;
      if (!inference.availableModelNames.includes(inference.selectedModel)) return;
      setError(null);
      if (optimistic)
        setMessages((current) => [
          ...current,
          {
            id: crypto.randomUUID(),
            role: 'user',
            parts: input,
            parent_id: current.at(-1)?.id ?? null,
            created_at: new Date().toISOString(),
          },
        ]);
      await generation.start(
        session.id,
        {
          request_id: crypto.randomUUID(),
          model: inference.selectedModel,
          expected_revision: session.revision,
          input,
          input_role: role,
          sampling: inference.sampling,
          system_prompt: inference.effectiveSettings.systemPrompt.trim(),
          include_reasoning_history: !inference.effectiveSettings.excludeReasoning,
          tools: [],
          tool_choice: 'none',
          stream: true,
        },
        onAccepted,
      );
      void refreshRuntime();
    },
    [inference, isActiveSession, generation, refreshRuntime, setError, setMessages],
  );

  const send = useCallback(
    async (text: string, accepted: () => void) => {
      if (!active || !conversation.conversationReady || busy || recoveryNeeded) return;
      const isConnectionCurrent = connectionScope();
      const isCurrent = () => isActiveSession(active.id) && isConnectionCurrent();
      setBusy(true);
      setError(null);
      const controller = getVoiceController();
      const resumeCapture = Boolean(controller?.capturing);
      const currentInference = inference;
      try {
        if (
          active.mode !== 'text' &&
          currentInference.realtimeAvailable &&
          controller &&
          !attachments.getAttachments().length
        ) {
          if (!text) return;
          await controller.submitText(text, realtimeSessionConfig(active.id));
          if (!isCurrent()) return;
          accepted();
          setVoiceMessages((current) => [
            ...current,
            {
              id: crypto.randomUUID(),
              sessionId: active.id,
              role: 'user',
              text,
              created_at: new Date().toISOString(),
            },
          ]);
          return;
        }
        if (active.mode !== 'text' && controller?.active) await controller.stop();
        if (!isCurrent()) return;
        const mediaError = currentInference.mediaCombinationError(
          useConversationStore.getState().messages,
          attachments.getAttachments(),
        );
        if (mediaError) throw new Error(mediaError);
        const parts = await attachments.uploadAttachments();
        if (!isCurrent()) return;
        if (text) parts.push({ type: 'text', text });
        if (!parts.length) return;
        setBusy(false);
        await generate(active, parts, true, 'user', () => {
          if (!isCurrent()) return;
          accepted();
          attachments.clearAttachments();
        });
      } catch (cause) {
        if (isCurrent()) setError(errorMessage(cause));
      } finally {
        if (isCurrent()) {
          setBusy(false);
          if (resumeCapture && controller && currentInference.realtimeAvailable) {
            await controller.start(realtimeSessionConfig(active.id)).catch((cause) => {
              setError(errorMessage(cause));
            });
          }
        }
      }
    },
    [
      active,
      conversation.conversationReady,
      busy,
      recoveryNeeded,
      attachments,
      isActiveSession,
      getVoiceController,
      connectionScope,
      inference,
      setVoiceMessages,
      realtimeSessionConfig,
      generate,
      setError,
      setBusy,
    ],
  );

  const messageActions = useMessageActions({
    conversation,
    blocked: busy || recoveryNeeded || !conversation.conversationReady,
    generate,
    setBusy,
  });
  const voiceView = useMemo(
    () => ({
      voiceMessages: voice.voiceMessages,
      setVoiceMessages: voice.setVoiceMessages,
      voiceState: voice.voiceState,
      liveVoice: voice.liveVoice,
    }),
    [voice.voiceMessages, voice.setVoiceMessages, voice.voiceState, voice.liveVoice],
  );
  const conversationView = useMemo(
    () => ({
      transitioning: conversation.transitioning,
      error: conversation.error,
      setError: conversation.setError,
      selectSession: conversation.selectSession,
      createSession: conversation.createSession,
      deleteSession: conversation.deleteSession,
      renameSession: conversation.renameSession,
      conversationReady: conversation.conversationReady,
      historyReady: conversation.historyReady,
      modelAvailable: conversation.modelAvailable,
    }),
    [
      conversation.transitioning,
      conversation.error,
      conversation.setError,
      conversation.selectSession,
      conversation.createSession,
      conversation.deleteSession,
      conversation.renameSession,
      conversation.conversationReady,
      conversation.historyReady,
      conversation.modelAvailable,
    ],
  );

  const {
    sessions: conversationSessions,
    transitioning: conversationTransitioning,
    deleteSession: deleteConversationSession,
    deleteAllSessions,
  } = conversation;

  const deleteConversation = useCallback(
    async (id: string) => {
      const session = conversationSessions.find((item) => item.id === id);
      if (!session || busy || conversationTransitioning) return;
      const isConnectionCurrent = connectionScope();
      const title = session.title || tr('未命名会话', 'Untitled chat');
      if (
        !(await studioConfirm(
          tr(`删除对话“${title}”？此操作无法撤销。`, `Delete "${title}"? This cannot be undone.`),
        ))
      )
        return;
      if (!isConnectionCurrent()) return;
      if ((await deleteConversationSession(id)) && isConnectionCurrent()) {
        setVoiceMessages((current) => current.filter((message) => message.sessionId !== id));
      }
    },
    [
      conversationSessions,
      conversationTransitioning,
      deleteConversationSession,
      connectionScope,
      busy,
      setVoiceMessages,
      tr,
    ],
  );

  const deleteAllConversations = useCallback(async () => {
    if (busy || conversationTransitioning || !conversationSessions.length) return;
    const isConnectionCurrent = connectionScope();
    if (
      !(await studioConfirm(
        tr(
          '删除此服务中的全部对话？包括消息与未发送的草稿，此操作无法撤销。',
          'Delete all conversations on this server, including messages and unsent drafts? This cannot be undone.',
        ),
      )) ||
      !isConnectionCurrent()
    )
      return;
    const deleted = new Set(await deleteAllSessions());
    if (deleted.size && isConnectionCurrent())
      setVoiceMessages((current) => current.filter((message) => !deleted.has(message.sessionId)));
  }, [
    conversationSessions,
    conversationTransitioning,
    deleteAllSessions,
    busy,
    connectionScope,
    setVoiceMessages,
    tr,
  ]);

  const clearActiveConversation = useCallback(async () => {
    const isConnectionCurrent = connectionScope();
    if (
      !active ||
      busy ||
      recoveryNeeded ||
      !(await studioConfirm(tr('清空当前对话？', 'Clear this conversation?'))) ||
      !isConnectionCurrent() ||
      !isActiveSession(active.id)
    )
      return;
    setBusy(true);
    try {
      const replacement = await sessionsApi.createSession(undefined, active.mode);
      if (!isConnectionCurrent() || !isActiveSession(active.id)) return;
      await sessionsApi.deleteSession(active.id);
      if (!isConnectionCurrent() || !isActiveSession(active.id)) return;
      setSessions((current) => [
        replacement,
        ...current.filter((session) => session.id !== active.id),
      ]);
      setVoiceMessages((current) => current.filter((message) => message.sessionId !== active.id));
      setActiveId(replacement.id);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }, [
    active,
    busy,
    recoveryNeeded,
    connectionScope,
    isActiveSession,
    tr,
    setSessions,
    setVoiceMessages,
    setActiveId,
    setError,
    setBusy,
  ]);

  const selectInteractionMode = useCallback(
    async (mode: SessionMode) => {
      if (!active || busy || active.mode === mode) return;
      const isConnectionCurrent = connectionScope();
      setBusy(true);
      try {
        await getVoiceController()?.stop();
        if (!isConnectionCurrent() || !isActiveSession(active.id)) return;
        const updated = await sessionsApi.updateSession(active.id, { mode });
        if (!isConnectionCurrent()) return;
        setSessions((current) =>
          current.map((session) => (session.id === updated.id ? updated : session)),
        );
      } catch (cause) {
        setError(errorMessage(cause));
      } finally {
        setBusy(false);
      }
    },
    [
      active,
      busy,
      connectionScope,
      isActiveSession,
      getVoiceController,
      setSessions,
      setError,
      setBusy,
    ],
  );

  const toggleVoice = useCallback(async () => {
    if (!active || active.mode === 'text' || !inference.realtimeAvailable || busy) return;
    await getVoiceController()
      ?.toggleCapture(realtimeSessionConfig(active.id))
      .catch((cause) => {
        setError(errorMessage(cause));
      });
  }, [active, busy, getVoiceController, inference, realtimeSessionConfig, setError]);

  const installOrEnableVoiceOutput = useCallback(async () => {
    if (voiceComponentBusy) return;
    setVoiceComponentBusy(true);
    try {
      if (voiceOutputReady) {
        const result = await runtimeApi.activateVoiceOutputComponent();
        if (!result.active)
          throw new Error(result.error || result.reason || 'Voice output activation failed');
      } else await runtimeApi.installVoiceOutputComponent();
      await refreshRuntime(false);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setVoiceComponentBusy(false);
    }
  }, [voiceComponentBusy, voiceOutputReady, refreshRuntime, setError]);

  return useMemo(
    () => ({
      conversation: conversationView,
      inference,
      voice: voiceView,
      messageActions,
      generation,
      generationPhase,
      busy,
      recoveryNeeded,
      send,
      clearActiveConversation,
      deleteConversation,
      deleteAllConversations,
      selectInteractionMode,
      toggleVoice,
      voiceComponentBusy,
      installOrEnableVoiceOutput,
    }),
    [
      conversationView,
      inference,
      voiceView,
      messageActions,
      generation,
      generationPhase,
      busy,
      recoveryNeeded,
      send,
      clearActiveConversation,
      deleteConversation,
      deleteAllConversations,
      selectInteractionMode,
      toggleVoice,
      voiceComponentBusy,
      installOrEnableVoiceOutput,
    ],
  );
}

type ChatDomain = ReturnType<typeof useChatDomain>;
const hotData = import.meta.hot?.data as { chatContext?: Context<ChatDomain | null> } | undefined;
const ChatContext: Context<ChatDomain | null> =
  hotData?.chatContext ?? createContext<ChatDomain | null>(null);
if (hotData) hotData.chatContext = ChatContext;

export function ChatProvider({ children }: ChildrenProps) {
  // Start Chat on first visit, then keep active generations alive across navigation.
  const onChatPage = useMatch(STUDIO_PATHS.chat) !== null;
  const [visited, setVisited] = useState(onChatPage);
  if (onChatPage && !visited) setVisited(true);
  if (!onChatPage && !visited) return children;

  return (
    <ChatAttachmentsProvider>
      <ChatLifecycleProvider>{children}</ChatLifecycleProvider>
    </ChatAttachmentsProvider>
  );
}

function ChatLifecycleProvider({ children }: ChildrenProps) {
  const value = useChatDomain();
  return <ChatContext.Provider value={value}>{children}</ChatContext.Provider>;
}

export function useChat() {
  const value = useContext(ChatContext);
  if (!value) throw new Error('ChatProvider is missing');
  return value;
}
