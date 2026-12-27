import { useCallback, useMemo } from 'react';
import { mediaInputError } from '@contracts/rules/capabilities';
import { useRuntime } from '../../../app/RuntimeProvider';
import { useSettings } from '../../settings/SettingsProvider';
import { modeTemplateSettings, type GenerationSettings } from '../../settings/configuration';
import { DOCUMENT_ACCEPT } from '../attachments';
import { runtimeModelNames } from '@shared/features/runtime/modelSelection';
import type { Message, SessionMode, SamplingParams } from '@contracts/api';
import type { PendingAttachment } from '../attachments';
import { useJobStore } from '../../../stores/jobStore';

const EMPTY_REASONING_VALUES: string[] = [];

export function useChatInference(mode: SessionMode) {
  const runtimeContext = useRuntime();
  const { runtime, realtime, selectedModel: model, instances, models } = runtimeContext;
  const modelLoadingJob = useJobStore((state) =>
    state.jobs.some(
      (job) =>
        job.kind === 'model.load' &&
        job.payload.model === model &&
        ['queued', 'running', 'cancelling'].includes(job.status),
    ),
  );
  const { settings, updateSettings } = useSettings();
  const effectiveSettings = useMemo(
    () =>
      settings.inheritModelDefaults
        ? modeTemplateSettings(settings, mode, runtime, realtime)
        : settings,
    [settings, mode, runtime, realtime],
  );
  const instance = instances.find((item) => item.model === model && item.state !== 'failed');
  const template =
    !runtime?.model || runtime.model === model ? runtime?.chat_template_capabilities : undefined;
  const thinkingSupported = template?.thinking?.supported === true;
  const effort = template?.reasoning_effort;
  const reasoningValues =
    (effort?.supported ?? thinkingSupported)
      ? (effort?.values ?? EMPTY_REASONING_VALUES)
      : EMPTY_REASONING_VALUES;
  const reasoningEffort =
    (!thinkingSupported || effectiveSettings.enableThinking) &&
    reasoningValues.includes(effectiveSettings.reasoningEffort)
      ? effectiveSettings.reasoningEffort
      : null;
  const capabilities =
    runtimeContext.capabilities?.model === model ? runtimeContext.capabilities : null;
  const visionSupported = Boolean(
    capabilities?.model_capabilities.features.image_input ||
    capabilities?.model_capabilities.features.video_input,
  );
  const visionAvailable = Boolean(capabilities?.vision_available || visionSupported);
  const mediaCombinationError = useCallback(
    (history: Message[], pending: PendingAttachment[]): string | undefined => {
      const counts = { images: 0, videos: 0, audio: 0, documents: 0 };
      for (const message of history) {
        for (const part of message.parts) {
          if (part.type === 'image') counts.images++;
          else if (part.type === 'video') counts.videos++;
          else if (part.type === 'audio' || part.type === 'generated_audio') counts.audio++;
          else if (part.type === 'document') counts.documents++;
        }
      }
      for (const attachment of pending) {
        if (attachment.kind === 'image') counts.images++;
        else if (attachment.kind === 'video') counts.videos++;
        else if (attachment.kind === 'audio') counts.audio++;
        else counts.documents++;
      }
      const features = capabilities?.model_capabilities.features;
      if (features && counts.images + counts.videos > 0 && !effectiveSettings.enableVision)
        return 'Vision input is disabled for this request.';
      return mediaInputError(counts, features)?.message;
    },
    [capabilities, effectiveSettings.enableVision],
  );
  const mtpSupported =
    instance?.mtp_supported ?? capabilities?.model_capabilities.features.mtp === true;
  const mtpServiceEnabled = runtime?.mtp_service_enabled !== false;
  const mtpAvailable =
    mtpServiceEnabled && (instance?.mtp_available ?? capabilities?.mtp_available === true);
  const attachmentAccept = [
    effectiveSettings.enableVision && capabilities?.model_capabilities.features.image_input
      ? 'image/*'
      : '',
    effectiveSettings.enableVision && capabilities?.model_capabilities.features.video_input
      ? 'video/*'
      : '',
    capabilities?.model_capabilities.features.audio_input ? 'audio/*' : '',
    DOCUMENT_ACCEPT,
  ]
    .filter(Boolean)
    .join(',');
  const sampling: SamplingParams = useMemo(
    () => ({
      max_tokens: effectiveSettings.maxTokens,
      temperature: effectiveSettings.temperature,
      top_k: effectiveSettings.topK,
      top_p: effectiveSettings.topP,
      presence_penalty: effectiveSettings.presencePenalty,
      frequency_penalty: effectiveSettings.frequencyPenalty,
      repetition_penalty: effectiveSettings.repetitionPenalty,
      seed: effectiveSettings.seed,
      enable_thinking: thinkingSupported && effectiveSettings.enableThinking,
      enable_vision: effectiveSettings.enableVision,
      enable_mtp: mtpSupported && mtpAvailable && effectiveSettings.enableMtp,
      reasoning_effort: reasoningEffort,
    }),
    [effectiveSettings, thinkingSupported, reasoningEffort, mtpSupported, mtpAvailable],
  );

  const updateGlobalInference = useCallback(
    (patch: Partial<GenerationSettings>) => {
      updateSettings({
        ...effectiveSettings,
        ...patch,
        inheritModelDefaults: false,
        preset: 'custom',
      });
    },
    [updateSettings, effectiveSettings],
  );
  const availableModelNames = useMemo(
    () => runtimeModelNames(models, instances),
    [models, instances],
  );
  return useMemo(
    () => ({
      ...runtimeContext,
      capabilities,
      effectiveSettings,
      sampling,
      thinkingSupported,
      reasoningValues,
      visionSupported,
      visionAvailable,
      mediaCombinationError,
      mtpSupported,
      mtpAvailable,
      mtpServiceEnabled,
      attachmentAccept,
      updateGlobalInference,
      availableModelNames,
      selectedModelLoading: instance?.state === 'loading' || modelLoadingJob,
      realtimeAvailable: realtime?.available === true,
    }),
    [
      runtimeContext,
      capabilities,
      effectiveSettings,
      sampling,
      thinkingSupported,
      reasoningValues,
      visionSupported,
      visionAvailable,
      mediaCombinationError,
      mtpSupported,
      mtpAvailable,
      mtpServiceEnabled,
      attachmentAccept,
      updateGlobalInference,
      availableModelNames,
      instance?.state,
      modelLoadingJob,
      realtime?.available,
    ],
  );
}
