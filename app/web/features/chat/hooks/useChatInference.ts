import { useCallback, useMemo } from 'react';
import { useRuntime } from '../../../app/RuntimeProvider';
import { useSettings } from '../../settings/SettingsProvider';
import { modeTemplateSettings, type GenerationSettings } from '../../settings/configuration';
import { DOCUMENT_ACCEPT } from '../attachments';
import type { SessionMode, SamplingParams } from '@shared/types/api';

const EMPTY_REASONING_VALUES: string[] = [];

export function useChatInference(mode: SessionMode) {
  const runtimeContext = useRuntime();
  const { runtime, realtime, capabilities, selectedModel, models } = runtimeContext;
  const { settings, updateSettings } = useSettings();
  const effectiveSettings = useMemo(() => settings.inheritModelDefaults ? modeTemplateSettings(settings, mode, runtime, realtime) : settings, [settings, mode, runtime, realtime]);
  const selected = models.find((model) => model.id === selectedModel);
  const features = capabilities?.model_capabilities?.features ?? {};
  const thinkingSupported = runtime?.chat_template_capabilities?.thinking?.supported === true;
  const reasoningValues = runtime?.chat_template_capabilities?.reasoning_effort?.values ?? EMPTY_REASONING_VALUES;
  const visionSupported = Boolean(features.image_input || features.video_input);
  const visionAvailable = capabilities?.vision_available === true;
  const mtpSupported = features.mtp === true;
  const mtpAvailable = capabilities?.mtp_available === true;
  const attachmentAccept = [
    effectiveSettings.enableVision && features.image_input ? 'image/*' : '',
    effectiveSettings.enableVision && features.video_input ? 'video/*' : '',
    features.audio_input ? 'audio/*' : '', DOCUMENT_ACCEPT,
  ].filter(Boolean).join(',');
  const sampling: SamplingParams = useMemo(() => ({
    ...(selected?.source === 'local' && settings.inheritModelDefaults ? {} : { max_tokens: effectiveSettings.maxTokens }), temperature: effectiveSettings.temperature,
    top_k: effectiveSettings.topK, top_p: effectiveSettings.topP,
    presence_penalty: effectiveSettings.presencePenalty, frequency_penalty: effectiveSettings.frequencyPenalty,
    repetition_penalty: effectiveSettings.repetitionPenalty, seed: effectiveSettings.seed,
    enable_thinking: thinkingSupported && effectiveSettings.enableThinking,
    enable_vision: effectiveSettings.enableVision,
    enable_mtp: mtpSupported && mtpAvailable && effectiveSettings.enableMtp,
    reasoning_effort: effectiveSettings.reasoningEffort || null,
  }), [effectiveSettings, selected?.source, settings.inheritModelDefaults, thinkingSupported, mtpSupported, mtpAvailable]);
  const updateGlobalInference = useCallback((patch: Partial<GenerationSettings>) => {
    updateSettings({ ...effectiveSettings, ...patch, inheritModelDefaults: false, preset: 'custom' });
  }, [updateSettings, effectiveSettings]);
  const availableModelIds = useMemo(() => models.filter((model) => model.state !== 'deleted').map((model) => model.id), [models]);
  return useMemo(() => ({
    ...runtimeContext, effectiveSettings, sampling, thinkingSupported, reasoningValues,
    visionSupported, visionAvailable, mtpSupported, mtpAvailable, attachmentAccept,
    updateGlobalInference, availableModelIds, selectedModelLoading: selected?.state === 'loading',
    realtimeAvailable: realtime?.available === true,
  }), [runtimeContext, effectiveSettings, sampling, thinkingSupported, reasoningValues,
    visionSupported, visionAvailable, mtpSupported, mtpAvailable, attachmentAccept,
    updateGlobalInference, availableModelIds, selected?.state, realtime?.available]);
}
