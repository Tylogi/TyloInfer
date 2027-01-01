import type { CSSProperties } from 'react';
import type { SessionMode } from '@contracts/api';
import { useChat } from '../ChatProvider';
import { useConversationSelector } from '../state/conversationStore';
import { useVoiceLevel } from '../../voice/voiceLevelStore';
import { useSettings } from '../../settings/SettingsProvider';
import { Icon } from '@ui/primitives/display';
import { Switch } from '@ui/primitives/Switch';
const MODE_LABELS: Record<SessionMode, [string, string]> = {
  text: ['文本', 'Text'],
  voice: ['语音', 'Voice'],
  full_duplex: ['全双工', 'Full duplex'],
};

const REASONING_LEVEL_LABELS: Record<string, [string, string]> = {
  none: ['关闭', 'Off'],
  on: ['开启', 'On'],
  minimal: ['极低', 'Minimal'],
  low: ['低', 'Low'],
  medium: ['中', 'Medium'],
  high: ['高', 'High'],
  xhigh: ['超高', 'Extra High'],
  max: ['最高', 'Max'],
};

export function ChatToolbar() {
  const { settings, updateSettings, tr, english } = useSettings();
  const active = useConversationSelector(
    (state) => state.sessions.find((session) => session.id === state.activeId) ?? null,
  );
  const voiceLevel = useVoiceLevel();
  const {
    conversation: { conversationReady },
    inference,
    voice,
    busy,
    selectInteractionMode,
    toggleVoice,
  } = useChat();
  const {
    capabilities,
    realtimeAvailable,
    visionSupported,
    visionAvailable,
    effectiveSettings,
    mtpSupported,
    mtpAvailable,
    mtpServiceEnabled,
    reasoningValues,
    updateGlobalInference,
  } = inference;
  const reasoningSwitch =
    reasoningValues.length === 2 && reasoningValues[0] === 'none' && reasoningValues[1] === 'on';
  const { voiceState } = voice;
  const mode = active?.mode ?? 'text';
  return (
    <>
      {capabilities &&
        (capabilities.model_capabilities.features.audio_input ||
          capabilities.model_capabilities.features.full_duplex) && (
          <select
            aria-label={tr('交互模式', 'Interaction mode')}
            disabled={!conversationReady || busy || voiceState !== 'idle'}
            onChange={(event) => void selectInteractionMode(event.target.value as SessionMode)}
            value={active?.mode ?? mode}
          >
            {(['text', 'voice', 'full_duplex'] as SessionMode[]).map((item) => {
              const feature = capabilities.model_capabilities.features;
              const disabled =
                item === 'voice'
                  ? !feature.audio_input
                  : item === 'full_duplex'
                    ? !feature.full_duplex
                    : false;
              return (
                <option disabled={disabled} key={item} value={item}>
                  {MODE_LABELS[item][english ? 1 : 0]}
                </option>
              );
            })}
          </select>
        )}
      {realtimeAvailable && (
        <button
          aria-label={tr('语音输入', 'Voice input')}
          aria-pressed={voiceState !== 'idle' && voiceState !== 'error'}
          className="voice-button"
          disabled={!conversationReady || active?.mode === 'text' || busy}
          onClick={() => void toggleVoice()}
          style={{ '--voice-level': voiceLevel } as CSSProperties}
          title={
            active?.mode === 'text'
              ? tr('请先选择语音或全双工模式', 'Select voice or full duplex mode first')
              : voiceState === 'processing'
                ? tr('语音处理中', 'Processing voice')
                : tr('语音输入', 'Voice input')
          }
          type="button"
        >
          <span />
        </button>
      )}
      {realtimeAvailable && active?.mode !== 'text' && (
        <Switch
          label={tr('语音播放', 'Voice playback')}
          checked={settings.playbackEnabled}
          onCheckedChange={(playbackEnabled) => {
            updateSettings({ playbackEnabled });
          }}
        />
      )}
      {active?.mode === 'text' && visionSupported && (
        <button
          aria-label={tr('视觉输入', 'Vision input')}
          aria-pressed={visionAvailable && effectiveSettings.enableVision}
          disabled={!visionAvailable}
          onClick={() => {
            updateGlobalInference({ enableVision: !effectiveSettings.enableVision });
          }}
          title={
            visionAvailable
              ? tr('视觉输入', 'Vision input')
              : tr('当前模型文件没有视觉权重', 'The current model artifact has no vision weights')
          }
          type="button"
        >
          <Icon name="image" />
          {tr('视觉', 'Vision')}
        </button>
      )}
      {active?.mode === 'text' && mtpSupported && (
        <button
          aria-label="MTP"
          aria-pressed={mtpAvailable && effectiveSettings.enableMtp}
          disabled={!mtpAvailable}
          onClick={() => {
            updateGlobalInference({ enableMtp: !effectiveSettings.enableMtp });
          }}
          title={
            !mtpServiceEnabled
              ? tr('服务已关闭 MTP', 'MTP is disabled by the service')
              : mtpAvailable
                ? 'MTP'
                : tr(
                    '当前模型文件没有完整 MTP 权重',
                    'The current model artifact has no complete MTP head',
                  )
          }
          type="button"
        >
          <Icon name="text-forward" />
          MTP
        </button>
      )}
      {active?.mode === 'text' && reasoningSwitch && (
        <button
          aria-pressed={inference.sampling.reasoning_effort === 'on'}
          onClick={() => {
            updateGlobalInference({
              reasoningEffort: inference.sampling.reasoning_effort === 'on' ? 'none' : 'on',
            });
          }}
          type="button"
        >
          <Icon name="lightbulb" />
          {tr('思考', 'Thinking')}
        </button>
      )}
      {active?.mode === 'text' && !reasoningSwitch && reasoningValues.length > 0 && (
        <label
          className="composer-reasoning-control"
          data-active={
            Boolean(
              inference.sampling.reasoning_effort && inference.sampling.reasoning_effort !== 'none',
            ) || undefined
          }
          title={tr('思考档位', 'Reasoning effort')}
        >
          <span className="composer-reasoning-label" aria-hidden="true">
            <Icon name="lightbulb" />
            {tr('思考', 'Thinking')}
          </span>
          <select
            aria-label={tr('思考档位', 'Reasoning effort')}
            onChange={(event) => {
              updateGlobalInference({ reasoningEffort: event.target.value });
            }}
            value={inference.sampling.reasoning_effort ?? ''}
          >
            {reasoningValues.map((value) => (
              <option key={value} value={value}>
                {REASONING_LEVEL_LABELS[value]?.[english ? 1 : 0] ?? value}
              </option>
            ))}
          </select>
        </label>
      )}
      <span className="composer-hint">
        {voiceState !== 'idle'
          ? voiceState
          : tr('Enter 发送 · Shift+Enter 换行', 'Enter to send · Shift+Enter for newline')}
      </span>
    </>
  );
}
