
import type { Preset, SessionMode } from '@shared/types/api';
import { type GenerationSettings, DEFAULT_SETTINGS } from './configuration';

export type StoredPresetSettings = Pick<
  GenerationSettings,
  | "systemPrompt"
  | "maxTokens"
  | "temperature"
  | "topP"
  | "topK"
  | "repetitionPenalty"
  | "presencePenalty"
  | "frequencyPenalty"
  | "enableThinking"
  | "enableVision"
  | "enableMtp"
  | "reasoningEffort"
  | "excludeReasoning"
  | "seed"
>;

export interface StoredPreset {
  id?: string;
  name: string;
  settings: StoredPresetSettings;
  inheritGlobalSettings: boolean;
  contextSize: number | null;
  model?: string | null;
  mode?: SessionMode | null;
  icon?: string;
  updatedAt: string;
}

export const STORED_PRESETS_KEY = "tyloinfer.studio.presets.v1";


export function presetSnapshot(settings: GenerationSettings): StoredPresetSettings {
  return {
    systemPrompt: settings.systemPrompt,
    maxTokens: settings.maxTokens,
    temperature: settings.temperature,
    topP: settings.topP,
    topK: settings.topK,
    repetitionPenalty: settings.repetitionPenalty,
    presencePenalty: settings.presencePenalty,
    frequencyPenalty: settings.frequencyPenalty,
    enableThinking: settings.enableThinking,
    enableVision: settings.enableVision,
    enableMtp: settings.enableMtp,
    reasoningEffort: settings.reasoningEffort,
    excludeReasoning: settings.excludeReasoning,
    seed: settings.seed,
  };
}


export function loadStoredPresets(key = STORED_PRESETS_KEY): StoredPreset[] {
  try {
    const decoded = JSON.parse(localStorage.getItem(key) || "[]");
    if (!Array.isArray(decoded)) return [];
    const fallback = presetSnapshot(DEFAULT_SETTINGS);
    return decoded.flatMap((candidate): StoredPreset[] => {
      if (!candidate || typeof candidate !== "object") return [];
      const raw = candidate as Record<string, unknown>;
      const name = typeof raw.name === "string" ? raw.name.replace(/\s+/g, " ").trim() : "";
      const source =
        raw.settings && typeof raw.settings === "object"
          ? (raw.settings as Record<string, unknown>)
          : {};
      if (!name) return [];
      const number = (key: keyof StoredPresetSettings, defaultValue: number) => {
        const value = Number(source[key]);
        return Number.isFinite(value) ? value : defaultValue;
      };
      const contextSize = Number(raw.contextSize);
      return [{
        id: typeof raw.id === "string" ? raw.id : undefined,
        name: name.slice(0, 64),
        settings: {
          systemPrompt:
            typeof source.systemPrompt === "string" ? source.systemPrompt : fallback.systemPrompt,
          maxTokens: number("maxTokens", fallback.maxTokens),
          temperature: number("temperature", fallback.temperature),
          topP: number("topP", fallback.topP),
          topK: number("topK", fallback.topK),
          repetitionPenalty: number("repetitionPenalty", fallback.repetitionPenalty),
          presencePenalty: number("presencePenalty", fallback.presencePenalty),
          frequencyPenalty: number("frequencyPenalty", fallback.frequencyPenalty),
          enableThinking:
            typeof source.enableThinking === "boolean"
              ? source.enableThinking
              : fallback.enableThinking,
          enableVision:
            typeof source.enableVision === "boolean"
              ? source.enableVision
              : fallback.enableVision,
          enableMtp:
            typeof source.enableMtp === "boolean"
              ? source.enableMtp
              : fallback.enableMtp,
          reasoningEffort:
            typeof source.reasoningEffort === "string"
              ? source.reasoningEffort
              : fallback.reasoningEffort,
          excludeReasoning:
            typeof source.excludeReasoning === "boolean"
              ? source.excludeReasoning
              : fallback.excludeReasoning,
          seed:
            source.seed == null || source.seed === ""
              ? null
              : number("seed", fallback.seed ?? 0),
        },
        inheritGlobalSettings:
          typeof raw.inheritGlobalSettings === "boolean" ? raw.inheritGlobalSettings : true,
        contextSize:
          Number.isFinite(contextSize) && contextSize >= 512
            ? Math.floor(contextSize)
            : null,
        model: typeof raw.model === "string" ? raw.model : null,
        mode:
          raw.mode === "text" || raw.mode === "voice" || raw.mode === "full_duplex"
            ? raw.mode
            : null,
        icon: typeof raw.icon === "string" ? raw.icon.slice(0, 8) : undefined,
        updatedAt:
          typeof raw.updatedAt === "string" ? raw.updatedAt : new Date(0).toISOString(),
      }];
    }).slice(0, 50);
  } catch {
    return [];
  }
}


export function storedPresetFromResource(preset: Preset): StoredPreset {
  const options = preset.options;
  return {
    id: preset.id,
    name: preset.name,
    settings: {
      systemPrompt: preset.systemPrompt ?? '',
      maxTokens: options.maxTokens ?? DEFAULT_SETTINGS.maxTokens,
      temperature: options.temperature ?? DEFAULT_SETTINGS.temperature,
      topP: options.topP ?? DEFAULT_SETTINGS.topP,
      topK: options.topK ?? DEFAULT_SETTINGS.topK,
      repetitionPenalty: options.repetitionPenalty ?? DEFAULT_SETTINGS.repetitionPenalty,
      presencePenalty: options.presencePenalty ?? DEFAULT_SETTINGS.presencePenalty,
      frequencyPenalty: options.frequencyPenalty ?? DEFAULT_SETTINGS.frequencyPenalty,
      enableThinking: options.template?.enable_thinking === true,
      enableVision: options.enableVision ?? DEFAULT_SETTINGS.enableVision,
      enableMtp: options.enableMtp ?? DEFAULT_SETTINGS.enableMtp,
      reasoningEffort: typeof options.template?.reasoning_effort === 'string' ? options.template.reasoning_effort : '',
      excludeReasoning: options.includeReasoningHistory === false,
      seed: options.seed ?? null,
    },
    inheritGlobalSettings: preset.metadata.inheritGlobalSettings !== false,
    contextSize: typeof preset.metadata.contextSize === 'number' ? preset.metadata.contextSize : null,
    model: preset.model,
    mode: ['text', 'voice', 'full_duplex'].includes(String(preset.metadata.mode)) ? preset.metadata.mode as SessionMode : null,
    icon: typeof preset.metadata.icon === 'string' ? preset.metadata.icon : undefined,
    updatedAt: preset.updatedAt,
  };
}

export function presetResourceBody(preset: StoredPreset, fallbackModel: string, fallbackMode: SessionMode): Omit<Preset, 'id' | 'createdAt' | 'updatedAt'> {
  return {
    name: preset.name,
    model: preset.model ?? fallbackModel,
    systemPrompt: preset.settings.systemPrompt,
    options: {
      maxTokens: preset.settings.maxTokens,
      temperature: preset.settings.temperature,
      topK: preset.settings.topK,
      topP: preset.settings.topP,
      presencePenalty: preset.settings.presencePenalty,
      frequencyPenalty: preset.settings.frequencyPenalty,
      repetitionPenalty: preset.settings.repetitionPenalty,
      ...(preset.settings.seed === null ? {} : { seed: preset.settings.seed }),
      enableVision: preset.settings.enableVision,
      enableMtp: preset.settings.enableMtp,
      template: { enable_thinking: preset.settings.enableThinking, reasoning_effort: preset.settings.reasoningEffort },
      includeReasoningHistory: !preset.settings.excludeReasoning,
    },
    metadata: {
      mode: preset.mode ?? fallbackMode,
      contextSize: preset.contextSize,
      icon: preset.icon || preset.name.slice(0, 1).toLocaleUpperCase(),
      inheritGlobalSettings: preset.inheritGlobalSettings,
    },
  };
}
