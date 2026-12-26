import type { GenerationPresetResource } from '@shared/types/api';
import type { Preset } from '../../../../server/sessions/types';
import { request } from '../client';
import { presetView } from '../sessionViews';
import { generationOptions } from '../nativeSampling';
const input = (p: Omit<GenerationPresetResource, 'id' | 'created_at' | 'updated_at'>) => ({
  name: p.name,
  model: p.model ?? undefined,
  systemPrompt: p.settings.system_prompt ?? undefined,
  options: {
    ...generationOptions(p.settings.sampling),
    includeReasoningHistory: p.settings.include_reasoning_history,
    tools: p.settings.tools,
    toolChoice: p.settings.tool_choice,
    responseFormat: p.settings.response_format,
  },
  metadata: { ...p.metadata, mode: p.mode, context_size: p.context_size, settings: p.settings },
});
export const presetsApi = {
  async generationPresets() {
    return (await request<{ presets: Preset[] }>('/api/presets')).presets.map(presetView);
  },
  async createGenerationPreset(
    p: Omit<GenerationPresetResource, 'id' | 'created_at' | 'updated_at'>,
  ) {
    return presetView(
      await request<Preset>('/api/presets', { method: 'POST', body: JSON.stringify(input(p)) }),
    );
  },
  async updateGenerationPreset(
    id: string,
    p: Omit<GenerationPresetResource, 'id' | 'created_at' | 'updated_at'>,
  ) {
    return presetView(
      await request<Preset>(`/api/presets/${encodeURIComponent(id)}`, {
        method: 'PUT',
        body: JSON.stringify(input(p)),
      }),
    );
  },
  async deleteGenerationPreset(id: string) {
    await request(`/api/presets/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },
};
