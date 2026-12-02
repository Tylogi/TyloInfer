import type { Preset } from '@shared/types/api';
import { request } from '../client';

type PresetInput = Omit<Preset, 'id' | 'createdAt' | 'updatedAt'>;

export const presetsApi = {
  async generationPresets(): Promise<Preset[]> { return (await request<{ presets: Preset[] }>('/api/presets')).presets; },
  createGenerationPreset(body: PresetInput): Promise<Preset> {
    return request('/api/presets', { method: 'POST', body: JSON.stringify(body) });
  },
  updateGenerationPreset(id: string, body: PresetInput): Promise<Preset> {
    return request(`/api/presets/${encodeURIComponent(id)}`, { method: 'PUT', body: JSON.stringify(body) });
  },
  async deleteGenerationPreset(id: string): Promise<void> { await request(`/api/presets/${encodeURIComponent(id)}`, { method: 'DELETE' }); },
};
