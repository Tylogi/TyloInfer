import { isRecord } from '@contracts/api/protocol';

export interface VoiceMessage {
  id: string;
  sessionId: string;
  role: 'user' | 'assistant';
  text: string;
  audioId?: string;
  pending?: boolean;
  created_at: string;
}

export interface LiveVoiceOutput {
  sessionId: string;
  text: string;
}

export const VOICE_HISTORY_KEY = 'tyloinfer.studio.voice-history.v1';

function isVoiceMessage(value: unknown): value is VoiceMessage {
  return (
    isRecord(value) &&
    typeof value.id === 'string' &&
    typeof value.sessionId === 'string' &&
    (value.role === 'user' || value.role === 'assistant') &&
    typeof value.text === 'string' &&
    typeof value.created_at === 'string' &&
    (value.audioId === undefined || typeof value.audioId === 'string') &&
    (value.pending === undefined || typeof value.pending === 'boolean')
  );
}

export function loadVoiceHistory(): VoiceMessage[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(VOICE_HISTORY_KEY) || '[]');
    return Array.isArray(value) ? value.filter(isVoiceMessage).slice(-200) : [];
  } catch {
    return [];
  }
}
