import { ModelBridgeError } from './model-api.ts';
export interface ConnectionInfo { serverId: string; baseUrl: string; openaiUrl: string; anthropicUrl: string }
export function validateConnectionInfo(value: any): ConnectionInfo {
  const invalid = () => new ModelBridgeError('tyloinfer/core-invalid-response', 'Invalid server connection metadata');
  const address = (value: any) => { if (typeof value !== 'string' || value.length > 4096) throw invalid(); let url: URL; try { url = new URL(value); } catch { throw invalid(); } if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) throw invalid(); return url; };
  if (!value || typeof value.serverId !== 'string' || !value.serverId) throw invalid();
  const base = address(value.baseUrl), openai = address(value.openaiUrl), anthropic = address(value.anthropicUrl);
  const expected = new URL(base); expected.pathname = base.pathname.replace(/\/v1\/?$/, '').replace(/\/$/, '') + '/v1';
  if (openai.href !== expected.href || anthropic.href !== expected.href + '/messages') throw invalid();
  return { serverId: value.serverId, baseUrl: base.href, openaiUrl: openai.href, anthropicUrl: anthropic.href };
}
