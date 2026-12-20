import { Api } from '../../server/api/server.ts';
import { Sessions } from '../../server/sessions/sessions.ts';
import type { InferenceService } from '../../shared/inference/service.ts';
import { ServerError } from '../../shared/inference/errors.ts';
import { fields, object, integer } from './validation.ts';
import type { RpcCall } from './types.ts';

/** Exposes the host's existing models through the same API as Studio. */
export class PluginService {
  readonly api: Api;
  readonly inference: InferenceService;
  constructor(inference: InferenceService) {
    this.inference = inference;
    this.api = new Api({ ...inference, sessions: new Sessions(inference.database, inference.media) });
  }
  async start() {
    const saved = this.inference.database.getSetting<{ port: number } | null>('listener', null);
    try { await this.api.listen('127.0.0.1', saved?.port ?? 8090); }
    catch (error) {
      if (!(error instanceof ServerError) || error.code !== 'listener_port_in_use') throw error;
      await this.api.listen('127.0.0.1', 0);
    }
  }
  snapshot() {
    const { port } = this.api.address;
    const base = `http://127.0.0.1:${port}/v1`;
    return { port, configuredPort: this.api.configuredPort, configurable: true, openai_base_url: base, anthropic_base_url: base,
      authentication: { enabled: this.api.auth.enabled, has_key: this.api.auth.enabled, environment: this.api.auth.environment } };
  }
  async configure(port: number) {
    await this.api.saveListener(port);
    return this.snapshot();
  }
  close() { return this.api.close(); }
}

export function resolveServiceCall(endpoint: string, payload: any): RpcCall | null {
  if (endpoint === 'service/get' && fields(payload, [])) return { kind: 'read', validResult: object };
  if (endpoint === 'service/listen' && fields(payload, ['port'], ['port']) && integer(payload.port, 1, 65535))
    return { kind: 'write', validResult: object };
  if (endpoint === 'service/authentication' && fields(payload, ['enabled', 'apiKey'], ['enabled']) && typeof payload.enabled === 'boolean')
    return { kind: 'write', validResult: object };
  return null;
}
