import { clientOriginForListener } from '../../shared/net/listener.ts';
import { Api } from '../../server/api/server.ts';
import { Sessions } from '../../server/sessions/sessions.ts';
import type { InferenceService } from '../../shared/inference/service.ts';
import { ServerError } from '../../shared/inference/errors.ts';
import { fields, object, integer } from './validation.ts';
import type { RpcCall } from './types.ts';

/** Exposes the host's existing models through the same API as Studio. */
export class PluginService {
  readonly api: Api;
  constructor(inference: InferenceService) {
    this.api = new Api({
      ...inference,
      sessions: new Sessions(inference.database, inference.media),
    });
  }
  async start() {
    const { host, port } = this.api.configuredAddress;
    try {
      await this.api.listen(host, port || 8090);
    } catch (error) {
      if (!(error instanceof ServerError) || error.code !== 'listener_port_in_use') throw error;
      await this.api.listen(host, 0);
    }
  }
  snapshot() {
    const { host, port } = this.api.address;
    const configured = this.api.configuredAddress;
    const base = `${clientOriginForListener(host, port)}/v1`;
    return {
      host,
      port,
      configuredHost: configured.host,
      configuredPort: configured.port,
      configurable: true,
      openai_base_url: base,
      anthropic_base_url: base,
      authentication: {
        enabled: this.api.auth.enabled,
        has_key: this.api.auth.enabled,
        environment: this.api.auth.environment,
      },
    };
  }
  configure(input: unknown) {
    this.api.saveListener(input);
    return this.snapshot();
  }
  close() {
    return this.api.close();
  }
}

export function resolveServiceCall(endpoint: string, payload: any): RpcCall | null {
  if (endpoint === 'service/get' && fields(payload, []))
    return { kind: 'read', validResult: object };
  if (
    endpoint === 'service/listen' &&
    fields(payload, ['port', 'host']) &&
    (payload.port !== undefined || payload.host !== undefined) &&
    (payload.port === undefined || integer(payload.port, 1, 65535)) &&
    (payload.host === undefined || payload.host === '127.0.0.1' || payload.host === '0.0.0.0')
  )
    return { kind: 'write', validResult: object };
  if (
    endpoint === 'service/authentication' &&
    fields(payload, ['enabled', 'apiKey'], ['enabled']) &&
    typeof payload.enabled === 'boolean'
  )
    return { kind: 'write', validResult: object };
  return null;
}
