import type { InferenceService } from '../../shared/inference/service.ts';
import type { CoreValues, CoreParams } from '../../shared/contracts/rpc/schema.ts';

type PluginIdentity = CoreValues['engine'];
export function coreReads({ models, downloads }: InferenceService, identity: PluginIdentity) {
  return {
    engine: () => identity,
    models: async (params, signal) => ({ models: await models.list(params, signal) }),
    resources: () => models.resources(),
    aliases: () => ({ aliases: models.aliases() }),
    configuration: () => models.configuration(),
    profiles: () => ({ profiles: models.profiles() }),
    nodes: async (params) => ({ nodes: await models.listNodes(params.refresh) }),
    metrics: (params) => ({ metrics: models.metrics(params.model, params.limit) }),
    downloads: (params) => ({ downloads: downloads.list(params) }),
    download_directory: () => ({ directory: downloads.directory() }),
  } satisfies {
    [K in keyof CoreValues]: (
      params: CoreParams,
      signal?: AbortSignal,
    ) => CoreValues[K] | Promise<CoreValues[K]>;
  };
}
