import type { ModelsOptions } from '../../../inference/models/models.ts';

export function fixtureReads(modelType = 'fixture'): NonNullable<ModelsOptions['rpc']> {
  return {
    getHardware: () => Promise.resolve({ backend: 'metal', pluginAbi: 1, cudaRuntimeMajor: 0 }),
    inspectModel: () =>
      Promise.resolve({
        config: { model_type: modelType },
        tensors: { weight: { shape: [2, 2], nbytes: 4 } },
      }),
    decodeTokens: () => Promise.reject(new Error('Unexpected fixture token decoding')),
  };
}
