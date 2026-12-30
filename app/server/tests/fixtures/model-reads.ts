import type { ModelsOptions } from '../../../inference/models/models.ts';
import type { LoadPlan, ModelPlanInput } from '../../../contracts/api/native.ts';

export function fixturePlan(input: ModelPlanInput): Promise<LoadPlan> {
  const context = input.settings.contextSize ?? input.settings.maxContextSize ?? 4096;
  return Promise.resolve({
    contextSize: context,
    maxContext: context,
    precision: input.settings.kvQuantizationBits || 16,
    weightsBytes: null,
    expertRamBytes: null,
    expertSsdBytes: null,
    kvBytes: null,
    gpuBudgetBytes: null,
    ramRequiredBytes: null,
    ramWorkingSetBytes: null,
    ramBudgetBytes: null,
    ssdCapacityBytes: null,
    ssdRequiredBytes: null,
    ssdAvailableBytes: input.diskAvailableBytes,
    cacheMode: 'legacy',
    residentBytes: null,
    availableBytes: null,
    usable: true,
    components: [],
    settings: input.settings,
    ...(input.pairedSettings ? { pairedSettings: input.pairedSettings } : {}),
  });
}
export function fixtureReads(modelType = 'fixture'): NonNullable<ModelsOptions['rpc']> {
  return {
    getHardware: () => Promise.resolve({ backend: 'metal', pluginAbi: 1, cudaRuntimeMajor: 0 }),
    inspectModel: () =>
      Promise.resolve({
        config: { model_type: modelType },
        tensors: { weight: { shape: [2, 2], nbytes: 4 } },
      }),
    decodeTokens: () => Promise.reject(new Error('Unexpected fixture token decoding')),
    planModel: fixturePlan,
  };
}
