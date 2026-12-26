import type { ComponentProps } from 'react';
import { modelsApi } from '../../shared/api/resources/models';
import { ModelLoadMemoryEstimateView } from '@shared/features/models/ModelLoadMemoryEstimateView';

const readProfile = (id: string, signal: AbortSignal) =>
  modelsApi.modelCacheProfile(id, signal, true);

export function ModelLoadMemoryEstimate(
  props: Omit<ComponentProps<typeof ModelLoadMemoryEstimateView>, 'readProfile'>,
) {
  return <ModelLoadMemoryEstimateView {...props} readProfile={readProfile} />;
}
