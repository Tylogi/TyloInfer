import type { ComponentProps } from 'react';
import { modelsApi } from '../../api/models';
import { ModelLoadMemoryEstimateView } from '@ui/features/models/ModelLoadMemoryEstimateView';

export function ModelLoadMemoryEstimate(
  props: Omit<ComponentProps<typeof ModelLoadMemoryEstimateView>, 'readProfile' | 'readPlan'>,
) {
  return (
    <ModelLoadMemoryEstimateView
      {...props}
      readProfile={modelsApi.modelCacheProfile}
      readPlan={modelsApi.loadPlan}
    />
  );
}
