import { useEffect, useState } from 'react';
import type { ModelArtifact, RuntimeStatus } from '@shared/types/api';
import { runtimeApi, type RuntimeContextPolicy } from '../../shared/api/resources/runtime';
import type { LoadContextDefaults } from './loadContextDefaults';
import { ModelLoadMemoryEstimate } from './ModelLoadMemoryEstimate';
import { ModelLoadContextView } from '@shared/features/models/ModelLoadContextView';

interface ModelLoadContextProps {
  value: LoadContextDefaults;
  onChange: (value: LoadContextDefaults) => void;
  disabled?: boolean;
  models?: ModelArtifact[];
  runtime?: RuntimeStatus | null;
  deviceIds?: string[];
  onReadyChange?: (ready: boolean) => void;
}

export function ModelLoadContext({
  value,
  onChange,
  onReadyChange,
  disabled = false,
  models = [],
  runtime,
  deviceIds = [],
}: ModelLoadContextProps) {
  const [policy, setPolicy] = useState<RuntimeContextPolicy | null>(null);
  const model = models.length === 1 ? models[0] : undefined;
  useEffect(() => {
    let active = true;
    if (model)
      void runtimeApi
        .contextPolicy()
        .then((value) => {
          if (active) setPolicy(value);
        })
        .catch(() => {});
    return () => {
      active = false;
    };
  }, [model?.id]);
  return (
    <ModelLoadContextView
      value={value}
      onChange={onChange}
      onReadyChange={onReadyChange}
      disabled={disabled}
      models={models}
      runtime={runtime}
      policy={policy}
      renderEstimate={(context, valid, onSparseChange) => (
        <ModelLoadMemoryEstimate
          models={models}
          runtime={runtime}
          deviceIds={deviceIds}
          value={context}
          valid={valid}
          disabled={disabled}
          onSparseChange={onSparseChange}
        />
      )}
    />
  );
}
