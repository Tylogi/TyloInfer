import { runtimeApi } from '../../api/resources/runtime';
import { useConnectionScope } from '../../app/useConnectionScope';
import { toast } from '../../stores/toastStore';
import { ModelAliasMappingView } from '@ui/features/connections/ModelAliasMappingView';
const services = {
  modelAliases: () => runtimeApi.modelAliases(),
  configureModelAliases: (aliases: Record<string, string>) =>
    runtimeApi.configureModelAliases(aliases),
};
interface ModelAliasMappingProps {
  models: string[];
  selectedModel: string;
}

export function ModelAliasMapping({ models, selectedModel }: ModelAliasMappingProps) {
  const connectionScope = useConnectionScope();
  return (
    <ModelAliasMappingView
      models={models}
      selectedModel={selectedModel}
      services={services}
      connectionScope={connectionScope}
      notify={(message) => toast.success(message)}
    />
  );
}
