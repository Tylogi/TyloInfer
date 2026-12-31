import type { ModelAlias } from '../api/native.ts';
export const modelAliasPattern = /^[\w][\w./:-]{0,127}$/;

type Model = { id: string; name: string };
export function modelAliasMap(models: readonly Model[], entries: readonly ModelAlias[]) {
  const names = new Map(models.map((model) => [model.id, model.name]));
  return Object.fromEntries(
    entries.flatMap(({ alias, modelId }) => {
      const name = names.get(modelId);
      return name && alias && alias !== name ? [[name, alias] as const] : [];
    }),
  );
}
