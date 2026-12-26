import { modelAliasPattern } from '../inference/models/alias.ts';

type Model = { id: string; name: string };
type Alias = { alias: string; modelId: string };
type AliasStore = {
  aliases(): Promise<readonly Alias[]>;
  setAlias(alias: string, id: string): Promise<unknown>;
  removeAlias(alias: string): Promise<unknown>;
};

export function modelAliasMap(models: readonly Model[], entries: readonly Alias[]) {
  const names = new Map(models.map((model) => [model.id, model.name]));
  return Object.fromEntries(
    entries.flatMap(({ alias, modelId }) => {
      const name = names.get(modelId);
      return name && alias && alias !== name ? [[name, alias] as const] : [];
    }),
  );
}

export async function applyModelAliases(
  models: readonly Model[],
  aliases: Record<string, string>,
  store: AliasStore,
  check?: () => void,
) {
  check?.();
  const entries = await store.aliases();
  const previous = modelAliasMap(models, entries);
  const changed = new Set<string>();
  const desired = new Map<string, string>();
  const ids = new Map<string, string[]>();
  for (const { name, id } of models) {
    const group = ids.get(name) ?? [];
    group.push(id);
    ids.set(name, group);
  }
  const used = new Set<string>();
  for (const name of new Set([...ids.keys(), ...Object.keys(aliases)])) {
    const next = Object.hasOwn(aliases, name) ? aliases[name]?.trim() : '';
    const matches = ids.get(name) ?? [];
    if (next && next !== name) {
      if (!modelAliasPattern.test(next) || ids.has(next) || used.has(next))
        throw new Error(`Invalid or duplicate model alias: ${next}`);
      used.add(next);
      if (Object.hasOwn(previous, name) && previous[name] === next) continue;
      if (matches.length !== 1) throw new Error(`Expected a unique model named ${name}.`);
      desired.set(next, matches[0]!);
    }
    for (const id of matches) changed.add(id);
  }
  // Free every old owner before assigning any key, including both sides of a swap.
  for (const { alias, modelId } of entries) {
    if (desired.get(alias) === modelId) {
      desired.delete(alias);
      continue;
    }
    if (changed.has(modelId) || desired.has(alias)) {
      check?.();
      await store.removeAlias(alias);
    }
  }
  for (const [alias, modelId] of desired) {
    check?.();
    await store.setAlias(alias, modelId);
  }
  check?.();
  const fresh = await store.aliases();
  check?.();
  return { aliases: modelAliasMap(models, fresh) };
}
