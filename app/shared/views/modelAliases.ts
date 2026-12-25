type Model = { id: string; name: string };
type Alias = { alias: string; modelId: string };

export function modelAliasMap(models: readonly Model[], entries: readonly Alias[]) {
  const names = new Map(models.map(model => [model.id, model.name]));
  return Object.fromEntries(entries.flatMap(({ alias, modelId }) => {
    const name = names.get(modelId);
    return name ? [[name, alias] as const] : [];
  }));
}

export function modelAliasChanges(models: readonly Model[], entries: readonly Alias[], aliases: Record<string, string>) {
  const previous = modelAliasMap(models, entries);
  const set: Alias[] = [], remove: string[] = [];
  for (const name of new Set([...Object.keys(previous), ...Object.keys(aliases)])) {
    const before = Object.hasOwn(previous, name) ? previous[name] : undefined;
    const next = Object.hasOwn(aliases, name) ? aliases[name]?.trim() : undefined;
    if (before === next) continue;
    const matches = models.filter(model => model.name === name);
    if (matches.length !== 1) throw new Error(`Expected a unique model named ${name}.`);
    if (next && next !== name) set.push({ modelId: matches[0]!.id, alias: next });
    if (before) remove.push(before);
  }
  return { set, remove };
}
