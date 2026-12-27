import { basename, dirname } from 'node:path';
import type { ModelRecord } from './models.ts';
import { checkpointKey, isQuantization } from '../../../contracts/catalog/checkpoint.ts';

type Checkpoint = ModelRecord & Required<Pick<ModelRecord, 'path' | 'gguf'>>;

// Limit matching to the same folder or a repository with separate quantization folders.
export function companionCandidates(records: ModelRecord[]) {
  const files = records.filter((item): item is Checkpoint => !!item.path && !!item.gguf);
  const models = files
    .filter((item) => !item.gguf.component)
    .map((model) => ({
      model,
      key: checkpointKey(model.name),
      dir: dirname(model.path),
      mtpIds: [] as string[],
      projectors: [] as Checkpoint[],
    }));
  for (const component of files) {
    const kind = component.gguf.component;
    if (!kind) continue;
    const folder = dirname(component.path);
    const root = basename(folder).toLowerCase() === kind ? dirname(folder) : folder;
    const name = component.name.replace(/^(?:mmproj|mtp)[-_.]?/i, '');
    const generic = !name || isQuantization(name) || name === component.name;
    const nearby = models.filter(
      ({ dir }) =>
        dir === folder || dir === root || (dirname(dir) === root && isQuantization(basename(dir))),
    );
    const key = checkpointKey(name);
    const named = nearby.filter((model) => model.key === key);
    const targets = named.length || !generic ? named : nearby;
    if (new Set(targets.map((model) => model.key)).size !== 1) continue;
    for (const model of targets) {
      if (kind === 'mtp') model.mtpIds.push(component.id);
      else model.projectors.push(component);
    }
  }
  return models;
}
