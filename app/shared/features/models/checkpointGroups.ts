import { modelVendor } from '@shared/ui/ModelVendorMark';
import type { ModelArtifact } from '@shared/types/api';
import { checkpointKey, checkpointModelName } from '@shared/inference/models/checkpoint-name';
export { checkpointModelName };

export interface CheckpointModelGroup {
  key: string;
  name: string;
  artifacts: ModelArtifact[];
}

export interface CheckpointFamilyGroup {
  key: string;
  name: string | null;
  models: CheckpointModelGroup[];
  count: number;
}

const vendorNames = {
  qwen: 'Qwen',
  deepseek: 'DeepSeek',
  zai: 'GLM',
  minicpm: 'MiniCPM',
  gemma: 'Gemma',
};

export function groupCheckpoints(
  artifacts: ModelArtifact[],
  catalog = artifacts,
): CheckpointFamilyGroup[] {
  const targets = new Map(
    catalog
      .filter((item) => !item.asset_kind || item.asset_kind === 'model')
      .map((item) => [checkpointKey(item.name), item]),
  );
  const owners = new Map<string, ModelArtifact>();
  for (const model of catalog) {
    if (model.projector_id) owners.set(model.projector_id, model);
    for (const id of model.mtp_ids ?? []) owners.set(id, model);
  }
  const families = new Map<string, CheckpointFamilyGroup>();
  const modelGroups = new Map<CheckpointFamilyGroup, Map<string, CheckpointModelGroup>>();
  const ordered = [...artifacts].sort(
    (a, b) => Number(owners.has(a.id)) - Number(owners.has(b.id)),
  );
  for (const artifact of ordered) {
    const owner = owners.get(artifact.id);
    const target =
      owner?.name ?? (artifact.asset_kind === 'dflash2' ? artifact.dflash2_target : undefined);
    const base = owner ?? (target ? targets.get(checkpointKey(target)) : undefined);
    const architecture = (target ? base?.architecture : artifact.architecture)?.trim();
    const vendor = modelVendor(target || artifact.name, architecture);
    const declared = architecture && architecture.toLowerCase() !== 'unknown' ? architecture : null;
    const decision = artifact.structured_decisions === true;
    const key = decision
      ? 'jev'
      : (vendor ?? (declared ? `architecture:${declared.toLowerCase()}` : 'other'));
    let family = families.get(key);
    if (!family) {
      family = {
        key,
        name: decision ? 'Jev' : vendor ? vendorNames[vendor] : declared,
        models: [],
        count: 0,
      };
      families.set(key, family);
      modelGroups.set(family, new Map());
    }
    const identity =
      artifact.asset_kind === 'engram' || artifact.asset_kind === 'ple'
        ? artifact.name.replace(
            /[-_](?:engram|ple|per[-_]?layer[-_]?(?:token[-_]?)?emb(?:eddings?|d)?)(?:[-_].*)?$/i,
            '',
          )
        : artifact.name;
    const name = checkpointModelName(target || identity || artifact.name);
    const modelKey = checkpointKey(name);
    let model = modelGroups.get(family)!.get(modelKey);
    if (!model) {
      model = { key: modelKey, name, artifacts: [] };
      family.models.push(model);
      modelGroups.get(family)!.set(modelKey, model);
    }
    model.artifacts.push(artifact);
    family.count++;
  }
  return [...families.values()];
}
