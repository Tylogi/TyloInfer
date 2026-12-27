import type { GgufDetails } from '../../../contracts/api/native.ts';

export function modelComponents(
  inspection: Record<string, unknown>,
): Pick<GgufDetails, 'component' | 'hasNativeMtp'> {
  const tensors = inspection.tensors;
  const names =
    tensors && typeof tensors === 'object' && !Array.isArray(tensors) ? Object.keys(tensors) : [];
  const predictor = names.some((name) => /^predictor\.block\.\d+\./.test(name));
  const backbone = names.some((name) => /^model\.block\.\d+\./.test(name));
  if (predictor && !backbone) return { component: 'mtp' };
  const config = inspection.config as Record<string, unknown> | undefined;
  if (
    !backbone &&
    (config?.asset_kind === 'mmproj' ||
      inspection.asset_kind === 'mmproj' ||
      (names.some((name) => name.startsWith('mm.')) &&
        names.some((name) => name.startsWith('v.blk.'))))
  )
    return { component: 'mmproj' };
  return { hasNativeMtp: predictor };
}
