import type { ModelAnalysisExpert, ModelAnalysisTensor } from '../../inference/models/types';
export interface Precision {
  parameters: number;
  weightedBits: number;
  bytes: number;
  bitsPerWeight: number;
}
function add(
  current: Precision | undefined,
  parameters: number,
  bits: number | null | undefined,
  bytes: number | undefined,
): Precision | undefined {
  if (
    !(parameters > 0) ||
    !Number.isFinite(parameters) ||
    bits == null ||
    !Number.isFinite(bits) ||
    bits < 0
  )
    return current;
  const count = (current?.parameters ?? 0) + parameters,
    weighted = (current?.weightedBits ?? 0) + parameters * bits;
  return {
    parameters: count,
    weightedBits: weighted,
    bytes: (current?.bytes ?? 0) + (Number.isFinite(bytes) ? bytes! : 0),
    bitsPerWeight: weighted / count,
  };
}
interface PrecisionSample {
  parameters: number;
  bitsPerWeight: number | null | undefined;
}

export function averagePrecision(values: PrecisionSample[]): number | null {
  let result: Precision | undefined;
  for (const value of values)
    result = add(result, value.parameters, value.bitsPerWeight, undefined);
  return result?.bitsPerWeight ?? null;
}
export function expertPrecision(
  experts: ModelAnalysisExpert[],
  projection?: string,
): Map<string, Precision & { layer: number; expert: number }> {
  const points = new Map<string, Precision & { layer: number; expert: number }>();
  for (const item of experts) {
    if (projection && item.projection !== projection) continue;
    if (
      !Number.isSafeInteger(item.layer) ||
      item.layer < 0 ||
      !Number.isSafeInteger(item.expert) ||
      item.expert < 0
    )
      continue;
    const key = `${item.layer}:${item.expert}`,
      point = add(points.get(key), item.parameters, item.bitsPerWeight, item.storedBytes);
    if (point) points.set(key, { ...point, layer: item.layer, expert: item.expert });
  }
  return points;
}
export function layerPrecision(tensors: ModelAnalysisTensor[]): (Precision & { layer: number })[] {
  const points = new Map<number, Precision>();
  for (const tensor of tensors) {
    if (tensor.layer == null || !Number.isSafeInteger(tensor.layer) || tensor.layer < 0) continue;
    const point = add(
      points.get(tensor.layer),
      tensor.parameters,
      tensor.bitsPerWeight,
      tensor.nbytes,
    );
    if (point) points.set(tensor.layer, point);
  }
  return [...points]
    .sort(([left], [right]) => left - right)
    .map(([layer, point]) => ({ layer, ...point }));
}
export const precisionColor = (bits: number) => {
  const shade = Math.round(245 - (Math.max(0, Math.min(8, bits)) / 8) * 210);
  return `rgb(${shade}, ${shade}, ${shade})`;
};
