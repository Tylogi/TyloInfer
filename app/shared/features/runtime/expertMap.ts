import type { ServingStatistics } from '../../types/contracts/serving';

export type ExpertRow = NonNullable<ServingStatistics['activity'][number]['experts']>[number] & {
  model: string;
  instance: string;
  key: string;
};
export interface ExpertCell {
  key: string;
  row: ExpertRow;
  expert: number;
  heat: number;
  resident: number;
  strength: number;
}

export function expertRows(data?: ServingStatistics | null, model?: string): ExpertRow[] {
  return (data?.activity ?? [])
    .filter((item) => !model || item.model === model)
    .flatMap((item) =>
      (item.experts ?? [])
        .filter((row) => row.layer >= 0)
        .map((row) => ({
          ...row,
          model: item.model,
          instance: item.instance_id,
          key: `${item.instance_id}:${row.id}`,
        })),
    )
    .sort(
      (a, b) =>
        a.instance.localeCompare(b.instance) || a.layer - b.layer || a.id.localeCompare(b.id),
    );
}

export function expertCells(rows: ExpertRow[], limit = 640): ExpertCell[] {
  const total = rows.reduce((sum, row) => sum + row.heat.length, 0);
  const cells: ExpertCell[] = [];
  let seen = 0;
  for (const row of rows) {
    const count = row.heat.length;
    const take =
      total <= limit
        ? count
        : Math.floor(((seen + count) * limit) / total) - Math.floor((seen * limit) / total);
    seen += count;
    const maximum = Math.max(1, ...row.heat);
    for (let i = 0; i < take; i++) {
      const expert =
        take === count ? i : Math.min(count - 1, Math.floor(((i + 0.5) * count) / take));
      const heat = Math.max(0, row.heat[expert] || 0);
      cells.push({
        key: `${row.key}:${expert}`,
        row,
        expert,
        heat,
        resident: row.resident[expert] ?? 0,
        strength: Math.round(Math.sqrt(heat / maximum) * 24) / 24,
      });
    }
  }
  return cells;
}

export function sameExperts(
  previous: ServingStatistics | null | undefined,
  next: ServingStatistics | null | undefined,
  model?: string,
) {
  const before = (previous?.activity ?? []).filter((item) => !model || item.model === model);
  const after = (next?.activity ?? []).filter((item) => !model || item.model === model);
  if (before.length !== after.length) return false;
  return before.every((instance, index) => {
    const other = after[index]!;
    if (instance.instance_id !== other.instance_id || instance.model !== other.model) return false;
    const rows = (instance.experts ?? []).filter((row) => row.layer >= 0),
      nextRows = (other.experts ?? []).filter((row) => row.layer >= 0);
    return (
      rows.length === nextRows.length &&
      rows.every((row, index) => {
        const next = nextRows[index]!;
        return (
          row.id === next.id &&
          row.layer === next.layer &&
          row.device === next.device &&
          row.sampled === next.sampled &&
          row.heat.length === next.heat.length &&
          row.resident.length === next.resident.length &&
          row.heat.every((value, i) => value === next.heat[i]) &&
          row.resident.every((value, i) => value === next.resident[i])
        );
      })
    );
  });
}
