import { paths } from './includes.ts';
import { budgets, type Diagnostic, type Graph } from './rules.ts';

export function fanout(units: Iterable<{ unit: string; graph: Graph }>): Diagnostic[] {
  const targets = new Map<string, { limit: number; routes: Map<string, string[]> }>();
  for (const { unit, graph } of units) {
    for (const { edge, chain } of paths(graph, unit, false)) {
      const budget = budgets.find(({ pattern }) => pattern.test(edge.target));
      if (!budget) continue;
      const file = budget.canonical ?? edge.target;
      const target = targets.get(file) ?? {
        limit: budget.limit,
        routes: new Map<string, string[]>(),
      };
      const previous = target.routes.get(unit);
      if (!previous || chain.length < previous.length) target.routes.set(unit, chain);
      targets.set(file, target);
    }
  }
  const diagnostics: Diagnostic[] = [];
  for (const [file, { limit, routes }] of targets) {
    if (routes.size <= limit) continue;
    const shortest = [...routes.values()].sort(
      (a, b) => a.length - b.length || a[0]!.localeCompare(b[0]!),
    );
    diagnostics.push({
      rule: 'C5',
      file,
      line: 1,
      summary: 'transitive fan-out exceeds budget ' + limit,
      value: routes.size,
      details: [...routes.keys()].sort(),
      evidence: shortest.slice(0, 5).map((chain) => chain.join(' -> ')),
    });
  }
  return diagnostics;
}
