import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from 'node:fs';
import { dirname, relative, resolve, sep } from 'node:path';
import { parseArgs } from 'node:util';
import { fanout } from './fanout.ts';
import { hygiene } from './hygiene.ts';
import { buildGraph, cycles, paths, translationUnits } from './includes.ts';
import {
  cmakePattern,
  forbiddenEdge,
  headerPattern,
  isSource,
  isolation,
  leaksHttp,
  leaksRpc,
  type Diagnostic,
  type Graph,
} from './rules.ts';

function dependencies(graph: Graph): Diagnostic[] {
  const issues: Diagnostic[] = [];
  for (const [file, edges] of graph) {
    for (const edge of edges) {
      if (forbiddenEdge(edge)) {
        issues.push({
          rule: 'C1',
          file,
          line: edge.line,
          summary: 'forbidden include ' + edge.target,
        });
      }
    }
    const header = headerPattern.test(file);
    const rules = isolation.filter((rule) => (header || rule.units) && rule.from.test(file));
    for (const { edge, line, chain } of paths(graph, file, true)) {
      const rpcLeak = leaksRpc(file, edge.target);
      if (
        leaksHttp(file, edge.target) ||
        rpcLeak ||
        ((header || chain.length > 2) && rules.some((rule) => rule.forbidden(edge)))
      ) {
        issues.push({
          rule: 'C3',
          file,
          line,
          summary: 'leaks ' + edge.target,
          permanent: rpcLeak,
          evidence: [chain.join(' -> ')],
        });
      }
    }
  }
  return issues;
}

function scan(root: string, commands?: string) {
  const files = new Map<string, string>();
  const dir = resolve(root, 'csrc');
  const names = readdirSync(dir, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile() && (isSource(entry.name) || cmakePattern.test(entry.name)))
    .map((entry) => relative(dir, resolve(entry.parentPath, entry.name)).split(sep).join('/'))
    .sort();
  for (const file of names) files.set(file, readFileSync(resolve(dir, file), 'utf8'));
  const graph = buildGraph(files);
  const diagnostics = [
    ...dependencies(graph),
    ...cycles(graph),
    ...hygiene(files, graph),
    ...fanout(translationUnits(files, graph, root, commands)),
  ];
  for (const issue of diagnostics) {
    if (files.has(issue.file)) issue.file = 'csrc/' + issue.file;
  }
  return diagnostics.sort(
    (a, b) =>
      a.rule.localeCompare(b.rule) ||
      (a.rule === 'C5' ? (b.value ?? 0) - (a.value ?? 0) : 0) ||
      a.file.localeCompare(b.file) ||
      a.line - b.line ||
      a.summary.localeCompare(b.summary),
  );
}

// Locations are evidence, not identity. Count duplicate edges and track SCC edges and TUs individually.
type Baseline = Record<string, number | string[]>;

function readBaseline(path: string): Baseline {
  const data: unknown = JSON.parse(readFileSync(path, 'utf8'));
  if (!data || typeof data !== 'object' || Array.isArray(data))
    throw new Error('Invalid baseline: ' + path);
  for (const [key, value] of Object.entries(data)) {
    const valid = /^\[C[25]\] /.test(key)
      ? Array.isArray(value) && value.length > 0 && value.every((item) => typeof item === 'string')
      : /^\[C[134]\] /.test(key) &&
        typeof value === 'number' &&
        Number.isSafeInteger(value) &&
        value > 0;
    if (!valid) throw new Error('Invalid baseline entry: ' + key);
  }
  return data as Baseline;
}

function compare(diagnostics: Diagnostic[], previous: Baseline, filtered: boolean) {
  const current: Baseline = {};
  const added: Diagnostic[] = [];
  for (const issue of diagnostics) {
    const { rule, file, summary, details, value } = issue;
    if (issue.permanent) {
      added.push(issue);
      continue;
    }
    // Removing an edge can change the shortest cycle or split an SCC without introducing a cycle.
    const key =
      rule === 'C2' ? '[C2] cyclic module edges' : '[' + rule + '] ' + file + ' ' + summary;
    const old = previous[key];
    if (details) {
      const seen = current[key];
      current[key] = Array.isArray(seen) ? [...seen, ...details] : details;
      const extra = Array.isArray(old) ? details.filter((item) => !old.includes(item)) : details;
      if (extra.length) {
        if (old) issue.evidence?.push('new: ' + extra.join(', '));
        added.push(issue);
      }
    } else {
      const total = value ?? Number(current[key] ?? 0) + 1;
      current[key] = total;
      if (typeof old !== 'number' || total > old) added.push(issue);
    }
  }
  const stale = Object.keys(previous).filter((key) => {
    // A configured build cannot prove that an unbuilt TU has stopped including a header.
    if (filtered && key.startsWith('[C5] ')) return false;
    const old = previous[key]!;
    const now = current[key];
    return Array.isArray(old)
      ? !Array.isArray(now) || old.some((item) => !now.includes(item))
      : typeof now !== 'number' || now < old;
  });
  return { current, added, stale };
}

function main() {
  // pnpm forwards the separator between the script and its options.
  const args = process.argv.slice(2).filter((arg) => arg !== '--');
  // Accept both --write-baseline <path> and --baseline <path> --write-baseline.
  const write = args.indexOf('--write-baseline');
  if (write >= 0 && args[write + 1] && !args[write + 1]!.startsWith('-')) {
    args.splice(write + 1, 0, '--baseline');
  }
  const { values } = parseArgs({
    args,
    options: {
      root: { type: 'string', default: process.cwd() },
      'compile-commands': { type: 'string' },
      baseline: { type: 'string' },
      'write-baseline': { type: 'boolean' },
      json: { type: 'boolean' },
    },
  });
  const root = resolve(values.root);
  const output = values['write-baseline'];
  const db = values['compile-commands'];
  const baseline = values.baseline ?? (output ? 'lint/cpp/baseline.json' : undefined);
  const path = baseline === undefined ? undefined : resolve(root, baseline);
  const initial = output && path !== undefined && !existsSync(path);
  const previous = path && !initial ? readBaseline(path) : {};
  // Updating a shared baseline requires the complete set of translation units.
  const commands = db && !output ? resolve(root, db) : undefined;
  const issues = scan(root, commands);
  const counts = { C1: 0, C2: 0, C3: 0, C4: 0, C5: 0 };
  for (const issue of issues) counts[issue.rule]++;
  const result = compare(issues, previous, Boolean(commands));
  const diagnostics = initial ? result.added.filter((issue) => issue.permanent) : result.added;
  const written = output && path !== undefined && diagnostics.length === 0;
  if (written) {
    mkdirSync(dirname(path), { recursive: true });
    const temp = path + '.' + process.pid + '.tmp';
    writeFileSync(temp, JSON.stringify(result.current, null, 2) + '\n', { flag: 'wx' });
    renameSync(temp, path);
  }
  const stale = written ? [] : result.stale;
  const accepted = issues.length - diagnostics.length;
  if (values.json) {
    console.log(JSON.stringify({ counts, accepted, diagnostics, stale }));
  } else {
    for (const { rule, file, line, summary, evidence, value } of diagnostics) {
      const actual = value === undefined ? '' : ' (actual ' + value + ')';
      console.log('[' + rule + '] ' + file + ':' + line + ' ' + summary + actual);
      for (const chain of evidence ?? []) console.log('  ' + chain);
    }
    for (const key of stale) console.log('[STALE] ' + baseline + ':1 stale entry ' + key);
    console.log(
      Object.entries(counts)
        .map(([rule, count]) => rule + '=' + count)
        .join(' '),
      'baselined=' + accepted,
      'new=' + diagnostics.length,
      'stale=' + stale.length,
    );
  }
  if (diagnostics.length || stale.length) process.exitCode = 1;
}

if (import.meta.main) {
  try {
    main();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (process.argv.includes('--json')) console.log(JSON.stringify({ error: message }));
    else console.error('[ERROR] lint/cpp/check.ts:1 ' + message);
    process.exitCode = 2;
  }
}
