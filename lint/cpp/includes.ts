import { readFileSync } from 'node:fs';
import { isAbsolute, posix, relative, resolve, sep } from 'node:path';
import {
  classify,
  firstPartyPattern,
  headerPattern,
  includeRoots,
  isSource,
  moduleOf,
  unitPattern,
  type Diagnostic,
  type Edge,
  type Graph,
} from './rules.ts';

// Match whole tokens so comment markers in literals (and quotes in comments) stay inert.
const tokens =
  /\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$)|(?:u8|[uUL])?R"([^\s()\\]{0,16})\([\s\S]*?\)\1"|"(?:\\.|[^"\\\n])*"|(?<!\w)(?:u8|[uUL])?'(?:\\.|[^'\\\n])+'/g;

export function maskCpp(source: string, literal?: (text: string, offset: number) => void): string {
  return source.replace(tokens, (token: string, _delimiter: string | undefined, offset: number) => {
    if (!token.startsWith('/') && token.endsWith('"')) literal?.(token, offset);
    const blank = token.replace(/[^\n]/g, ' ');
    // Keep delimiters and offsets so a quoted include can be read from the original text.
    return token.startsWith('/') ? blank : token[0]! + blank.slice(1, -1) + token.at(-1)!;
  });
}

export function* includes(source: string) {
  // The preprocessor splices lines before recognizing even a // comment.
  const splices: number[] = [];
  let removed = 0;
  const logical = source.replace(/\\\r?\n/g, (match, offset: number) => {
    splices.push(offset - removed);
    removed += match.length;
    return '';
  });
  const directive = /^[^\S\n]*#[^\S\n]*include[^\S\n]*(?:"[^"\n]+"|<[^>\n]+>)/gm;
  let line = 1;
  let cursor = 0;
  let splice = 0;
  for (const match of maskCpp(logical).matchAll(directive)) {
    const start = match.index;
    line += logical.slice(cursor, start).split('\n').length - 1;
    cursor = start;
    while (splice < splices.length && splices[splice]! <= start) splice++;
    const name = logical.slice(start + match[0].search(/["<]/) + 1, start + match[0].length - 1);
    yield { name: name.replaceAll('\\', '/'), line: line + splice };
  }
}

function commandArguments(item: object): string[] {
  if ('arguments' in item) {
    const args = item.arguments;
    if (!Array.isArray(args) || !args.every((arg: unknown) => typeof arg === 'string')) {
      throw new Error('Invalid compile command arguments');
    }
    return args;
  }
  if (!('command' in item)) return [];
  if (typeof item.command !== 'string') throw new Error('Invalid compile command');
  // Keep quoted paths intact, including -I"some directory". Never execute a command.
  const words = item.command.match(/(?:[^\s"']+|"[^"]*"|'[^']*')+/g) ?? [];
  return words.map((word) => word.replace(/["']/g, ''));
}

function compileGroups(path: string, root: string) {
  const parsed: unknown = JSON.parse(readFileSync(path, 'utf8'));
  if (!Array.isArray(parsed)) throw new Error('Expected compile command array in ' + path);
  const groups = new Map<string, { roots: string[]; units: Set<string> }>();
  const base = resolve(root, 'csrc');
  for (const item of parsed as unknown[]) {
    if (
      !item ||
      typeof item !== 'object' ||
      !('file' in item) ||
      typeof item.file !== 'string' ||
      !item.file
    )
      throw new Error('Missing compile command file in ' + path);
    const directory = 'directory' in item ? item.directory : root;
    if (typeof directory !== 'string')
      throw new Error('Invalid compile command directory in ' + path);
    const local = (file: string) =>
      relative(base, resolve(root, directory, file))
        .split(sep)
        .join('/');
    const unit = local(item.file);
    if (!unitPattern.test(unit) || unit.startsWith('../') || isAbsolute(unit)) continue;
    const args = commandArguments(item);
    const includes: string[] = [];
    const system: string[] = [];
    for (let i = 0; i < args.length; i++) {
      const flag = /^(-I|-isystem)(.*)$/.exec(args[i]!);
      if (!flag) continue;
      const value = flag[2] || args[++i];
      if (!value) throw new Error('Missing include directory in ' + path);
      const dir = local(value);
      if (!dir || dir === '..' || dir.startsWith('../') || isAbsolute(dir)) continue;
      (flag[1] === '-I' ? includes : system).push(dir);
    }
    // Headers inherit their TU's search order. Never pool unrelated targets' include paths.
    const roots = [...new Set([...includes, ...system])];
    const key = roots.join('\0');
    const group = groups.get(key) ?? { roots, units: new Set<string>() };
    group.units.add(unit);
    groups.set(key, group);
  }
  return groups.values();
}

function resolveTarget(
  directory: string,
  name: string,
  files: ReadonlyMap<string, string>,
  roots: readonly string[],
): Pick<Edge, 'target' | 'kind'> {
  for (const root of [directory, '', 'engine', ...roots]) {
    const target = posix.join(root, name).replace(/^csrc\//, '');
    if (files.has(target)) return { target, kind: 'local' };
  }
  const target = (
    name.startsWith('.') ? posix.join(directory, name) : posix.normalize(name)
  ).replace(/^csrc\//, '');
  return { target, kind: firstPartyPattern.test(target) ? 'local' : classify(target) };
}

export function buildGraph(
  files: ReadonlyMap<string, string>,
  roots = includeRoots,
  units: Iterable<string> = files.keys(),
): Graph {
  const graph: Graph = new Map();
  const queue = new Set(units);
  for (const file of queue) {
    const source = files.get(file);
    if (source === undefined || !isSource(file)) continue;
    const edges: Edge[] = [];
    const directory = posix.dirname(file);
    for (const { name, line } of includes(source)) {
      const edge = { file, line, ...resolveTarget(directory, name, files, roots) };
      edges.push(edge);
      if (edge.kind === 'local') queue.add(edge.target);
    }
    graph.set(file, edges);
  }
  return graph;
}

export function* translationUnits(
  files: ReadonlyMap<string, string>,
  graph: Graph,
  root: string,
  commands?: string,
) {
  if (!commands) {
    for (const unit of graph.keys()) if (unitPattern.test(unit)) yield { unit, graph };
    return;
  }
  for (const { roots, units } of compileGroups(commands, root)) {
    const configured = roots.length ? buildGraph(files, roots, units) : graph;
    for (const unit of units) yield { unit, graph: configured };
  }
}

// Breadth-first discovery gives one shortest path per target even through include cycles.
export function* paths(graph: Graph, start: string, headersOnly: boolean) {
  const visited = new Set([start]);
  const queue = [{ file: start, line: 0, chain: [start] }];
  for (const current of queue) {
    for (const edge of graph.get(current.file) ?? []) {
      const file = edge.target;
      if (visited.has(file)) continue;
      visited.add(file);
      const line = current.line || edge.line;
      const chain = [...current.chain, file];
      yield { edge, line, chain };
      if (edge.kind === 'local' && (!headersOnly || headerPattern.test(file))) {
        queue.push({ file, line, chain });
      }
    }
  }
}

type Modules = Map<string, Map<string, Edge>>;

function stronglyConnectedComponents(graph: Modules) {
  const index = new Map<string, number>();
  const low = new Map<string, number>();
  const stack: string[] = [];
  const active = new Set<string>();
  const groups: string[][] = [];
  function visit(node: string) {
    const id = index.size;
    index.set(node, id);
    low.set(node, id);
    stack.push(node);
    active.add(node);
    for (const next of graph.get(node)?.keys() ?? []) {
      if (!index.has(next)) {
        visit(next);
        low.set(node, Math.min(low.get(node)!, low.get(next)!));
      } else if (active.has(next)) {
        low.set(node, Math.min(low.get(node)!, index.get(next)!));
      }
    }
    if (low.get(node) !== id) return;
    const group = stack.splice(stack.lastIndexOf(node));
    for (const member of group) active.delete(member);
    if (group.length > 1) groups.push(group.sort());
  }
  for (const node of graph.keys()) if (!index.has(node)) visit(node);
  return groups;
}

function shortestCycle(graph: Modules, members: Set<string>) {
  let best: Edge[] | undefined;
  for (const start of members) {
    const queue: { node: string; route: Edge[] }[] = [{ node: start, route: [] }];
    const visited = new Set([start]);
    for (const { node, route } of queue) {
      if (best && route.length + 1 >= best.length) break;
      for (const [next, edge] of graph.get(node)!) {
        if (next === start) {
          best = [...route, edge];
          break;
        }
        if (!members.has(next) || visited.has(next)) continue;
        visited.add(next);
        queue.push({ node: next, route: [...route, edge] });
      }
    }
  }
  return best!;
}

export function cycles(graph: Graph): Diagnostic[] {
  const modules: Modules = new Map();
  for (const [file, edges] of graph) {
    const from = moduleOf(file);
    const targets = modules.get(from) ?? new Map<string, Edge>();
    for (const edge of edges) {
      if (edge.kind !== 'local' || !graph.has(edge.target)) continue;
      const to = moduleOf(edge.target);
      if (from !== to && !targets.has(to)) targets.set(to, edge);
    }
    modules.set(from, targets);
  }
  return stronglyConnectedComponents(modules).map((group) => {
    const members = new Set(group);
    const cycle = shortestCycle(modules, members);
    const { file, line } = cycle[0]!;
    const details: string[] = [];
    for (const from of group) {
      for (const to of modules.get(from)!.keys()) {
        if (members.has(to)) details.push(from + ' -> ' + to);
      }
    }
    return {
      rule: 'C2',
      file,
      line,
      summary:
        'module cycle ' +
        [moduleOf(file), ...cycle.map((edge) => moduleOf(edge.target))].join(' -> '),
      evidence: cycle.map(
        (edge) => 'csrc/' + edge.file + ':' + edge.line + ' -> csrc/' + edge.target,
      ),
      details: details.sort(),
    };
  });
}
