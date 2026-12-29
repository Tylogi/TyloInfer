import { posix } from 'node:path';
import { includes, maskCpp } from './includes.ts';
import {
  cmakePattern,
  headerPattern,
  hygieneRules as rules,
  testPattern,
  unitPattern,
  type Diagnostic,
  type Graph,
} from './rules.ts';

// Treat CMake quotes and bracket arguments as single tokens, including embedded '#' and ')'.
function* declarations(source: string) {
  const tokens = /#?\[(=*)\[[\s\S]*?\]\1\]|#[^\n]*|"(?:\\.|[^"\\])*"|[()]|[^\s()#"]+/g;
  let start = -1;
  let command = '';
  let depth = 0;
  const args: string[] = [];
  for (const match of source.matchAll(tokens)) {
    const token = match[0];
    if (token.startsWith('#')) continue;
    if (token === '(') {
      depth++;
    } else if (token === ')') {
      depth--;
      if (!depth && start >= 0) {
        const [name, ...options] = args;
        yield {
          command,
          args: [...args],
          name: name?.toLowerCase() ?? '',
          options,
          line: source.slice(0, start).split('\n').length,
        };
        start = -1;
        args.length = 0;
      }
    } else if (!depth) {
      command = token.toLowerCase();
      start = match.index;
    } else if (start >= 0) {
      args.push(
        token.startsWith('"')
          ? token.slice(1, -1)
          : token.replace(/^\[(=*)\[([\s\S]*)\]\1\]$/, '$2'),
      );
    }
  }
}

function environmentLines(source: string): Set<number> {
  const lines = new Set<number>();
  const continuations: number[] = [];
  let removed = 0;
  const logical = source.replace(/\\\r?\n/g, (match: string, offset: number) => {
    continuations.push(offset - removed);
    removed += match.length;
    return '';
  });
  const mark = (offset: number) => {
    const line = logical.slice(0, offset).split('\n').length;
    lines.add(line + continuations.filter((at) => at <= offset).length);
  };
  const code = maskCpp(logical, (literal, offset) => {
    if (literal.includes('TYLOINFER_')) mark(offset);
  });
  for (const match of code.matchAll(rules.environmentAccess)) mark(match.index);
  return lines;
}

const realHeaderPattern = /\.(?:h|hpp|cuh)$/;

function stemOf(file: string): string {
  return file.replace(/\.[^/.]+$/, '');
}

function hasIncludeGuard(source: string): boolean {
  const code = maskCpp(source.replace(/^\uFEFF/, ''));
  const lines = code
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  const first = lines[0];
  if (!first) return true;
  if (/^#\s*pragma\s+once\b/.test(first)) return true;
  const ifndef = /^#\s*ifndef\s+([A-Za-z_]\w*)\b/.exec(first);
  if (ifndef) {
    const macro = ifndef[1]!;
    return lines.slice(1, 4).some((line) => new RegExp(`^#\\s*define\\s+${macro}\\b`).test(line));
  }
  return false;
}

function topLevelIncludes(source: string) {
  const splices: number[] = [];
  let removed = 0;
  const logical = source.replace(/\\\r?\n/g, (match, offset: number) => {
    splices.push(offset - removed);
    removed += match.length;
    return '';
  });
  const masked = maskCpp(logical);
  const rawLines = logical.split('\n');
  const maskedLines = masked.split('\n');
  const results: { name: string; line: number; depth: number }[] = [];
  let depth = 0;
  let offset = 0;
  let splice = 0;
  for (let i = 0; i < maskedLines.length; i++) {
    while (splice < splices.length && splices[splice]! <= offset) splice++;
    const line = maskedLines[i]!;
    const trimmed = line.trim();
    if (/^#\s*if(?:n?def)?\b/.test(trimmed)) {
      depth++;
    } else if (/^#\s*endif\b/.test(trimmed)) {
      depth = Math.max(0, depth - 1);
    } else {
      const match = /^[^\S\n]*#[^\S\n]*include[^\S\n]*(?:"[^"\n]+"|<[^>\n]+>)/.exec(line);
      if (match) {
        const raw = rawLines[i]!;
        const start = raw.search(/["<]/);
        const end = raw.lastIndexOf(raw[start] === '<' ? '>' : '"');
        if (start >= 0 && end > start) {
          results.push({
            name: raw.slice(start + 1, end).replaceAll('\\', '/'),
            line: i + 1 + splice,
            depth,
          });
        }
      }
    }
    offset += rawLines[i]!.length + 1;
  }
  return results;
}

function headerGovernance(files: ReadonlyMap<string, string>, graph?: Graph): Diagnostic[] {
  const diagnostics: Diagnostic[] = [];
  const allHeaders = new Set<string>();
  const byBasename = new Map<string, string[]>();
  let cmakeText = '';
  let hasUnits = false;

  for (const [file, source] of files) {
    if (cmakePattern.test(file)) {
      cmakeText += source + '\n';
      continue;
    }
    if (unitPattern.test(file)) hasUnits = true;
    if (realHeaderPattern.test(file)) {
      allHeaders.add(file);
      const base = posix.basename(file);
      const list = byBasename.get(base) ?? [];
      list.push(file);
      byBasename.set(base, list);
    }
  }

  const includers = new Map<string, Set<string>>();
  const outgoing = new Map<string, Set<string>>();
  const multiIncluded = new Set<string>();

  for (const [file, source] of files) {
    if (cmakePattern.test(file)) continue;
    const perFileCounts = new Map<string, number>();
    const addEdge = (target: string) => {
      if (target === file || !allHeaders.has(target)) return;
      const set = includers.get(target) ?? new Set<string>();
      set.add(file);
      includers.set(target, set);
      const out = outgoing.get(file) ?? new Set<string>();
      out.add(target);
      outgoing.set(file, out);
    };
    for (const edge of graph?.get(file) ?? []) {
      if (edge.kind === 'local') addEdge(edge.target);
    }
    const dir = posix.dirname(file);
    for (const { name } of includes(source)) {
      const base = posix.basename(name);
      const normalized = name.startsWith('.') ? posix.normalize(posix.join(dir, name)) : name;
      for (const candidate of byBasename.get(base) ?? []) {
        if (candidate === file) continue;
        if (
          candidate === name ||
          candidate === normalized ||
          candidate.endsWith('/' + name) ||
          candidate.endsWith('/' + normalized)
        ) {
          addEdge(candidate);
          const count = (perFileCounts.get(candidate) ?? 0) + 1;
          perFileCounts.set(candidate, count);
          if (count > 1) multiIncluded.add(candidate);
        }
      }
    }
  }

  const cmakeMentioned = new Set<string>();
  if (cmakeText) {
    for (const header of allHeaders) {
      if (cmakeText.includes(posix.basename(header))) cmakeMentioned.add(header);
    }
  }

  const reachable = new Set<string>();
  if (graph && hasUnits) {
    const queue: string[] = [];
    for (const file of files.keys()) {
      if (
        unitPattern.test(file) ||
        cmakeMentioned.has(file) ||
        rules.publicEntrypointHeader.test(file) ||
        rules.headerGuardExempt.some((pattern) => pattern.test(file))
      ) {
        reachable.add(file);
        queue.push(file);
      }
    }
    for (let i = 0; i < queue.length; i++) {
      for (const next of outgoing.get(queue[i]!) ?? []) {
        if (!reachable.has(next)) {
          reachable.add(next);
          queue.push(next);
        }
      }
    }
  }

  for (const [file, source] of files) {
    if (file.startsWith('backends/hip/') || cmakePattern.test(file)) continue;
    if (!rules.duplicateIncludeExempt.test(file)) {
      const seen = new Set<string>();
      for (const { name, line, depth } of topLevelIncludes(source)) {
        if (depth !== 0) continue;
        const base = posix.basename(name);
        const isMulti = (byBasename.get(base) ?? []).some((candidate) =>
          multiIncluded.has(candidate),
        );
        if (isMulti) continue;
        if (seen.has(name)) {
          diagnostics.push({
            rule: 'C4',
            file,
            line,
            summary: 'duplicate include ' + name,
          });
        } else {
          seen.add(name);
        }
      }
    }

    if (!realHeaderPattern.test(file)) continue;
    const exemptGuard = rules.headerGuardExempt.some((pattern) => pattern.test(file));
    if (!exemptGuard && !multiIncluded.has(file)) {
      const nonComment = maskCpp(source.replace(/^\uFEFF/, '')).trim();
      if (nonComment.length > 0 && !hasIncludeGuard(source)) {
        diagnostics.push({
          rule: 'C4',
          file,
          line: 1,
          summary: 'header missing include guard',
        });
      }
    }

    if (!graph) continue;
    if (hasUnits && !reachable.has(file)) {
      diagnostics.push({
        rule: 'C4',
        file,
        line: 1,
        summary: 'unused header',
      });
      continue;
    }

    if (
      !file.startsWith('engine/') ||
      testPattern.test(file) ||
      rules.publicEntrypointHeader.test(file) ||
      cmakeMentioned.has(file)
    ) {
      continue;
    }
    const refs = includers.get(file);
    if (!refs || refs.size !== 1) continue;
    const sole = [...refs][0]!;
    if (unitPattern.test(sole) && stemOf(sole) === stemOf(file)) {
      diagnostics.push({
        rule: 'C4',
        file,
        line: 1,
        summary: 'header is only included by its own source',
        evidence: [sole],
      });
      continue;
    }
    if (multiIncluded.has(file) || rules.microHeaderExempt.some((pattern) => pattern.test(file)))
      continue;
    const lines =
      source.length === 0 ? 0 : source.split('\n').length - Number(source.endsWith('\n'));
    if (lines > 0 && lines <= rules.microHeaderMaxLines) {
      diagnostics.push({
        rule: 'C4',
        file,
        line: 1,
        summary: 'single-consumer micro-header',
        evidence: [sole],
      });
    }
  }
  return diagnostics;
}

export function hygiene(files: ReadonlyMap<string, string>, graph?: Graph): Diagnostic[] {
  const diagnostics: Diagnostic[] = [];
  const names = new Map<string, string>();
  const skips = new Set<string>();
  for (const [file, source] of files) {
    if (rules.environmentSource.test(file) && !cmakePattern.test(file) && !testPattern.test(file)) {
      for (const line of environmentLines(source))
        diagnostics.push({
          rule: 'C4',
          file,
          line,
          summary: rules.environmentDiagnostic,
          permanent: true,
        });
    }
    if (file.startsWith('backends/hip/') || cmakePattern.test(file) || !testPattern.test(file))
      continue;
    const code = maskCpp(source);
    for (const { name, line } of includes(source))
      if (name === 'cassert' || name === 'assert.h')
        diagnostics.push({
          rule: 'C4',
          file,
          line,
          summary: 'use tests/support/check.h instead of ' + name,
        });
    for (const match of code.matchAll(/\bassert\s*\(/g))
      diagnostics.push({
        rule: 'C4',
        file,
        line: code.slice(0, match.index).split('\n').length,
        summary: 'use unconditional require() in tests',
      });
    if (/\breturn\s+77\b|\bskip_test\s*\(|\bexit\s*\(\s*77\s*\)|\?\s*77\s*:|:\s*77\s*;/.test(code))
      skips.add(file);
  }
  for (const [file, source] of files) {
    const report = (line: number, summary: string, value?: number, evidence?: string[]) =>
      diagnostics.push({ rule: 'C4', file, line, summary, value, evidence });
    if (rules.modelOps.test(file))
      report(1, 'model families must use model.h, model.cpp and forward.cpp instead of ops files');
    if (rules.misplacedBackend.test(file)) report(1, 'weights and models belong under engine/');
    if (file.endsWith('.inc')) {
      if (!rules.controlledInc.includes(file) || !rules.constants.test(maskCpp(source))) {
        report(1, 'only approved constant codebooks may use .inc');
      }
    } else if (headerPattern.test(file)) {
      if (file.endsWith('_internal.h') && !rules.backendPattern.test(file)) {
        report(1, 'private *_internal.h outside backend implementation');
      }
      if (!file.startsWith('engine/')) continue;
      const fixed = rules.headerLimits.get(file);
      const limit = fixed ?? rules.engineHeaderMaxLines;
      const lines = source.split('\n').length - Number(source.endsWith('\n'));
      const deviceKernel =
        rules.kernelDirectory.test(file) &&
        /\b(?:__device__|__global__|METAL_FUNC)\b/.test(maskCpp(source));
      if (lines > limit && !deviceKernel) {
        report(limit + 1, 'header exceeds ' + limit + ' lines', lines);
      }
    } else if (cmakePattern.test(file)) {
      const calls = [...declarations(source)];
      if (!file.startsWith('backends/hip/'))
        diagnostics.push(...testRegistrations(file, calls, skips));
      for (const { command, name, options, line } of calls) {
        if (command !== 'fetchcontent_declare') continue;
        const label = 'FetchContent_Declare(' + name + ') ';
        const option = (key: string) => {
          const index = options.findIndex((token) => token.toUpperCase() === key);
          return index < 0 ? '' : (options[index + 1] ?? '');
        };
        if (!file.startsWith(rules.cmakeRoot)) report(line, label + 'must be under csrc/cmake/');
        const url = option('URL');
        if (!rules.archive.test(url) || rules.floating.test(url))
          report(line, label + 'requires a fixed archive URL');
        if (!rules.hash.test(option('URL_HASH')))
          report(line, label + 'requires URL_HASH SHA256=<64 hex digits>');
        const previous = names.get(name);
        if (previous)
          report(line, label + 'duplicates library', undefined, ['first declared at ' + previous]);
        else names.set(name, 'csrc/' + file + ':' + line);
      }
    }
  }
  diagnostics.push(...headerGovernance(files, graph));
  return diagnostics;
}

const testLabels = new Set(['cpu', 'gpu-fast', 'gpu-heavy', 'real-weights']);

function testRegistrations(
  file: string,
  calls: { command: string; args: string[]; options: string[]; line: number }[],
  skips: Set<string>,
) {
  const issues: Diagnostic[] = [];
  const targets = new Set<string>();
  const configured = new Set<string>();
  const labels = new Map<string, string>();
  for (const { command, args, options } of calls) {
    if (command === 'set_tests_properties') {
      const end = args.indexOf('PROPERTIES');
      const label = args.indexOf('LABELS', end);
      if (label >= 0)
        for (const name of args.slice(0, end)) labels.set(name, args[label + 1] ?? '');
      const index = args.indexOf('SKIP_RETURN_CODE', end);
      if (index >= 0 && args[index + 1] === '77')
        for (const name of args.slice(0, end)) configured.add(name);
    }
    if (
      ![
        'add_executable',
        'target_sources',
        'mfq_add_cuda_test',
        'tyloinfer_add_core_test',
      ].includes(command)
    )
      continue;
    for (const source of options) {
      const path = source
        .replace(/^[$]\{PROJECT_SOURCE_DIR\}\//, '/')
        .replace(/^[$]\{TYLOINFER_CUDA_ROOT\}\//, '/engine/backends/cuda/');
      if (skips.has(path.startsWith('/') ? path.slice(1) : posix.join(posix.dirname(file), path)))
        targets.add(args[command === 'mfq_add_cuda_test' ? 1 : 0]!);
    }
  }
  for (const { command, args, line } of calls) {
    const helper = command === 'tyloinfer_test' || command === 'mfq_add_cuda_test';
    const core = command === 'tyloinfer_add_core_test';
    if (!helper && !core && command !== 'add_test') continue;
    const named = command === 'add_test' && args[0] === 'NAME';
    const name = args[named || helper ? 1 : 0]!;
    const label = helper ? args[0]! : core ? 'cpu' : (labels.get(name) ?? '');
    const shared = file === 'CMakeLists.txt' && name === '${name}';
    const forwarded =
      label === '${label}' &&
      (shared || (file === 'engine/backends/cuda/tests/CMakeLists.txt' && name === '${target}'));
    if (
      !forwarded &&
      (helper
        ? !testLabels.has(label)
        : label.split(';').filter((part) => testLabels.has(part)).length !== 1)
    )
      issues.push({ rule: 'C4', file, line, summary: name + ' requires one standard CTest label' });

    // The shared helper sets the skip code for GPU and real-weight tests.
    if (helper && label !== 'cpu') continue;
    const invocation = helper
      ? command === 'mfq_add_cuda_test' || args.length === 2
        ? [name]
        : args.slice(2)
      : core
        ? [name]
        : args.slice(named ? args.indexOf('COMMAND') + 1 : 1);
    const skipsTest = invocation.some((arg) =>
      targets.has(arg.replace(/^\$<TARGET_FILE:([^>]+)>$/, '$1')),
    );
    if ((shared || skipsTest) && !configured.has(name))
      issues.push({ rule: 'C4', file, line, summary: name + ' requires SKIP_RETURN_CODE 77' });
  }
  return issues;
}
