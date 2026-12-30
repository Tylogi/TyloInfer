import { posix } from 'node:path';
import { includes, maskCpp } from './includes.ts';
import {
  cmakePattern,
  headerPattern,
  hygieneRules as rules,
  testPattern,
  type Diagnostic,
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

export function hygiene(files: ReadonlyMap<string, string>): Diagnostic[] {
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
