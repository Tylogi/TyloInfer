import { maskCpp } from './includes.ts';
import { cmakePattern, headerPattern, hygieneRules as rules, type Diagnostic } from './rules.ts';

function isTemplateOrKernelHeader(file: string, source: string): boolean {
  const code = maskCpp(source).replace(/^\s*#.*$/gm, '');
  if (rules.kernelDirectory.test(file) && /\b(?:__device__|__global__|METAL_FUNC)\b/.test(code))
    return true;

  // Skip entire template bodies, but never let a helper template exempt a sibling definition.
  let depth = 0;
  let start = 0;
  let template = false;
  for (const { 0: token, index } of code.matchAll(/[{};]/g)) {
    const declaration = code.slice(start, index).trim();
    start = index + 1;
    if (depth) {
      if (token === '{') depth++;
      if (token === '}') depth--;
    } else if (token === '{') {
      if (/^(?:inline\s+)?namespace\b/.test(declaration)) continue;
      if (!/^template\s*<\s*[^>\s][\s\S]*>/.test(declaration)) return false;
      template = true;
      depth++;
    } else if (token === ';' && declaration && !/^(?:using|template)\b/.test(declaration)) {
      return false;
    }
  }
  return template && depth === 0;
}

// Treat CMake quotes and bracket arguments as single tokens, including embedded '#' and ')'.
function* declarations(source: string) {
  const tokens = /#?\[(=*)\[[\s\S]*?\]\1\]|#[^\n]*|"(?:\\.|[^"\\])*"|[()]|[^\s()#"]+/g;
  let start = -1;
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
          name: name?.toLowerCase() ?? '',
          options,
          line: source.slice(0, start).split('\n').length,
        };
        start = -1;
        args.length = 0;
      }
    } else if (!depth) {
      start = /^FetchContent_Declare$/i.test(token) ? match.index : -1;
    } else if (start >= 0) {
      args.push(
        token.startsWith('"')
          ? token.slice(1, -1)
          : token.replace(/^\[(=*)\[([\s\S]*)\]\1\]$/, '$2'),
      );
    }
  }
}

export function hygiene(files: ReadonlyMap<string, string>): Diagnostic[] {
  const diagnostics: Diagnostic[] = [];
  const names = new Map<string, string>();
  for (const [file, source] of files) {
    const report = (line: number, summary: string, value?: number, evidence?: string[]) =>
      diagnostics.push({ rule: 'C4', file, line, summary, value, evidence });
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
      if (lines > limit && (fixed || !isTemplateOrKernelHeader(file, source))) {
        report(limit + 1, 'header exceeds ' + limit + ' lines', lines);
      }
    } else if (cmakePattern.test(file)) {
      for (const { name, options, line } of declarations(source)) {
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
