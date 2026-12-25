import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { ESLint } from 'eslint';

await test('autofix defers project reviews until the next read-only check', (t) => {
  const cwd = mkdtempSync(join(tmpdir(), 'tylo-fix-'));
  t.after(() => {
    rmSync(cwd, { recursive: true, force: true });
  });
  writeFileSync(join(cwd, 'tsconfig.json'), '{"compilerOptions":{"strict":true,"types":[]}}');
  const config = new URL('../eslint.config.mjs', import.meta.url);
  writeFileSync(
    join(cwd, 'eslint.config.mjs'),
    `import app from '${config.href}';
     export default [...app, {languageOptions: {parserOptions: {tsconfigRootDir: import.meta.dirname}}}];`,
  );
  const path = join(cwd, 'example.ts');
  const input =
    'type Item = { id: number }; export function id(item: Item): number { return item.id; }';
  writeFileSync(path, input);
  const cli = fileURLToPath(new URL('bin/eslint.js', import.meta.resolve('eslint/package.json')));
  const lint = (...flags: string[]) =>
    execFileSync(process.execPath, [cli, ...flags, path], { cwd, encoding: 'utf8' });
  const reviews = /local\/(prefer-inference|review-type-shapes)/;
  assert.doesNotMatch(lint('--fix-dry-run'), reviews);
  assert.equal(readFileSync(path, 'utf8'), input);
  assert.doesNotMatch(lint('--fix'), reviews);
  assert.match(readFileSync(path, 'utf8'), /interface Item/);
  const report = lint();
  assert.match(report, /local\/prefer-inference/);
  assert.match(report, /local\/review-type-shapes/);
});

await test('app rules use the project, preserve inference boundaries and flag inline parameters', async (t) => {
  const cwd = mkdtempSync(join(tmpdir(), 'tylo-lint-'));
  t.after(() => {
    rmSync(cwd, { recursive: true, force: true });
  });
  writeFileSync(
    join(cwd, 'tsconfig.json'),
    JSON.stringify({ compilerOptions: { strict: true, jsx: 'preserve', types: [] } }),
  );
  mkdirSync(join(cwd, 'web'));
  mkdirSync(join(cwd, 'shared'));
  writeFileSync(
    join(cwd, 'web/types.ts'),
    `
    export type Local = { name: string };
    export interface Shared { id: number; title: string }
    export function first(p: Shared) {}
  `,
  );
  const lines = [
    "import type { Local, Shared as Other } from '../web/types';",
    'function second(p: Other, item: Local) {}',
    'function ok(p: Other = {id:1,title:""}): {id:number} { return p; }',
    'const View = ({ id }: { id: number }) => <div>{id}</div>;',
    'class Store { add(...items: Array<{ id: number }>) {} }',
    'const ids = [1].map((p: { id: number } | null) => p?.id);',
    'function method(this: { id: number }) {}',
    'type Copy = { title:string; id:number };',
    'type All = Pick<Other, keyof Other>;',
    'type Subset = Pick<Other, "id">;',
    'const x = 1 as unknown as Other;',
    'const y = { id: 1 } as Other;',
    'const z = { id: 1 } as const;',
    'type Hidden = unknown;',
    'function length(x: string): number { return x.length; }',
    'function widen(): string | null { return "ok"; }',
    'const sizes = ["a"].map((s: string) => s.length);',
    'const size: number = Math.abs(-1);',
    'const names: string[] = [];',
    'const xs = [1].map<number>(n => n + 1);',
    'const widened: unknown = 2;',
    'const n = widened as number;',
    'const a: any = 1;',
    'function f<T extends unknown>(v: T) { return v; }',
    'type Redundant = string | "a";',
    'type Duplicate = string | string;',
    'const unsafe = JSON.parse("null") as Other;',
    'function generic<T = string>() {}',
    'generic<string>();',
    'const exact = Math.abs(-1) as number;',
    'const redundant = String("x");',
    'let count: number = 1;',
    'function once<T>(value: T): void { console.log(value); }',
    'type Existing = ReturnType<typeof model>;',
    'function model(): Other { return {id:1, title:"a"}; }',
    'type Same = Omit<Other, never>;',
    'const cast = 1 as number;',
    '// The schema validated this payload.',
    'const verified = JSON.parse("null") as Other;',
    'const state = { title: "ok" };',
    'function safe(p: Other) { const local: { id: number } = p; return local; }',
    '// eslint-disable-next-line react-dom/no-dangerously-set-innerhtml',
    'const html = <div dangerouslySetInnerHTML={{ __html: "" }} />;',
  ];
  const path = join(cwd, 'shared/sample.tsx');
  writeFileSync(path, lines.join('\n'));
  async function lint(config: string) {
    const eslint = new ESLint({
      cwd,
      overrideConfigFile: resolve(import.meta.dirname, config),
      overrideConfig: { languageOptions: { parserOptions: { tsconfigRootDir: cwd } } },
    });
    const [result] = await eslint.lintFiles([path]);
    assert.ok(result);
    return result;
  }
  const result = await lint('../eslint.config.mjs');
  const types = await lint('types.mjs');
  assert.equal(types.fatalErrorCount, 0);
  assert.deepEqual(
    types.messages.filter((m) => m.ruleId?.startsWith('react-')),
    [],
  );
  assert.equal(
    types.messages.filter((m) => m.ruleId === 'local/no-inline-object-params').length,
    4,
  );
  const hits = (rule: string) =>
    result.messages
      .filter((m) => m.ruleId === rule || (m.ruleId?.startsWith('local/') && m.messageId === rule))
      .map((m) => m.line);
  assert.deepEqual(
    result.messages.filter((m) => m.fatal),
    [],
  );
  assert.deepEqual(hits('local/no-inline-object-params'), [4, 5, 6, 7]);
  assert.deepEqual(hits('architecture/layers'), [1]);
  assert.deepEqual(hits('single'), [2]);
  assert.deepEqual(hits('duplicate'), [8]);
  assert.deepEqual(hits('utility'), [9, 34, 36]);
  assert.deepEqual(hits('chain'), [11]);
  assert.deepEqual(hits('widen'), [22]);
  assert.deepEqual(hits('no-restricted-syntax'), [14]);
  assert.deepEqual(hits('@typescript-eslint/consistent-type-assertions'), [12]);
  assert.ok(hits('explain').includes(37));
  assert.ok(!hits('explain').includes(39));
  assert.ok(
    result.messages
      .filter((m) => m.ruleId === 'local/no-inline-object-params')
      .every((m) => m.severity === 2),
  );
  const inference = hits('local/prefer-inference');
  for (const line of [15, 17, 18, 20]) assert.ok(inference.includes(line), lines[line - 1]);
  for (const line of [16, 19]) assert.ok(!inference.includes(line), lines[line - 1]);
  for (const [line, rule] of [
    [23, 'no-explicit-any'],
    [24, 'no-unnecessary-type-constraint'],
    [25, 'no-redundant-type-constituents'],
    [26, 'no-duplicate-type-constituents'],
    [27, 'no-unsafe-type-assertion'],
    [29, 'no-unnecessary-type-arguments'],
    [30, 'no-unnecessary-type-assertion'],
    [31, 'no-unnecessary-type-conversion'],
    [32, 'no-inferrable-types'],
    [33, 'no-unnecessary-type-parameters'],
  ] as const)
    assert.ok(hits('@typescript-eslint/' + rule).includes(line), rule);
});
