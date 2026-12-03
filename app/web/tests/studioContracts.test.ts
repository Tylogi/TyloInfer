import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { expect, it } from 'vitest';

const root = resolve(import.meta.dirname, '..');
function sources(directory: string): string[] {
  return readdirSync(directory).flatMap((name) => {
    if (['node_modules', 'dist', 'artifacts', 'tests', 'e2e'].includes(name)) return [];
    const path = join(directory, name);
    return statSync(path).isDirectory()
      ? sources(path)
      : /\.tsx?$/.test(name) && !name.includes('.test.')
        ? [readFileSync(path, 'utf8')]
        : [];
  });
}

it('Studio and its shared views have no Python Server private protocol or generic Job contracts', () => {
  const shared = resolve(root, '../shared');
  const source = [...sources(root), ...['features', 'ui', 'types'].flatMap(name => sources(join(shared, name))),
    ...['presentation.tsx', 'formatters.ts'].map(name => readFileSync(join(shared, name), 'utf8'))].join('\n');
  expect(source).not.toMatch(/\/api\/v1\//);
  expect(source).not.toMatch(
    /\b(?:JobResource|JobEventResource|useJobStore|ModelArtifact|RuntimeInstance)\b/,
  );
  for (const file of [
    'shared/api/resources/jobs.ts',
    'shared/api/resources/runtime.ts',
    'shared/api/resources/models.ts',
    'stores/jobStore.ts',
  ])
    expect(existsSync(join(root, file))).toBe(false);
});

it('Studio private model APIs use the shared Model contract directly', () => {
  const source = readFileSync(join(root, 'shared/api/resources/modelObjects.ts'), 'utf8');
  expect(source).toContain('shared/inference/models/types');
  expect(source).toContain('/api/models');
  expect(source).not.toMatch(/operation_id|instance_id|workspace_id/);
});

it('every stylesheet imported by the Studio entry resolves to a real file', () => {
  const visited = new Set<string>();
  function check(path: string) {
    if (visited.has(path)) return;
    visited.add(path);
    expect(existsSync(path), path).toBe(true);
    for (const match of readFileSync(path, 'utf8').matchAll(/@import\s+['"]([^'"]+)['"]/g))
      check(resolve(dirname(path), match[1]!));
  }
  check(join(root, 'styles.css'));
});
