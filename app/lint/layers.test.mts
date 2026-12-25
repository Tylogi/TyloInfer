import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative, resolve } from 'node:path';
import test from 'node:test';
import { ESLint } from 'eslint';

test('check resolved dependencies across all five app layers outside tests', async (t) => {
  const cwd = mkdtempSync(join(tmpdir(), 'tylo-layers-'));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const files = {
    'shared/index.ts': "export * from '../server/index';\nexport type T = string;",
    'server/index.ts': "export type T = import('@ui').T;\nimport './nested/../../desktop/main';",
    'desktop/main.ts': "export { T } from '@ui';\nimport '../server/index';",
    'web/index.ts':
      "import '../server/index';\nexport type T = string;\nvoid import('../plugins/index');",
    'plugins/index.ts': "import '../server/index';\nimport '../desktop/main';",
    'shared/tests/sample.ts': "import '@ui';",
    'shared/sample.test.mts': "import '@ui';",
    'plugins/sample.spec.ts': "import '@ui';",
    'web/e2e/setup.ts': "import '../../desktop/main';",
  };
  writeFileSync(
    join(cwd, 'tsconfig.json'),
    JSON.stringify({
      compilerOptions: { paths: { '@ui': ['./web/index.ts'] }, types: [] },
    }),
  );
  for (const [file, source] of Object.entries(files)) {
    mkdirSync(resolve(cwd, file, '..'), { recursive: true });
    writeFileSync(join(cwd, file), source);
  }
  const eslint = new ESLint({
    cwd,
    overrideConfigFile: resolve(import.meta.dirname, '../eslint.config.mjs'),
    overrideConfig: { languageOptions: { parserOptions: { tsconfigRootDir: cwd } } },
  });
  const results = await eslint.lintFiles(Object.keys(files));
  const violations = results.flatMap(({ filePath, messages }) => {
    assert.deepEqual(
      messages.filter((m) => m.fatal),
      [],
    );
    return messages
      .filter((m) => m.ruleId === 'architecture/layers')
      .map((m) => `${relative(cwd, filePath).replaceAll('\\', '/')}:${m.line}`);
  });
  assert.deepEqual(violations.sort(), [
    'desktop/main.ts:1',
    'plugins/index.ts:2',
    'server/index.ts:1',
    'server/index.ts:2',
    'shared/index.ts:1',
    'web/index.ts:3',
  ]);
});
