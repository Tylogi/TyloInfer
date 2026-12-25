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
    'shared/index.ts':
      "export * from '../server/index';\nimport '../web/styles.css';\nimport '../web/worklet.js';\nexport type T = string;",
    'server/index.ts':
      "export type T = import('@ui').T;\nexport const value = 1;\nimport './nested/../../desktop/main';",
    'desktop/main.ts':
      "export { T } from '@ui';\nimport '../server/index';\nconst bad = require('../web/index');\nvoid bad;",
    'web/index.ts':
      "import type { T as ServerType } from '../server/index';\nimport { value } from '../server/index';\nexport type T = ServerType;\nvoid value;\nvoid import('../plugins/index');",
    'web/styles.css': 'body {}',
    'web/worklet.js': 'export {};',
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
  const tsFiles = Object.keys(files).filter((file) => /\.(?:ts|tsx|mts|cts)$/.test(file));
  const results = await eslint.lintFiles(tsFiles);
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
    'desktop/main.ts:3',
    'plugins/index.ts:2',
    'server/index.ts:1',
    'server/index.ts:3',
    'shared/index.ts:1',
    'shared/index.ts:2',
    'shared/index.ts:3',
    'web/index.ts:2',
    'web/index.ts:5',
  ]);
});
