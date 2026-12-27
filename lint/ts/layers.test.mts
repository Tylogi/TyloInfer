import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative, resolve } from 'node:path';
import test from 'node:test';
import { ESLint } from 'eslint';

await test('enforce app layers and keep build tools out of product code', async (t) => {
  const cwd = mkdtempSync(join(tmpdir(), 'tylo-layers-'));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const files = {
    'app/shared/index.ts':
      "export * from '../server/index';\nimport '../web/styles.css';\nimport '../web/worklet.js';\nexport type T = string;",
    'app/server/index.ts':
      "export type T = import('@ui').T;\nexport const value = 1;\nimport './nested/../../desktop/main';",
    'app/desktop/main.ts':
      "export { T } from '@ui';\nimport '../server/index';\nconst bad = require('../web/index');\nvoid bad;",
    'app/web/index.ts':
      "import type { T as ServerType } from '../server/index';\nimport { value } from '../server/index';\nexport type T = ServerType;\nvoid value;\nvoid import('../plugins/index');",
    'app/web/styles.css': 'body {}',
    'app/web/worklet.js': 'export {};',
    'app/plugins/index.ts': "import '../server/index';\nimport '../desktop/main';",
    'app/server/build.ts': "import type { Config } from '@packaging';",
    'app/plugins/build.ts': "void import('../../scripts/tool.mjs');",
    'app/web/tools.ts': [
      "export * from '../../lint/ts/layers';",
      "import '../../build-node.ts';",
      "import type { Config } from '@vite-config';",
      "void import('../../eslint.config.mjs');",
      "import '../../tsconfig.json';",
      "import '../../Makefile?raw';",
      "import manifest from '../../package.json';",
      "import version from '#manifest';",
      "import '../local.ts';",
    ].join('\n'),
    'app/local.ts': 'export {};',
    'lint/ts/layers.ts': 'export {};',
    'build-node.ts': 'export {};',
    'vite.config.ts': 'export type Config = string;',
    'package.json': '{"version":"1.0.0"}',
    'packaging/build.ts': "import '../app/plugins/index';\nexport type Config = string;",
    'scripts/tool.mjs': 'export {};',
    'app/shared/tests/sample.ts': "import '@ui';",
    'app/shared/sample.test.mts': "import '@ui';",
    'app/plugins/sample.spec.ts': "import '@ui';",
    'app/web/e2e/setup.ts': "import '../../desktop/main';",
  };
  writeFileSync(
    join(cwd, 'tsconfig.json'),
    JSON.stringify({
      compilerOptions: {
        paths: {
          '@ui': ['./app/web/index.ts'],
          '@packaging': ['./packaging/build.ts'],
          '@vite-config': ['./vite.config.ts'],
          '#manifest': ['./package.json'],
        },
        resolveJsonModule: true,
        moduleResolution: 'bundler',
        types: [],
      },
    }),
  );
  for (const [file, source] of Object.entries(files)) {
    mkdirSync(resolve(cwd, file, '..'), { recursive: true });
    writeFileSync(join(cwd, file), source);
  }
  const eslint = new ESLint({
    cwd,
    overrideConfigFile: resolve(import.meta.dirname, '../../eslint.config.mjs'),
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
    'app/desktop/main.ts:1',
    'app/desktop/main.ts:3',
    'app/plugins/build.ts:1',
    'app/plugins/index.ts:2',
    'app/server/build.ts:1',
    'app/server/index.ts:1',
    'app/server/index.ts:3',
    'app/shared/index.ts:1',
    'app/shared/index.ts:2',
    'app/shared/index.ts:3',
    'app/web/index.ts:2',
    'app/web/index.ts:5',
    'app/web/tools.ts:1',
    'app/web/tools.ts:2',
    'app/web/tools.ts:3',
    'app/web/tools.ts:4',
    'app/web/tools.ts:5',
    'app/web/tools.ts:6',
  ]);
});
