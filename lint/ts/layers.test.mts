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
    'app/contracts/index.ts': [
      "import '../web/index';",
      "import '../shared/index';",
      "import '../../lint/ts/layers.ts';",
      "import '../../packaging/build.ts';",
      "import '../../scripts/tool.mjs';",
      "import '../../build-node.ts';",
      "import '../../package.json';",
      "import 'node:fs';",
      "import 'fastify';",
      "import 'react';",
      "import 'react-dom';",
      "import 'electron';",
      'const badWindow = window.location;',
      'const badProcess = process.env;',
      'const badDocument = document.body;',
      'const badGlobal = globalThis.window;',
      'const property = record.window;',
      "const object = { window: 'name', document: 'name' };",
      'interface Window { value: string }',
      'type Document = Window;',
      'void property; void object;',
      'type Local = { performance?: number; window?: string };',
      'const local = (window: string) => window;',
      'type Cancel = AbortSignal;',
      "import 'fs/promises';",
      "import '@deepseek-ai/dsh';",
      "import '../../csrc/tool';",
      "import 'node-fetch';",
      "import 'express';",
      "import '@contracts/data';",
      "import './data';",
    ].join('\n'),
    'app/contracts/data.ts': 'export const id = 1;',
    'app/contracts/tests/helper.ts': "import 'node:fs';\nexport type Fixture = string;",
    'app/contracts/escape.ts': [
      "import type { Fixture } from '@contracts/tests/helper';",
      "export * from './tests/helper.ts';",
      "import '@contracts/data';",
    ].join('\n'),
    'app/web/escape.ts': [
      "import '../shared/sample.test.mts';",
      "void import('../plugins/sample.spec');",
      "const fixture = require('./tests/style.css?raw');",
      "import './e2e/setup';",
      "import './contest';",
      "import '@contracts/tests/fixture.json?raw';",
      "import './tests/../index';",
    ].join('\n'),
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
          '@contracts/*': ['./app/contracts/*'],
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
    'app/contracts/escape.ts:1',
    'app/contracts/escape.ts:2',
    'app/contracts/index.ts:1',
    'app/contracts/index.ts:10',
    'app/contracts/index.ts:11',
    'app/contracts/index.ts:12',
    'app/contracts/index.ts:13',
    'app/contracts/index.ts:14',
    'app/contracts/index.ts:15',
    'app/contracts/index.ts:16',
    'app/contracts/index.ts:2',
    'app/contracts/index.ts:24',
    'app/contracts/index.ts:25',
    'app/contracts/index.ts:26',
    'app/contracts/index.ts:27',
    'app/contracts/index.ts:28',
    'app/contracts/index.ts:29',
    'app/contracts/index.ts:3',
    'app/contracts/index.ts:4',
    'app/contracts/index.ts:5',
    'app/contracts/index.ts:6',
    'app/contracts/index.ts:7',
    'app/contracts/index.ts:8',
    'app/contracts/index.ts:9',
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
    'app/web/escape.ts:1',
    'app/web/escape.ts:2',
    'app/web/escape.ts:3',
    'app/web/escape.ts:4',
    'app/web/escape.ts:6',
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
