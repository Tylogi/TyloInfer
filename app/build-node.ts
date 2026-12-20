import { cpSync, rmSync } from 'node:fs';
import ts from 'typescript';

// Only the Node entry points and their imports belong in the desktop and plugin packages.
const config = ts.readConfigFile('tsconfig.json', ts.sys.readFile);
if (config.error) throw new Error(String(config.error.messageText));
const { fileNames, options, errors } = ts.parseJsonConfigFileContent(
  {
    ...config.config,
    include: [
      'server/**/*.ts',
      'desktop/**/*.mts',
      'desktop/**/*.cts',
      'plugins/host/*.ts',
      'shared/inference/**/*.ts',
    ],
    exclude: [...config.config.exclude, '**/tests', '**/*.test.*'],
  },
  ts.sys,
  process.cwd(),
  {
    rootDir: process.cwd(),
    outDir: 'dist',
    noEmit: false,
    declaration: true,
    rewriteRelativeImportExtensions: true,
    noUncheckedIndexedAccess: true,
    verbatimModuleSyntax: true,
    erasableSyntaxOnly: true,
  },
);
const program = ts.createProgram(fileNames, options);
const diagnostics = [...errors, ...ts.getPreEmitDiagnostics(program)];
if (!diagnostics.length) {
  rmSync('dist', { recursive: true, force: true });
  diagnostics.push(...program.emit().diagnostics);
}
if (diagnostics.length) {
  console.error(
    ts.formatDiagnostics(diagnostics, {
      getCanonicalFileName: (name) => name,
      getCurrentDirectory: process.cwd,
      getNewLine: () => '\n',
    }),
  );
  process.exitCode = 1;
} else {
  cpSync('shared/inference/voice', 'dist/shared/inference/voice', { recursive: true });
}
