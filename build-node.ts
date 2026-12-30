import { cpSync, readFileSync, rmSync } from 'node:fs';
import ts from 'typescript';
import type tsconfig from './tsconfig.json';

// Only the Node entry points and their imports belong in the desktop and plugin packages.
const config = ts.readConfigFile('tsconfig.json', (file) => ts.sys.readFile(file));
if (config.error) throw new Error(ts.flattenDiagnosticMessageText(config.error.messageText, '\n'));
const project = config.config as typeof tsconfig;
const { fileNames, options, errors } = ts.parseJsonConfigFileContent(
  {
    ...project,
    include: [
      'app/shared/contracts/**/*.ts',
      'app/server/**/*.ts',
      'app/desktop/**/*.mts',
      'app/plugins/host/*.ts',
      'app/shared/inference/**/*.ts',
    ],
    exclude: [...project.exclude, '**/tests', '**/*.test.*'],
  },
  ts.sys,
  process.cwd(),
  {
    noEmit: false,
    rootDir: 'app',
    declaration: true,
    rewriteRelativeImportExtensions: true,
  },
);
const program = ts.createProgram(fileNames, options);
const diagnostics = [...errors, ...ts.getPreEmitDiagnostics(program)];
if (!diagnostics.length) {
  rmSync('dist', { recursive: true, force: true });
  const result = program.emit(undefined, (file, code, bom) => {
    // Electron's sandbox runs the preload synchronously as CommonJS.
    if (file.replaceAll('\\', '/').endsWith('/studio-preload.mjs')) {
      const { outputText } = ts.transpileModule(code, {
        compilerOptions: { module: ts.ModuleKind.CommonJS, target: options.target },
      });
      ts.sys.writeFile(
        file.replace(/\.mjs$/, '.cjs'),
        `((exports) => {\n${outputText}\n})({});\n`,
        bom,
      );
    } else ts.sys.writeFile(file, code, bom);
  });
  diagnostics.push(...result.diagnostics);
}
if (diagnostics.length) {
  console.error(
    ts.formatDiagnostics(diagnostics, {
      getCanonicalFileName: (name) => name,
      getCurrentDirectory: () => process.cwd(),
      getNewLine: () => '\n',
    }),
  );
  process.exitCode = 1;
} else {
  const preload = readFileSync('dist/desktop/studio/studio-preload.cjs', 'utf8');
  const imports = ts.preProcessFile(preload, true, true).importedFiles;
  if (imports.length !== 1 || imports[0]?.fileName !== 'electron')
    throw new Error('Sandboxed Studio preload must depend only on electron');
  cpSync('app/shared/inference/voice', 'dist/shared/inference/voice', { recursive: true });
}
