import { dirname } from 'node:path';
import ts from 'typescript';

process.chdir(dirname(import.meta.dirname));
const { config, error } = ts.readConfigFile('tsconfig.json', ts.sys.readFile);
if (error) throw new Error(String(error.messageText));
const parsed = ts.parseJsonConfigFileContent({
  ...config, include: ['plugins/client/*.tsx', 'plugins/client/*.d.ts'],
}, ts.sys, process.cwd());
const program = ts.createProgram(parsed.fileNames, parsed.options);
const errors = [...parsed.errors, ...ts.getPreEmitDiagnostics(program)];
if (errors.length) {
  console.error(ts.formatDiagnostics(errors, {
    getCanonicalFileName: file => file, getCurrentDirectory: ts.sys.getCurrentDirectory, getNewLine: () => ts.sys.newLine,
  }));
  process.exitCode = 1;
}
