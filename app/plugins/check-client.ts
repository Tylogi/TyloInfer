import ts from 'typescript';

const { config, error } = ts.readConfigFile('tsconfig.web.json', ts.sys.readFile);
if (error) throw new Error(String(error.messageText));
const parsed = ts.parseJsonConfigFileContent({
  ...config, include: ['plugins/client/*.tsx', 'plugins/client/*.d.ts'],
}, ts.sys, process.cwd());
const program = ts.createProgram(parsed.fileNames, parsed.options);
// The TSX views still use untyped props. Check syntax, imports and unresolved names in all callbacks.
const bindingErrors = new Set([1361, 2304, 2305, 2307, 2459, 2552, 2614, 2693, 2724, 18004]);
const errors = [...parsed.errors, ...program.getSyntacticDiagnostics(),
  ...program.getSemanticDiagnostics().filter(d => bindingErrors.has(d.code))];
if (errors.length) {
  console.error(ts.formatDiagnostics(errors, {
    getCanonicalFileName: file => file, getCurrentDirectory: ts.sys.getCurrentDirectory, getNewLine: () => ts.sys.newLine,
  }));
  process.exitCode = 1;
}
