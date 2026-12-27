import { dirname, relative, resolve, sep } from 'node:path';
import { AST_NODE_TYPES, ESLintUtils, TSESLint, type TSESTree } from '@typescript-eslint/utils';

const tooling = new Set([
  'lint',
  'packaging',
  'scripts',
  'Makefile',
  '.editorconfig',
  '.prettierignore',
]);
const forbidden: Record<string, string[]> = {
  contracts: [],
  shared: ['web', 'plugins', 'desktop', 'server'],
  server: ['web', 'plugins', 'desktop'],
  desktop: ['web', 'plugins'],
  web: ['plugins', 'desktop'],
  plugins: ['web', 'desktop'],
};
const environmentGlobals = new Set([
  'window',
  'document',
  'navigator',
  'location',
  'localStorage',
  'sessionStorage',
  'fetch',
  'XMLHttpRequest',
  'WebSocket',
  'EventSource',
  'Event',
  'EventTarget',
  'DOMParser',
  'MutationObserver',
  'CustomEvent',
  'HTMLElement',
  'Node',
  'Blob',
  'File',
  'FormData',
  'Headers',
  'Request',
  'Response',
  'URL',
  'URLSearchParams',
  'AbortSignal',
  'AbortController',
  'TextEncoder',
  'TextDecoder',
  'crypto',
  'performance',
  'setTimeout',
  'clearTimeout',
  'queueMicrotask',
  'requestAnimationFrame',
  'process',
  'Buffer',
  'global',
  'globalThis',
  'require',
  'module',
  'exports',
  '__dirname',
  '__filename',
]);
function isTestPath(parts: string[]) {
  return (
    parts.includes('tests') ||
    /\.(?:test|spec)\./.test(parts.at(-1) ?? '') ||
    (parts[0] === 'app' && parts[1] === 'web' && parts[2] === 'e2e')
  );
}

function specifierText(node: TSESTree.Node): string | null {
  if (node.type === AST_NODE_TYPES.Literal && typeof node.value === 'string') return node.value;
  if (node.type === AST_NODE_TYPES.TemplateLiteral && node.expressions.length === 0)
    return node.quasis[0]?.value.cooked ?? null;
  return null;
}

export const layers = ESLintUtils.RuleCreator.withoutDocs({
  meta: {
    type: 'problem',
    schema: [],
    messages: {
      layer: '{{from}} cannot import {{to}}.',
      global: 'contracts cannot access environment global {{name}}.',
      webServerValue:
        'web cannot import runtime values from server. Use `import type` or move shared types to app/contracts/.',
    },
  },
  create(context) {
    const services = ESLintUtils.getParserServices(context);
    const root = context.languageOptions.parserOptions.tsconfigRootDir;
    if (typeof root !== 'string') return {};
    const layer = (file: string) => {
      const path = relative(root, file).split(sep);
      const [top = '', sub = ''] = path;
      if (isTestPath(path)) return 'tests';
      return top === 'app' && Object.hasOwn(forbidden, sub) ? sub : top;
    };
    const from = layer(context.filename);

    function targetLayer(source: TSESTree.Node): string {
      const target = services.getSymbolAtLocation(source)?.declarations?.[0]?.getSourceFile();
      if (target) {
        const candidate = layer(target.fileName);
        if (candidate && candidate !== 'node_modules' && candidate !== '..') return candidate;
      }
      const raw = specifierText(source)?.split(/[?#]/, 1)[0];
      if (!raw) return '';
      if (raw.startsWith('./') || raw.startsWith('../'))
        return layer(resolve(dirname(context.filename), raw));
      return isTestPath(raw.split('/')) ? 'tests' : '';
    }

    function check(source: TSESTree.Node | null, typeOnly = false) {
      if (!source) return;
      const to = targetLayer(source);
      // Contracts currently need only ES and their own modules.
      if (from === 'contracts') {
        if (to !== 'contracts')
          context.report({
            node: source,
            messageId: 'layer',
            data: { from, to: to || specifierText(source) || 'dynamic module' },
          });
        return;
      }
      if (!to) return;
      const rootTool = to !== 'package.json' && /\.(?:[cm]?[jt]sx?|json|ya?ml)$/.test(to);
      if (to === 'tests' || rootTool || tooling.has(to) || forbidden[from]?.includes(to)) {
        context.report({ node: source, messageId: 'layer', data: { from, to } });
      } else if (from === 'web' && to === 'server' && !typeOnly) {
        context.report({ node: source, messageId: 'webServerValue' });
      }
    }

    return {
      ImportDeclaration: (node) =>
        check(
          node.source,
          node.importKind === 'type' ||
            (node.specifiers.length > 0 &&
              node.specifiers.every(
                (specifier) =>
                  specifier.type === AST_NODE_TYPES.ImportSpecifier &&
                  specifier.importKind === 'type',
              )),
        ),
      ExportNamedDeclaration: (node) =>
        check(
          node.source,
          node.exportKind === 'type' ||
            (node.specifiers.length > 0 &&
              node.specifiers.every((specifier) => specifier.exportKind === 'type')),
        ),
      ExportAllDeclaration: (node) => check(node.source, node.exportKind === 'type'),
      ImportExpression: (node) => check(node.source, false),
      TSImportType: (node) => check(node.source, true),
      TSExternalModuleReference: (node) => check(node.expression, false),
      CallExpression: (node) => {
        if (
          node.callee.type === AST_NODE_TYPES.Identifier &&
          node.callee.name === 'require' &&
          node.arguments[0]
        )
          check(node.arguments[0], false);
      },
      'Program:exit': (node) => {
        if (from !== 'contracts') return;
        const scope = context.sourceCode.getScope(node);
        const module = scope.childScopes.find(
          (child) => child.type === TSESLint.Scope.ScopeType.module,
        );
        for (const { identifier } of (module ?? scope).through) {
          if (environmentGlobals.has(identifier.name))
            context.report({
              node: identifier,
              messageId: 'global',
              data: { name: identifier.name },
            });
        }
      },
    };
  },
});
