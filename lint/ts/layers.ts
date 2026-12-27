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
  ui: [],
  shared: ['ui', 'web', 'plugins', 'client', 'host', 'desktop', 'server'],
  inference: ['ui', 'web', 'plugins', 'client', 'host', 'desktop', 'server'],
  server: ['ui', 'web', 'plugins', 'client', 'host', 'desktop'],
  desktop: ['ui', 'web', 'plugins', 'client', 'host'],
  web: ['shared', 'inference', 'server', 'plugins', 'client', 'host', 'desktop'],
  plugins: ['web', 'desktop'],
  host: ['ui', 'web', 'desktop', 'client'],
  client: ['shared', 'inference', 'server', 'plugins', 'host', 'desktop', 'web'],
};

// Browser dependencies are opt-in, including for type-only and dynamic imports.
const renderPackages = new Set([
  'react',
  'react-dom',
  '@phosphor-icons/react',
  'dompurify',
  'katex',
  'marked',
  'prismjs',
]);
const webPackages = new Set(['react-router', 'zustand', 'fflate', 'pdfjs-dist', 'saxes']);
function browserPackage(from: string, specifier: string) {
  if (specifier.endsWith('.node') || specifier.includes('/../')) return false;
  if (/^react-dom\/server(?:[./]|$)/.test(specifier)) return false;
  const parts = specifier.split('/');
  const name = specifier.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0]!;
  if (renderPackages.has(name) || name.startsWith('@radix-ui/')) return true;
  if (from === 'web') return webPackages.has(name);
  return (
    from === 'client' &&
    (specifier === 'tyloinfer:studio-styles' ||
      name.startsWith('@deepseek-ai/dsh-client-') ||
      name === '@deepseek-ai/dsh-api-session-controller' ||
      name === '@deepseek-ai/dsh-typert-protocol')
  );
}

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
      fetch: 'ui cannot use fetch directly. Inject a service instead.',
      location: 'ui cannot access location directly. Inject a service instead.',
    },
  },
  create(context) {
    const services = ESLintUtils.getParserServices(context);
    const root = context.languageOptions.parserOptions.tsconfigRootDir;
    if (typeof root !== 'string') return {};
    const appRoot = resolve(root, 'app');
    const layer = (file: string) => {
      const path = relative(root, file).split(sep);
      const [top = '', sub = ''] = path;
      if (isTestPath(path)) return 'tests';
      if (top !== 'app') return top;
      if (sub === 'plugins' && (path[2] === 'client' || path[2] === 'host')) return path[2];
      return Object.hasOwn(forbidden, sub) ? sub : top;
    };
    const from = layer(context.filename);

    function targetLayer(source: TSESTree.Node, raw: string): string {
      const target = services.getSymbolAtLocation(source)?.declarations?.[0]?.getSourceFile();
      if (target) {
        const candidate = layer(target.fileName);
        if (candidate && candidate !== 'node_modules' && candidate !== '..') return candidate;
      }
      if (raw.startsWith('./') || raw.startsWith('../') || raw.startsWith('/'))
        return layer(resolve(dirname(context.filename), raw));
      // CSS, SVG and unresolved imports may have no TypeScript declaration.
      if (raw.startsWith('@ui/') || raw.startsWith('@contracts/'))
        return layer(resolve(appRoot, raw.slice(1)));
      if (raw === '#manifest') return 'package.json';
      return isTestPath(raw.split('/')) ? 'tests' : '';
    }

    function check(source: TSESTree.Node | null) {
      if (!source) return;
      const raw = specifierText(source)?.replace(/(?:\?|(?<!^)#).*$/, '') ?? '';
      const to = targetLayer(source, raw);
      const rootTool = to !== 'package.json' && /\.(?:[cm]?[jt]sx?|json|ya?ml)$/.test(to);
      const browser = from === 'ui' || from === 'web' || from === 'client';
      if (
        (from === 'contracts' && to !== 'contracts') ||
        (from === 'ui' && to && to !== 'ui' && to !== 'contracts') ||
        (browser && (to === 'node_modules' || (!to && !browserPackage(from, raw)))) ||
        to === 'tests' ||
        rootTool ||
        tooling.has(to) ||
        forbidden[from]?.includes(to)
      )
        context.report({
          node: source,
          messageId: 'layer',
          data: { from, to: to || raw || 'dynamic module' },
        });
    }

    return {
      ImportDeclaration: (node) => check(node.source),
      ExportNamedDeclaration: (node) => check(node.source),
      ExportAllDeclaration: (node) => check(node.source),
      ImportExpression: (node) => check(node.source),
      TSImportType: (node) => check(node.source),
      TSExternalModuleReference: (node) => check(node.expression),
      CallExpression: (node) => {
        if (
          node.callee.type === AST_NODE_TYPES.Identifier &&
          node.callee.name === 'require' &&
          node.arguments[0]
        )
          check(node.arguments[0]);
      },
      MemberExpression: (node) => {
        if (from !== 'ui' || node.object.type !== AST_NODE_TYPES.Identifier) return;
        if (!['window', 'globalThis', 'self'].includes(node.object.name)) return;
        const property =
          !node.computed && node.property.type === AST_NODE_TYPES.Identifier
            ? node.property.name
            : specifierText(node.property);
        if (property === 'fetch' || property === 'location')
          context.report({ node, messageId: property });
      },
      'Program:exit': (node) => {
        if (from !== 'contracts' && from !== 'ui') return;
        const scope = context.sourceCode.getScope(node);
        const module = scope.childScopes.find(
          (child) => child.type === TSESLint.Scope.ScopeType.module,
        );
        for (const { identifier } of (module ?? scope).through) {
          if (from === 'ui') {
            if (identifier.name === 'fetch' || identifier.name === 'location')
              context.report({ node: identifier, messageId: identifier.name });
          } else if (environmentGlobals.has(identifier.name))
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
