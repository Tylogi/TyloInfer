import { isBuiltin } from 'node:module';
import { dirname, relative, resolve, sep } from 'node:path';
import { AST_NODE_TYPES, ESLintUtils, TSESLint, type TSESTree } from '@typescript-eslint/utils';

// Local dependencies are opt-in. Each layer can also import its own files.
const dependencies: Record<string, string[]> = {
  contracts: [],
  ui: ['contracts'],
  inference: ['contracts'],
  server: ['contracts', 'inference', 'package.json'],
  host: ['contracts', 'inference', 'package.json'],
  client: ['contracts', 'ui'],
  web: ['contracts', 'ui', 'package.json'],
  desktop: ['contracts', 'inference/data-dir'],
  plugins: ['package.json'],
};
const nodePackages: Record<string, string[]> = {
  inference: ['fflate', 'saxes', 'pdfjs-dist', 'onnxruntime-node'],
  server: ['fastify', '@fastify/websocket', 'ws'],
  host: ['@deepseek-ai/dsh', '@deepseek-ai/dsh-llm', '@deepseek-ai/schemastery'],
  desktop: ['electron'],
  plugins: ['vite', 'postcss', 'typescript'],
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
function allowedPackage(from: string, specifier: string, agentBoot: boolean) {
  if (specifier.endsWith('.node') || specifier.includes('/../')) return false;
  if (/^react-dom\/server(?:[./]|$)/.test(specifier)) return false;
  const parts = specifier.split('/');
  const name = specifier.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0]!;
  if (Object.hasOwn(nodePackages, from)) {
    if (
      agentBoot &&
      ['@deepseek-ai/dsh-app-boot', '@deepseek-ai/dsh/profile-boot'].includes(specifier)
    )
      return true;
    return isBuiltin(specifier) || Boolean(nodePackages[from]?.includes(name));
  }
  if (from === 'contracts') return false;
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

const domGlobals = new Set([
  'self',
  'Window',
  'Document',
  'Element',
  'Node',
  'HTMLElement',
  'DOMParser',
  'MutationObserver',
  'XMLHttpRequest',
  'requestAnimationFrame',
  'window',
  'document',
  'navigator',
  'location',
  'localStorage',
  'sessionStorage',
]);
const nodeGlobals = new Set([
  'process',
  'Buffer',
  'global',
  'NodeJS',
  'module',
  'exports',
  '__dirname',
  '__filename',
]);
const environmentGlobals = new Set([
  ...domGlobals,
  ...nodeGlobals,
  'fetch',
  'WebSocket',
  'EventSource',
  'Event',
  'EventTarget',
  'CustomEvent',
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
  'globalThis',
  'require',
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
      global: '{{from}} cannot access environment global {{name}}.',
      directory: 'Unknown product directory {{name}}.',
      jsx: '{{from}} cannot render JSX.',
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
      if (top !== 'app')
        return top === 'package.json' || top === 'node_modules' || top === '..' ? top : 'tooling';
      if (sub === 'plugins' && (path[2] === 'client' || path[2] === 'host')) return path[2];
      if (sub === 'host' || sub === 'client' || !Object.hasOwn(dependencies, sub)) return 'unknown';
      return sub;
    };
    const from = layer(context.filename);
    const isNode = Object.hasOwn(nodePackages, from);
    const globals = from === 'contracts' ? environmentGlobals : isNode ? domGlobals : nodeGlobals;
    // DOM and Node share web APIs such as fetch. Reject symbols supplied solely by lib.dom.
    function domOnly(identifier: TSESTree.Identifier | TSESTree.JSXIdentifier) {
      if (environmentGlobals.has(identifier.name)) return false;
      const declarations = services.getSymbolAtLocation(identifier)?.declarations;
      return (
        declarations?.length &&
        declarations.every((d) =>
          /[/\\]lib\.dom(?:\.\w+)*\.d\.ts$/.test(d.getSourceFile().fileName),
        )
      );
    }
    const agentBoot = context.filename === resolve(appRoot, 'desktop/agent/boot.mts');
    const dataDir = resolve(appRoot, 'inference/data-dir');
    function targetFile(file: string) {
      if (from === 'desktop' && file.replace(/\.[jt]s$/, '') === dataDir)
        return 'inference/data-dir';
      return layer(file);
    }

    function targetLayer(source: TSESTree.Node, raw: string): string {
      const target = services.getSymbolAtLocation(source)?.declarations?.[0]?.getSourceFile();
      if (target) {
        const candidate = targetFile(target.fileName);
        if (candidate && candidate !== 'node_modules' && candidate !== '..') return candidate;
      }
      if (raw.startsWith('./') || raw.startsWith('../') || raw.startsWith('/'))
        return targetFile(resolve(dirname(context.filename), raw));
      // CSS, SVG and unresolved imports may have no TypeScript declaration.
      if (raw.startsWith('@ui/') || raw.startsWith('@contracts/'))
        return targetFile(resolve(appRoot, raw.slice(1)));
      if (raw === '#manifest') return 'package.json';
      return isTestPath(raw.split('/')) ? 'tests' : '';
    }

    function check(source: TSESTree.Node | null) {
      if (!source) return;
      const raw = specifierText(source)?.replace(/(?:\?|(?<!^)#).*$/, '') ?? '';
      const to = targetLayer(source, raw);
      const allowed = to
        ? to === from || dependencies[from]?.includes(to)
        : allowedPackage(from, raw, agentBoot);
      if (!allowed)
        context.report({
          node: source,
          messageId: 'layer',
          data: { from, to: to || raw || 'dynamic module' },
        });
    }

    return {
      Program: (program) => {
        if (from === 'unknown')
          context.report({
            node: program,
            messageId: 'directory',
            data: { name: relative(appRoot, context.filename) },
          });
      },
      'JSXElement, JSXFragment': (node: TSESTree.JSXElement | TSESTree.JSXFragment) => {
        if (isNode || from === 'contracts')
          context.report({ node, messageId: 'jsx', data: { from } });
      },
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
      'Program:exit': (program) => {
        const scope = context.sourceCode.getScope(program);
        const module = scope.childScopes.find(
          (child) => child.type === TSESLint.Scope.ScopeType.module,
        );
        for (const { identifier } of (module ?? scope).through) {
          let name = identifier.name;
          const access = identifier.parent;
          if (
            from !== 'contracts' &&
            access.type === AST_NODE_TYPES.MemberExpression &&
            access.object === identifier &&
            (name === 'globalThis' || (!isNode && ['window', 'self'].includes(name)))
          ) {
            name =
              (!access.computed && access.property.type === AST_NODE_TYPES.Identifier
                ? access.property.name
                : specifierText(access.property)) ?? name;
          }
          if (from === 'ui' && (name === 'fetch' || name === 'location'))
            context.report({ node: identifier, messageId: name });
          else if (globals.has(name) || (isNode && domOnly(identifier)))
            context.report({
              node: identifier,
              messageId: 'global',
              data: { from, name },
            });
        }
      },
    };
  },
});
