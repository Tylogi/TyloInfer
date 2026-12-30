import { isBuiltin } from 'node:module';
import { dirname, relative, resolve, sep } from 'node:path';
import {
  AST_NODE_TYPES,
  AST_TOKEN_TYPES,
  ASTUtils,
  ESLintUtils,
  TSESLint,
  type TSESTree,
} from '@typescript-eslint/utils';

// noInlineConfig ignores directives but only warns about the comment itself.
export const noInlineOverrides = ESLintUtils.RuleCreator.withoutDocs({
  meta: {
    type: 'problem',
    schema: [],
    messages: { override: 'Inline ESLint overrides are forbidden.' },
  },
  defaultOptions: [],
  create(context) {
    return {
      Program() {
        for (const comment of context.sourceCode.getAllComments()) {
          if (
            /^\s*eslint-disable(?:-next-line|-line)?(?:\s|$)/u.test(comment.value) ||
            (comment.type === AST_TOKEN_TYPES.Block &&
              /^\s*(?:eslint(?:-enable)?|globals?|exported)(?:\s|$)/u.test(comment.value))
          )
            context.report({ node: comment, messageId: 'override' });
        }
      },
    };
  },
});

// Local dependencies are opt-in. Each layer can also import its own files.
const dependencies: Record<string, string[]> = {
  contracts: [],
  ui: ['contracts'],
  inference: ['contracts'],
  server: ['contracts', 'inference', 'package.json'],
  host: ['contracts', 'inference', 'package.json'],
  client: ['contracts', 'ui'],
  web: ['contracts', 'ui', 'package.json'],
  desktop: ['contracts'],
  plugins: ['package.json'],
};
const nodePackages: Record<string, string[]> = {
  inference: [
    'fflate',
    'saxes',
    'pdfjs-dist',
    'onnxruntime-node',
    '@grpc/grpc-js',
    '@bufbuild/protobuf',
  ],
  server: ['fastify', '@fastify/websocket', 'ws'],
  host: ['@deepseek-ai/dsh', '@deepseek-ai/dsh-llm', '@deepseek-ai/schemastery'],
  desktop: ['electron'],
  plugins: ['vite', 'postcss', 'typescript'],
  'lint/ts': ['@typescript-eslint/utils', 'eslint', 'typescript'],
  'lint/cpp': [],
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
const transportPackages = new Set(['fflate', 'pdfjs-dist', 'saxes']);
const webPackages = new Set(['react-router', 'zustand', ...transportPackages]);
const webEntries = new Set(['main', 'App', 'app/App', 'app/StudioShell']);
const browserTestPackages = new Set([
  '@testing-library/react',
  '@testing-library/user-event',
  '@testing-library/jest-dom/vitest',
]);
function allowedPackage(
  from: string,
  specifier: string,
  agentBoot: boolean,
  test: ReturnType<typeof testRole>,
) {
  if (specifier.endsWith('.node') || specifier.includes('/../')) return false;
  if (/^react-dom\/server(?:[./]|$)/.test(specifier)) return false;
  const parts = specifier.split('/');
  const name = specifier.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0]!;
  if (Object.hasOwn(nodePackages, from)) {
    if (name === 'node:test') return !!test;
    if (
      agentBoot &&
      ['@deepseek-ai/dsh-app-boot', '@deepseek-ai/dsh/profile-boot'].includes(specifier)
    )
      return true;
    return isBuiltin(specifier) || Boolean(nodePackages[from]?.includes(name));
  }
  if (test === 'e2e') {
    if (specifier === '@playwright/test') return true;
  } else if (test && specifier === 'vitest') return true;
  if (from === 'contracts') return false;
  if (from === 'web/api') return transportPackages.has(name);
  if (test && test !== 'e2e' && browserTestPackages.has(specifier)) return true;
  if (from === 'client' && (name === 'react-dom' || name.startsWith('@radix-ui/'))) return false;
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
  'require',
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
  'React',
  'JSX',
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
]);
function testRole(parts: string[]) {
  if (parts[0] === 'app' && parts[1] === 'web' && parts[2] === 'e2e') return 'e2e';
  if (
    parts.some((part) =>
      ['tests', '__tests__', 'fixtures', '__fixtures__', '__mocks__'].includes(part),
    ) ||
    /\.(?:test|spec|fixtures?)(?:\.|$)/.test(parts.at(-1) ?? '')
  )
    return 'unit';
}

function specifierText(node: TSESTree.Node): string | null {
  if (node.type === AST_NODE_TYPES.Literal && typeof node.value === 'string') return node.value;
  if (node.type === AST_NODE_TYPES.TemplateLiteral && node.expressions.length === 0)
    return node.quasis[0]?.value.cooked ?? null;
  return null;
}

const bridgeAccessors = new Set([
  'Object.defineProperty',
  'Object.getOwnPropertyDescriptor',
  'Object.hasOwn',
  'Reflect.defineProperty',
  'Reflect.deleteProperty',
  'Reflect.get',
  'Reflect.getOwnPropertyDescriptor',
  'Reflect.has',
  'Reflect.set',
]);

function accessesBridge(target: TSESTree.Node, scope: TSESLint.Scope.Scope): boolean {
  const access = target.parent;
  if (!access) return false;
  if (
    ASTUtils.isTypeAssertion(access) ||
    access.type === AST_NODE_TYPES.TSNonNullExpression ||
    access.type === AST_NODE_TYPES.TSSatisfiesExpression
  )
    return accessesBridge(access, scope);
  if (
    access.type === AST_NODE_TYPES.BinaryExpression &&
    access.operator === 'in' &&
    access.right === target
  )
    return ASTUtils.getStringIfConstant(access.left, scope) === 'tyloinferStudio';
  if (access.type === AST_NODE_TYPES.MemberExpression && access.object === target) {
    const name = ASTUtils.getPropertyName(access, scope);
    return name === 'tyloinferStudio' || (name === 'window' && accessesBridge(access, scope));
  }
  const hasBridge = (object: TSESTree.ObjectExpression | TSESTree.ObjectPattern) =>
    object.properties.some(
      (prop) =>
        prop.type === AST_NODE_TYPES.Property &&
        ASTUtils.getPropertyName(prop, scope) === 'tyloinferStudio',
    );
  if (access.type === AST_NODE_TYPES.VariableDeclarator)
    return access.id.type === AST_NODE_TYPES.ObjectPattern && hasBridge(access.id);
  if (access.type === AST_NODE_TYPES.AssignmentExpression)
    return access.left.type === AST_NODE_TYPES.ObjectPattern && hasBridge(access.left);
  if (access.type !== AST_NODE_TYPES.CallExpression || access.arguments[0] !== target) return false;
  const { callee, arguments: args } = access;
  if (
    callee.type !== AST_NODE_TYPES.MemberExpression ||
    callee.object.type !== AST_NODE_TYPES.Identifier ||
    ASTUtils.findVariable(scope, callee.object)?.defs.length
  )
    return false;
  const method = `${callee.object.name}.${ASTUtils.getPropertyName(callee, scope)}`;
  if (method === 'Object.assign' || method === 'Object.defineProperties')
    return args
      .slice(1)
      .some((arg) => arg.type === AST_NODE_TYPES.ObjectExpression && hasBridge(arg));
  return (
    bridgeAccessors.has(method) &&
    !!args[1] &&
    ASTUtils.getStringIfConstant(args[1], scope) === 'tyloinferStudio'
  );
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
      bridge: 'Access window.tyloinferStudio through web/platform/studio.ts.',
    },
  },
  create(context) {
    const services = ESLintUtils.getParserServices(context);
    const root = context.languageOptions.parserOptions.tsconfigRootDir ?? context.cwd;
    const appRoot = resolve(root, 'app');
    const sharedLayers = new Set(['contracts', 'inference', 'ui']);
    const layer = (file: string) => {
      const path = relative(root, file).split(sep);
      const [top = '', sub = ''] = path;
      if (top === 'lint') return `lint/${sub}`;
      if (top !== 'app')
        return top === 'package.json' || top === 'node_modules' || top === '..' ? top : 'tooling';
      if (sub === 'shared' && sharedLayers.has(path[2] ?? '')) return path[2]!;
      if (sub === 'plugins' && (path[2] === 'client' || path[2] === 'host')) return path[2];
      if (
        sub === 'shared' ||
        sharedLayers.has(sub) ||
        sub === 'host' ||
        sub === 'client' ||
        !Object.hasOwn(dependencies, sub)
      )
        return 'unknown';
      return sub;
    };
    const path = relative(root, context.filename).split(sep);
    const from = layer(context.filename);
    const test = testRole(path);
    const webArea = from === 'web' ? path[2] : undefined;
    const webBase = ['api', 'stores', 'platform'].includes(webArea ?? '');
    const packageLayer = webArea === 'api' ? 'web/api' : from;
    const bridge = /^app\/web\/platform\/studio(?:\.test)?\.ts$/.test(path.join('/'));
    const protectBridge = !bridge && ['web', 'ui', 'client'].includes(from);
    const isNode = Object.hasOwn(nodePackages, from);
    const globals = from === 'contracts' ? environmentGlobals : isNode ? domGlobals : nodeGlobals;
    // Node shares some web APIs with the DOM. Contracts only have the ES standard library.
    function platformOnly(identifier: TSESTree.Identifier | TSESTree.JSXIdentifier) {
      const declarations = services.getSymbolAtLocation(identifier)?.declarations;
      if (from === 'contracts')
        return (
          declarations?.length &&
          declarations.every((d) => !/[/\\]lib\.es[\w.]*\.d\.ts$/.test(d.getSourceFile().fileName))
        );
      if (environmentGlobals.has(identifier.name)) return false;
      return (
        declarations?.length &&
        declarations.every((d) =>
          /[/\\]lib\.dom(?:\.\w+)*\.d\.ts$/.test(d.getSourceFile().fileName),
        )
      );
    }
    const agentBoot = context.filename === resolve(appRoot, 'desktop/agent/boot.mts');
    const dataDir = resolve(appRoot, 'shared/inference/data-dir');
    function targetFile(source: TSESTree.Node, raw: string) {
      const target = services.getSymbolAtLocation(source)?.declarations?.[0]?.getSourceFile();
      if (target && !['node_modules', '..'].includes(layer(target.fileName)))
        return target.fileName;
      if (raw.startsWith('./') || raw.startsWith('../') || raw.startsWith('/'))
        return resolve(dirname(context.filename), raw);
      // CSS, SVG and unresolved imports may have no TypeScript declaration.
      if (raw.startsWith('@ui/') || raw.startsWith('@contracts/'))
        return resolve(appRoot, 'shared', raw.slice(1));
      if (raw === '#manifest') return resolve(root, 'package.json');
    }

    function localViolation(file: string) {
      const parts = relative(root, file).split(sep);
      const to = layer(file);
      const role = testRole(parts);
      if (role && (role !== test || from !== to)) return `${to} ${role} test code`;
      if (
        from !== 'inference' &&
        to === 'inference' &&
        parts[3] === 'rpc' &&
        parts[4] === 'generated'
      )
        return 'inference/rpc/generated';
      if (packageLayer === 'web/api' && to === 'ui') return to;
      if (to === 'web' && (webBase || webArea === 'features')) {
        const target = parts
          .slice(2)
          .join('/')
          .replace(/\.[cm]?[jt]sx?$/, '');
        if (webEntries.has(target)) return `web/${target}`;
        if (webBase && ['app', 'features'].includes(parts[2] ?? '')) return `web/${parts[2]}`;
      }
      if (from === 'desktop' && file.replace(/\.[jt]s$/, '') === dataDir) return;
      if (to !== from && !dependencies[from]?.includes(to)) return to;
    }

    function definition(id: TSESTree.Identifier) {
      return ASTUtils.findVariable(context.sourceCode.getScope(id), id)?.defs[0]?.node;
    }

    function imported(id: TSESTree.Identifier, source: string, name: string) {
      const def = definition(id);
      if (!def) return id.name === name;
      return (
        def.type === AST_NODE_TYPES.ImportSpecifier &&
        def.parent.source?.value.replace(/^node:/, '') === source &&
        def.imported.type === AST_NODE_TYPES.Identifier &&
        def.imported.name === name
      );
    }

    function isLoader(callee: TSESTree.CallExpression['callee']) {
      if (callee.type === AST_NODE_TYPES.Identifier) {
        const def = definition(callee);
        if (callee.name === 'require') return isNode || !!def;
        if (def?.type !== AST_NODE_TYPES.VariableDeclarator || !def.init) return false;
        if (def.init.type === AST_NODE_TYPES.Identifier) return def.init.name === 'require';
        callee = def.init;
      }
      return (
        callee.type === AST_NODE_TYPES.CallExpression &&
        callee.callee.type === AST_NODE_TYPES.Identifier &&
        imported(callee.callee, 'module', 'createRequire')
      );
    }

    function check(source: TSESTree.Node | null) {
      if (!source) return;
      const raw = specifierText(source)?.replace(/(?:\?|(?<!^)#).*$/, '') ?? '';
      const file = raw && targetFile(source, raw);
      if (!file && allowedPackage(packageLayer, raw, agentBoot, test)) return;
      const violation = file ? localViolation(file) : raw || 'dynamic module';
      if (violation)
        context.report({
          node: source,
          messageId: 'layer',
          data: {
            from: webBase || webArea === 'features' ? `web/${webArea}` : from,
            to: violation,
          },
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
        if (isNode || from === 'contracts' || webArea === 'api')
          context.report({ node, messageId: 'jsx', data: { from: packageLayer } });
      },
      MetaProperty: (node) => {
        if (from === 'contracts' && node.meta.name === 'import')
          context.report({ node, messageId: 'global', data: { from, name: 'import.meta' } });
      },
      ImportDeclaration: (node) => check(node.source),
      ExportNamedDeclaration: (node) => check(node.source),
      ExportAllDeclaration: (node) => check(node.source),
      ImportExpression: (node) => check(node.source),
      TSImportType: (node) => check(node.source),
      TSExternalModuleReference: (node) => check(node.expression),
      CallExpression: (node) => {
        const {
          callee,
          arguments: [source],
        } = node;
        if (!source) return;
        if (isLoader(callee)) return check(source);
        if (callee.type !== AST_NODE_TYPES.MemberExpression) return;
        const method = ASTUtils.getPropertyName(callee, context.sourceCode.getScope(callee));
        const object = callee.object;
        if (
          object.type === AST_NODE_TYPES.MetaProperty &&
          object.meta.name === 'import' &&
          method === 'glob'
        ) {
          if (from === 'contracts') return;
          for (const pattern of source.type === AST_NODE_TYPES.ArrayExpression
            ? source.elements
            : [source]) {
            if (pattern && !specifierText(pattern)?.startsWith('!')) check(pattern);
          }
          return;
        }
        if (object.type !== AST_NODE_TYPES.Identifier) return;
        if (
          protectBridge &&
          method === 'stubGlobal' &&
          imported(object, 'vitest', 'vi') &&
          ASTUtils.getStringIfConstant(source, context.sourceCode.getScope(source)) ===
            'tyloinferStudio'
        )
          context.report({ node: source, messageId: 'bridge' });
        if (isNode && object.name === 'module' && method === 'require' && !definition(object))
          check(source);
        if (
          test &&
          ['mock', 'doMock', 'unmock', 'doUnmock', 'importActual', 'importMock'].includes(
            method ?? '',
          ) &&
          imported(object, 'vitest', 'vi') &&
          source.type !== AST_NODE_TYPES.ImportExpression
        )
          check(source);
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
            name = ASTUtils.getPropertyName(access, context.sourceCode.getScope(access)) ?? name;
          }
          if (
            protectBridge &&
            ['window', 'self', 'globalThis'].includes(identifier.name) &&
            accessesBridge(identifier, context.sourceCode.getScope(identifier))
          )
            context.report({ node: identifier, messageId: 'bridge' });
          if (from === 'ui' && (name === 'fetch' || name === 'location'))
            context.report({ node: identifier, messageId: name });
          else if (
            globals.has(name) ||
            ((isNode || from === 'contracts') && platformOnly(identifier))
          )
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
