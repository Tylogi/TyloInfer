import { dirname, relative, resolve, sep } from 'node:path';
import { AST_NODE_TYPES, ESLintUtils, type TSESTree } from '@typescript-eslint/utils';

const tooling = new Set([
  'lint',
  'packaging',
  'scripts',
  'Makefile',
  '.editorconfig',
  '.prettierignore',
]);
const forbidden: Record<string, string[]> = {
  shared: ['web', 'plugins', 'desktop', 'server'],
  server: ['web', 'plugins', 'desktop'],
  desktop: ['web', 'plugins'],
  web: ['plugins', 'desktop'],
  plugins: ['web', 'desktop'],
};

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
      webServerValue:
        'web cannot import runtime values from server. Use `import type` or move shared code to app/shared/.',
    },
  },
  create(context) {
    const services = ESLintUtils.getParserServices(context);
    const root = context.languageOptions.parserOptions.tsconfigRootDir;
    if (typeof root !== 'string') return {};
    const layer = (file: string) => {
      const [top = '', sub = ''] = relative(root, file).split(sep);
      return top === 'app' && Object.hasOwn(forbidden, sub) ? sub : top;
    };
    const from = layer(context.filename);

    function targetLayer(source: TSESTree.Node): string {
      const target = services.getSymbolAtLocation(source)?.declarations?.[0]?.getSourceFile();
      if (target) {
        const candidate = layer(target.fileName);
        if (candidate && candidate !== 'node_modules' && candidate !== '..') return candidate;
      }
      const raw = specifierText(source);
      if (raw && (raw.startsWith('./') || raw.startsWith('../'))) {
        const stripped = raw.split(/[?#]/, 1)[0] ?? raw;
        return layer(resolve(dirname(context.filename), stripped));
      }
      return '';
    }

    function check(source: TSESTree.Node | null, typeOnly = false) {
      if (!source) return;
      const to = targetLayer(source);
      if (!to) return;
      const rootTool = to !== 'package.json' && /\.(?:[cm]?[jt]sx?|json|ya?ml)$/.test(to);
      if (rootTool || tooling.has(to) || forbidden[from]?.includes(to)) {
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
    };
  },
});
