import { relative, sep } from 'node:path';
import { ESLintUtils, type TSESTree } from '@typescript-eslint/utils';

const forbidden: Record<string, string[]> = {
  shared: ['web', 'plugins', 'desktop', 'server'],
  server: ['web', 'plugins', 'desktop'],
  desktop: ['web', 'plugins'],
  web: ['plugins', 'desktop'],
  plugins: ['web', 'desktop'],
};

export const layers = ESLintUtils.RuleCreator.withoutDocs({
  meta: {
    type: 'problem',
    schema: [],
    messages: { layer: '{{from}} cannot import {{to}}. Put shared code in shared/.' },
  },
  create(context) {
    const services = ESLintUtils.getParserServices(context);
    const root = context.languageOptions.parserOptions.tsconfigRootDir;
    if (typeof root !== 'string') return {};
    const layer = (file: string) => relative(root, file).split(sep)[0] ?? '';
    const from = layer(context.filename);

    function check(source: TSESTree.Node | null) {
      if (!source) return;
      const target = services.getSymbolAtLocation(source)?.declarations?.[0]?.getSourceFile();
      if (!target) return;
      const to = layer(target.fileName);
      if (forbidden[from]?.includes(to))
        context.report({ node: source, messageId: 'layer', data: { from, to } });
    }

    return {
      ImportDeclaration: (node) => check(node.source),
      ExportNamedDeclaration: (node) => check(node.source),
      ExportAllDeclaration: (node) => check(node.source),
      ImportExpression: (node) => check(node.source),
      TSImportType: (node) => check(node.source),
      TSExternalModuleReference: (node) => check(node.expression),
    };
  },
});
