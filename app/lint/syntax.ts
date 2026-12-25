import { relative, sep } from 'node:path';
import { ESLintUtils, type TSESTree } from '@typescript-eslint/utils';
import ts from 'typescript';

export const inlineParams = ESLintUtils.RuleCreator.withoutDocs({
  meta: {
    type: 'problem',
    schema: [],
    messages: {
      inline: 'Avoid inline object types in parameters. Prefer inference or reuse a named type.',
    },
  },
  create(context) {
    const { esTreeNodeToTSNodeMap: nodes } = ESLintUtils.getParserServices(context);
    return {
      TSTypeLiteral(node) {
        let type: ts.Node = nodes.get(node);
        while (ts.isTypeNode(type.parent)) type = type.parent;
        if (ts.isParameter(type.parent) && type.parent.type === type)
          context.report({ node, messageId: 'inline' });
      },
    };
  },
});

export const assertions = ESLintUtils.RuleCreator.withoutDocs({
  meta: {
    type: 'suggestion',
    schema: [],
    messages: {
      chain: 'Chained assertions bypass type checking. Validate the input instead.',
      explain: 'Explain why this assertion is safe or replace it with a checked assignment.',
      widen: 'This value was widened before the assertion. Prefer preserving the original type.',
    },
  },
  create(context) {
    const { program, esTreeNodeToTSNodeMap: nodes } = ESLintUtils.getParserServices(context);
    const checker = program.getTypeChecker();
    return {
      'TSAsExpression, TSTypeAssertion'(node: TSESTree.TSAsExpression | TSESTree.TSTypeAssertion) {
        const expr = nodes.get(node);
        if (!ts.isAsExpression(expr) && !ts.isTypeAssertionExpression(expr)) return;
        if (expr.type.getText() === 'const') return;
        let value = expr.expression;
        while (ts.isParenthesizedExpression(value)) value = value.expression;
        if (ts.isAsExpression(value) || ts.isTypeAssertionExpression(value)) {
          context.report({ node, messageId: 'chain' });
          return;
        }
        if (ts.isIdentifier(value)) {
          const decl = checker.getSymbolAtLocation(value)?.valueDeclaration;
          if (
            decl &&
            ts.isVariableDeclaration(decl) &&
            decl.initializer &&
            decl.type &&
            (decl.type.kind === ts.SyntaxKind.UnknownKeyword ||
              decl.type.kind === ts.SyntaxKind.AnyKeyword)
          ) {
            context.report({ node, messageId: 'widen' });
            return;
          }
        }
        const comments = context.sourceCode.getCommentsBefore(node);
        const line = context.sourceCode.lines.at(node.loc.start.line - 2);
        if (!comments.length && (node.loc.start.line === 1 || !line?.trim().startsWith('//')))
          context.report({ node, messageId: 'explain' });
      },
    };
  },
});

// Mirror the dependency directions in web/tests/architecture.test.ts, including aliased imports.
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
    const forbidden =
      from === 'shared' ? ['web', 'plugins'] : from === 'web' ? ['plugins'] : ['web'];
    function check(source: TSESTree.Expression) {
      const target = services.getSymbolAtLocation(source)?.declarations?.[0]?.getSourceFile();
      if (!target || target.isDeclarationFile) return;
      const to = layer(target.fileName);
      if (forbidden.includes(to))
        context.report({ node: source, messageId: 'layer', data: { from, to } });
    }
    return {
      ImportDeclaration(node) {
        check(node.source);
      },
      ExportNamedDeclaration(node) {
        if (node.source) check(node.source);
      },
      ExportAllDeclaration(node) {
        check(node.source);
      },
      ImportExpression(node) {
        check(node.source);
      },
    };
  },
});
