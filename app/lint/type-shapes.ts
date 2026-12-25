import { relative } from 'node:path';
import { ESLintUtils, type TSESTree } from '@typescript-eslint/utils';
import ts from 'typescript';

function objectShape(type: ts.TypeNode) {
  return (
    ts.isTypeLiteralNode(type) ||
    ((ts.isIntersectionTypeNode(type) || ts.isUnionTypeNode(type)) && type.types.some(objectShape))
  );
}

function index(program: ts.Program) {
  const checker = program.getTypeChecker();
  const uses = new Map<ts.Symbol, ts.Node | null>();
  const printer = ts.createPrinter({ removeComments: true });
  function location(node: ts.Node) {
    const file = node.getSourceFile();
    const line = file.getLineAndCharacterOfPosition(node.getStart()).line + 1;
    return `${relative(program.getCurrentDirectory(), file.fileName)}:${String(line)}`;
  }
  const shapes = new Map<string, ts.Declaration>();
  const duplicates = new Map<ts.Node, string>();

  function visit(node: ts.Node) {
    if (ts.isTypeReferenceNode(node) || ts.isExpressionWithTypeArguments(node)) {
      let symbol = checker.getSymbolAtLocation(
        ts.isTypeReferenceNode(node) ? node.typeName : node.expression,
      );
      if (symbol && symbol.flags & ts.SymbolFlags.Alias) symbol = checker.getAliasedSymbol(symbol);
      if (symbol) uses.set(symbol, !uses.has(symbol) && ts.isParameter(node.parent) ? node : null);
    }
    if (ts.isInterfaceDeclaration(node) || ts.isTypeAliasDeclaration(node)) {
      const members = ts.isInterfaceDeclaration(node)
        ? node.members
        : ts.isTypeLiteralNode(node.type)
          ? node.type.members
          : undefined;
      if (
        members?.length &&
        !node.typeParameters &&
        !(ts.isInterfaceDeclaration(node) && node.heritageClauses) &&
        members.every((m) => ts.isPropertySignature(m) && m.type)
      ) {
        const key = members
          .map((m) =>
            printer
              .printNode(ts.EmitHint.Unspecified, m, node.getSourceFile())
              .replace(/[;,]$/, ''),
          )
          .sort()
          .join('\n');
        const other = shapes.get(key);
        if (other) {
          duplicates.set(node, location(other));
          duplicates.set(other, location(node));
        } else shapes.set(key, node);
      }
    }
    ts.forEachChild(node, visit);
  }

  for (const name of program.getRootFileNames()) {
    const file = program.getSourceFile(name);
    if (file) visit(file);
  }

  const single = new Set<ts.Node>();
  for (const [symbol, use] of uses) {
    const declaration = symbol.declarations?.[0];
    if (!use || !declaration || declaration.getSourceFile().isDeclarationFile) continue;
    if (
      ts.isInterfaceDeclaration(declaration) ||
      (ts.isTypeAliasDeclaration(declaration) && objectShape(declaration.type))
    )
      single.add(use);
  }
  return { single, duplicates };
}

const indexes = new WeakMap<ts.Program, ReturnType<typeof index>>();

export const typeShapes = ESLintUtils.RuleCreator.withoutDocs({
  meta: {
    type: 'suggestion',
    schema: [],
    messages: {
      single: 'Only this parameter references {{name}}. Check whether an existing type fits.',
      duplicate:
        'Same properties as {{location}}. Check whether these represent the same contract.',
      utility: 'Review this {{name}}. The complete type is already declared.',
    },
  },
  create(context) {
    const { program, esTreeNodeToTSNodeMap: nodes } = ESLintUtils.getParserServices(context);
    const info = indexes.get(program) ?? index(program);
    indexes.set(program, info);
    const { single, duplicates } = info;
    const checker = program.getTypeChecker();
    return {
      'TSTypeAliasDeclaration, TSInterfaceDeclaration'(
        node: TSESTree.TSTypeAliasDeclaration | TSESTree.TSInterfaceDeclaration,
      ) {
        const location = duplicates.get(nodes.get(node));
        if (location) context.report({ node, messageId: 'duplicate', data: { location } });
      },
      TSTypeReference(node) {
        const ref = nodes.get(node);
        const name = ref.typeName.getText();
        if (single.has(ref)) context.report({ node, messageId: 'single', data: { name } });
        if (!ref.typeArguments?.length || !['Pick', 'Omit', 'ReturnType'].includes(name)) return;
        const symbol = checker.getSymbolAtLocation(ref.typeName);
        if (
          !symbol?.declarations?.some((d) => program.isSourceFileDefaultLibrary(d.getSourceFile()))
        )
          return;
        const source = checker.getTypeFromTypeNode(ref.typeArguments[0]);
        const result = checker.getTypeFromTypeNode(ref);
        if (name === 'ReturnType') {
          const signatures = source.getCallSignatures();
          if (signatures.length !== 1 || !signatures[0].declaration) return;
          const declared = signatures[0].getDeclaration().type;
          if (
            !declared ||
            !ts.isTypeReferenceNode(declared) ||
            result !== checker.getTypeFromTypeNode(declared)
          )
            return;
          context.report({ node, messageId: 'utility', data: { name } });
        } else if (
          source.getProperties().length &&
          !source.isUnion() &&
          !source.getCallSignatures().length &&
          !checker.getIndexInfosOfType(source).length &&
          source.getProperties().length === result.getProperties().length &&
          checker.isTypeAssignableTo(source, result) &&
          checker.isTypeAssignableTo(result, source)
        ) {
          context.report({ node, messageId: 'utility', data: { name } });
        }
      },
    };
  },
});
