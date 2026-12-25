import { ESLintUtils } from '@typescript-eslint/utils';
import ts from 'typescript';

function annotation(node: ts.Node): [number, number] | undefined {
  if (ts.isCallExpression(node) || ts.isNewExpression(node)) {
    const args = node.typeArguments;
    if (!args?.length || !node.arguments) return;
    const tokens = node.getChildren();
    const open = tokens.find((t) => t.kind === ts.SyntaxKind.LessThanToken);
    const close = tokens.find((t) => t.kind === ts.SyntaxKind.GreaterThanToken);
    if (open && close) return [open.getStart(), close.end];
    return;
  }
  if (!(
    ((ts.isVariableDeclaration(node) || ts.isPropertyDeclaration(node)) && node.initializer) ||
    (ts.isParameter(node) &&
      (node.initializer ||
        ts.isArrowFunction(node.parent) ||
        ts.isFunctionExpression(node.parent))) ||
    (ts.isFunctionLike(node) && 'body' in node && node.body)
  ))
    return;
  if (!node.type || ts.isTypePredicateNode(node.type) || ts.isTypeLiteralNode(node.type)) return;
  const colon = node.getChildren().find((child) => child.kind === ts.SyntaxKind.ColonToken);
  if (colon) return [colon.getStart(), node.type.end];
}

function key(node: ts.Node) {
  // A parameter can end earlier after erasure. Chained calls can share a start.
  return ts.isCallExpression(node) || ts.isNewExpression(node) ? -node.end : node.getStart();
}

function signature(checker: ts.TypeChecker, node: ts.Node) {
  const types = [checker.getTypeAtLocation(node)];
  if (ts.isCallExpression(node) || ts.isNewExpression(node)) {
    const call = checker.getResolvedSignature(node);
    const args = call && checker.getTypeArgumentsForResolvedSignature(call);
    if (!args?.length) return;
    types.push(...args);
  }
  if (types.some((t) => t.flags & (ts.TypeFlags.Any | ts.TypeFlags.Unknown | ts.TypeFlags.Never)))
    return;
  return types
    .map((t) =>
      checker.typeToString(
        t,
        node,
        ts.TypeFormatFlags.NoTruncation | ts.TypeFormatFlags.UseFullyQualifiedType,
      ),
    )
    .join('\n');
}

// Probe in one additional program per project. Preserve offsets so diagnostics and nodes line up.
function probe(program: ts.Program) {
  const candidates = new Map<string, Map<number, ts.Node>>();
  const texts = new Map<string, string>();
  for (const name of program.getRootFileNames()) {
    const file = program.getSourceFile(name);
    if (!file || file.isDeclarationFile) continue;
    const nodes = new Map<number, ts.Node>();
    const parts: string[] = [];
    const edits = new Map<ts.Node, [number, number]>();
    let end = 0;
    function collect(node: ts.Node) {
      const range = annotation(node);
      if (range) edits.set(node, range);
      ts.forEachChild(node, collect);
    }
    collect(file);
    for (const [node, [start, stop]] of [...edits].sort((a, b) => a[1][0] - b[1][0])) {
      if (start < end) continue;
      nodes.set(key(node), node);
      parts.push(file.text.slice(end, start), ' '.repeat(stop - start));
      end = stop;
    }
    if (end) {
      candidates.set(name, nodes);
      texts.set(name, parts.join('') + file.text.slice(end));
    }
  }

  const options = {
    ...program.getCompilerOptions(),
    noUnusedLocals: false,
    noUnusedParameters: false,
  };
  const host = ts.createCompilerHost(options, true);
  const read = host.readFile.bind(host);
  host.readFile = (name) => texts.get(name) ?? program.getSourceFile(name)?.text ?? read(name);
  const inferred = ts.createProgram(program.getRootFileNames(), options, host);
  const before = program.getTypeChecker();
  const after = inferred.getTypeChecker();
  // Keep cross-file inference, but only request diagnostics for files ESLint visits.
  return (name: string) => {
    const nodes = candidates.get(name);
    const file = inferred.getSourceFile(name);
    if (!nodes || !file || inferred.getSyntacticDiagnostics(file).length) return [];
    const errors = inferred.getSemanticDiagnostics(file);
    const ranges: [number, number][] = [];
    const compare = (node: ts.Node) => {
      const original = nodes.get(key(node));
      if (
        original?.kind === node.kind &&
        !errors.some((d) => d.start !== undefined && d.start >= node.pos && d.start < node.end)
      ) {
        const originalType = signature(before, original);
        const range = annotation(original);
        if (range && originalType && originalType === signature(after, node)) ranges.push(range);
      }
      ts.forEachChild(node, compare);
    };
    compare(file);
    return ranges;
  };
}

const probes = new WeakMap<ts.Program, ReturnType<typeof probe>>();

export const inference = ESLintUtils.RuleCreator.withoutDocs({
  meta: {
    type: 'suggestion',
    schema: [],
    messages: {
      inferred:
        'TypeScript inferred the same type in a trial without this annotation. Check whether it is needed for the contract.',
    },
  },
  create(context) {
    const { program, esTreeNodeToTSNodeMap: nodes } = ESLintUtils.getParserServices(context);
    return {
      Program(node) {
        const checkFile = probes.get(program) ?? probe(program);
        probes.set(program, checkFile);
        for (const [start, end] of checkFile(nodes.get(node).fileName)) {
          context.report({
            node,
            loc: {
              start: context.sourceCode.getLocFromIndex(start),
              end: context.sourceCode.getLocFromIndex(end),
            },
            messageId: 'inferred',
          });
        }
      },
    };
  },
});
