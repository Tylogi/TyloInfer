// Inspect compiled JS imports and install locked runtime dependencies.
import { copyFileSync, globSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createRequire, isBuiltin } from 'node:module';
import { dirname, join, posix, relative, resolve, sep } from 'node:path';
import app from '../../app/package.json' with { type: 'json' };
import { APP_DIR, run } from '../lib/host.ts';

interface YamlModule {
  parse(source: string): unknown;
  stringify(value: unknown): string;
}

interface TypeScriptPreProcess {
  preProcessFile(
    sourceText: string,
    readImportFiles?: boolean,
    detectJavaScriptImports?: boolean,
  ): { importedFiles: { fileName: string }[] };
}

const appRequire = createRequire(new URL('../../app/package.json', import.meta.url));
const { parse, stringify } = appRequire('yaml') as YamlModule;
const ts = appRequire('typescript') as TypeScriptPreProcess;

const APP_DIST = join(APP_DIR, 'dist');
export const AGENT_PROFILE_BUNDLES = ['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-web-app'] as const;

type AppDependencyName = keyof typeof app.dependencies;
type LockedDependency = { specifier: string; version: string };
type WorkspaceLock = { importers: Record<string, { dependencies?: Record<string, LockedDependency> }> };

function packageNameFromSpecifier(specifier: string): string {
  const parts = specifier.split('/');
  return specifier.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0]!;
}

function resolveDeclaredDependency(name: string, context: string): string {
  if (!Object.hasOwn(app.dependencies, name)) {
    throw new Error(`Undeclared runtime import ${name} in ${context}`);
  }
  return app.dependencies[name as AppDependencyName];
}

export function collectRuntimeDependencies({
  patterns,
  exclude = [],
  extra = [],
  distDir = APP_DIST,
}: {
  patterns: readonly string[];
  exclude?: readonly RegExp[];
  extra?: readonly string[];
  distDir?: string;
}): Record<string, string> {
  const dependencies: Record<string, string> = {};
  for (const pattern of patterns) {
    const files = globSync(pattern, { cwd: distDir })
      .map(file => file.split(sep).join('/'))
      .filter(file => !exclude.some(rule => rule.test(file)));
    if (!files.length) throw new Error(`No compiled files for ${pattern}`);
    for (const file of files) {
      const source = readFileSync(join(distDir, file), 'utf8');
      for (const { fileName } of ts.preProcessFile(source, true, true).importedFiles) {
        if (fileName.startsWith('.') || fileName.startsWith('#') || isBuiltin(fileName)) continue;
        const name = packageNameFromSpecifier(fileName);
        dependencies[name] = resolveDeclaredDependency(name, file);
      }
    }
  }
  for (const name of extra) {
    dependencies[name] = resolveDeclaredDependency(name, 'extra runtime dependencies');
  }
  return dependencies;
}

export function runtimeDependencies(...patterns: string[]): Record<string, string> {
  return collectRuntimeDependencies({ patterns });
}

export function agentBootDependencies(distDir = APP_DIST): Record<string, string> {
  return collectRuntimeDependencies({
    patterns: ['desktop/agent/boot.mjs'],
    extra: AGENT_PROFILE_BUNDLES,
    distDir,
  });
}

export function collectLocalModuleGraph(
  entries: readonly string[],
  { allowedExternal = [], distDir = APP_DIST }: { allowedExternal?: readonly string[]; distDir?: string } = {},
): string[] {
  const root = resolve(distDir);
  const allowed = new Set(allowedExternal);
  const visited = new Set<string>();
  const queue = entries.map(entry => posix.normalize(entry.split(sep).join('/')));

  while (queue.length > 0) {
    const current = queue.shift()!;
    if (visited.has(current)) continue;
    const fullPath = resolve(root, current);
    if (!fullPath.startsWith(root + sep)) throw new Error(`Local module escapes dist root: ${current}`);
    if (!statSync(fullPath, { throwIfNoEntry: false })?.isFile()) {
      throw new Error(`Missing compiled module: ${current}`);
    }
    visited.add(current);
    const source = readFileSync(fullPath, 'utf8');
    for (const { fileName } of ts.preProcessFile(source, true, true).importedFiles) {
      if (isBuiltin(fileName)) continue;
      if (fileName.startsWith('.')) {
        const target = resolve(dirname(fullPath), fileName);
        if (!target.startsWith(root + sep)) {
          throw new Error(`Relative import ${fileName} in ${current} escapes dist root`);
        }
        const rel = relative(root, target).split(sep).join('/');
        if (!visited.has(rel)) queue.push(rel);
        continue;
      }
      const pkg = packageNameFromSpecifier(fileName);
      if (!allowed.has(pkg)) throw new Error(`Unexpected external import ${fileName} in ${current}`);
    }
  }

  return [...visited].sort();
}

export function stageDependencies(
  directory: string,
  dependencies: Record<string, string>,
  env: NodeJS.ProcessEnv,
): void {
  const lock = parse(readFileSync(new URL('../../app/pnpm-lock.yaml', import.meta.url), 'utf8')) as WorkspaceLock;
  const locked: Record<string, LockedDependency> = {};
  for (const [name, version] of Object.entries(dependencies)) {
    const entry = lock.importers['.']?.dependencies?.[name];
    if (!entry || entry.specifier !== version || version !== app.dependencies[name as AppDependencyName]) {
      throw new Error(`Stale app lockfile for ${name}`);
    }
    locked[name] = entry;
  }

  const manifest = {
    type: app.type,
    version: app.version,
    packageManager: app.packageManager,
    imports: app.imports,
    dependencies,
  };
  lock.importers = { '.': { dependencies: locked } };
  writeFileSync(join(directory, 'package.json'), JSON.stringify(manifest, null, 2) + '\n');
  writeFileSync(join(directory, 'pnpm-lock.yaml'), stringify(lock));
  copyFileSync(new URL('../../app/pnpm-workspace.yaml', import.meta.url), join(directory, 'pnpm-workspace.yaml'));

  run(
    ['pnpm', '--config.node-linker=hoisted', '--config.package-import-method=copy', 'install', '--prod', '--frozen-lockfile', '--ignore-scripts'],
    { cwd: directory, env },
  );

  for (const file of ['pnpm-lock.yaml', 'pnpm-workspace.yaml']) {
    rmSync(join(directory, file));
  }
  const modules = join(directory, 'node_modules');
  for (const name of readdirSync(modules)) {
    if (name.startsWith('.')) rmSync(join(modules, name), { recursive: true, force: true });
  }
}
