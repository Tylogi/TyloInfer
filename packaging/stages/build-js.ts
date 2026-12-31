import { cpSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { isBuiltin } from 'node:module';
import { dirname, join } from 'node:path';
import * as esbuild from 'esbuild';
import manifest from '../../package.json' with { type: 'json' };
import { AGENT_PROFILE_BUNDLES, APP_DIR, PROJECT_DIR } from '../config.ts';

export type JsBuildTarget = 'all' | 'server' | 'desktop' | 'studio' | 'agent';

type AppDependencyName = keyof typeof manifest.dependencies;

const DIST_DIR = join(PROJECT_DIR, 'dist');
const VOICE_SOURCE = join(APP_DIR, 'shared/inference/voice');

export function packageNameFromSpecifier(specifier: string): string {
  const parts = specifier.split('/');
  return specifier.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0]!;
}

export function externalPackagesFromMetafile(
  metafile: esbuild.Metafile,
  { extra = [], ignore = [] }: { extra?: readonly string[]; ignore?: readonly string[] } = {},
): Record<string, string> {
  const ignored = new Set(ignore);
  const packages = new Set<string>(extra);
  for (const output of Object.values(metafile.outputs)) {
    for (const entry of output.imports) {
      if (!entry.external) continue;
      if (isBuiltin(entry.path) || ignored.has(entry.path)) continue;
      packages.add(packageNameFromSpecifier(entry.path));
    }
  }
  const dependencies: Record<string, string> = {};
  for (const name of [...packages].sort()) {
    if (!Object.hasOwn(manifest.dependencies, name)) {
      throw new Error(`Undeclared runtime import ${name} in bundle output`);
    }
    dependencies[name] = manifest.dependencies[name as AppDependencyName];
  }
  return dependencies;
}

function assertOnlyAllowedExternals(
  metafile: esbuild.Metafile,
  allowed: readonly string[],
  label: string,
): void {
  const permitted = new Set(allowed);
  for (const output of Object.values(metafile.outputs)) {
    for (const entry of output.imports) {
      if (!entry.external || isBuiltin(entry.path)) continue;
      const pkg = packageNameFromSpecifier(entry.path);
      if (!permitted.has(pkg)) {
        throw new Error(`${label} cannot depend on external package ${entry.path}`);
      }
    }
  }
}

export async function buildServerBundle(): Promise<Record<string, string>> {
  const outDir = join(DIST_DIR, 'server');
  rmSync(outDir, { recursive: true, force: true });
  mkdirSync(outDir, { recursive: true });
  const result = await esbuild.build({
    entryPoints: [join(APP_DIR, 'server/main.ts')],
    outfile: join(outDir, 'main.js'),
    bundle: true,
    platform: 'node',
    target: 'node24',
    format: 'esm',
    packages: 'external',
    external: ['#manifest'],
    metafile: true,
    logLevel: 'warning',
  });
  const dependencies = externalPackagesFromMetafile(result.metafile, { ignore: ['#manifest'] });
  writeFileSync(join(outDir, 'runtime-deps.json'), JSON.stringify(dependencies, null, 2) + '\n');
  cpSync(VOICE_SOURCE, join(outDir, 'voice'), { recursive: true });
  return dependencies;
}

export async function buildStudioDesktopBundle(): Promise<void> {
  const outDir = join(DIST_DIR, 'desktop/studio');
  rmSync(outDir, { recursive: true, force: true });
  mkdirSync(outDir, { recursive: true });

  const mainResult = await esbuild.build({
    entryPoints: [join(APP_DIR, 'desktop/studio/main.mts')],
    outfile: join(outDir, 'main.mjs'),
    bundle: true,
    platform: 'node',
    target: 'node24',
    format: 'esm',
    external: ['electron'],
    metafile: true,
    logLevel: 'warning',
  });
  assertOnlyAllowedExternals(mainResult.metafile, ['electron'], 'Studio main process');

  // Electron's sandbox runs the preload synchronously as a script with only require('electron').
  const preloadResult = await esbuild.build({
    entryPoints: [join(APP_DIR, 'desktop/studio/studio-preload.mts')],
    outfile: join(outDir, 'studio-preload.cjs'),
    bundle: true,
    platform: 'node',
    target: 'node24',
    format: 'iife',
    external: ['electron'],
    metafile: true,
    logLevel: 'warning',
  });
  assertOnlyAllowedExternals(preloadResult.metafile, ['electron'], 'Studio preload');
}

export async function buildAgentDesktopBundle(): Promise<void> {
  const outDir = join(DIST_DIR, 'desktop/agent');
  mkdirSync(outDir, { recursive: true });
  const mainResult = await esbuild.build({
    entryPoints: [join(APP_DIR, 'desktop/agent/main.mts')],
    outfile: join(outDir, 'main.mjs'),
    bundle: true,
    platform: 'node',
    target: 'node24',
    format: 'esm',
    external: ['electron'],
    metafile: true,
    logLevel: 'warning',
  });
  assertOnlyAllowedExternals(mainResult.metafile, ['electron'], 'Agent main process');
}

export async function buildAgentBootBundle(): Promise<Record<string, string>> {
  const outDir = join(DIST_DIR, 'desktop/agent');
  mkdirSync(outDir, { recursive: true });
  const result = await esbuild.build({
    entryPoints: [join(APP_DIR, 'desktop/agent/boot.mts')],
    outfile: join(outDir, 'boot.mjs'),
    bundle: true,
    platform: 'node',
    target: 'node24',
    format: 'esm',
    packages: 'external',
    metafile: true,
    logLevel: 'warning',
  });
  const dependencies = externalPackagesFromMetafile(result.metafile, {
    extra: AGENT_PROFILE_BUNDLES,
  });
  writeFileSync(join(outDir, 'boot-deps.json'), JSON.stringify(dependencies, null, 2) + '\n');
  return dependencies;
}

export async function buildNodeBundles(target: JsBuildTarget = 'all'): Promise<void> {
  if (target === 'all') {
    rmSync(DIST_DIR, { recursive: true, force: true });
    mkdirSync(dirname(DIST_DIR), { recursive: true });
  }
  switch (target) {
    case 'server':
      await buildServerBundle();
      return;
    case 'desktop':
      await Promise.all([buildStudioDesktopBundle(), buildAgentDesktopBundle()]);
      return;
    case 'studio':
      await Promise.all([buildServerBundle(), buildStudioDesktopBundle()]);
      return;
    case 'agent':
      await Promise.all([buildAgentDesktopBundle(), buildAgentBootBundle()]);
      return;
    case 'all':
      await Promise.all([
        buildServerBundle(),
        buildStudioDesktopBundle(),
        buildAgentDesktopBundle(),
        buildAgentBootBundle(),
      ]);
      return;
  }
}

if (import.meta.main) {
  const arg = (process.argv[2] ?? 'all') as JsBuildTarget;
  if (!['all', 'server', 'desktop', 'studio', 'agent'].includes(arg)) {
    console.error(`Usage: node packaging/stages/build-js.ts [all|server|desktop|studio|agent]`);
    process.exitCode = 1;
  } else {
    await buildNodeBundles(arg);
  }
}
