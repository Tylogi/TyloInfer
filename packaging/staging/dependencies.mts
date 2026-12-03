// Install a product's runtime dependencies from the app's verified lockfile.
import { copyFileSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createRequire } from 'node:module';
import app from '../../app/package.json' with { type: 'json' };

const { parse, stringify } = createRequire(new URL('../../app/package.json', import.meta.url))('yaml');

type LockedDependency = { specifier: string; version: string };
type WorkspaceLock = { importers: Record<string, { dependencies?: Record<string, LockedDependency> }> };

export function stageDependencies(
  directory: string,
  names: readonly (keyof typeof app.dependencies)[],
  run: (command: string, args: string[], cwd: string) => void,
) {
  const lock = parse(readFileSync(new URL('../../app/pnpm-lock.yaml', import.meta.url), 'utf8')) as WorkspaceLock;
  const dependencies: Record<string, string> = {};
  const locked: Record<string, LockedDependency> = {};
  for (const name of names) {
    const entry = lock.importers['.']?.dependencies?.[name];
    if (!entry || entry.specifier !== app.dependencies[name]) throw new Error('Stale app lockfile for ' + name);
    dependencies[name] = entry.specifier;
    locked[name] = entry;
  }
  const manifest = { type: app.type, version: app.version, packageManager: app.packageManager, imports: app.imports, dependencies };
  lock.importers = { '.': { dependencies: locked } };
  writeFileSync(join(directory, 'package.json'), JSON.stringify(manifest, null, 2) + '\n');
  writeFileSync(join(directory, 'pnpm-lock.yaml'), stringify(lock));
  copyFileSync(new URL('../../app/pnpm-workspace.yaml', import.meta.url), join(directory, 'pnpm-workspace.yaml'));
  run('pnpm', ['--config.node-linker=hoisted', '--config.package-import-method=copy', 'install', '--prod', '--frozen-lockfile', '--ignore-scripts'], directory);
  for (const file of ['pnpm-lock.yaml', 'pnpm-workspace.yaml', 'node_modules/.bin'])
    rmSync(join(directory, file), { recursive: true, force: true });
}
