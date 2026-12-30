import { statSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';

export const CATALOG_FILE = 'server.sqlite';
export const CATALOG_ID = 0x54594c4f;

function present(path: string, directory = false) {
  const info = statSync(path, { throwIfNoEntry: false });
  return directory ? info?.isDirectory() : info?.isFile();
}

// Keep existing catalogs in place: model registrations, downloads and caches can
// contain absolute paths, and a running server owns the lock beside its SQLite DB.
export function dataPaths(home = homedir(), platform = process.platform, env = process.env) {
  const root = join(home, '.tyloinfer');
  const appData =
    platform === 'win32'
      ? env.APPDATA || join(home, 'AppData', 'Roaming')
      : platform === 'darwin'
        ? join(home, 'Library', 'Application Support')
        : env.XDG_CONFIG_HOME || join(home, '.config');
  const local =
    platform === 'win32'
      ? env.LOCALAPPDATA || join(home, 'AppData', 'Local')
      : platform === 'darwin'
        ? appData
        : env.XDG_DATA_HOME || join(home, '.local', 'share');
  const desktop = join(local, 'com.tylogi.tyloinfer');
  const legacyStudio = join(desktop, 'ts');
  const legacyCli = join(home, '.tyloinfer-ts');
  const legacyDsh = join(appData, 'com.tylogi.tyloinfer.agent', 'dsh');
  const hasCatalog = (dir: string) => present(join(dir, CATALOG_FILE));
  // Query only the paths needed by the current entry point.
  const catalog = (preferred: string, alternate: string) =>
    [root, preferred, alternate].find(hasCatalog) ?? root;
  const hasSettings = (dir: string) =>
    present(join(dir, 'studio.json')) || present(join(dir, 'credential.enc'));
  return {
    root,
    get serverDir() {
      return catalog(legacyStudio, legacyCli);
    },
    get cliDir() {
      return catalog(legacyCli, legacyStudio);
    },
    get settingsDir() {
      // Connection settings and their encrypted credential must stay together.
      return !hasSettings(root) && hasSettings(desktop) ? desktop : root;
    },
    get dshDir() {
      const dsh = join(root, 'dsh');
      return !present(dsh, true) && present(legacyDsh, true) ? legacyDsh : dsh;
    },
  };
}
