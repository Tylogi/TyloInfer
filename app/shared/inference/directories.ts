import { readdir, realpath, stat } from 'node:fs/promises';
import { basename, dirname, join, parse } from 'node:path';
import { spawn } from 'node:child_process';
import { ServerError } from './errors.ts';
import { checkpointFile } from './models/model-files.ts';

export class Directories {
  private readonly roots: () => string[];
  constructor(roots: () => string[]) {
    this.roots = roots;
  }

  async browse(path?: string) {
    if (!path) {
      const roots =
        process.platform === 'win32'
          ? (
              await Promise.all(
                Array.from({ length: 26 }, (_, i) => `${String.fromCharCode(65 + i)}:\\`).map(
                  async (root) => {
                    try {
                      return (await stat(root)).isDirectory() ? root : null;
                    } catch {
                      return null;
                    }
                  },
                ),
              )
            ).filter((root): root is string => root !== null)
          : ['/'];
      return {
        path: null,
        parent: null,
        modelCount: 0,
        files: [],
        directories: roots.map((path) => ({ path, name: path })),
        shortcuts: this.roots().map((path) => ({ path, name: basename(path) || path })),
      };
    }
    const location = await this.resolve(path),
      entries = await readdir(location, { withFileTypes: true });
    const files = await Promise.all(
      entries
        .filter(
          (entry) =>
            entry.isFile() && (checkpointFile(entry.name) || /\.safetensors$/i.test(entry.name)),
        )
        .map(async (entry) => {
          const info = await stat(join(location, entry.name));
          return { name: entry.name, bytes: info.size };
        }),
    );
    return {
      path: location,
      parent: parse(location).root === location ? null : dirname(location),
      modelCount: files.length,
      files,
      directories: entries
        .filter((entry) => entry.isDirectory())
        .map((entry) => ({ path: join(location, entry.name), name: entry.name }))
        .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true })),
      shortcuts: [],
    };
  }

  async open(path: string) {
    const location = await this.resolve(path);
    const command =
      process.platform === 'win32'
        ? 'explorer.exe'
        : process.platform === 'darwin'
          ? 'open'
          : 'xdg-open';
    await new Promise<void>((resolve, reject) => {
      const child = spawn(command, [location], {
        shell: false,
        stdio: 'ignore',
        windowsHide: true,
      });
      child.once('error', reject);
      child.once('spawn', () => {
        child.unref();
        resolve();
      });
    });
    return { opened: true };
  }

  private async resolve(path: string) {
    if (!path.trim() || path.includes('\0'))
      throw new ServerError(400, 'invalid_directory', 'Select a directory');
    try {
      const location = await realpath(path);
      if (!(await stat(location)).isDirectory()) throw new Error('Not a directory');
      return location;
    } catch {
      throw new ServerError(404, 'directory_unavailable', 'The directory is unavailable');
    }
  }
}
