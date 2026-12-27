// Compile exported Metal sources into precompiled libraries for the runtime.
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { cpus, tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { pathToFileURL } from 'node:url';

const MATH_MODE = 2;
const METAL4 = 4 << 16;
const VARIANTS = [
  ['metal3.2', (3 << 16) + 2, '15.0'],
  ['metal4.0', METAL4, '26.0'],
];

export function fingerprint(source, mode, language) {
  return createHash('sha256')
    .update(
      Buffer.concat([
        source,
        Buffer.from('\0'),
        Buffer.from(String(mode)),
        Buffer.from('\0'),
        Buffer.from(String(language)),
      ]),
    )
    .digest('hex');
}

export function workerCount(jobs, cores = cpus().length) {
  return Math.max(1, Math.min(jobs, cores || 1));
}

function run(command) {
  return new Promise((resolve, reject) => {
    const child = spawn(command[0], command.slice(1), { stdio: 'inherit' });
    child.on('error', reject);
    child.on('close', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`${command.join(' ')} failed with exit ${code}`));
    });
  });
}

export async function main(argv) {
  const { values: options, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    strict: true,
    options: { metal: { type: 'string' }, metallib: { type: 'string' }, sdk: { type: 'string' } },
  });
  for (const required of ['metal', 'metallib', 'sdk']) {
    if (!options[required]) throw new Error(`--${required} is required`);
  }
  const [sources, output] = positionals;
  if (!sources || !output)
    throw new Error(
      'usage: compile_metal_libraries.mjs SOURCES OUTPUT --metal PATH --metallib PATH --sdk PATH',
    );
  const names = (await readdir(sources)).filter((name) => name.endsWith('.metal')).sort();
  if (!names.length) throw new Error('no exported Metal sources');
  await mkdir(output, { recursive: true });

  const jobs = names.flatMap((name) =>
    VARIANTS.filter(([, language]) => !name.startsWith('tinfer_gguf_') || language >= METAL4).map(
      ([standard, language, minimum]) => [name, standard, language, minimum],
    ),
  );
  const libraries = new Array(jobs.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: workerCount(jobs.length) }, async () => {
      while (next < jobs.length) {
        const index = next++;
        const [name, standard, language, minimum] = jobs[index];
        const source = join(sources, name);
        const sourceBytes = await readFile(source);
        const file = fingerprint(sourceBytes, MATH_MODE, language) + '.metallib';
        const temporary = await mkdtemp(join(tmpdir(), 'mfq-metal-'));
        try {
          const air = join(temporary, 'kernel.air');
          const compiled = join(temporary, 'kernel.metallib');
          await run([
            options.metal,
            `-std=${standard}`,
            '-ffast-math',
            '-isysroot',
            options.sdk,
            '-DTYLOINFER_METAL_AOT',
            '-isystem',
            sources,
            `-mmacosx-version-min=${minimum}`,
            '-c',
            source,
            '-o',
            air,
          ]);
          await run([options.metallib, air, '-o', compiled]);
          const library = await readFile(compiled);
          await writeFile(join(output, file), library);
          libraries[index] = {
            name: name.slice(0, -'.metal'.length),
            source_sha256: createHash('sha256').update(sourceBytes).digest('hex'),
            math_mode: MATH_MODE,
            language,
            file,
            sha256: createHash('sha256').update(library).digest('hex'),
          };
        } finally {
          await rm(temporary, { recursive: true, force: true });
        }
      }
    }),
  );
  const expected = new Set(libraries.map((entry) => entry.file));
  for (const name of await readdir(output)) {
    if (name.endsWith('.metallib') && !expected.has(name)) {
      await rm(join(output, name), { force: true });
    }
  }
  await writeFile(join(output, 'manifest.json'), JSON.stringify({ libraries }, null, 2) + '\n');
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv.slice(2)).catch((error) => {
    console.error(error.message);
    process.exitCode = 2;
  });
}
