// Package a separately built optimization library without Core binaries.
import { createHash } from 'node:crypto';
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { basename, dirname, extname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { zipSync } from 'fflate';

const REPOSITORY = resolve(dirname(fileURLToPath(import.meta.url)), '..');

export async function packageLibrary(libraryPath, metadataPath, outputPath, releaseUrl = null) {
  const manifest = JSON.parse(await readFile(metadataPath, 'utf8'));
  if (manifest.schema !== 1 || !/^[a-z0-9-]{1,64}$/.test(manifest.id ?? '')) {
    throw new Error('Unsupported plugin manifest');
  }
  if (
    manifest.library !== basename(libraryPath) ||
    !['.dll', '.so'].includes(extname(libraryPath))
  ) {
    throw new Error('Library does not match the manifest');
  }
  const architectures = manifest.cuda_architectures ?? [];
  if (!architectures.length || !architectures.every((a) => /^[0-9]+(?:-real|-virtual)?$/.test(a))) {
    throw new Error('Manifest must contain resolved CUDA architecture numbers');
  }
  const payload = await readFile(libraryPath);
  manifest.sha256 = createHash('sha256').update(payload).digest('hex');
  const base = `plugins/cuda/${manifest.id}/`;
  const notices = ['LICENSE', 'LICENSES/llama.cpp-MIT.txt', 'LICENSES/Strata-MIT.txt'];
  if (manifest.id === 'dflash2') notices.push('LICENSES/exllamav3-MIT.txt');
  const licenseData = {};
  for (const name of notices) licenseData[name] = await readFile(join(REPOSITORY, name));
  await mkdir(dirname(outputPath), { recursive: true });
  const archive = {
    [base + basename(libraryPath)]: payload,
    [base + 'plugin.json']: new TextEncoder().encode(JSON.stringify(manifest, null, 2) + '\n'),
  };
  for (const [name, data] of Object.entries(licenseData)) archive[base + name] = data;
  await writeFile(outputPath, zipSync(archive));
  console.log(`${basename(outputPath)}: ${payload.length.toLocaleString('en-US')} library bytes`);
  if (!releaseUrl) return;
  if (
    !/^https:\/\/github\.com\/Tylogi\/TyloInfer\/releases\/download\/[A-Za-z0-9_.-]+$/.test(
      releaseUrl,
    )
  ) {
    throw new Error('Use an official release download URL without a trailing slash');
  }
  for (const key of ['id', 'version', 'platform', 'architecture', 'cuda_runtime_major']) {
    if (manifest[key] === undefined) throw new Error('Invalid release asset identity');
  }
  const identity = ['id', 'version', 'platform', 'architecture', 'cuda_runtime_major']
    .map((key) => String(manifest[key]))
    .join('-');
  if (!/^[A-Za-z0-9_.-]+$/.test(identity)) throw new Error('Invalid release asset identity');
  const assets = join(dirname(outputPath), 'assets');
  await mkdir(assets, { recursive: true });
  const files = [];
  for (const [name, data] of Object.entries({ [basename(libraryPath)]: payload, ...licenseData })) {
    const asset = identity + '-' + name.replaceAll('/', '-');
    if (name === basename(libraryPath)) await copyFile(libraryPath, join(assets, asset));
    else await writeFile(join(assets, asset), data);
    files.push({
      name,
      size: data.length,
      sha256: createHash('sha256').update(data).digest('hex'),
      url: releaseUrl + '/' + asset,
    });
  }
  const index = join(assets, 'optimization-packages.json');
  let catalog;
  try {
    catalog = JSON.parse(await readFile(index, 'utf8'));
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    catalog = { schema: 1, packages: [] };
  }
  const identityFields = ['id', 'platform', 'architecture', 'cuda_runtime_major'];
  catalog.packages = catalog.packages.filter((item) =>
    identityFields.some((key) => item[key] !== manifest[key]),
  );
  catalog.packages.push({
    ...manifest,
    files,
    download_bytes: files.reduce((total, item) => total + item.size, 0),
  });
  await writeFile(index, JSON.stringify(catalog, null, 2) + '\n', 'utf8');
}

const HELP = `usage: package_optimization.mjs --library PATH --manifest PATH --output PATH [--release-url URL]

Package a separately built optimization library without Core binaries.`;

export async function main(argv) {
  let options;
  try {
    ({ values: options } = parseArgs({
      args: argv,
      strict: true,
      options: {
        library: { type: 'string' },
        manifest: { type: 'string' },
        output: { type: 'string' },
        'release-url': { type: 'string' },
        help: { type: 'boolean', short: 'h' },
      },
    }));
  } catch (error) {
    console.error(error.message);
    return 2;
  }
  if (options.help) {
    console.log(HELP);
    return 0;
  }
  for (const required of ['library', 'manifest', 'output']) {
    if (!options[required]) {
      console.error(`--${required} is required`);
      return 2;
    }
  }
  try {
    await packageLibrary(
      resolve(options.library),
      resolve(options.manifest),
      resolve(options.output),
      options['release-url'] ?? null,
    );
  } catch (error) {
    console.error(error.message);
    return 1;
  }
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv.slice(2))
    .then((code) => {
      process.exitCode = code;
    })
    .catch((error) => {
      console.error(error.message);
      process.exitCode = 2;
    });
}
