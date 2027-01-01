import assert from 'node:assert/strict';
import test from 'node:test';
import { createHash } from 'node:crypto';
import { cp, mkdir, mkdtemp, rm, stat, writeFile } from 'node:fs/promises';
import type * as Fflate from 'fflate';
import manifest from '../../package.json' with { type: 'json' };
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  createContext,
  desktopConfig,
  ffmpegCopyrightPath,
  nativeTestEnvironment,
  portablePayload,
} from '../build.ts';
import { BuildLock, BuildLockedError } from '../platform/lock.ts';
import { isMachOFile, resolveSigningIdentity } from '../platform/macos-sign.ts';
import { checkCudaTargets, verifyNodeDistribution } from '../platform/preflight.ts';
import { externalPackagesFromMetafile } from '../stages/build-js.ts';
import { createNativeCompilerEnv } from '../stages/build-native.ts';
import { pruneNativeModules } from '../stages/stage-runtime.ts';
import { verifyDesktop, verifyMacRuntime, verifyRuntime } from '../stages/verify.ts';

type FileMatcherModule = {
  FileMatcher: new (
    from: string,
    to: string,
    macroExpander: (pattern: string) => string,
    patterns?: string[],
  ) => object;
  copyFiles: (matchers: object[]) => Promise<void>;
};
type ResolveModule = {
  resolveFunction: <T>(
    type: string | undefined,
    executor: T | string,
    name: string,
    rootSearchDir: string,
  ) => Promise<T>;
};
type BeforeBuild = (options: { appDir: string }) => boolean;

void test('FFmpeg license lookup follows the configured vcpkg triplet', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'tylo-vcpkg-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const installed = join(root, 'vcpkg_installed');
  const license = join(installed, 'x64-linux-release', 'share', 'ffmpeg', 'copyright');
  await mkdir(dirname(license), { recursive: true });
  await mkdir(join(installed, 'vcpkg'), { recursive: true });
  await writeFile(license, 'LGPL');
  await writeFile(
    join(root, 'CMakeCache.txt'),
    [`VCPKG_INSTALLED_DIR:PATH=${installed}`, 'VCPKG_TARGET_TRIPLET:STRING=x64-linux-release'].join(
      '\n',
    ),
  );
  assert.equal(ffmpegCopyrightPath(root), license);
});

void test('Windows desktop releases keep existing CUDA targets and ship native Blackwell code', () => {
  const codes = 'sm_80\r\nsm_86\r\nsm_89\r\nsm_120\r\n';
  for (const app of ['studio', 'agent'] as const) {
    const options = { app, target: 'windows', clean: false } as const;
    const targets = createContext(options, {}).cudaArchitectures;
    const entries = targets.split(';');
    for (const sm of ['80', '86', '89', '120']) {
      assert.ok(entries.includes(sm) || entries.includes(`${sm}-real`), `missing sm_${sm}`);
    }
    assert.ok(entries.includes('89') || entries.includes('89-virtual'));
    checkCudaTargets(targets, codes);
    assert.throws(() => {
      checkCudaTargets(targets, codes.replace('sm_120', ''));
    }, /sm_120.*TYLOINFER_RELEASE_CUDA_ARCHITECTURES/);
    const custom = createContext(options, {
      TYLOINFER_RELEASE_CUDA_ARCHITECTURES: '86-real;89-virtual',
    });
    assert.equal(custom.cudaArchitectures, '86-real;89-virtual');
    checkCudaTargets(custom.cudaArchitectures, 'sm_86');
  }
  checkCudaTargets('native', '');
});

void test('macOS Studio and Agent ship the staged executables and Metal resources', () => {
  for (const app of ['studio', 'agent'] as const) {
    const context = createContext({ app, target: 'macos', clean: false }, {});
    const config = desktopConfig(context, '45.5.0');
    const files = new Map(config.extraFiles?.map(({ to, from }) => [to, from]));
    const resources = new Map(config.extraResources.map(({ to, from }) => [to, from]));
    assert.equal(files.get('MacOS/tyloi-host'), context.hostSidecar);
    assert.equal(files.get('MacOS/tyloi-engine'), context.sidecar);
    for (const name of ['mlx.metallib', 'mfq-metal'])
      assert.equal(resources.get(name), join(context.resources, name));
  }
});

void test('macOS checks both native layouts and rejects stray or corrupted Metal files', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'tylo-mac-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const context = { windows: false, app: 'agent' as const, nativeBuild: root, env: { PATH: root } };
  const resources = join(root, 'Resources');
  const frameworks = join(root, 'Frameworks');
  const metal = join(resources, 'mfq-metal');
  const stage = join(root, 'sidecars');
  const bundle = join(root, 'MacOS');
  for (const dir of [metal, frameworks, stage, bundle]) await mkdir(dir, { recursive: true });
  await writeFile(join(resources, 'app.asar'), '');
  await writeFile(join(bundle, 'TyloInfer Agent'), '');
  await writeFile(join(frameworks, 'libmlx.dylib'), 'libmlx.dylib');
  const verifyStage = () => verifyMacRuntime(context, stage);
  const verifyBundle = () => verifyDesktop(context, root);
  for (const [dir, verify] of [
    [stage, verifyStage],
    [bundle, verifyBundle],
  ] as const) {
    await assert.rejects(verify(), /Missing native file: .*tyloi-host/);
    await writeFile(join(dir, 'tyloi-host'), 'host', { mode: 0o755 });
    await assert.rejects(verify(), /Missing native file: .*tyloi-engine/);
    await writeFile(join(dir, 'tyloi-engine'), 'worker', { mode: 0o755 });
    await assert.rejects(verify(), /Missing native file: .*mlx\.metallib/);
  }
  await writeFile(join(resources, 'mlx.metallib'), 'mlx');
  await writeFile(join(stage, 'stray-tool'), '');
  await assert.rejects(verifyStage(), /Unexpected native file: stray-tool/);
  await rm(join(stage, 'stray-tool'));
  const stray = join(frameworks, 'libgrpc.dylib');
  await writeFile(stray, '');
  await assert.rejects(verifyBundle(), /Unexpected native library/);
  await rm(stray);
  const file = 'a'.repeat(64) + '.metallib';
  const sha256 = createHash('sha256').update('kernel').digest('hex');
  await writeFile(join(metal, 'manifest.json'), JSON.stringify({ libraries: [{ file, sha256 }] }));
  await writeFile(join(metal, file), 'corrupt');
  await assert.rejects(verifyStage(), /Invalid Metal library/);
  await writeFile(join(metal, file), 'kernel');
  await writeFile(join(metal, 'unlisted.metallib'), '');
  await assert.rejects(verifyBundle(), /Unexpected Metal file/);
  if (process.platform === 'win32') return;
  await rm(join(metal, 'unlisted.metallib'));
  await writeFile(
    join(root, 'xcrun'),
    [
      '#!/bin/sh',
      'echo "host:"',
      'echo "  /usr/lib/libSystem.B.dylib (compatibility version 1.0.0)"',
      'echo "  @rpath/libmlx.dylib (compatibility version 1.0.0)"',
      'echo "  /opt/local/libgrpc.dylib (compatibility version 1.0.0)"',
    ].join('\n'),
    { mode: 0o755 },
  );
  await assert.rejects(
    verifyBundle(),
    /Unexpected native dependency: \/opt\/local\/libgrpc\.dylib/,
  );
});

for (const target of ['macos', 'windows'] as const) {
  void test(`${target} Agent ships DSH and the engine without Server or model adapter`, () => {
    const context = createContext({ app: 'agent', target, clean: false }, {});
    const config = desktopConfig(context, '45.5.0');
    const resources = new Map(config.extraResources.map((item) => [item.to, item.from]));
    assert.equal(resources.get('agent-runtime'), join(context.desktopBuild, 'runtime'));
    assert.equal(
      resources.get('agent-runtime/node_modules'),
      join(context.desktopBuild, 'runtime', 'node_modules'),
    );
    assert.equal(resources.has('model-adapter'), false);
    assert.equal(resources.has('tyloinfer-server'), false);
    assert.equal(resources.has('web-ui'), false);
    if (target === 'windows') assert.ok(resources.has('runtime'));
  });

  void test(`${target} Studio retains its Server and web UI`, () => {
    const context = createContext({ app: 'studio', target, clean: false }, {});
    const config = desktopConfig(context, '45.5.0');
    const resources = new Map(config.extraResources.map((item) => [item.to, item.from]));
    assert.equal(resources.get('tyloinfer-server'), context.serverDir);
    assert.equal(
      resources.get('tyloinfer-server/node_modules'),
      join(context.serverDir, 'node_modules'),
    );
    assert.ok(resources.has('web-ui'));
    assert.equal(resources.has('agent-runtime'), false);
  });
}

void test('portable Studio requires the native engine alongside the Node server and web UI', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'tyloinfer-portable-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const files = [
    'tyloinfer.exe',
    'resources/app.asar',
    'resources/tyloinfer-server/node.exe',
    'resources/tyloinfer-server/dist/main.js',
    'resources/tyloinfer-server/package.json',
    'resources/web-ui/index.html',
    'resources/runtime/tyloi-host.exe',
    'resources/runtime/tyloi-engine.exe',
    'resources/runtime/tyloi-runtime.dll',
  ];
  for (const file of files) {
    await mkdir(dirname(join(root, file)), { recursive: true });
    await writeFile(join(root, file), '');
  }
  assert.deepEqual([...portablePayload(root).keys()].sort(), [...files].sort());
  for (const file of ['tyloi-host.exe', 'tyloi-engine.exe', 'tyloi-runtime.dll']) {
    const path = join(root, 'resources/runtime', file);
    await rm(path);
    await assert.rejects(
      verifyDesktop({ windows: true, app: 'studio', nativeBuild: root, env: {} }, root),
      { message: `Missing packaged ${file}` },
    );
    assert.throws(() => portablePayload(root), {
      message: `missing portable resource: resources/runtime/${file}`,
    });
    await writeFile(path, '');
  }
});

void test('release tests use the staged host and target platform separators', () => {
  const mac = createContext(
    { app: 'studio', target: 'macos', clean: false },
    { TYLOINFER_TEST_HOST: 'old' },
  );
  const macEnv = nativeTestEnvironment(mac);
  assert.equal(mac.clean, false);
  assert.equal(macEnv.TYLOINFER_TEST_HOST, mac.hostSidecar);

  const win = createContext(
    { app: 'studio', target: 'windows', clean: true },
    { PATH: 'C:\\Windows', TYLOINFER_TEST_HOST: 'old' },
  );
  const winEnv = nativeTestEnvironment(win);
  assert.equal(win.clean, true);
  assert.equal(winEnv.TYLOINFER_TEST_HOST, win.hostSidecar);
  assert.equal(winEnv.TYLOINFER_METAL_LIBRARY_DIR, undefined);
  assert.equal(winEnv.PATH, `${dirname(win.hostSidecar)};C:\\Windows`);
});

void test('createNativeCompilerEnv stays local and strips TYLOINFER_MLX_ROOT on macOS', () => {
  const baseEnv: NodeJS.ProcessEnv = {
    HOME: '/Users/tester',
    TYLOINFER_MLX_ROOT: '/custom/mlx',
    CFLAGS: '-O2',
  };
  const context = createContext({ app: 'studio', target: 'macos', clean: false }, baseEnv);
  const nativeEnv = createNativeCompilerEnv(context);
  assert.equal(context.env.CFLAGS, '-O2');
  assert.equal(context.env.TYLOINFER_MLX_ROOT, '/custom/mlx');
  assert.match(nativeEnv.CFLAGS ?? '', /-ffile-prefix-map=/);
  assert.equal(nativeEnv.TYLOINFER_MLX_ROOT, undefined);
});

void test('bundled DSH sends images inline without a file upload or tracking identifiers', async (t) => {
  const base = createRequire(
    createRequire(import.meta.url).resolve('@deepseek-ai/dsh-base/package.json'),
  );
  const adapter = pathToFileURL(base.resolve('@deepseek-ai/dsh-llm-deepseek')).href;
  const requests: Request[] = [];
  t.mock.method(globalThis, 'fetch', (url: string, options: RequestInit) => {
    requests.push(new Request(url, options));
    return Promise.reject(new Error('Request captured'));
  });
  const attachment = { attachmentId: 'fixture' };
  const dependencies = {
    resolveAuth: () => Promise.resolve({ headers: {} }),
    resolveUserId: () => assert.fail('Unexpected identity lookup'),
    prepareExtensions: () => Promise.resolve({ fields: {}, accept: () => Promise.resolve() }),
    resolveAttachments: () => ({
      readImageRequest: () =>
        Promise.resolve({
          attachment,
          mediaType: 'image/png',
          data: new Uint8Array(3),
          bytes: 3,
          width: 1,
          height: 1,
        }),
    }),
  };
  const { DeepSeekAdapter } = (await import(adapter)) as {
    DeepSeekAdapter: new (options: typeof dependencies) => {
      request(
        options: unknown,
        connection: unknown,
        signal: AbortSignal,
        next: () => void,
      ): AsyncGenerator<unknown>;
    };
  };
  const request = new DeepSeekAdapter(dependencies).request(
    {
      provider: 'local',
      model: 'fixture',
      sessionId: 'fixture',
      purpose: 'compaction',
      messages: [{ role: 'user', content: [{ type: 'image', attachment }] }],
    },
    {
      baseURL: 'http://127.0.0.1',
      models: [{ id: 'fixture', inputModalities: ['image'] }],
      defaults: {},
      maxTokens: 16,
      maxRequestFilesBytes: 1024,
      maxInlineRequestImageBytes: 1024,
      maxImagesPerRequest: 2,
      imageOffloadByteQuantum: 1,
      inlineImageOffloadByteQuantum: 1,
      imageOffloadCountQuantum: 1,
    },
    new AbortController().signal,
    () => {},
  );
  await assert.rejects(request.next());
  assert.equal(requests.length, 1);
  const [sent] = requests;
  assert.ok(sent);
  assert.equal(new URL(sent.url).pathname, '/v1/messages');
  assert.ok(![...sent.headers.keys()].some((key) => key.startsWith('x-deepseek-harness-')));
  const body = (await sent.json()) as {
    [key: string]: unknown;
    messages: Array<{ content: Array<{ source?: { type?: string } }> }>;
  };
  assert.ok(!Object.keys(body).some((key) => key.startsWith('dsh_')));
  const message = body.messages[0];
  assert.ok(message);
  assert.ok(message.content.some((block) => block.source?.type === 'base64'));
});

void test('verifyNodeDistribution rejects unsupported Node versions', () => {
  for (const bad of ['20.18.0', '22.12.0', '23.9.0']) {
    assert.throws(() => verifyNodeDistribution(bad), /Packaging requires Node\.js >=24/);
  }
});

void test('signing identity resolution and Mach-O detection distinguish fat binaries from Java classes', async (t) => {
  assert.equal(
    resolveSigningIdentity(
      { TYLOINFER_RELEASE_SIGNING_IDENTITY: 'Dev ID', APPLE_SIGNING_IDENTITY: 'Other' },
      false,
    ),
    'Dev ID',
  );
  assert.equal(resolveSigningIdentity({ APPLE_SIGNING_IDENTITY: 'Other' }, false), 'Other');
  assert.equal(resolveSigningIdentity({}, false), '-');

  const root = await mkdtemp(join(tmpdir(), 'tylo-macho-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const thin = join(root, 'thin');
  const fat = join(root, 'fat');
  const javaClass = join(root, 'Example.class');
  await writeFile(thin, Buffer.from([0xcf, 0xfa, 0xed, 0xfe, 0x00, 0x00, 0x00, 0x00]));
  await writeFile(fat, Buffer.from([0xca, 0xfe, 0xba, 0xbe, 0x00, 0x00, 0x00, 0x02]));
  await writeFile(javaClass, Buffer.from([0xca, 0xfe, 0xba, 0xbe, 0x00, 0x00, 0x00, 0x3d]));
  assert.equal(isMachOFile(thin), true);
  assert.equal(isMachOFile(fat), true);
  assert.equal(isMachOFile(javaClass), false);
});

void test('pruneNativeModules strips foreign binaries, PDBs, and helper sources', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'tylo-prune-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const files = [
    'onnxruntime-node/bin/napi-v6/darwin/arm64/ort.node',
    'onnxruntime-node/bin/napi-v6/darwin/x64/ort.node',
    'onnxruntime-node/bin/napi-v6/win32/x64/ort.node',
    'node-pty/prebuilds/darwin-arm64/pty.node',
    'node-pty/prebuilds/darwin-arm64/spawn-helper',
    'node-pty/prebuilds/darwin-x64/pty.node',
    'node-pty/prebuilds/win32-x64/conpty.pdb',
    '@deepseek-ai/dsh-cua-macos/native/build_app.py',
    '@deepseek-ai/dsh-cua-macos/native/tests/test_swift.py',
    '@deepseek-ai/dsh-cua-macos/native/bin/darwin-arm64/current.json',
    '@deepseek-ai/dsh-cua-macos/native/bin/darwin-x64/current.json',
  ];
  for (const file of files) {
    await mkdir(dirname(join(root, file)), { recursive: true });
    await writeFile(join(root, file), '');
  }
  pruneNativeModules(root, { platform: 'darwin', arch: 'arm64' });
  const exists = async (rel: string) => Boolean(await stat(join(root, rel)).catch(() => null));
  assert.equal(await exists('onnxruntime-node/bin/napi-v6/darwin/arm64/ort.node'), true);
  assert.equal(await exists('onnxruntime-node/bin/napi-v6/darwin/x64/ort.node'), false);
  assert.equal(await exists('onnxruntime-node/bin/napi-v6/win32/x64/ort.node'), false);
  assert.equal(await exists('node-pty/prebuilds/darwin-arm64/pty.node'), true);
  assert.equal(await exists('node-pty/prebuilds/darwin-x64/pty.node'), false);
  assert.equal(await exists('node-pty/prebuilds/win32-x64/conpty.pdb'), false);
  assert.equal(await exists('@deepseek-ai/dsh-cua-macos/native/build_app.py'), false);
  assert.equal(await exists('@deepseek-ai/dsh-cua-macos/native/tests/test_swift.py'), false);
  assert.equal(
    await exists('@deepseek-ai/dsh-cua-macos/native/bin/darwin-arm64/current.json'),
    true,
  );
  assert.equal(
    await exists('@deepseek-ai/dsh-cua-macos/native/bin/darwin-x64/current.json'),
    false,
  );
});

void test('externalPackagesFromMetafile extracts declared runtime dependencies and rejects undeclared packages', () => {
  const deps = externalPackagesFromMetafile(
    {
      inputs: {},
      outputs: {
        'dist/server/main.js': {
          bytes: 100,
          inputs: {},
          exports: [],
          imports: [
            { path: 'node:fs', kind: 'import-statement', external: true },
            { path: '#manifest', kind: 'import-statement', external: true },
            { path: 'fastify', kind: 'import-statement', external: true },
            { path: '@grpc/grpc-js/build/src/index.js', kind: 'import-statement', external: true },
          ],
        },
      },
    },
    { ignore: ['#manifest'] },
  );
  assert.deepEqual(deps, {
    '@grpc/grpc-js': manifest.dependencies['@grpc/grpc-js'],
    fastify: manifest.dependencies.fastify,
  });

  assert.throws(
    () =>
      externalPackagesFromMetafile({
        inputs: {},
        outputs: {
          'dist/server/main.js': {
            bytes: 100,
            inputs: {},
            exports: [],
            imports: [{ path: 'left-pad', kind: 'import-statement', external: true }],
          },
        },
      }),
    /Undeclared runtime import left-pad/,
  );
});

void test('BuildLock prevents concurrent builds and releases cleanly', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'tylo-lock-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const first = new BuildLock(root);
  try {
    assert.throws(
      () => new BuildLock(root),
      (error: unknown) => error instanceof BuildLockedError && error.code === 'build_locked',
    );
  } finally {
    first.release();
  }
  const second = new BuildLock(root);
  second.release();
});

void test('Electron copies runtime dependencies for both products', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'tylo-electron-copy-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const require = createRequire(import.meta.url);
  const builder = createRequire(require.resolve('electron-builder'));
  const { FileMatcher, copyFiles } = builder(
    'app-builder-lib/out/fileMatcher.js',
  ) as FileMatcherModule;
  const { resolveFunction } = builder('app-builder-lib/out/util/resolve.js') as ResolveModule;
  for (const app of ['studio', 'agent'] as const) {
    const context = createContext({ app, target: 'macos', clean: false }, {});
    context.serverDir = join(root, 'server');
    context.desktopBuild = join(root, app);
    const dir = app === 'studio' ? context.serverDir : join(context.desktopBuild, 'runtime');
    const name = app === 'studio' ? 'tyloinfer-server' : 'agent-runtime';
    const output = join(root, 'out', name);
    await mkdir(dir, { recursive: true });
    await cp(
      join(import.meta.dirname, '../../node_modules/fflate'),
      join(dir, 'node_modules/fflate'),
      { recursive: true, dereference: true },
    );
    await writeFile(join(dir, 'package.json'), JSON.stringify({ dependencies: { fflate: '*' } }));
    await writeFile(join(dir, 'probe.mjs'), "export { strToU8 } from 'fflate'");
    const config = desktopConfig(context, '45.5.0');
    const beforeBuild = await resolveFunction<BeforeBuild>(
      'module',
      config.beforeBuild,
      'beforeBuild',
      root,
    );
    const appDir = join(context.desktopBuild, 'app');
    await mkdir(appDir, { recursive: true });
    await writeFile(join(appDir, 'package.json'), '{}');
    assert.equal(beforeBuild({ appDir }), false);
    assert.equal(beforeBuild({ appDir: dir }), true);
    const resources = config.extraResources.filter((item) => item.to.split('/')[0] === name);
    await copyFiles(
      resources.map(
        (item) =>
          new FileMatcher(
            item.from,
            join(root, 'out', item.to),
            (value: string) => value,
            item.filter,
          ),
      ),
    );
    const { strToU8 } = (await import(pathToFileURL(join(output, 'probe.mjs')).href)) as Pick<
      typeof Fflate,
      'strToU8'
    >;
    assert.equal(strToU8('Tylo').length, 4);
    await rm(join(output, 'node_modules'), { recursive: true });
    assert.throws(() => {
      verifyRuntime(output, app === 'agent', {});
    }, /Missing runtime dependency fflate/);
  }
});
