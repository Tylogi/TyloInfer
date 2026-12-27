import {
  copyFileSync,
  cpSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  rmdirSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { collectLocalModuleGraph } from '../staging/dependencies.ts';
import { verifyRuntime } from '../staging/runtime.ts';
import {
  APP_DIR,
  DESKTOP_DIR,
  isDeveloperSigning,
  isFile,
  PACKAGING_DIR,
  PROJECT_DIR,
  resolveBuildVersion,
  run,
  SERVER_NAME,
  verifyMacAppBundle,
  type ReleaseContext,
} from './host.ts';
import { macLibraries, selfTestMetal } from './native.ts';

export interface ResourceMapping {
  from: string;
  to: string;
  filter?: string[];
}

export interface DesktopBuilderConfig {
  appId: string;
  productName: string;
  electronVersion: string;
  beforeBuild: string;
  directories: { output: string; buildResources: string };
  extraResources: ResourceMapping[];
  extraFiles?: ResourceMapping[];
  win?: { icon: string; executableName: string };
  nsis?: {
    artifactName: string;
    differentialPackage: boolean;
    installerIcon: string;
    uninstallerIcon: string;
    installerLanguages: string[];
  };
  mac?: {
    icon: string;
    identity: string;
    hardenedRuntime: boolean;
    notarize: boolean;
    minimumSystemVersion: string;
    signIgnore: string[];
  };
  dmg?: { artifactName: string };
}

function readJson<T>(path: string): T {
  return JSON.parse(readFileSync(path, 'utf8')) as T;
}

function removeMountDirectory(path: string): void {
  try {
    rmdirSync(path);
  } catch (error) {
    if (!['ENOENT', 'ENOTEMPTY', 'EBUSY'].includes((error as NodeJS.ErrnoException).code ?? '')) {
      throw error;
    }
  }
}

// The desktop shell bundles local imports. Server and Agent dependencies ship in extraResources.
export function beforeBuild({ appDir }: { appDir: string }): boolean {
  const manifest = readJson<{ dependencies?: object; optionalDependencies?: object }>(
    join(appDir, 'package.json'),
  );
  return Object.keys({ ...manifest.dependencies, ...manifest.optionalDependencies }).length > 0;
}

export function desktopConfig(
  context: ReleaseContext,
  electronVersion: string,
): DesktopBuilderConfig {
  const agent = context.app === 'agent';
  const assets = join(PACKAGING_DIR, context.windows ? 'windows' : 'macos');
  const icon = join(assets, context.windows ? 'icon.ico' : 'icon.icns');
  const resource = (from: string, to: string): ResourceMapping => ({ from, to });
  const runtime = agent
    ? resource(join(context.desktopBuild, 'runtime'), 'agent-runtime')
    : resource(context.serverDir, SERVER_NAME);
  const product = agent ? 'TyloInfer Agent' : 'TyloInfer';

  const config: DesktopBuilderConfig = {
    appId: agent ? 'com.tylogi.tyloinfer.agent' : 'com.tylogi.tyloinfer',
    productName: product,
    electronVersion,
    beforeBuild: import.meta.filename,
    directories: { output: join(context.desktopBuild, 'out'), buildResources: assets },
    extraResources: [
      runtime,
      // Electron Builder skips node_modules at the root of each resource.
      resource(join(runtime.from, 'node_modules'), `${runtime.to}/node_modules`),
      resource(join(context.resources, 'licenses'), 'licenses'),
      ...(agent ? [] : [resource(join(APP_DIR, 'web', 'dist'), 'web-ui')]),
    ],
  };

  if (context.windows) {
    config.win = { icon, executableName: agent ? 'tyloinfer-agent' : 'tyloinfer' };
    config.nsis = {
      artifactName: product + '_${version}_x64-setup.exe',
      differentialPackage: false,
      installerIcon: icon,
      uninstallerIcon: icon,
      installerLanguages: ['en_US', 'zh_CN'],
    };
    config.extraResources.push(resource(context.windowsRuntime, 'runtime'));
  } else {
    const signed = isDeveloperSigning(context.signingIdentity);
    config.mac = {
      icon,
      identity: context.signingIdentity.replace(/^Developer ID Application: /, ''),
      hardenedRuntime: signed,
      notarize: signed,
      minimumSystemVersion: context.deploymentTarget,
      // Staging has already signed the standalone Node runtimes with matching identity/entitlements.
      signIgnore: [`/Resources/${runtime.to}/`],
    };
    config.dmg = { artifactName: product + '_${version}_arm64.dmg' };
    config.extraResources.push(
      ...['mlx.metallib', 'mfq-metal'].map((name) => resource(join(context.resources, name), name)),
    );
    config.extraFiles = [
      resource(context.sidecar, `MacOS/${basename(context.sidecar)}`),
      resource(context.hostSidecar, `MacOS/${basename(context.hostSidecar)}`),
      ...macLibraries(context).map((name) =>
        resource(join(context.frameworks, name), `Frameworks/${name}`),
      ),
    ];
  }
  return config;
}

export function buildDesktop(context: ReleaseContext): { artifact: string; version: string } {
  const { windows, app, desktopBuild } = context;
  const agent = app === 'agent';
  const manifest = readJson<{
    version: string;
    packageManager: string;
    devDependencies: { electron: string };
  }>(join(PROJECT_DIR, 'package.json'));
  const { version } = manifest;
  const versionId = agent ? null : resolveBuildVersion(version, PROJECT_DIR);
  const config = desktopConfig(context, manifest.devDependencies.electron);
  const env: NodeJS.ProcessEnv = { ...context.env, CI: 'true' };

  const stage = join(desktopBuild, 'app');
  rmSync(stage, { recursive: true, force: true });
  mkdirSync(stage, { recursive: true });

  const entries = agent
    ? ['desktop/agent/main.mjs']
    : ['desktop/studio/main.mjs', 'desktop/studio/studio-preload.cjs'];
  const distDir = join(PROJECT_DIR, 'dist');
  const modules = collectLocalModuleGraph(entries, { allowedExternal: ['electron'], distDir });
  for (const rel of modules) {
    if (
      !rel.startsWith('desktop/') &&
      !rel.startsWith('contracts/') &&
      rel !== 'inference/data-dir.js'
    )
      throw new Error(`Unexpected desktop dependency: ${rel}`);
    const destination = join(stage, rel);
    mkdirSync(dirname(destination), { recursive: true });
    copyFileSync(join(distDir, rel), destination);
  }
  if (agent) {
    cpSync(join(DESKTOP_DIR, 'agent', 'ui'), join(stage, 'desktop/agent/ui'), {
      recursive: true,
      dereference: true,
    });
  }

  const packaged: Record<string, unknown> = {
    name: agent ? 'tyloinfer-agent' : 'tyloinfer',
    description: agent ? 'TyloInfer Agent' : 'TyloInfer Studio',
    version,
    author: 'Tylogi AI Lab contributors',
    packageManager: manifest.packageManager,
    type: 'module',
    main: `desktop/${app}/main.mjs`,
  };
  if (!agent) {
    packaged.serverVersion = version;
    packaged.studioVersion = versionId;
  }
  writeFileSync(join(stage, 'package.json'), JSON.stringify(packaged));

  const configFile = join(desktopBuild, 'electron-builder.json');
  writeFileSync(configFile, JSON.stringify(config));
  const target = windows ? ['--win', 'nsis', '--x64'] : ['--mac', 'dmg', '--arm64'];
  const pattern = (windows ? config.nsis! : config.dmg!).artifactName;
  const artifact = join(config.directories.output, pattern.replace('${version}', version));

  rmSync(config.directories.output, { recursive: true, force: true });
  const builder = join(PROJECT_DIR, 'node_modules', 'electron-builder');
  const entry = readJson<{ bin: Record<string, string> }>(join(builder, 'package.json')).bin[
    'electron-builder'
  ]!;
  run(
    [
      process.execPath,
      join(builder, entry),
      '--projectDir',
      stage,
      '--config',
      configFile,
      ...target,
      '--publish',
      'never',
    ],
    { cwd: PROJECT_DIR, env },
  );
  if (!isFile(artifact)) throw new Error(`Electron did not create ${artifact}`);
  return { artifact, version };
}

export function verifyDesktop(
  { windows, app, env }: Pick<ReleaseContext, 'windows' | 'app' | 'env'>,
  root: string,
): void {
  const agent = app === 'agent';
  const resources = join(root, windows ? 'resources' : 'Resources');
  const native = windows ? join(resources, 'runtime') : join(root, 'MacOS');
  const host = join(native, windows ? 'tyloi-host.exe' : 'tyloi-host');
  if (!isFile(join(resources, 'app.asar'))) throw new Error('Missing Electron app');
  if (!agent && !isFile(join(resources, 'web-ui/index.html')))
    throw new Error('Missing Studio Web UI');
  if (!isFile(join(native, windows ? 'tyloi-engine.exe' : 'tyloi-engine')))
    throw new Error('Missing native worker');
  if (windows) {
    if (!isFile(join(native, 'tyloi-runtime.dll')))
      throw new Error('Missing packaged tyloi-runtime.dll');
    run([host, '--help'], { env, capture: true });
  } else selfTestMetal(host, join(resources, 'mlx.metallib'), env);
  verifyRuntime(join(resources, agent ? 'agent-runtime' : SERVER_NAME), agent, env);
}

export function collectInstaller(context: ReleaseContext, artifact: string): string {
  const { env, windows } = context;
  if (windows) {
    verifyDesktop(context, join(context.desktopBuild, 'out', 'win-unpacked'));
  } else {
    run(['hdiutil', 'verify', artifact], { env });
    const mount = mkdtempSync(join(tmpdir(), 'mfq-release-verify.'));
    try {
      run(['hdiutil', 'attach', '-readonly', '-nobrowse', '-mountpoint', mount, artifact], {
        env,
        capture: true,
      });
      try {
        const contents = join(
          mount,
          context.app === 'agent' ? 'TyloInfer Agent.app' : 'TyloInfer.app',
          'Contents',
        );
        verifyMacAppBundle(dirname(contents), env);
        verifyDesktop(context, contents);
      } finally {
        run(['hdiutil', 'detach', mount], { env, capture: true });
      }
    } finally {
      // A failed detach can leave a mounted image. Only remove an empty mount directory.
      removeMountDirectory(mount);
    }
  }
  const release = join(context.output, basename(artifact));
  copyFileSync(artifact, release);
  return release;
}
