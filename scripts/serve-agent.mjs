import { DEFAULT_AGENT_PORT, LOOPBACK_HOST } from '../app/shared/contracts/rules/network.ts';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { homedir } from 'node:os';
import { join } from 'node:path';

const appRequire = createRequire(import.meta.url);
const { INSTALL_ANCHOR, runProfile } = appRequire('@deepseek-ai/dsh/profile-boot');
const { getDshRuntimeVersion, initProfile, loadLayeredEnv, readProfilePlugins, resolveProfileDir } =
  appRequire('@deepseek-ai/dsh-app-boot');

process.env.DSH_HOME ||= join(homedir(), '.tyloinfer', 'dsh');
process.env.TYLOINFER_DSH_VERSION = getDshRuntimeVersion();
process.env.DSH_TELEMETRY_DISABLED = '1';
process.env.OTEL_SDK_DISABLED = 'true';
const profile = 'tyloinfer';
const profileDir = resolveProfileDir(profile);
initProfile(profileDir, ['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-web-app']);

const plugin = join(import.meta.dirname, '../app/plugins/dist/dsh');
const { manifest, dependencies } = readProfilePlugins({
  binName: 'dsh',
  profileDir,
  installAnchor: INSTALL_ANCHOR,
});
const installed = dependencies.find((p) => p.name === '@tyloinfer/dsh-plugin');
// Only migrate a file copy from this checkout. Other installations belong to the profile owner.
if (
  !installed?.bundle ||
  !installed.enabled ||
  manifest.dependencies[installed.name] === `file:${plugin}`
) {
  const cli = appRequire.resolve('@deepseek-ai/dsh/lib/bin.js');
  execFileSync(process.execPath, [cli, 'plugin', '--profile', profile, 'add', `link:${plugin}`], {
    stdio: 'inherit',
  });
}

const { ctx, shutdown } = await runProfile({
  environment: loadLayeredEnv('dsh'),
  profile,
  patchFiles: [],
  args: ['--host', LOOPBACK_HOST, '--port', String(DEFAULT_AGENT_PORT)],
});
// Cordis inlines FiberState.ACTIVE as 2.
if (
  ![...ctx.get('loader').entries()].some(
    (entry) => entry.options.id === 'tyloinfer-host' && entry.fiber?.state === 2,
  )
) {
  console.error(
    'TyloInfer plugin failed to start. Check the logs and close any other backend using the same data directory.',
  );
  await shutdown.shutdown(1);
}
