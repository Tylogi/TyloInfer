import { build } from 'vite';
import postcss from 'postcss';
import { copyFile, cp, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { globSync, readFileSync } from 'node:fs';
import { isBuiltin } from 'node:module';
import { join, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';
import app from '../package.json' with { type: 'json' };
import { privacyPatch } from './dsh-privacy.ts';

const root = fileURLToPath(new URL('.', import.meta.url));
const dsbot = process.argv.includes('--dsbot');
const output = new URL(dsbot ? './dist/dsbot/' : './dist/dsh/', import.meta.url);
const clientEntry = fileURLToPath(new URL('./client/client.tsx', import.meta.url));
const sharedSource = new URL('../shared/', import.meta.url);
const sharedRoot = fileURLToPath(sharedSource).replaceAll('\\', '/');
const productVersion = app.version;

const SERVER_EXCLUDE = [/(?:^|\/)tests(?:\/|$)/, /(?:^|\/)main\.js$/];
const isPackagedServerSource = (source: string) => {
  const normalized = source.replaceAll('\\', '/');
  return (
    !/[\\/]tests(?:[\\/]|$)/.test(source) &&
    !normalized.endsWith('/main.js') &&
    !normalized.endsWith('.d.ts')
  );
};
const isRuntimeJsOrAsset = (source: string) => !source.endsWith('.d.ts');

function scanPluginDependencies(patterns: readonly string[]): Record<string, string> {
  const distDir = fileURLToPath(new URL('../dist', import.meta.url));
  const dependencies: Record<string, string> = {};
  for (const pattern of patterns) {
    const files = globSync(pattern, { cwd: distDir })
      .map((file) => file.split(sep).join('/'))
      .filter((file) => !SERVER_EXCLUDE.some((rule) => rule.test(file)));
    if (!files.length) throw new Error(`No compiled files for ${pattern}`);
    for (const file of files) {
      const source = readFileSync(join(distDir, file), 'utf8');
      for (const { fileName } of ts.preProcessFile(source, true, true).importedFiles) {
        if (fileName.startsWith('.') || fileName.startsWith('#') || isBuiltin(fileName)) continue;
        const name = fileName
          .split('/')
          .slice(0, fileName.startsWith('@') ? 2 : 1)
          .join('/');
        if (!Object.hasOwn(app.dependencies, name)) {
          throw new Error(`Undeclared runtime import ${fileName} in ${file}`);
        }
        dependencies[name] = app.dependencies[name as keyof typeof app.dependencies];
      }
    }
  }
  return dependencies;
}

const manifest = {
  name: '@tyloinfer/dsh-plugin',
  version: productVersion,
  type: 'module',
  private: true,
  license: 'Apache-2.0',
  engines: { dsh: app.dependencies['@deepseek-ai/dsh'], node: app.engines.node },
  dependencies: scanPluginDependencies([
    'plugins/host/**/*.js',
    'shared/inference/**/*.js',
    'shared/views/**/*.js',
    'shared/net/**/*.js',
    'server/**/*.js',
  ]),
  imports: { '#manifest': './package.json' },
  exports: {
    '.': { types: './lib/host/index.d.ts', default: './lib/host/index.js' },
    './client': './lib/client.js',
    './locale/*.json': './host/locale/*.json',
    './package.json': './package.json',
  },
  dsh: {
    bundle: {
      patch: './cordis.patch.yml',
    },
    client: {
      platform: 'web',
      immediately: true,
      inject: [
        '@deepseek-ai/dsh-client-modules',
        '@deepseek-ai/dsh-client-connection',
        '@deepseek-ai/dsh-client-ui-sidebar',
        '@deepseek-ai/dsh-client-ui-settings',
        '@deepseek-ai/dsh-client-ui-settings-general',
        '@deepseek-ai/dsh-client-ui-conversation',
      ],
    },
  },
  peerDependencies: { react: app.dependencies.react, 'react-dom': app.dependencies['react-dom'] },
};

// The Client shows the Studio presentation inside the host shell, so the shared
// styles are scoped to one class in cascade order instead of leaking onto the host document.
const STYLE_PATHS = [
  'styles/tokens.css',
  'styles/base.css',
  'styles/components.css',
  'styles/lists.css',
  'styles/dialogs.css',
  'ui/primitives.css',
  'features/models/model-workbench.css',
  'styles/configuration-layout.css',
  'features/models/model-load-context.css',
  'features/models/model-load-progress.css',
  'features/models/model-delete.css',
  'features/runtime/runtime.css',
  'features/runtime/serving.css',
  'features/runtime/cache.css',
  'features/runtime/logs.css',
  'features/connections/connections.css',
  'features/connections/service-layout.css',
  'features/models/model-browser.css',
  'features/models/community-model-browser.css',
  'features/analysis/analysis.css',
  'styles/model-vendor.css',
  'styles/responsive.css',
  'styles/selects.css',
  'styles/numeric-values.css',
  'styles/typography.css',
] as const;

const discoveredStyles = globSync('**/*.css', { cwd: sharedRoot })
  .map((file) => file.split(sep).join('/'))
  .sort();
const listedStyles = new Set<string>(STYLE_PATHS);
const unlistedStyles = discoveredStyles.filter((file) => !listedStyles.has(file));
if (unlistedStyles.length > 0) {
  throw new Error(`Shared CSS files missing from STYLE_PATHS: ${unlistedStyles.join(', ')}`);
}

const scopedStyles: string[] = [];
for (const path of STYLE_PATHS) {
  const tree = postcss.parse(await readFile(new URL(path, sharedSource), 'utf8'));
  tree.walkAtRules('import', (rule) => {
    rule.remove();
  });
  tree.walkRules((rule) => {
    if (rule.parent?.type === 'atrule' && rule.parent.name.endsWith('keyframes')) return;
    rule.selectors = rule.selectors.map((selector) =>
      selector.includes(':root')
        ? selector
            .replaceAll(':root', '.tylo-studio-inference')
            .replaceAll('data-theme', 'data-studio-theme')
        : `.tylo-studio-inference ${selector}`,
    );
  });
  scopedStyles.push(tree.toString());
}

const hasReactValueImport = (code: string) =>
  /^\s*import\s+(?!type\b)(?:React\b|\*\s+as\s+React\b)/m.test(code);

const result = await build({
  configFile: false,
  root,
  logLevel: 'error',
  plugins: [
    {
      name: 'tyloinfer-plugin-client-bundle',
      enforce: 'pre',
      async resolveId(source, importer) {
        if (source === 'tyloinfer:studio-styles') return '\0tyloinfer:studio-styles';
        if (!importer?.replaceAll('\\', '/').startsWith(sharedRoot)) return;
        if (source.endsWith('.css')) return '\0tyloinfer:empty-style';
        if (
          /(?:SettingsProvider|stores\/jobStore|stores\/toastStore|RuntimeProvider|react-router)|\/api\/(?:client|resources\/)/.test(
            source,
          )
        ) {
          throw new Error(`Shared presentation imports an application service: ${source}`);
        }
        if (/^[@\w][^:]*$/.test(source) && !source.startsWith('@shared/')) {
          // Shared presentation uses this workspace's dependencies, not Studio's installation.
          return (
            (await this.resolve(source, clientEntry, { skipSelf: true })) ??
            this.error(`Missing plugin dependency: ${source}`)
          );
        }
      },
      load(id) {
        if (id === '\0tyloinfer:studio-styles')
          return `export default ${JSON.stringify(scopedStyles.join('\n'))};`;
        if (id === '\0tyloinfer:empty-style') return 'export default "";';
      },
      transform(code, id) {
        const path = id.replaceAll('\\', '/');
        if (path.startsWith(sharedRoot) && path.endsWith('.tsx') && !hasReactValueImport(code)) {
          return `import React from 'react';\n${code}`;
        }
      },
    },
  ],
  define: {
    __TYLOINFER_PRODUCT_VERSION__: JSON.stringify(productVersion),
    __TYLOINFER_PLUGIN_NAME__: JSON.stringify(manifest.name),
    __TYLOINFER_DSBOT__: JSON.stringify(dsbot),
  },
  esbuild: { jsx: 'transform' },
  resolve: { alias: { '@shared': fileURLToPath(new URL('../shared', import.meta.url)) } },
  build: {
    write: false,
    minify: false,
    lib: { entry: clientEntry, name: 'TyloInferClient', formats: ['iife'] },
    rollupOptions: { external: ['react'], output: { globals: { react: 'React' } } },
  },
});

const outputs = Array.isArray(result) ? result : [result];
const chunks = outputs
  .flatMap((item) => ('output' in item ? item.output : []))
  .filter((item) => item.type === 'chunk');
if (chunks.length !== 1) throw new Error('Expected one self-contained Client factory');

await rm(output, { recursive: true, force: true });
await mkdir(new URL('lib/', output), { recursive: true });
const portal = dsbot ? "const createDSBotPortal = require('react-dom').createPortal;\n" : '';
await writeFile(
  new URL(manifest.exports['./client'], output),
  `window.__ModuleLoader__.load({ id: ${JSON.stringify(manifest.name)}, factory(require) {\nconst React = require('react');\n${portal}${chunks[0]!.code}\nreturn TyloInferClient;\n} });\n`,
);

await cp(new URL('../dist/plugins/host/', import.meta.url), new URL('lib/host/', output), {
  recursive: true,
});
await cp(
  new URL('../dist/shared/inference/', import.meta.url),
  new URL('shared/inference/', output),
  { recursive: true, filter: isRuntimeJsOrAsset },
);
await cp(new URL('../dist/shared/net/', import.meta.url), new URL('shared/net/', output), {
  recursive: true,
  filter: isRuntimeJsOrAsset,
});
await cp(new URL('../dist/shared/views/', import.meta.url), new URL('shared/views/', output), {
  recursive: true,
  filter: isRuntimeJsOrAsset,
});
await cp(new URL('../dist/server/', import.meta.url), new URL('server/', output), {
  recursive: true,
  filter: isPackagedServerSource,
});
await cp(new URL('./host/locale/', import.meta.url), new URL('host/locale/', output), {
  recursive: true,
});
if (dsbot) {
  await copyFile(new URL('dsbot.patch.yml', import.meta.url), new URL('cordis.patch.yml', output));
} else {
  const patch = await readFile(new URL('cordis.patch.yml', import.meta.url), 'utf8');
  await writeFile(new URL('cordis.patch.yml', output), patch.trimEnd() + '\n' + privacyPatch);
  await writeFile(new URL('privacy.patch.yml', output), privacyPatch);
}
await writeFile(new URL('package.json', output), JSON.stringify(manifest, null, 2) + '\n');
console.log('CLIENT_BUILD_OK external_react=true factory_count=1');
