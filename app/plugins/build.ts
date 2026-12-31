import * as esbuild from 'esbuild';
import { build } from 'vite';
import postcss from 'postcss';
import { cp, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { globSync } from 'node:fs';
import { isBuiltin } from 'node:module';
import { sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import app from '../../package.json' with { type: 'json' };
import { privacyPatch } from './dsh-privacy.ts';

type AppDependencyName = keyof typeof app.dependencies;

const root = fileURLToPath(new URL('.', import.meta.url));
const output = new URL('./dist/dsh/', import.meta.url);
const clientEntry = fileURLToPath(new URL('./client/client.tsx', import.meta.url));
const uiSource = new URL('../shared/ui/', import.meta.url);
const uiRoot = fileURLToPath(uiSource).replaceAll('\\', '/');
const voiceSource = new URL('../shared/inference/voice/', import.meta.url);
const productVersion = app.version;

function collectHostDependencies(metafile: esbuild.Metafile): Record<string, string> {
  const packages = new Set<string>();
  for (const out of Object.values(metafile.outputs)) {
    for (const entry of out.imports) {
      if (!entry.external || isBuiltin(entry.path) || entry.path.startsWith('#')) continue;
      const parts = entry.path.split('/');
      packages.add(entry.path.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0]!);
    }
  }
  const dependencies: Record<string, string> = {};
  for (const name of [...packages].sort()) {
    if (!Object.hasOwn(app.dependencies, name)) {
      throw new Error(`Undeclared runtime import ${name} in DSH plugin host`);
    }
    dependencies[name] = app.dependencies[name as AppDependencyName];
  }
  return dependencies;
}

// The Client shows the Studio presentation inside the host shell, so the shared
// styles are scoped to one class in cascade order instead of leaking onto the host document.
const STYLE_PATHS = [
  'styles/tokens.css',
  'styles/base.css',
  'styles/components.css',
  'styles/lists.css',
  'styles/dialogs.css',
  'styles/primitives.css',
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

const discoveredStyles = globSync('**/*.css', { cwd: uiRoot })
  .map((file) => file.split(sep).join('/'))
  .sort();
const listedStyles = new Set<string>(STYLE_PATHS);
const unlistedStyles = discoveredStyles.filter((file) => !listedStyles.has(file));
if (unlistedStyles.length > 0) {
  throw new Error(`Shared CSS files missing from STYLE_PATHS: ${unlistedStyles.join(', ')}`);
}

const scopedStyles: string[] = [];
for (const path of STYLE_PATHS) {
  const tree = postcss.parse(await readFile(new URL(path, uiSource), 'utf8'));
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

await rm(output, { recursive: true, force: true });
await mkdir(new URL('lib/', output), { recursive: true });

// Compose the HTTP listener at the package entry and bundle first-party TS into one ESM module.
const hostResult = await esbuild.build({
  stdin: {
    contents: [
      "export { name, inject, Config } from './host/index.ts';",
      "import { startHost } from './host/index.ts';",
      "import { HttpListener } from '../server/listener.ts';",
      'export const apply = startHost.bind(null, HttpListener);',
    ].join('\n'),
    resolveDir: root,
    loader: 'ts',
  },
  outfile: fileURLToPath(new URL('lib/index.js', output)),
  bundle: true,
  platform: 'node',
  target: 'node24',
  format: 'esm',
  packages: 'external',
  external: ['#manifest'],
  metafile: true,
  logLevel: 'warning',
});

const manifest = {
  name: '@tyloinfer/dsh-plugin',
  version: productVersion,
  type: 'module',
  private: true,
  license: 'Apache-2.0',
  engines: { dsh: app.dependencies['@deepseek-ai/dsh'], node: app.engines.node },
  dependencies: collectHostDependencies(hostResult.metafile),
  imports: { '#manifest': './package.json' },
  exports: {
    '.': { default: './lib/index.js' },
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
  peerDependencies: { react: app.dependencies.react },
};

const result = await build({
  configFile: false,
  root,
  logLevel: 'warn',
  plugins: [
    {
      name: 'tyloinfer-plugin-client-bundle',
      enforce: 'pre',
      resolveId(source, importer) {
        if (isBuiltin(source)) this.error(`Node module in plugin client: ${source}`);
        if (/^(?:react-dom(?:\/|$)|@radix-ui\/)/.test(source))
          this.error(`Unsupported DSH client dependency: ${source}`);
        if (source === 'tyloinfer:studio-styles') return '\0tyloinfer:studio-styles';
        if (!importer?.replaceAll('\\', '/').startsWith(uiRoot)) return;
        if (source.endsWith('.css')) return '\0tyloinfer:empty-style';
        if (
          /(?:SettingsProvider|stores\/jobStore|stores\/toastStore|RuntimeProvider|react-router)|(?:^|\/)web\/api\//.test(
            source.replaceAll('\\', '/'),
          )
        ) {
          throw new Error(`Shared presentation imports an application service: ${source}`);
        }
      },
      load(id) {
        if (id === '\0tyloinfer:studio-styles')
          return `export default ${JSON.stringify(scopedStyles.join('\n'))};`;
        if (id === '\0tyloinfer:empty-style') return 'export default "";';
      },
      transform(code, id) {
        const path = id.replaceAll('\\', '/');
        if (path.startsWith(uiRoot) && path.endsWith('.tsx') && !hasReactValueImport(code)) {
          return `import React from 'react';\n${code}`;
        }
      },
    },
  ],
  define: {
    __TYLOINFER_PRODUCT_VERSION__: JSON.stringify(productVersion),
    __TYLOINFER_PLUGIN_NAME__: JSON.stringify(manifest.name),
  },
  esbuild: { jsx: 'transform' },
  resolve: {
    alias: {
      '@contracts': fileURLToPath(new URL('../shared/contracts', import.meta.url)),
      '@ui': fileURLToPath(new URL('../shared/ui', import.meta.url)),
    },
  },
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

await writeFile(
  new URL(manifest.exports['./client'], output),
  `window.__ModuleLoader__.load({ id: ${JSON.stringify(manifest.name)}, factory(require) {\nconst React = require('react');\n${chunks[0]!.code}\nreturn TyloInferClient;\n} });\n`,
);
await cp(voiceSource, new URL('lib/voice/', output), { recursive: true });
await cp(new URL('./host/locale/', import.meta.url), new URL('host/locale/', output), {
  recursive: true,
});
const patch = await readFile(new URL('cordis.patch.yml', import.meta.url), 'utf8');
await writeFile(new URL('cordis.patch.yml', output), patch.trimEnd() + '\n' + privacyPatch);
await writeFile(new URL('privacy.patch.yml', output), privacyPatch);
await writeFile(new URL('package.json', output), JSON.stringify(manifest, null, 2) + '\n');
console.log('CLIENT_BUILD_OK external_react=true factory_count=1');
