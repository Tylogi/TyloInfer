import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { version } from './package.json';

const webRoot = new URL('./app/web/', import.meta.url);
const uiRoot = fileURLToPath(new URL('../shared/ui/', webRoot)).replaceAll('\\', '/');

function git(...args: string[]) {
  try {
    return execFileSync('git', args, {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
  } catch {
    return '';
  }
}

const revision = git('rev-parse', '--short=8', 'HEAD');
const modified = Boolean(git('status', '--porcelain', '--untracked-files=normal'));
const release = !modified && git('tag', '--points-at', 'HEAD').split('\n').includes(`v${version}`);

export default defineConfig({
  root: fileURLToPath(webRoot),
  resolve: {
    alias: {
      '@contracts': fileURLToPath(new URL('../shared/contracts', webRoot)),
      '@ui': fileURLToPath(new URL('../shared/ui', webRoot)),
    },
  },
  plugins: [react()],
  css: {
    postcss: {
      plugins: [
        {
          postcssPlugin: 'scope-studio-ui',
          Once(root) {
            root.walkRules((rule) => {
              if (!rule.source?.input.file?.replaceAll('\\', '/').startsWith(uiRoot)) return;
              if (rule.parent?.type === 'atrule' && rule.parent.name.endsWith('keyframes')) return;
              // Include body portals without changing the specificity of shared controls.
              rule.selectors = rule.selectors.map((selector) =>
                selector.startsWith(':root')
                  ? selector.replace(':root', '.tylo-ui')
                  : `:where(.tylo-ui) ${selector}`,
              );
            });
          },
        },
      ],
    },
  },
  build: {
    rollupOptions: {
      output: { manualChunks: { react: ['react', 'react-dom/client', 'react-router'] } },
    },
  },
  define: {
    __TYLOINFER_STUDIO_BUILD__: JSON.stringify({
      version: release
        ? version
        : `${version}+dev.${revision || 'local'}${modified ? '.modified' : ''}`,
      release,
    }),
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:11435',
    },
  },
});
