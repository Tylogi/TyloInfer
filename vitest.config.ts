import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';
import { fileURLToPath } from 'node:url';

export default defineConfig({
  root: fileURLToPath(new URL('./app/web/', import.meta.url)),
  resolve: {
    alias: {
      '@contracts': fileURLToPath(new URL('./app/shared/contracts', import.meta.url)),
      '@ui': fileURLToPath(new URL('./app/shared/ui', import.meta.url)),
    },
  },
  plugins: [react()],
  test: {
    environment: 'jsdom',
    // Let jsdom provide per-window storage even when Node exposes Web Storage globals.
    execArgv: ['--no-experimental-webstorage'],
    clearMocks: true,
    restoreMocks: true,
    unstubGlobals: true,
    projects: [
      {
        extends: true,
        test: {
          name: 'web',
          css: { include: [/\.css\?inline/] },
          setupFiles: ['./tests/setup.ts'],
          include: ['**/*.test.{ts,tsx}'],
        },
      },
      {
        extends: true,
        root: fileURLToPath(new URL('./app/plugins/client', import.meta.url)),
        test: {
          name: 'plugins-client',
          environment: 'jsdom',
          setupFiles: ['./tests/setup.ts'],
          include: ['tests/**/*.test.{ts,tsx}'],
        },
      },
      {
        extends: true,
        root: fileURLToPath(new URL('./packaging/tests', import.meta.url)),
        test: {
          name: 'dsh-bundle',
          include: ['dsh*.test.tsx'],
        },
      },
      {
        extends: true,
        root: fileURLToPath(new URL('./app/shared/ui', import.meta.url)),
        test: {
          name: 'ui',
          setupFiles: ['./tests/setup.ts'],
          include: ['**/*.test.{ts,tsx}'],
        },
      },
      {
        extends: true,
        root: fileURLToPath(new URL('./app/shared/contracts', import.meta.url)),
        test: {
          name: 'contracts',
          environment: 'node',
          include: ['tests/**/*.test.ts'],
        },
      },
    ],
  },
});
