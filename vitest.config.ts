import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';
import { fileURLToPath } from 'node:url';

export default defineConfig({
  root: fileURLToPath(new URL('./app/web/', import.meta.url)),
  resolve: {
    alias: {
      '@contracts': fileURLToPath(new URL('./app/contracts', import.meta.url)),
      '@shared': fileURLToPath(new URL('./app/shared', import.meta.url)),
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
          setupFiles: ['./tests/setup.ts'],
          include: ['**/*.test.{ts,tsx}'],
        },
      },
      {
        extends: true,
        root: fileURLToPath(new URL('./app/shared', import.meta.url)),
        test: {
          name: 'shared',
          setupFiles: ['./tests/setup.ts'],
          include: ['**/*.test.{ts,tsx}'],
        },
      },
      {
        extends: true,
        root: fileURLToPath(new URL('./app/contracts', import.meta.url)),
        test: {
          name: 'contracts',
          environment: 'node',
          include: ['tests/**/*.test.ts'],
        },
      },
    ],
  },
});
