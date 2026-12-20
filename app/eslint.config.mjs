import js from '@eslint/js';
import { defineConfig } from 'eslint/config';
import prettier from 'eslint-config-prettier/flat';
import a11y from 'eslint-plugin-jsx-a11y-x';
import dom from 'eslint-plugin-react-dom';
import hooks from 'eslint-plugin-react-hooks';
import ts from 'typescript-eslint';
import { files, types } from './lint/types.mjs';
import { layers } from './lint/syntax.ts';

// Keep existing findings visible while migrating. Explicit project rules below take precedence.
function advisory(...presets) {
  return presets.flat().map((config) => ({
    ...config,
    rules: Object.fromEntries(
      Object.entries(config.rules ?? {}).map(([key, rule]) => {
        if (rule === 'error') return [key, 'warn'];
        if (Array.isArray(rule) && rule[0] === 'error') return [key, ['warn', ...rule.slice(1)]];
        return [key, rule];
      }),
    ),
  }));
}

export default defineConfig(
  {
    files,
    extends: [
      js.configs.recommended,
      ...advisory(ts.configs.strictTypeChecked, ts.configs.stylisticTypeChecked),
    ],
    rules: {
      'no-empty': 'warn',
      'no-control-regex': 'warn',
      'no-useless-assignment': 'warn',
      'no-useless-escape': 'warn',
      'preserve-caught-error': 'warn',
      'require-yield': 'warn',
    },
  },
  types,
  {
    files: ['{plugins,shared,web}/**/*.{ts,tsx,mts,cts}'],
    ignores: ['**/tests/**', '**/*.test.*', '**/*.spec.*'],
    plugins: { architecture: { rules: { layers } } },
    rules: { 'architecture/layers': 'error' },
  },
  {
    files: ['**/*.{ts,tsx}'],
    extends: advisory(hooks.configs.flat.recommended),
  },
  {
    files: ['**/*.tsx'],
    extends: advisory(a11y.configs.recommended),
    plugins: { 'react-dom': dom },
    rules: {
      'react-dom/no-dangerously-set-innerhtml': 'error',
      'react-dom/no-dangerously-set-innerhtml-with-children': 'error',
      'react-dom/no-missing-button-type': 'warn',
    },
  },
  prettier,
);
