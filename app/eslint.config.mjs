import js from '@eslint/js';
import { defineConfig, globalIgnores } from 'eslint/config';
import prettier from 'eslint-config-prettier/flat';
import a11y from 'eslint-plugin-jsx-a11y-x';
import dom from 'eslint-plugin-react-dom';
import hooks from 'eslint-plugin-react-hooks';
import ts from 'typescript-eslint';
import { layers } from './lint/layers.ts';

export default defineConfig(
  globalIgnores(['**/dist/', 'plugins/lib/', 'web/artifacts/']),
  {
    files: ['**/*.{ts,tsx,mts,cts}'],
    extends: [js.configs.recommended, ts.configs.recommendedTypeChecked],
    languageOptions: {
      parserOptions: { project: './tsconfig.json', tsconfigRootDir: import.meta.dirname },
    },
    rules: {
      '@typescript-eslint/consistent-type-imports': 'error',
      '@typescript-eslint/no-unused-vars': [
        'error',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_', caughtErrorsIgnorePattern: '^_' },
      ],
      // Wiki TODO, Stage 2: narrow untyped data and review async callers.
      '@typescript-eslint/no-explicit-any': 'warn',
      '@typescript-eslint/no-unsafe-assignment': 'warn',
      '@typescript-eslint/no-unsafe-member-access': 'warn',
      '@typescript-eslint/no-unsafe-argument': 'warn',
      '@typescript-eslint/no-unsafe-call': 'warn',
      '@typescript-eslint/no-unsafe-return': 'warn',
      '@typescript-eslint/no-floating-promises': 'warn',
      '@typescript-eslint/require-await': 'warn',
    },
  },
  {
    files: ['{desktop,plugins,server,shared,web}/**/*.{ts,tsx,mts,cts}'],
    ignores: ['**/tests/**', '**/*.test.*', '**/*.spec.*', 'web/e2e/**'],
    plugins: { architecture: { rules: { layers } } },
    rules: { 'architecture/layers': 'error' },
  },
  {
    files: ['**/*.{ts,tsx}'],
    extends: [hooks.configs.flat.recommended],
    rules: {
      'react-hooks/rules-of-hooks': 'error',
      'react-hooks/exhaustive-deps': 'warn',
      // Wiki TODO, Stage 2: existing React compiler findings.
      'react-hooks/set-state-in-effect': 'warn',
      'react-hooks/refs': 'warn',
      'react-hooks/purity': 'warn',
      'react-hooks/preserve-manual-memoization': 'warn',
      'react-hooks/globals': 'warn',
    },
  },
  {
    files: ['**/*.tsx'],
    extends: [a11y.configs.recommended],
    plugins: { 'react-dom': dom },
    rules: {
      'react-dom/no-dangerously-set-innerhtml': 'error',
      'react-dom/no-dangerously-set-innerhtml-with-children': 'error',
      'react-dom/no-missing-button-type': 'warn',
      // Wiki TODO, Stage 2: existing dialog, delegated link and media accessibility findings.
      'jsx-a11y-x/click-events-have-key-events': 'warn',
      'jsx-a11y-x/no-static-element-interactions': 'warn',
      'jsx-a11y-x/no-noninteractive-element-interactions': 'warn',
      'jsx-a11y-x/media-has-caption': 'warn',
      'jsx-a11y-x/no-autofocus': 'warn',
      'jsx-a11y-x/img-redundant-alt': 'warn',
      'jsx-a11y-x/no-noninteractive-tabindex': 'warn',
    },
  },
  {
    files: [
      '**/tests/**/*.{ts,tsx,mts,cts}',
      '**/*.{test,spec}.{ts,tsx,mts,cts}',
      'web/e2e/**/*.{ts,tsx}',
    ],
    rules: { '@typescript-eslint/unbound-method': 'off' },
  },
  prettier,
);
