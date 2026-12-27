import js from '@eslint/js';
import { defineConfig, globalIgnores } from 'eslint/config';
import prettier from 'eslint-config-prettier/flat';
import a11y from 'eslint-plugin-jsx-a11y-x';
import dom from 'eslint-plugin-react-dom';
import hooks from 'eslint-plugin-react-hooks';
import ts from 'typescript-eslint';
import { layers } from './lint/ts/layers.ts';

export default defineConfig(
  globalIgnores([
    '*/',
    '!app/',
    '!lint/',
    '!packaging/',
    '!scripts/',
    '**/node_modules/',
    '**/dist/',
    '**/build/',
    'app/plugins/lib/',
    'app/web/artifacts/',
  ]),
  {
    files: ['scripts/**/*.mjs'],
    extends: [js.configs.recommended],
    languageOptions: {
      globals: {
        Buffer: 'readonly',
        console: 'readonly',
        process: 'readonly',
        TextEncoder: 'readonly',
      },
    },
  },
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
      '@typescript-eslint/no-explicit-any': 'error',
      '@typescript-eslint/no-unsafe-assignment': 'error',
      '@typescript-eslint/no-unsafe-member-access': 'error',
      '@typescript-eslint/no-unsafe-argument': 'error',
      '@typescript-eslint/no-unsafe-call': 'error',
      '@typescript-eslint/no-unsafe-return': 'error',
      '@typescript-eslint/no-floating-promises': 'error',
      '@typescript-eslint/require-await': 'error',
    },
  },
  {
    files: ['app/**/*.{ts,tsx,mts,cts}'],
    ignores: ['**/tests/**', '**/*.test.*', '**/*.spec.*', 'app/web/e2e/**'],
    plugins: { architecture: { rules: { layers } } },
    rules: { 'architecture/layers': 'error' },
  },
  {
    files: ['app/**/*.{ts,tsx}'],
    extends: [hooks.configs.flat.recommended],
    rules: {
      'react-hooks/rules-of-hooks': 'error',
      'react-hooks/exhaustive-deps': 'error',
      'react-hooks/set-state-in-effect': 'error',
      'react-hooks/refs': 'error',
      'react-hooks/purity': 'error',
      'react-hooks/preserve-manual-memoization': 'error',
      'react-hooks/globals': 'error',
    },
  },
  {
    files: ['**/*.tsx'],
    extends: [a11y.configs.recommended],
    plugins: { 'react-dom': dom },
    rules: {
      'react-dom/no-dangerously-set-innerhtml': 'error',
      'react-dom/no-dangerously-set-innerhtml-with-children': 'error',
      'react-dom/no-missing-button-type': 'error',
      'jsx-a11y-x/click-events-have-key-events': 'error',
      'jsx-a11y-x/no-static-element-interactions': 'error',
      'jsx-a11y-x/no-noninteractive-element-interactions': 'error',
      'jsx-a11y-x/media-has-caption': 'error',
      'jsx-a11y-x/no-autofocus': 'error',
      'jsx-a11y-x/img-redundant-alt': 'error',
      'jsx-a11y-x/no-noninteractive-tabindex': 'error',
    },
  },
  {
    files: [
      '**/tests/**/*.{ts,tsx,mts,cts}',
      '**/*.{test,spec}.{ts,tsx,mts,cts}',
      'app/web/e2e/**/*.{ts,tsx}',
    ],
    rules: { '@typescript-eslint/unbound-method': 'off' },
  },
  prettier,
);
