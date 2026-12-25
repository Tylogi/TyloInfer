import { dirname } from 'node:path';
import { defineConfig, globalIgnores } from 'eslint/config';
import dom from 'eslint-plugin-react-dom';
import hooks from 'eslint-plugin-react-hooks';
import ts from 'typescript-eslint';
import { inlineParams, assertions } from './syntax.ts';
import { typeShapes } from './type-shapes.ts';
import { inference } from './inference.ts';

export const files = ['**/*.{ts,tsx,mts,cts}'];

// Each autofix pass creates a new TS program. Run project-wide reviews on the final sources.
const fixing = process.argv.includes('--fix') || process.argv.includes('--fix-dry-run');

export const types = defineConfig(globalIgnores(['**/dist/', 'plugins/lib/', 'web/artifacts/']), {
  files,
  languageOptions: {
    parser: ts.parser,
    parserOptions: {
      project: './tsconfig*.json',
      tsconfigRootDir: dirname(import.meta.dirname),
      // Dry runs also reparse edited files and need the full project for type-aware fixes.
      disallowAutomaticSingleRunInference: fixing,
    },
  },
  plugins: {
    '@typescript-eslint': ts.plugin,
    local: {
      rules: {
        'no-inline-object-params': inlineParams,
        'review-assertions': assertions,
        'review-type-shapes': typeShapes,
        'prefer-inference': inference,
      },
    },
  },
  rules: {
    'local/no-inline-object-params': 'error',
    'local/review-assertions': 'warn',
    'local/review-type-shapes': fixing ? 'off' : 'warn',
    'local/prefer-inference': fixing ? 'off' : 'warn',
    'no-restricted-syntax': [
      'warn',
      {
        selector: 'TSTypeAliasDeclaration > TSUnknownKeyword',
        message: 'Do not hide unknown behind a type alias.',
      },
    ],
    '@typescript-eslint/no-inferrable-types': 'error',
    '@typescript-eslint/no-unnecessary-type-constraint': 'error',
    '@typescript-eslint/no-duplicate-type-constituents': 'error',
    '@typescript-eslint/no-redundant-type-constituents': 'warn',
    '@typescript-eslint/no-unnecessary-type-arguments': 'warn',
    '@typescript-eslint/no-unnecessary-type-assertion': 'warn',
    '@typescript-eslint/no-unnecessary-type-conversion': 'warn',
    '@typescript-eslint/no-unnecessary-type-parameters': 'warn',
    '@typescript-eslint/no-explicit-any': 'warn',
    '@typescript-eslint/no-unsafe-type-assertion': 'warn',
    '@typescript-eslint/consistent-type-assertions': [
      'warn',
      { assertionStyle: 'as', objectLiteralTypeAssertions: 'never' },
    ],
  },
});

// Recognize React disable comments when running the type rules alone. Full lint checks their usage.
export default defineConfig(types, {
  files,
  plugins: { 'react-dom': dom, 'react-hooks': hooks },
  linterOptions: { reportUnusedDisableDirectives: 'off' },
});
