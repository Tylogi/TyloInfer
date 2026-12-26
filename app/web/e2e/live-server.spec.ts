import { expect, test } from '@playwright/test';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

test('production Studio uses the real TS Server routes and security headers', async ({ page }) => {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-studio-http-'));
  const main = fileURLToPath(new URL('../../server/main.ts', import.meta.url));
  const web = fileURLToPath(new URL('../dist', import.meta.url));
  const child = spawn(
    process.execPath,
    [
      main,
      '--data-dir',
      directory,
      '--port',
      '0',
      '--web',
      web,
      '--token-env',
      'TYLOINFER_SMOKE_TOKEN',
      '--exit-on-stdin-close',
    ],
    {
      stdio: 'pipe',
      env: {
        ...process.env,
        TYLOINFER_SMOKE_TOKEN: '',
        HF_ENDPOINT: 'http://127.0.0.1:1',
        MODELSCOPE_ENDPOINT: 'http://127.0.0.1:1',
      },
    },
  );
  const closed = once(child, 'close');
  const lines = createInterface({ input: child.stdout });
  let diagnostics = '';
  child.stderr.on('data', (chunk) => {
    diagnostics = (diagnostics + chunk).slice(-8192);
  });
  try {
    const address = await new Promise<{ host: string; port: number; server: string }>(
      (resolve, reject) => {
        const timeout = setTimeout(() => {
          reject(new Error(`Server startup timed out: ${diagnostics}`));
        }, 10000);
        child.once('error', reject);
        child.once('close', (code) => {
          clearTimeout(timeout);
          reject(new Error(`Server exited ${code}: ${diagnostics}`));
        });
        lines.once('line', (line) => {
          clearTimeout(timeout);
          try {
            resolve(JSON.parse(line));
          } catch (error) {
            reject(new Error('Invalid server startup message', { cause: error }));
          }
        });
      },
    );
    const origin = `http://${address.host}:${address.port}`;
    // Keep external repository traffic deterministic while exercising the local server.
    await page.route(origin + '/api/hub/**', (route) => {
      const [, , , provider, repo] = new URL(route.request().url()).pathname.split('/');
      if (provider === 'official') return route.fallback();
      if (!repo) return route.fulfill({ json: { models: [], next: null } });
      return route.fulfill({
        json: {
          provider,
          repository: decodeURIComponent(repo),
          revision: 'main',
          files: [],
          tags: [],
        },
      });
    });
    const errors: string[] = [];
    const responses = new Map<string, number>();
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('response', (response) => {
      const url = new URL(response.url());
      if (
        url.origin === origin &&
        (url.pathname.startsWith('/api/') ||
          url.pathname === '/health' ||
          url.pathname.startsWith('/assets/'))
      ) {
        responses.set(url.pathname, response.status());
      }
    });
    // The remote model hubs are offline in this test. Keep the local Studio API live.
    await page.route(/\/api\/hub\/(huggingface|modelscope)(\/|\?|$)/, (route) => {
      const [, , , provider, repo] = new URL(route.request().url()).pathname.split('/');
      return route.fulfill({
        json: repo
          ? {
              provider,
              repository: decodeURIComponent(repo),
              revision: 'main',
              description: '',
              downloads: 0,
              likes: 0,
              tags: [],
              files: [],
            }
          : { models: [], next: null },
      });
    });
    await page.addInitScript(() => {
      localStorage.setItem('tyloinfer.studio.generation.v1', JSON.stringify({ language: 'en' }));
      document.addEventListener('securitypolicyviolation', (event) => {
        throw new Error(`CSP blocked ${event.violatedDirective}: ${event.blockedURI}`);
      });
    });
    for (const [path, heading] of [
      ['/inference', 'Overview'],
      ['/models', 'Models'],
      ['/runtime', 'Service'],
      ['/resources', 'Resources'],
      ['/logs', 'Logs'],
      ['/analysis', 'Analysis'],
      ['/model-hub?tab=downloads', 'Model browser'],
      ['/versions', 'Version manager'],
      ['/chat', 'Chat'],
    ]) {
      const response = await page.goto(origin + path);
      expect(response?.status(), path).toBe(200);
      expect(response?.headers()['content-security-policy'], path).toContain("default-src 'self'");
      if (path === '/chat')
        await expect(page.getByRole('textbox', { name: 'Message', exact: true })).toBeVisible();
      else
        await expect(
          page.getByRole('heading', { name: heading, exact: true }).first(),
        ).toBeVisible();
      await expect.poll(() => responses.get('/api/models')).toBe(200);
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        path,
      ).toBe(true);
    }
    const health = await (await page.request.get(origin + '/health')).json();
    expect(health).toMatchObject({ status: 'ok', server: address.server, pid: child.pid });
    for (const path of [
      '/health',
      '/api/server',
      '/api/models',
      '/api/resources',
      '/api/models/configuration',
      '/api/downloads',
      '/api/downloads/directory',
      '/api/nodes',
      '/api/aliases',
      '/api/profiles',
      '/api/keys',
    ]) {
      const response = await page.request.get(origin + path);
      expect(response.status(), path).toBe(200);
    }
    expect([...responses].filter(([, status]) => status >= 400)).toEqual([]);
    expect(errors).toEqual([]);
  } finally {
    lines.close();
    await page.goto('about:blank');
    child.stdin.end();
    const timeout = setTimeout(() => child.kill('SIGKILL'), 5000);
    const [code] = await closed;
    clearTimeout(timeout);
    await rm(directory, { recursive: true, force: true });
    expect(code, diagnostics).toBe(0);
  }
});
