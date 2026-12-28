import { expect, test } from '@playwright/test';
test('production Studio uses the real TS Server routes and security headers', async ({ page }) => {
  const origin = 'http://127.0.0.1:5188';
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
      await expect(page.getByRole('heading', { name: heading, exact: true }).first()).toBeVisible();
    await expect.poll(() => responses.get('/api/models')).toBe(200);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      path,
    ).toBe(true);
  }
  const health: unknown = await (await page.request.get(origin + '/health')).json();
  expect(health).toMatchObject({
    status: 'ok',
    server: expect.any(String),
    pid: expect.any(Number),
  });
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
});
