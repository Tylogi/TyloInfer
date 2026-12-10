import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { once } from 'node:events';
import { chromium, expect } from '@playwright/test';

// Require a dedicated build and create fresh data and evidence directories for each run, without connecting to user services.
const [serverPath, webPath, evidenceRoot] = process.argv.slice(2);
const serviceOnly = process.argv.includes('--service-only');
assert(serverPath && webPath && evidenceRoot, 'Usage: node e2e/native-capabilities.acceptance.mjs SERVER WEB_ROOT EVIDENCE_ROOT');
await mkdir(resolve(evidenceRoot), { recursive: true });
const output = await mkdtemp(resolve(evidenceRoot, 'run-'));
const server = spawn(resolve(serverPath), ['--port', '0', '--data-dir', resolve(output, 'data'),
  '--web-root', resolve(webPath), '--exit-on-stdin-close'], { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'],
    env: { ...process.env, TYLOINFER_RUNTIME_PREFIX_CACHE_DIR: resolve(output, 'prefix') } });
let stdout = '';
let stderr = '';
server.stdout.on('data', chunk => { stdout += chunk; });
server.stderr.on('data', chunk => { stderr += chunk; });
const listening = await new Promise((resolveListening, reject) => {
  const timer = setTimeout(() => reject(new Error(`Native server did not start: ${stderr}`)), 15000);
  server.once('error', cause => { clearTimeout(timer); reject(cause); });
  server.once('exit', code => { clearTimeout(timer); reject(new Error(`Native server exited: ${code}; ${stderr}`)); });
  server.stdout.on('data', () => {
    const event = stdout.split('\n').find(line => line.includes('"event":"listening"'));
    if (event) { clearTimeout(timer); resolveListening(JSON.parse(event)); }
  });
}).catch(cause => { server.stdin.end(); throw cause; });
const baseURL = `http://127.0.0.1:${listening.port}`;
let browser;
const requests = [];
const httpErrors = [];
const consoleErrors = [];
const report = { baseURL, output, checks: [], requests, httpErrors, consoleErrors,
  inference: 'Not tested: this isolated infrastructure build has no GPU inference backend.' };
try {
  browser = await chromium.launch({ channel: process.env.TYLOINFER_BROWSER_CHANNEL || undefined });
  const context = await browser.newContext({ locale: 'en-US', viewport: { width: 1440, height: 1000 } });
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  page.setDefaultNavigationTimeout(15000);
  page.on('request', request => requests.push({ method: request.method(), url: request.url() }));
  page.on('response', response => { if (response.status() >= 400) httpErrors.push({ status: response.status(), url: response.url() }); });
  page.on('pageerror', error => consoleErrors.push(error.message));
  await page.addInitScript(() => {
    localStorage.setItem('tyloinfer.studio.generation.v1', JSON.stringify({ language: 'en' }));
    window.cspViolations = [];
    document.addEventListener('securitypolicyviolation', event => window.cspViolations.push({
      blockedURI: event.blockedURI, directive: event.effectiveDirective,
    }));
  });
  const initial = await page.goto(`${baseURL}/chat`);
  report.csp = initial.headers()['content-security-policy'];
  assert(report.csp.includes("connect-src 'self' https://api.github.com ws: wss:;"));
  await page.getByRole('textbox', { name: 'Message', exact: true }).waitFor();
  report.checks.push('Text chat route renders against the native service with no loaded model');
  await page.screenshot({ path: resolve(output, 'chat.png') });

  await page.goto(`${baseURL}/models`);
  await page.getByRole('button', { name: 'Add model', exact: true }).waitFor();
  await page.getByRole('button', { name: 'Add model', exact: true }).click();
  await page.getByRole('dialog').waitFor();
  await page.getByRole('textbox', { name: 'Current directory' }).waitFor();
  await page.screenshot({ path: resolve(output, 'model-directory.png') });
  report.checks.push('Model management opens the real native directory browser');

  await page.goto(`${baseURL}/runtime`);
  await page.getByRole('combobox', { name: 'Authentication', exact: true }).waitFor();
  assert(await page.getByRole('spinbutton', { name: 'OpenAI port' }).isDisabled());
  assert.equal(await page.getByRole('button', { name: 'Inference engine', exact: true }).count(), 0);
  await expect(page.getByRole('navigation', { name: 'Inference navigation' })).toBeVisible();
  const mtp = page.getByRole('switch', { name: 'Service MTP', exact: true });
  await expect(mtp).toBeEnabled();
  await expect(mtp).toHaveAttribute('aria-checked', 'true');
  const savedMtp = page.waitForResponse(response => response.url().endsWith('/api/runtime/inference-policy') && response.request().method() === 'PUT');
  await mtp.click();
  assert.equal((await (await savedMtp).json()).mtp_enabled, false);
  await page.reload();
  await expect(mtp).toHaveAttribute('aria-checked', 'false');
  report.checks.push('MTP writes the native policy and survives a page reload');
  await page.getByRole('tab', { name: 'Cache', exact: true }).click();
  const ramMode = page.getByLabel('RAM prefix cache budget mode');
  await expect(ramMode).toBeEnabled();
  await ramMode.selectOption('manual');
  await page.getByLabel('RAM prefix cache limit', { exact: true }).fill('1');
  await page.getByLabel('SSD budget mode').selectOption('manual');
  await page.getByLabel('SSD budget limit', { exact: true }).fill('2');
  const savedCache = page.waitForResponse(response => response.url().endsWith('/api/runtime/memory-policy') && response.request().method() === 'PUT');
  await page.getByRole('button', { name: 'Apply', exact: true }).click();
  const accepted = await (await savedCache).json();
  await expect.poll(async () => (await (await context.request.get(`${baseURL}/api/jobs/${accepted.operation_id}`)).json()).status).toBe('succeeded');
  const cache = await (await context.request.get(`${baseURL}/api/runtime/memory-policy`)).json();
  assert.equal(cache.effective_prefix_ram_limit_bytes, 2 ** 30);
  assert.equal(cache.effective_prefix_disk_limit_bytes, 2 * 2 ** 30);
  await page.reload();
  await page.getByRole('tab', { name: 'Cache', exact: true }).click();
  await expect(page.getByLabel('RAM prefix cache limit', { exact: true })).toHaveValue('1');
  await expect(page.getByLabel('SSD budget limit', { exact: true })).toHaveValue('2');
  assert.equal(await page.getByRole('tab', { name: 'Advanced', exact: true }).count(), 0);
  await page.screenshot({ path: resolve(output, 'runtime-cache.png') });
  await page.getByRole('button', { name: 'Settings', exact: true }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  assert.equal(await page.getByRole('button', { name: 'Agent presets', exact: true }).count(), 0);
  await page.screenshot({ path: resolve(output, 'settings.png') });
  await page.getByRole('dialog').getByRole('button', { name: 'Close', exact: true }).click();
  await page.getByRole('tab', { name: 'General', exact: true }).click();
  await page.screenshot({ path: resolve(output, 'runtime.png') });
  assert.deepEqual(httpErrors.filter(response => response.url.startsWith(baseURL)), []);
  assert.deepEqual(consoleErrors, []);
  report.checks.push('Cache controls save real budgets, complete the native job and restore the saved values after reload');
  report.checks.push('Standalone navigation and display settings do not contain Agent placeholder sections');
  await page.getByRole('button', { name: 'Settings', exact: true }).click();
  await page.getByRole('combobox', { name: 'Appearance', exact: true }).selectOption('dark');
  await page.getByRole('dialog').getByRole('button', { name: 'Close', exact: true }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await page.screenshot({ path: resolve(output, 'runtime-dark.png'), animations: 'disabled' });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: 'Open sidebar', exact: true }).click();
  await expect(page.getByRole('navigation', { name: 'Inference navigation' })).toBeVisible();
  await page.getByRole('button', { name: 'Service', exact: true }).click();
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
  await page.screenshot({ path: resolve(output, 'runtime-mobile.png'), animations: 'disabled' });
  await page.setViewportSize({ width: 1440, height: 1000 });
  report.checks.push('Dark theme and mobile navigation remain usable in the standalone layout');

  if (!serviceOnly) {
  await page.goto(`${baseURL}/model-hub`);
  await page.getByRole('tab', { name: 'Recommended models', exact: true }).waitFor();
  await page.getByRole('tab', { name: 'Model browser', exact: true }).click();
  await page.getByRole('textbox', { name: 'Search models' }).waitFor();
  assert(await page.getByRole('button', { name: 'Search', exact: true }).isEnabled());
  await page.waitForTimeout(6500);
  const unsupported = /\/api\/cluster/;
  assert.deepEqual(requests.filter(request => unsupported.test(request.url)), []);
  assert.deepEqual(httpErrors.filter(response => response.url.startsWith(baseURL)), []);
  assert.deepEqual(consoleErrors, []);
  report.checks.push('Service settings only request registered native routes');

  await page.goto(`${baseURL}/versions`);
  await page.getByRole('heading', { name: 'Version manager', exact: true }).waitFor();
  report.github = await page.evaluate(async () => {
    try {
      const response = await fetch('https://api.github.com/repos/Tylogi/TyloInfer/releases?per_page=100', { signal: AbortSignal.timeout(15000) });
      return { status: response.status, reachedNetwork: true };
    } catch (cause) { return { error: String(cause), reachedNetwork: false }; }
  });
  assert.deepEqual(await page.evaluate(() => window.cspViolations), []);
  report.checks.push('GitHub version check is not blocked by the local CSP');
  // CSP should block the disallowed origin before any network request is sent.
  await page.evaluate(async () => { await fetch('https://example.invalid/csp-probe').catch(() => {}); });
  await page.waitForFunction(() => window.cspViolations.some(event => event.blockedURI === 'https://example.invalid/csp-probe'));
  report.checks.push('An unrelated external HTTP origin remains blocked by CSP');
  await page.screenshot({ path: resolve(output, 'versions.png') });

  // Verify cross-origin navigation through another hostname for the same isolated service, without starting or probing user services.
  await page.goto(`${baseURL}/runtime`);
  await page.getByRole('combobox', { name: 'Service connection', exact: true }).selectOption('remote');
  const remote = page.getByRole('textbox', { name: 'Remote endpoint', exact: true });
  await remote.fill(`http://localhost:${listening.port}/prefix/v1`);
  await remote.press('Enter');
  await page.getByRole('alert').filter({ hasText: 'Path prefixes are not supported.' }).waitFor();
  assert.equal(page.url(), `${baseURL}/runtime`);
  report.checks.push('Unsupported web URL prefixes produce a clear error without navigating');
  await remote.fill(`http://localhost:${listening.port}`);
  await remote.press('Enter');
  await page.waitForURL(`http://localhost:${listening.port}/runtime`);
  await page.getByRole('combobox', { name: 'Authentication', exact: true }).waitFor();
  assert.deepEqual(httpErrors.filter(response => new URL(response.url).port === String(listening.port)), []);
  report.checks.push('A user-selected remote web connection navigates to its own origin without broadening CSP');
  }
  report.status = 'passed';
} catch (cause) {
  report.status = 'failed';
  report.error = cause.stack || String(cause);
  throw cause;
} finally {
  await browser?.close();
  if (server.exitCode === null) {
    const closed = once(server, 'exit');
    server.stdin.end();
    await closed;
  }
  await writeFile(resolve(output, 'server.stdout.log'), stdout);
  await writeFile(resolve(output, 'server.stderr.log'), stderr);
  await writeFile(resolve(output, 'report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ status: report.status, output, checks: report.checks, github: report.github }));
}
