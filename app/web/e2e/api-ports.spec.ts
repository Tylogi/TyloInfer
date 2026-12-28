import { expect, test } from '@playwright/test';
import { postData, mockStudioServer } from './mockServer';
for (const language of ['zh-CN', 'en'] as const) {
  test(`overview shows and copies the running API URLs (${language})`, async ({
    page,
  }, testInfo) => {
    const state = await mockStudioServer(page, { language });
    await page.addInitScript(() => {
      Object.defineProperty(navigator, 'clipboard', {
        configurable: true,
        value: {
          writeText: (value: string) => {
            document.documentElement.dataset.copiedEndpoint = value;
            return Promise.resolve();
          },
        },
      });
    });
    await page.goto('/inference');
    const panel = page.locator('.overview-endpoint-panel');
    const serviceOrigin = new URL(page.url()).origin;
    await expect(panel.locator('code')).toHaveText([
      `${serviceOrigin}/v1`,
      `${serviceOrigin}/v1/messages`,
      `${serviceOrigin}/v1/systemone`,
    ]);
    await panel
      .getByRole('button', {
        name: language === 'en' ? 'Copy OpenAI endpoint' : '复制 OpenAI 端点',
      })
      .click();
    await expect(page.locator('html')).toHaveAttribute(
      'data-copied-endpoint',
      `${serviceOrigin}/v1`,
    );
    await panel
      .getByRole('button', {
        name: language === 'en' ? 'Copy Anthropic endpoint' : '复制 Anthropic 端点',
      })
      .click();
    await expect(page.locator('html')).toHaveAttribute(
      'data-copied-endpoint',
      `${serviceOrigin}/v1/messages`,
    );
    await panel
      .getByRole('button', { name: language === 'en' ? 'Copy Jev endpoint' : '复制 Jev 端点' })
      .click();
    await expect(page.locator('html')).toHaveAttribute(
      'data-copied-endpoint',
      `${serviceOrigin}/v1/systemone`,
    );
    await panel.scrollIntoViewIfNeeded();
    const endpointBounds = await panel.boundingBox();
    const sessionBounds = await page.locator('.overview-session-panel').boundingBox();
    const viewportHeight = page.viewportSize()!.height;
    expect(endpointBounds!.height).toBeLessThanOrEqual(viewportHeight);
    expect(sessionBounds!.height).toBeLessThanOrEqual(viewportHeight);
    expect(
      await panel
        .locator('.overview-api-entry')
        .first()
        .evaluate((element) => {
          const label = element.querySelector('strong')!.getBoundingClientRect();
          const url = element.querySelector('code')!.getBoundingClientRect();
          return Math.abs(label.top + label.height / 2 - (url.top + url.height / 2)) < 2;
        }),
    ).toBe(true);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
    await page.locator('.overview-footer-grid').screenshot({
      path: testInfo.outputPath('overview-api-endpoints.png'),
      animations: 'disabled',
    });
    expect(state.requests.filter((request) => /^(POST|PUT|DELETE) /.test(request))).toEqual([]);
  });

  test(`host and port changes wait for manual restart and leave the page connected (${language})`, async ({
    page,
  }) => {
    await mockStudioServer(page, { language });
    const writes: unknown[] = [];
    const listener = { host: '127.0.0.1', port: 8090 };
    const saved = { ...listener };
    await page.route('**/api/server', (route) =>
      route.fulfill({
        json: {
          server: 'studio-test',
          authentication: true,
          listener,
          configuredHost: saved.host,
          configuredPort: saved.port,
        },
      }),
    );
    await page.route('**/api/server/listener', (route) => {
      const body = postData(route.request());
      writes.push(body);
      Object.assign(saved, body);
      return route.fulfill({ json: saved });
    });
    await page.goto('/runtime');
    const panel = page.locator('.server-api-panel');
    const port = panel.getByRole('spinbutton', {
      name: language === 'en' ? 'OpenAI port' : 'OpenAI 端口',
    });
    await expect(port).toHaveValue('8090');
    await expect(panel.getByRole('spinbutton', { name: /Anthropic/ })).toHaveCount(0);
    await expect(panel).toContainText('/v1/messages');
    await panel.evaluate((element) => {
      element.setAttribute('data-session', 'original');
    });
    await port.fill('8092');
    expect(writes).toEqual([]);
    await port.press('Enter');
    await expect(panel.getByRole('status')).toContainText(
      language === 'en' ? 'Restart the service manually' : '手动重启服务后生效',
    );
    await expect(panel).toHaveAttribute('data-session', 'original');
    await expect(panel.getByText('http://127.0.0.1:8090/v1')).toBeVisible();
    await expect(port).toHaveValue('8092');
    const toggle = panel.getByRole('switch', {
      name: language === 'en' ? 'Allow access from other devices' : '允许其他设备访问',
    });
    await toggle.click();
    await expect(toggle).toBeChecked();
    await expect(panel.getByRole('status')).toContainText(
      language === 'en' ? 'Restart the service manually' : '手动重启服务后生效',
    );
    await expect(panel).toHaveAttribute('data-session', 'original');
    await expect(panel.getByText('http://127.0.0.1:8090/v1')).toBeVisible();
    await page.reload();
    await expect(toggle).toBeChecked();
    await expect(port).toHaveValue('8092');
    await expect(panel.getByText(/127\.0\.0\.1.*0\.0\.0\.0/)).toBeVisible();
    await port.fill('65536');
    await port.blur();
    await expect(panel.getByRole('alert')).toHaveText(
      language === 'en'
        ? 'Port must be an integer between 1 and 65535'
        : '端口必须为 1–65535 的整数',
    );
    expect(writes).toEqual([{ port: 8092 }, { host: '0.0.0.0' }]);
    await port.fill('9123');
    await port.blur();
    await expect.poll(() => writes.at(-1)).toEqual({ port: 9123 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  });
}
