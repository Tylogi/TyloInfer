import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';
for (const language of ['zh-CN', 'en'] as const) {
  test(`overview shows and copies the same-origin endpoints (${language})`, async ({ page }) => {
    await mockStudioServer(page, { language });
    await page.addInitScript(() => Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: async (value: string) => sessionStorage.setItem('copy', value) },
    }));
    await page.goto('/inference');
    const origin = new URL(page.url()).origin;
    const panel = page.locator('.overview-api-list');
    for (const [api, path] of [['OpenAI', '/v1'], ['Anthropic', '/v1/messages'], ['Jev', '/v1/systemone']]) {
      const entry = panel.locator('.overview-api-entry').filter({ has: page.getByText(api, { exact: true }) });
      await expect(entry.locator('code')).toHaveText(origin + path);
      await entry.getByRole('button').click();
      await expect.poll(() => page.evaluate(() => sessionStorage.getItem('copy'))).toBe(origin + path);
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  });

  test(`shared API port validates input and applies on blur and Enter (${language})`, async ({ page }) => {
    const state = await mockStudioServer(page, { language });
    await page.goto('/runtime');
    const port = page.getByRole('spinbutton', { name: /OpenAI/ });
    await expect(port).toHaveValue('8090');
    await expect(page.getByRole('spinbutton', { name: /Anthropic/ })).toHaveCount(0);
    await expect(page.getByRole('tabpanel')).toContainText('/v1/messages');
    const writes = () => state.writes.filter(w => w.path === '/api/server/listener');
    await port.fill('65536');
    await port.press('Enter');
    await expect(port).toBeEnabled();
    expect(writes()).toHaveLength(0);
    await port.fill('9123');
    await port.blur();
    await expect.poll(() => writes()[0]?.body.port).toBe(9123);
    await port.fill('9124');
    await port.press('Enter');
    await expect.poll(() => writes().map(w => w.body.port)).toEqual([9123, 9124]);
  });
}
