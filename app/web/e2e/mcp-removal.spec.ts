import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';

for (const language of ['zh-CN', 'en'] as const) {
  test(`service has no managed MCP dependency (${language})`, async ({ page }, testInfo) => {
    const state = await mockStudioServer(page, { language });
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.goto('/runtime');
    await page
      .getByRole('tab', { name: language === 'zh-CN' ? '高级' : 'Advanced', exact: true })
      .click();
    await expect(
      page.getByText(language === 'zh-CN' ? '远程路由' : 'Remote routing', { exact: true }),
    ).toBeVisible();
    await expect(
      page.getByRole('textbox', { name: language === 'zh-CN' ? '节点名称' : 'Node name' }),
    ).toBeVisible();
    await expect(page.getByText('MCP', { exact: true })).toHaveCount(0);
    await expect.poll(() => state.requests.includes('GET /api/nodes')).toBe(true);
    await page.locator('.remote-routing-grid').scrollIntoViewIfNeeded();
    expect(
      await page.locator('.remote-routing-grid .cluster-panel').evaluate((panel) => {
        const bounds = panel.getBoundingClientRect();
        return [...panel.querySelectorAll('.node-form input, .node-form button')].every(
          (control) => {
            const rect = control.getBoundingClientRect();
            return rect.left >= bounds.left && rect.right <= bounds.right;
          },
        );
      }),
    ).toBe(true);
    await page.screenshot({
      path: testInfo.outputPath('remote-routing.png'),
      animations: 'disabled',
    });
    expect(errors).toEqual([]);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
    ).toBe(true);
  });
}
