import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';

for (const language of ['zh-CN', 'en'] as const) {
  test(`main text uses the Harness system stack without replacing numeric fonts (${language})`, async ({ page }) => {
    await mockStudioServer(page, { language });
    await page.goto('/');
    const heading = page.locator('main h1');
    await expect(heading).toBeVisible();
    const family = await page.locator('html').evaluate(element => getComputedStyle(element).fontFamily);
    expect(family).toMatch(/^-apple-system, (BlinkMacSystemFont|"system-ui"),/);
    expect(family).toContain('PingFang SC');
    expect(family).toContain('Microsoft YaHei');
    expect(family).not.toContain('SF Pro Text');
    expect(family).not.toContain('MFQ Small Numerals');
    await expect(heading).toHaveCSS('font-family', family);
    await expect(page.locator('.studio-engine-trigger')).toHaveCSS('font-family', family);
    await page.goto('/models');
    await expect(page.getByRole('heading', {name: language === 'en' ? 'Models' : '模型', exact: true})).toHaveCSS('font-family', family);
    await expect(page.locator('table')).toContainText('Studio Test Model');

  });
}
