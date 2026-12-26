import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';

test('session sidebar keeps neutral controls and inference navigation stays secondary', async ({
  page,
}, testInfo) => {
  await mockStudioServer(page);
  await page.goto('/inference');
  await expect(page.locator('main h1')).toBeVisible();
  if (testInfo.project.name === 'mobile')
    await page.getByRole('button', { name: 'Open sidebar', exact: true }).click();
  const sidebar = page.locator('#studio-sidebar');
  const engine = sidebar.getByRole('button', { name: 'Models', exact: true });
  await expect(engine).toBeVisible();
  const colors = new Map<string, string>();
  for (const theme of ['light', 'dark', 'system'] as const) {
    for (const scheme of theme === 'system' ? (['light', 'dark'] as const) : [theme]) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.evaluate((value) => (document.documentElement.dataset.theme = value), theme);
      const { color, icon } = await engine.evaluate(async (element) => {
        // Read both colors in the same frame after the theme transition.
        await Promise.allSettled(
          element
            .getAnimations({ subtree: true })
            .filter((animation) => animation instanceof CSSTransition)
            .map((animation) => animation.finished),
        );
        return {
          color: getComputedStyle(element).color,
          icon: getComputedStyle(element.querySelector('.ui-icon')!).color,
        };
      });
      const channels = color
        .match(/[\d.]+/g)!
        .slice(0, 3)
        .map(Number);
      expect(Math.max(...channels) - Math.min(...channels)).toBeLessThanOrEqual(4);
      expect(icon).toBe(color);
      if (theme === 'system') expect(color).toBe(colors.get(scheme));
      else colors.set(scheme, color);
    }
  }
  expect(colors.get('light')).not.toBe(colors.get('dark'));
  await engine.click();
  await expect(page).toHaveURL(/\/models$/);
  await expect(page.getByRole('heading', { name: 'Models', exact: true })).toBeVisible();
});
