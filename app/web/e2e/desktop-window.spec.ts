import { expect, test, type Page } from '@playwright/test';
import { mockStudioServer } from './mockServer';

async function windowsBridge(page: Page) {
  await page.addInitScript(() => {
    const state = {
      maximized: false,
      minimized: false,
      closed: false,
      theme: null as string | null,
    };
    Object.assign(window, {
      __TYLOINFER_WINDOW_TEST__: state,
      tyloinferStudio: {
        async studioCustomTitlebar() {
          return true;
        },
        async studioStatus() {
          return {
            config: { mode: 'local', remote_url: location.origin, local_service_port: 5187 },
            service_url: location.origin,
            reachable: true,
            managed_pid: null,
          };
        },
        async studioCredentialGet() {
          return '';
        },
        async studioUpdateStatus() {
          return {
            current_version: '0.4.0',
            current_release: false,
            platform_supported: false,
            automatic_check: false,
            automatic_download: false,
            update_available: false,
            releases_page: 'https://github.com/Tylogi/TyloInfer/releases',
            releases: [],
            installed_versions: [],
          };
        },
        async windowIsMaximized() {
          return state.maximized;
        },
        async windowMinimize() {
          state.minimized = true;
        },
        async windowToggleMaximize() {
          state.maximized = !state.maximized;
        },
        async windowClose() {
          state.closed = true;
        },
        async windowSetTheme(theme: string) {
          state.theme = theme;
        },
        onWindowMaximizedChanged() {
          return () => {};
        },
      },
    });
  });
}

for (const theme of ['light', 'dark'] as const) {
  test(`Windows frame follows the ${theme} panel and leaves the workspace within the viewport`, async ({
    page,
  }, testInfo) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await mockStudioServer(page, { theme });
    await windowsBridge(page);
    await page.goto('/');
    const titlebar = page.getByRole('banner', { name: 'Window title bar' });
    await expect(titlebar).toBeVisible();
    await expect(page.locator('.app-shell')).toBeVisible();
    await expect(titlebar).toHaveCSS(
      'background-color',
      theme === 'dark' ? 'rgb(28, 29, 33)' : 'rgb(238, 240, 243)',
    );
    await expect(page.locator('.app-shell')).toHaveCSS('height', '864px');
    await expect
      .poll(() => page.evaluate(() => Reflect.get(window, '__TYLOINFER_WINDOW_TEST__').theme))
      .toBe(theme);
    await page.screenshot({ path: testInfo.outputPath(`windows-frame-${theme}.png`) });
    await page.getByRole('button', { name: 'Maximize', exact: true }).click();
    await expect(page.getByRole('button', { name: 'Restore window' })).toBeVisible();
    await page.getByRole('button', { name: 'Restore window' }).click();
    await expect(page.getByRole('button', { name: 'Maximize', exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Minimize', exact: true }).click();
    expect(
      await page.evaluate(() => Reflect.get(window, '__TYLOINFER_WINDOW_TEST__').minimized),
    ).toBe(true);
    await page.getByRole('button', { name: 'Close window' }).click();
    expect(await page.evaluate(() => Reflect.get(window, '__TYLOINFER_WINDOW_TEST__').closed)).toBe(
      true,
    );
  });
}

test('browser windows keep the original layout without desktop controls', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await mockStudioServer(page);
  await page.goto('/');
  await expect(page.locator('.app-shell')).toBeVisible();
  await expect(page.locator('.desktop-titlebar')).toHaveCount(0);
  await expect(page.locator('.app-shell')).toHaveCSS('height', '900px');
});
