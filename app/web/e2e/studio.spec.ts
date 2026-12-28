import { expect, test, type Page } from '@playwright/test';
import { postData, mockStudioServer, checkpoint, localModel } from './mockServer';
import { download, mockRepository, mockTransfer } from './catalogFixtures';
import { device, memory, GiB } from './resourceFixtures';
import { openModelSettings } from './modelSettings';

for (const language of ['zh', 'en'] as const) {
  test(`compact tool navigation keeps labels aligned (${language})`, async ({ page }, testInfo) => {
    await mockStudioServer(page, { language: language === 'zh' ? 'zh-CN' : 'en' });
    await page.goto('/inference');
    await expect(page.locator('main h1')).toBeVisible();
    if (testInfo.project.name === 'mobile') {
      await page
        .getByRole('button', { name: language === 'zh' ? '打开侧栏' : 'Open sidebar' })
        .click();
    }
    const sidebar = page.locator('#studio-sidebar');
    const nav = sidebar.getByRole('navigation', {
      name: language === 'zh' ? '推理导航' : 'Inference navigation',
    });
    await expect(nav.getByRole('button')).toHaveCount(8);
    await expect(
      nav.getByRole('button', { name: language === 'zh' ? '概览' : 'Overview', exact: true }),
    ).toHaveAttribute('aria-current', 'page');
    await expect(
      nav.getByRole('button', { name: language === 'zh' ? '分析' : 'Analysis', exact: true }),
    ).toBeVisible();
    await expect(
      sidebar.getByRole('button', {
        name: language === 'zh' ? '新建会话' : 'New session',
        exact: true,
      }),
    ).toHaveCount(0);
    expect((await sidebar.boundingBox())!.width).toBeCloseTo(200, 3);
    for (const button of await sidebar.locator('button').all()) {
      expect(await button.evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(
        true,
      );
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
    await sidebar.screenshot({ path: testInfo.outputPath(`compact-sidebar-${language}.png`) });
  });
}

test('resource telemetry and service profiles have separate responsive homes', async ({
  page,
}, testInfo) => {
  await mockStudioServer(page);
  let samples = 0;
  await page.route('**/api/resources/monitor', (route) =>
    route.fulfill({
      json: {
        sampledAt: Date.now(),
        intervalMs: 2000,
        cpuPercent: ++samples === 1 ? 36 : 43,
        gpuPercent: { '0': 24 },
      },
    }),
  );
  await page.goto('/resources');
  await expect(page.getByText('Resource monitoring', { exact: true })).toBeVisible();
  await expect(page.getByRole('meter', { name: 'CPU: Test CPU 8C' })).toHaveAttribute(
    'aria-valuenow',
    '36',
  );
  await expect(page.getByRole('meter', { name: 'GPU 0: Test GPU' })).toBeVisible();
  await expect(page.getByRole('meter', { name: 'CPU: Test CPU 8C' })).toHaveAttribute(
    'aria-valuenow',
    '43',
  );
  await expect(page.getByText('Runtime profiles', { exact: true })).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page
    .locator('.resource-monitor-panel')
    .screenshot({ path: testInfo.outputPath('resource-monitor.png') });
  await page.goto('/runtime');
  await expect(page.getByRole('heading', { name: 'Service', exact: true })).toBeVisible();
  await expect(page.getByText('Runtime profiles', { exact: true })).toHaveCount(0);
  await expect(page.getByText('Resource monitoring', { exact: true })).toHaveCount(0);
  await page.goto('/resources');
  await expect(page.getByRole('meter', { name: 'CPU: Test CPU 8C' })).toHaveAttribute(
    'aria-valuenow',
    '43',
  );
});

async function navigateClient(page: Page, path: string) {
  await page.evaluate((next) => {
    window.history.pushState(null, '', next);
    window.dispatchEvent(new PopStateEvent('popstate'));
  }, path);
}

test('服务页不再包含旧聊天设置和可执行文件入口', async ({ page }) => {
  await mockStudioServer(page);
  await page.goto('/runtime');
  await expect(page.getByText('Runtime executable', { exact: true })).toHaveCount(0);
  await expect(page.getByRole('textbox', { name: 'System prompt' })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Alias mapping' })).toBeEnabled();
  await page.getByRole('tab', { name: 'Cache', exact: true }).click();
  await expect(page.getByText(/\/data\/prefix-cache/)).toBeVisible();
});

test('每个模型独立保存上下文、精度和设备设置', async ({ page }) => {
  const state = await mockStudioServer(page, {
    models: [localModel('Model A', 'a'), localModel('Model B', 'b')],
  });
  const dialog = await openModelSettings(page, 'Model A');
  await dialog.getByRole('region').getByRole('spinbutton').fill('8192');
  await dialog.getByRole('region').getByRole('combobox').selectOption('4');
  await dialog.getByRole('tab').last().click();
  await dialog.getByRole('combobox', { name: 'Compute device' }).selectOption('0');
  await dialog.getByRole('button', { name: 'Save settings' }).click();
  await expect
    .poll(() => state.writes.filter((w) => w.path.endsWith('/configuration')))
    .toMatchObject([
      {
        path: '/api/models/a/configuration',
        body: { contextSize: 8192, kvQuantizationBits: 4, deviceIds: ['0'] },
      },
    ]);
  const other = await openModelSettings(page, 'Model B');
  await expect(other.getByRole('region').getByRole('spinbutton')).toHaveValue('');
  await expect(other.getByRole('region').getByRole('combobox')).toHaveValue('automatic');
  expect(state.writes.some((w) => w.path.startsWith('/api/models/b/configuration'))).toBe(false);
});

test('网页服务拒绝无效端口，保留当前连接', async ({ page }) => {
  const state = await mockStudioServer(page);
  await page.goto('/runtime');
  const port = page.getByRole('spinbutton', { name: 'OpenAI port' });
  await expect(port).toHaveValue('8090');
  for (const value of ['0', '65536', '-1']) {
    await port.fill(value);
    await port.blur();
    await expect(page.getByText('http://127.0.0.1:8090/v1', { exact: true })).toBeVisible();
    expect(state.writes.some((w) => w.path === '/api/server/listener')).toBe(false);
  }
});

test('模型列表按架构显示标识，操作按钮不越界', async ({ page }) => {
  const models = [
    localModel('Qwen3.5-9B', 'q'),
    localModel('DeepSeek-V4.1-Flash', 'd', GiB, 'deepseek_v41_text'),
    localModel('MiniCPM-4B', 'm', GiB, 'minicpm'),
  ];
  await mockStudioServer(page, { models });
  await page.goto('/models');
  await expect(page.locator('.model-row')).toHaveCount(3);
  for (const model of models) {
    const row = page.locator('.model-row').filter({ hasText: model.name });
    const mark = row.locator('.model-vendor-mark');
    await expect(mark).toBeVisible();
    await expect(mark).toHaveCSS('border-top-width', '0px');
    const box = (await row.locator('.model-row-actions').boundingBox())!;
    expect(box.x + box.width).toBeLessThanOrEqual(page.viewportSize()!.width);
  }
});

test('模型下载按内存架构分列容量和带宽', async ({ page }) => {
  const hw = device(false);
  await mockStudioServer(page, { hardware: hw });
  await page.goto('/model-hub');
  const pools = page.locator('.detected-memory-pool');
  await expect(pools).toHaveCount(2);
  await expect(pools.first()).toContainText('128 GiB RAM');
  await expect(pools.last()).toContainText('24 GiB VRAM');
  for (const pool of await pools.all()) await expect(pool).toContainText('Bandwidth unavailable');
  Object.assign(hw, device(true));
  await page.reload();
  await expect(pools).toHaveCount(1);
  await expect(pools.first()).toContainText('128 GiB');
});

test('注册资产显示文件总大小', async ({ page }) => {
  await mockStudioServer(page, {
    models: [localModel('Model A', 'a', 3 * GiB), localModel('Model B', 'b', 8 * GiB)],
  });
  await page.goto('/models');
  await expect(page.locator('.model-library-summary strong')).toHaveText(['0', '2', '11 GiB']);
  await expect(page.locator('.model-row').filter({ hasText: 'Model A' })).toContainText('3 GiB');
  await expect(page.locator('.model-row').filter({ hasText: 'Model B' })).toContainText('8 GiB');
});

test('下载来源和元数据使用一致的字体，正文与标签有区分', async ({ page }) => {
  await mockStudioServer(page);
  await page.goto('/model-hub');
  const grid = page.locator('.model-metadata-grid');
  await expect(grid).toBeVisible();
  const label = grid.locator('dt').first();
  const value = grid.locator('dd').first();
  await expect(value).toHaveCSS(
    'font-family',
    await label.evaluate((e) => getComputedStyle(e).fontFamily),
  );
  expect(await label.evaluate((e) => getComputedStyle(e).color)).not.toEqual(
    await value.evaluate((e) => getComputedStyle(e).color),
  );
  await expect(page.getByRole('combobox', { name: 'Download source' })).toBeEnabled();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test('运行资源按模型分段，端点包含 v1', async ({ page }) => {
  await mockStudioServer(page, {
    runtime: memory,
    models: [checkpoint, { ...checkpoint, name: 'Model B', id: 'b' }],
  });
  await page.goto('/inference');
  await expect(page.locator('.runtime-endpoint')).toContainText('/v1');
  await expect(page.locator('.memory-model-legend i')).toHaveCount(2);
  const bars = page.locator('[data-tier="weights"] .memory-tier-track > span');
  await expect(bars).toHaveCount(2);
  expect(
    new Set(
      await bars.evaluateAll((nodes) =>
        nodes.map((node) => getComputedStyle(node).backgroundColor),
      ),
    ).size,
  ).toBe(1);
  await expect(page.locator('.overview-api-entry code')).toHaveCount(3);
});

async function holdModelLoad(page: Page) {
  const model = localModel('Loading fixture', 'loading');
  await mockStudioServer(page, { models: [model] });
  let release!: () => void;
  const wait = new Promise<void>((resolve) => {
    release = resolve;
  });
  const loadProgress = { phase: 'layers', completed: 2, total: 8 };
  await page.route('**/api/models/loading/load', async (route) => {
    await wait;
    return route.fulfill({ json: { ...model, state: 'loaded' } });
  });
  await page.route('**/api/models/loading', (route) =>
    route.fulfill({ json: { ...model, state: 'loading', loadProgress } }),
  );
  await page.goto('/models');
  await page.getByRole('button', { name: 'Load', exact: true }).click();
  return { release, loadProgress };
}

test('模型加载条显示实际层数和完成比例', async ({ page }) => {
  const load = await holdModelLoad(page);
  try {
    const progress = page.getByRole('progressbar', { name: /load progress/ });
    await expect(progress).toHaveAttribute('aria-valuenow', '25');
    load.loadProgress.completed = 6;
    await expect(progress).toHaveAttribute('aria-valuenow', '75');
    await expect(progress).toHaveAttribute('aria-valuetext', /6 \/ 8/);
  } finally {
    load.release();
  }
});

test('模型加载时离开页面再返回，仍可看到进度', async ({ page }) => {
  const load = await holdModelLoad(page);
  try {
    await expect(page.locator('.model-load-progress')).toBeVisible();
    await navigateClient(page, '/resources');
    await expect(page.locator('.resource-monitor-panel')).toBeVisible();
    load.loadProgress.completed = 4;
    await navigateClient(page, '/models');
    await expect(page.getByRole('progressbar', { name: /load progress/ })).toHaveAttribute(
      'aria-valuenow',
      '50',
    );
  } finally {
    load.release();
  }
});

test('下载事件流中断后切页返回仍同步进度', async ({ page }) => {
  await mockStudioServer(page);
  const job = download();
  await mockTransfer(page, job);
  await page.goto('/model-hub');
  await page.getByRole('tab', { name: 'Download queue' }).click();
  const progress = page.getByRole('progressbar', { name: 'Download progress' });
  await expect(progress).toHaveAttribute('value', '0.125');
  await navigateClient(page, '/inference');
  await expect(page.locator('.runtime-hero')).toBeVisible();
  job.bytesDownloaded = 4096;
  job.updatedAt = new Date().toISOString();
  await navigateClient(page, '/model-hub');
  await page.getByRole('tab', { name: 'Download queue' }).click();
  await expect(progress).toHaveAttribute('value', '0.5');
});

test('页面按需请求自己的资源，概览不预载其他业务列表', async ({ page }) => {
  const state = await mockStudioServer(page);
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/inference');
  await expect(page.getByRole('heading', { name: 'Overview', exact: true })).toBeVisible();
  for (const path of [
    'sessions',
    'datasets',
    'datasets/catalog',
    'evaluations',
    'evaluations/tools',
    'profiles',
    'nodes',
    'downloads/directory',
  ]) {
    expect(state.requests).not.toContain(`GET /api/${path}`);
  }
  const routes = [
    ['/model-hub', null],
    ['/versions', null],
    ['/runtime', null],
    ['/resources', '/api/resources/monitor'],
    ['/logs', '/api/models/instance-1/logs'],
  ] as const;
  for (const [path, endpoint] of routes) {
    await navigateClient(page, path);
    await expect(page.locator('main h1')).toBeVisible();
    if (endpoint) await expect.poll(() => state.requests.includes(`GET ${endpoint}`)).toBe(true);
    if (path === '/runtime') {
      expect(state.requests).not.toContain('GET /api/nodes');
      await page.getByRole('tab', { name: 'Advanced', exact: true }).click();
      await expect.poll(() => state.requests.includes('GET /api/nodes')).toBe(true);
    }
    if (path === '/versions') expect(state.requests).not.toContain('GET /api/presets');
  }
  expect(errors).toEqual([]);
  expect(state.unexpected).toEqual([]);
});

test('下载操作留在模型页，任务进入下载队列', async ({ page }) => {
  await mockStudioServer(page);
  await mockRepository(page, ['model-Q4_K_M.gguf']);
  const job = download();
  const writes: unknown[] = [];
  await page.route('**/api/downloads', (route) => {
    if (route.request().method() === 'GET')
      return route.fulfill({ json: { downloads: writes.length ? [job] : [] } });
    writes.push(postData(route.request()).files);
    return route.fulfill({ json: job });
  });
  await page.route('**/api/downloads/transfer', (route) => route.fulfill({ json: job }));
  await page.goto('/model-hub');
  await page.locator('.model-variant button').first().click();
  await expect(page.locator('.download-circle-count')).toHaveText('1');
  expect(writes).toEqual([['model-Q4_K_M.gguf']]);
  await expect(page.getByRole('tab', { name: 'Recommended models' })).toHaveAttribute(
    'aria-selected',
    'true',
  );
  await page.locator('.download-circle').click();
  await expect(page.getByRole('tab', { name: 'Download queue' })).toHaveAttribute(
    'aria-selected',
    'true',
  );
  await expect(page.getByRole('progressbar', { name: 'Download progress' })).toBeVisible();
});

test('路由导航及模型目录弹窗键盘焦点', async ({ page }, testInfo) => {
  const state = await mockStudioServer(page);
  await page.goto('/models');
  const addModel = page.getByRole('button', { name: 'Add model', exact: true }).first();
  await expect(addModel).toBeEnabled();
  await addModel.click();
  const dialog = page.getByRole('dialog', { name: 'Choose model folder' });
  await expect(dialog).toBeVisible();
  await page.keyboard.press('Tab');
  expect(await dialog.evaluate((element) => element.contains(document.activeElement))).toBe(true);
  await page.screenshot({ path: testInfo.outputPath('model-dialog.png'), fullPage: true });
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(addModel).toBeFocused();
  if (testInfo.project.name === 'mobile')
    await page.getByRole('button', { name: 'Open sidebar', exact: true }).click();
  await page
    .locator('#studio-sidebar')
    .getByRole('button', { name: 'Overview', exact: true })
    .click();
  await expect(page).toHaveURL('/inference');
  await expect(page.getByRole('heading', { name: 'Overview', exact: true })).toBeVisible();
  await expect(page.locator('.sidebar')).not.toHaveClass(/open/);
  await expect(page.getByRole('main')).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
    true,
  );
  expect(state.unexpected).toEqual([]);
  await page.screenshot({
    path: testInfo.outputPath('overview.png'),
    fullPage: true,
    animations: 'disabled',
  });
});

test('明暗主题的页面内容保持在工作区内且可滚动访问', async ({ page }, testInfo) => {
  const state = await mockStudioServer(page);
  await mockRepository(page, ['model-Q3_K_M.gguf', 'model-Q4_K_M.gguf', 'model-Q5_K_M.gguf']);
  const routes = [
    ['/inference', 'Overview'],
    ['/models', 'Models'],
    ['/runtime', 'Service'],
    ['/model-hub', 'Model downloads'],
  ] as const;
  for (const theme of ['light', 'dark']) {
    await page.goto('/inference');
    await page
      .locator('#dashboard-overview .appearance-controls')
      .getByRole('button', { name: theme === 'light' ? 'Light' : 'Dark', exact: true })
      .click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
    for (const [path, title] of routes) {
      await navigateClient(page, path);
      await expect(page.getByRole('heading', { name: title, exact: true })).toBeVisible();
      if (path === '/model-hub') {
        await expect(page.locator('.model-detail-panel')).toBeVisible();
        await expect(page.locator('.model-variant')).toHaveCount(3);
      }
      const layout = await page.locator('.dashboard-view').evaluate((element) => ({
        width: element.clientWidth,
        scrollWidth: element.scrollWidth,
        height: element.clientHeight,
        bottom: element.getBoundingClientRect().bottom,
        viewport: window.innerHeight,
      }));
      expect(layout.scrollWidth).toBeLessThanOrEqual(layout.width + 1);
      expect(layout.height).toBeGreaterThan(0);
      expect(layout.bottom).toBeLessThanOrEqual(layout.viewport + 1);
      await page.screenshot({
        path: testInfo.outputPath(`${title.replaceAll(' ', '-')}-${theme}.png`),
        fullPage: true,
        animations: 'disabled',
      });
    }
  }
  expect(state.unexpected).toEqual([]);
});
