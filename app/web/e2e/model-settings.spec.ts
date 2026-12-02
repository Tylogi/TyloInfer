import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';

test('model configuration saves context, KV, devices and prefix budgets on one model', async ({page}) => {
  const state = await mockStudioServer(page);
  await page.goto('/models');
  await page.getByRole('button',{name:'Configure',exact:true}).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByLabel('Context length',{exact:true}).fill('16384');
  await dialog.getByLabel('KV GPU budget (MiB)',{exact:true}).fill('512');
  await dialog.getByLabel('GPU devices',{exact:true}).fill('0,1');
  await dialog.getByRole('combobox',{name:'KV quantization bits',exact:true}).selectOption('4');
  await dialog.getByLabel('YaRN context extension',{exact:true}).check();
  await dialog.getByRole('button',{name:'Apply configuration',exact:true}).click();
  await expect.poll(()=>state.writes.find(item=>item.path.endsWith('/configuration'))?.body).toMatchObject({contextSize:16384,kvGpuBudgetBytes:512*1048576,deviceIds:['0','1'],kvQuantizationBits:4,yarn:true});
  await dialog.getByRole('button',{name:'Close',exact:true}).click();
  await expect(page.getByRole('button',{name:'Configure',exact:true})).toBeFocused();
  expect(state.requests.some(item=>item.includes('/jobs'))).toBe(false);
});

test('load and unload act on a model and deletion confirms exact files', async ({page}) => {
  const state = await mockStudioServer(page);
  await page.goto('/models');
  await page.getByRole('button',{name:'Unload',exact:true}).click();
  await expect(page.getByRole('button',{name:'Load',exact:true})).toBeEnabled();
  await page.getByRole('button',{name:'Load',exact:true}).click();
  await expect(page.getByRole('button',{name:'Unload',exact:true})).toBeEnabled();
  await page.getByRole('button',{name:'Unload',exact:true}).click();
  await page.getByRole('button',{name:'Delete files',exact:true}).click();
  const dialog=page.getByRole('dialog');
  await expect(dialog).toContainText('/models/model.tq');
  await dialog.getByRole('button',{name:'Permanently delete listed files',exact:true}).click();
  await expect(page.getByText('No models found. Register an existing model or download one.')).toBeVisible();
  expect(state.writes.find(item=>item.method==='DELETE')?.body).toEqual({token:'deletion-token'});
});
