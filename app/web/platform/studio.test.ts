import { expect, it, vi } from 'vitest';
import { isStudio, studioCustomTitlebar, studioWindowControls } from './studio';

it('keeps native controls optional and delegates titlebar detection to the desktop bridge', async () => {
  expect(isStudio()).toBe(false);
  expect(studioWindowControls()).toBeUndefined();
  expect(await studioCustomTitlebar()).toBe(false);
  const bridge = {
    studioCustomTitlebar: vi.fn(() => Promise.resolve(true)),
    windowMinimize: vi.fn(),
  };
  vi.stubGlobal('tyloinferStudio', bridge);
  expect(isStudio()).toBe(true);
  expect(await studioCustomTitlebar()).toBe(true);
  await studioWindowControls()?.windowMinimize();
  expect(bridge.windowMinimize).toHaveBeenCalledOnce();
});
