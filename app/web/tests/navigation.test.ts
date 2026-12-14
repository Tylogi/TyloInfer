
import { describe, expect, it } from 'vitest';
import {
  dashboardPath,
  isStudioPath,
  labPath,
  normalizeStudioPath,
  resolveStudioLocation,
} from '../navigation';

describe('Studio 页面路由', () => {
  it.each([
    ['/', 'dashboard', 'overview'],
    ['/inference', 'dashboard', 'overview'],
    ['/chat', 'dashboard', 'chat'],
    ['/chat/', 'dashboard', 'chat'],
    ['/models', 'dashboard', 'models'],
    ['/runtime', 'dashboard', 'connections'],
    ['/resources', 'dashboard', 'cache'],
    ['/logs', 'dashboard', 'logs'],
    ['/model-hub', 'lab', 'models'],
    ['/analysis', 'lab', 'analysis'],
    ['/versions', 'versions', 'overview'],
  ])('解析深链接 %s', (path, view, page) => {
    expect(isStudioPath(path)).toBe(true);
    const location = resolveStudioLocation(path);
    expect(location.view).toBe(view);
    expect(view === 'lab' ? location.labPage : location.dashboardPage).toBe(page);
  });

  it('生成的业务路径可回读，兼容尾部斜杠', () => {
    expect(resolveStudioLocation(`${dashboardPath('connections')}/`).dashboardPage).toBe(
      'connections',
    );
    expect(resolveStudioLocation(`${labPath('analysis')}///`).labPage).toBe('analysis');
    expect(normalizeStudioPath('/')).toBe('/');
  });

  it('未知地址不会被视为业务页面', () => {
    expect(isStudioPath('/agent/')).toBe(false);
    expect(isStudioPath('/applications/')).toBe(false);
    expect(isStudioPath('/settings')).toBe(false);
    expect(isStudioPath('/missing')).toBe(false);
    expect(isStudioPath('/quantization')).toBe(false);
    expect(isStudioPath('/quantization/')).toBe(false);
    expect(isStudioPath('/chat/extra')).toBe(false);
  });
});
