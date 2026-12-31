import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { OptimizationServices } from '@contracts/services';
import { OptimizationPackagesView } from './OptimizationPackagesView';

const tr = (zh: string) => zh;
function services() {
  return {
    optimizations: vi.fn<OptimizationServices<AbortSignal>['optimizations']>().mockResolvedValue({
      backend: 'cuda',
      data: [
        {
          id: 'qwen4',
          installed: true,
          installed_version: '1.0',
          available_version: '1.1',
          compatible: true,
          enabled: true,
          loaded: false,
        },
      ],
    }),
    installOptimization: vi
      .fn<OptimizationServices<AbortSignal>['installOptimization']>()
      .mockResolvedValue({ id: 'install', status: 'queued' }),
    configureOptimization: vi
      .fn<OptimizationServices<AbortSignal>['configureOptimization']>()
      .mockResolvedValue({ enabled: false }),
    optimizationJob: vi
      .fn<OptimizationServices<AbortSignal>['optimizationJob']>()
      .mockResolvedValue({ id: 'install', status: 'succeeded' }),
  } satisfies OptimizationServices<AbortSignal>;
}

it('updates the server before reporting a saved package preference', async () => {
  const api = services();
  let finish: (() => void) | undefined;
  api.configureOptimization.mockImplementation(
    () =>
      new Promise((resolve) => {
        finish = () => {
          resolve({ enabled: false });
        };
      }),
  );
  render(<OptimizationPackagesView services={api} tr={tr} />);
  const toggle = await screen.findByRole('switch', { name: '启用 qwen4' });
  fireEvent.click(toggle);
  expect(api.configureOptimization).toHaveBeenCalledWith('qwen4', false, expect.any(AbortSignal));
  expect(screen.queryByText('已保存。下次加载模型时生效。')).not.toBeInTheDocument();
  expect(screen.getByRole('switch', { name: '启用 qwen4' })).toBeDisabled();
  finish!();
  await screen.findByText('已保存。下次加载模型时生效。');
});

it('waits for the install job and restores progress after the page is reopened', async () => {
  const api = services();
  api.optimizations.mockResolvedValue({
    backend: 'cuda',
    data: [],
    active_install: { id: 'install', status: 'running', progress: 0.4 },
  });
  render(<OptimizationPackagesView services={api} tr={tr} mode="download" />);
  const progress = await screen.findByRole('progressbar');
  expect(progress).toHaveAttribute('value', '0.4');
  expect(screen.getByRole('button', { name: '检查可用版本' })).toBeDisabled();
  await waitFor(
    () => {
      expect(api.optimizationJob).toHaveBeenCalled();
    },
    { timeout: 2500 },
  );
  await screen.findByText('安装完成。重新加载模型后启用。');
});

it('keeps loaded package updates disabled in downloads', async () => {
  const api = services();
  api.optimizations.mockResolvedValue({
    backend: 'cuda',
    data: [
      {
        id: 'qwen4',
        installed: true,
        installed_version: '1.0',
        available_version: '1.1',
        compatible: true,
        enabled: true,
        loaded: true,
      },
    ],
  });
  render(<OptimizationPackagesView services={api} tr={tr} mode="download" />);
  expect(await screen.findByRole('button', { name: '更新' })).toBeDisabled();
  expect(screen.queryByRole('switch')).not.toBeInTheDocument();
});

it('starts one install on an explicit click and does not retry a rejected write', async () => {
  const api = services();
  api.installOptimization.mockRejectedValue(new Error('Download rejected'));
  render(<OptimizationPackagesView services={api} tr={tr} mode="download" />);
  fireEvent.click(await screen.findByRole('button', { name: '更新' }));
  await screen.findByText('Download rejected');
  expect(api.installOptimization).toHaveBeenCalledTimes(1);
});

it('offers management and navigation without downloads or remote checks on the service page', async () => {
  const api = services();
  const onDownload = vi.fn();
  render(<OptimizationPackagesView services={api} tr={tr} onDownload={onDownload} />);
  expect(await screen.findByRole('switch', { name: '启用 qwen4' })).toBeEnabled();
  expect(screen.queryByRole('button', { name: '更新' })).not.toBeInTheDocument();
  expect(screen.queryByRole('button', { name: '检查可用版本' })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: '下载与更新' }));
  expect(onDownload).toHaveBeenCalledOnce();
  expect(api.optimizations).toHaveBeenCalledExactlyOnceWith(false, expect.any(AbortSignal));
  expect(api.installOptimization).not.toHaveBeenCalled();
});
