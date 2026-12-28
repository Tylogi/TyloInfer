import { itemAt } from '../tests/itemAt.ts';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { Dialog } from '@ui/primitives/Dialog';
import { ToastContainer } from './ToastContainer';
import { toast, useToastStore } from '../stores/toastStore';

describe('Toast', () => {
  beforeEach(() => {
    useToastStore.getState().clearToasts();
  });

  it('does not dismiss a settings dialog when closing a notification outside its portal', async () => {
    const onOpenChange = vi.fn();
    render(
      <>
        <Dialog open title="模型目录" closeLabel="关闭" onOpenChange={onOpenChange}>
          <input aria-label="目录路径" />
        </Dialog>
        <ToastContainer />
      </>,
    );
    act(() => {
      toast.success('Saved');
    });
    const close = document.querySelector<HTMLButtonElement>('.studio-toast-close')!;
    await new Promise((resolve) => setTimeout(resolve, 0));
    fireEvent.pointerDown(close, { pointerType: 'mouse', button: 0 });
    fireEvent.click(close);
    await waitFor(() => {
      expect(document.querySelector('.studio-toast-container')).toBeNull();
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(onOpenChange).not.toHaveBeenCalled();
    expect(screen.getByRole('dialog', { name: '模型目录' })).toBeInTheDocument();
  });

  it('展示错误与成功通知，支持无障碍语义和手动关闭', async () => {
    const user = userEvent.setup();
    render(<ToastContainer />);

    expect(screen.queryByRole('region', { name: '通知提示' })).not.toBeInTheDocument();

    toast.error('模型加载失败', { title: '错误' });
    toast.success('配置已保存');

    expect(await screen.findByRole('alert')).toHaveTextContent('模型加载失败');
    expect(screen.getByText('错误')).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent('配置已保存');

    const closeButtons = screen.getAllByRole('button', { name: '关闭通知' });
    expect(closeButtons).toHaveLength(2);

    await user.click(itemAt(closeButtons, 0));
    await waitFor(() => {
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });
    expect(screen.getByRole('status')).toHaveTextContent('配置已保存');
  });

  it('到达 duration 时自动销毁通知', () => {
    vi.useFakeTimers();
    render(<ToastContainer />);

    act(() => {
      toast.info('临时提示', { duration: 1500 });
    });
    expect(screen.getByRole('status')).toHaveTextContent('临时提示');

    act(() => {
      vi.advanceTimersByTime(1600);
    });
    expect(screen.queryByRole('status')).not.toBeInTheDocument();

    vi.useRealTimers();
  });

  it('同 ID 替换后重新计时，旧版本关闭回调不能移除新通知', () => {
    vi.useFakeTimers();
    render(<ToastContainer />);

    act(() => {
      toast.info('旧提示', { id: 'replaceable', duration: 1000 });
    });
    const oldRevision = itemAt(useToastStore.getState().toasts, 0).revision;
    act(() => {
      vi.advanceTimersByTime(900);
    });

    act(() => {
      toast.info('新提示', { id: 'replaceable', duration: 1000 });
    });
    expect(itemAt(useToastStore.getState().toasts, 0).revision).not.toBe(oldRevision);

    act(() => {
      vi.advanceTimersByTime(200);
      useToastStore.getState().dismissToast('replaceable', oldRevision);
    });
    expect(screen.getByRole('status')).toHaveTextContent('新提示');

    act(() => {
      vi.advanceTimersByTime(800);
    });
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
    vi.useRealTimers();
  });
});
