import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { createRef } from 'react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { DialogFixture } from '../tests/DialogFixture';
import { EmbeddedDialog, InlineTooltip } from './embedded';
import { Switch } from './Switch';
import { Tooltip, TooltipProvider } from './Tooltip';
import { ToastItem, ToastList } from './Toast';

beforeEach(() => {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe = vi.fn();
      unobserve = vi.fn();
      disconnect = vi.fn();
    },
  );
});

describe('Dialog', () => {
  it('关联标题和描述，Esc 关闭后返回本次打开的入口', async () => {
    const user = userEvent.setup();
    render(<DialogFixture />);
    for (const name of ['入口一', '入口二']) {
      const trigger = screen.getByRole('button', { name });
      await user.click(trigger);
      const dialog = screen.getByRole('dialog', { name: '模型目录' });
      expect(dialog).toHaveAccessibleDescription('选择服务器上的目录');
      expect(dialog).toContainElement(document.activeElement as HTMLElement);
      await user.keyboard('{Escape}');
      await waitFor(() => {
        expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
      });
      await waitFor(() => {
        expect(trigger).toHaveFocus();
      });
    }
  });

  it('Tab 和 Shift+Tab 不离开模态内容', async () => {
    const user = userEvent.setup();
    render(<DialogFixture />);
    await user.click(screen.getByRole('button', { name: '入口一' }));
    expect(screen.getByRole('button', { name: '关闭目录' })).toHaveFocus();
    await user.tab({ shift: true });
    expect(screen.getByRole('button', { name: '确认目录' })).toHaveFocus();
    await user.tab();
    expect(screen.getByRole('button', { name: '关闭目录' })).toHaveFocus();
  });

  it('支持业务显式指定异步打开前保存的焦点目标', async () => {
    const user = userEvent.setup();
    render(<DialogFixture explicitTarget />);
    await user.click(screen.getByRole('button', { name: '入口二' }));
    await user.click(screen.getByRole('button', { name: '关闭目录' }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: '入口一' })).toHaveFocus();
    });
  });
});

it('嵌入式弹窗不会因 ref 更换而重开，关闭时才读取返回焦点', () => {
  const showModal = vi.fn(function (this: HTMLDialogElement) {
    this.open = true;
  });
  const close = vi.fn();
  const onOpenChange = vi.fn();
  const dialog = (open: boolean, returnFocusRef: React.RefObject<HTMLElement | null>) => {
    const initialFocusRef = createRef<HTMLButtonElement>();
    return (
      <EmbeddedDialog
        open={open}
        title="模型目录"
        closeLabel="关闭目录"
        onOpenChange={onOpenChange}
        initialFocusRef={initialFocusRef}
        returnFocusRef={returnFocusRef}
      >
        <button
          type="button"
          ref={(button) => {
            initialFocusRef.current = button;
            // jsdom lacks modal methods. Stub only this dialog.
            const element = button?.closest('dialog');
            if (element) Object.assign(element, { showModal, close });
          }}
        >
          确认目录
        </button>
      </EmbeddedDialog>
    );
  };
  render(
    <>
      <button type="button">入口</button>
      <button type="button">新目标</button>
    </>,
  );
  const trigger = screen.getByText('入口');
  trigger.focus();
  const view = render(dialog(true, { current: trigger }));
  expect(screen.getByRole('dialog', { name: '模型目录' })).toBeInTheDocument();
  expect(screen.getByText('确认目录')).toHaveFocus();
  const target = createRef<HTMLElement>();
  view.rerender(dialog(true, target));
  expect(showModal).toHaveBeenCalledTimes(1);
  expect(close).not.toHaveBeenCalled();
  target.current = screen.getByText('新目标');
  fireEvent.click(screen.getByRole('button', { name: '关闭目录' }));
  expect(onOpenChange).toHaveBeenCalledWith(false);
  view.rerender(dialog(false, target));
  expect(close).toHaveBeenCalledTimes(1);
  expect(target.current).toHaveFocus();

  trigger.focus();
  view.rerender(dialog(true, { current: null }));
  view.unmount();
  expect(trigger).toHaveFocus();
});

describe('Switch', () => {
  it('暴露名称和受控状态，空格键触发更新且不提交表单', async () => {
    const user = userEvent.setup();
    const change = vi.fn();
    const submit = vi.fn((event: React.FormEvent) => {
      event.preventDefault();
    });
    const view = render(
      <form onSubmit={submit}>
        <Switch label="自动跟随" checked={false} onCheckedChange={change} />
      </form>,
    );
    await user.tab();
    await user.keyboard(' ');
    expect(change).toHaveBeenCalledWith(true);
    expect(submit).not.toHaveBeenCalled();
    view.rerender(<Switch label="自动跟随" checked onCheckedChange={change} />);
    expect(screen.getByRole('switch', { name: '自动跟随' })).toBeChecked();
  });

  it('禁用开关不触发设置更新', async () => {
    const user = userEvent.setup();
    const change = vi.fn();
    render(<Switch label="自动跟随" checked={false} onCheckedChange={change} disabled />);
    await user.click(screen.getByRole('switch', { name: '自动跟随' }));
    expect(change).not.toHaveBeenCalled();
  });
});

describe('Tooltip', () => {
  it('键盘聚焦原生按钮时显示提示，Esc 可关闭', async () => {
    const user = userEvent.setup();
    render(
      <TooltipProvider delayDuration={0}>
        <Tooltip content="重新生成回答">
          <button type="button" aria-label="重新生成">
            R
          </button>
        </Tooltip>
      </TooltipProvider>,
    );
    await user.tab();
    expect(await screen.findByRole('tooltip')).toHaveTextContent('重新生成回答');
    expect(screen.getByRole('button', { name: '重新生成' })).toHaveFocus();
    await user.keyboard('{Escape}');
    await waitFor(() => {
      expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();
    });
  });
});

it('内联提示通过 aria-describedby 为触发按钮提供描述', () => {
  render(
    <InlineTooltip content="重新生成回答">
      <button type="button">重试</button>
    </InlineTooltip>,
  );
  const button = screen.getByRole('button', { name: '重试' });
  expect(button).toHaveAttribute('aria-describedby', screen.getByRole('tooltip').id);
  expect(button).toHaveAccessibleDescription('重新生成回答');
});

it('通知重渲染时保留原倒计时，到期仅调用最新的内联回调', () => {
  vi.useFakeTimers();
  try {
    const toast = {
      id: 'job',
      revision: 2,
      type: 'info',
      message: 'Saved',
      duration: 1000,
    } as const;
    const dismiss = vi.fn<(label: string, id: string, revision?: number) => void>();
    const item = (label: string) => (
      <ToastItem toast={toast} onDismiss={(id, revision) => dismiss(label, id, revision)} />
    );
    const view = render(item('first'));
    vi.advanceTimersByTime(600);
    view.rerender(item('latest'));
    vi.advanceTimersByTime(399);
    expect(dismiss).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(dismiss).toHaveBeenCalledWith('latest', 'job', 2);
    vi.advanceTimersByTime(1000);
    expect(dismiss).toHaveBeenCalledTimes(1);
  } finally {
    vi.useRealTimers();
  }
});

it('悬停暂停倒计时，重复移出和卸载不会留下计时器', () => {
  vi.useFakeTimers();
  try {
    const dismiss = vi.fn();
    const view = render(
      <ToastItem
        toast={{ id: 'job', revision: 1, type: 'info', message: 'Saved', duration: 3000 }}
        onDismiss={dismiss}
      />,
    );
    const toast = screen.getByRole('status');
    vi.advanceTimersByTime(1200);
    fireEvent.mouseEnter(toast);
    vi.advanceTimersByTime(5000);
    fireEvent.mouseLeave(toast);
    fireEvent.mouseLeave(toast);
    expect(vi.getTimerCount()).toBe(1);
    vi.advanceTimersByTime(1799);
    expect(dismiss).not.toHaveBeenCalled();
    view.unmount();
    vi.advanceTimersByTime(3000);
    expect(dismiss).not.toHaveBeenCalled();
  } finally {
    vi.useRealTimers();
  }
});

it('provides the notification id and revision to the host on dismissal', async () => {
  const user = userEvent.setup();
  const onDismiss = vi.fn();
  render(
    <ToastList
      label="Notifications"
      dismissLabel="Dismiss"
      toasts={[{ id: 'job', revision: 2, message: 'Saved', type: 'success' }]}
      onDismiss={onDismiss}
    />,
  );
  expect(screen.getByRole('region', { name: 'Notifications' })).toHaveTextContent('Saved');
  await user.click(screen.getByRole('button', { name: 'Dismiss' }));
  expect(onDismiss).toHaveBeenCalledWith('job', 2);
});
