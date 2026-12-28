import { setApiServerInstance } from '../../api/client';
import { itemAt } from '../../tests/itemAt.ts';

import { act, render, screen } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { mediaApi } from '../../api/media';
import {
  ChatAttachmentsProvider,
  useChatAttachmentActions,
  useChatAttachmentList,
} from './ChatAttachmentsProvider';
import { useConversationStore } from './state/conversationStore';

const revoke = vi.fn<typeof URL.revokeObjectURL>();
const runtime = vi.hoisted(() => ({ connectionRevision: 1 }));
vi.mock('../../app/RuntimeProvider', () => ({ useRuntime: () => runtime }));

beforeEach(() => {
  vi.restoreAllMocks();
  useConversationStore.getState().reset();
  useConversationStore.getState().setActiveId('session-a');
  runtime.connectionRevision = 1;
  URL.createObjectURL = vi.fn(() => 'blob:preview');
  URL.revokeObjectURL = revoke;
});

it('上传失败时保留原附件，供下一次发送重试', async () => {
  vi.spyOn(mediaApi, 'uploadMedia').mockRejectedValueOnce(new Error('upload failed'));
  let actions!: ReturnType<typeof useChatAttachmentActions>;
  function Consumer() {
    actions = useChatAttachmentActions();
    const attachments = useChatAttachmentList();
    return <span>{attachments.length}</span>;
  }
  render(
    <ChatAttachmentsProvider>
      <Consumer />
    </ChatAttachmentsProvider>,
  );
  const file = new File(['text'], 'notes.txt', { type: 'text/plain' });
  act(() => {
    actions.selectAttachments([file]);
  });
  await act(async () => {
    await expect(actions.uploadAttachments()).rejects.toThrow('upload failed');
  });
  expect(itemAt(actions.getAttachments(), 0).file).toBe(file);
  expect(screen.getByText('1')).toBeInTheDocument();
});

it('选择附件时只更新附件订阅者，切会话和切服务释放预览 URL', () => {
  let actionRenders = 0;
  let actions!: ReturnType<typeof useChatAttachmentActions>;
  function Actions() {
    actions = useChatAttachmentActions();
    actionRenders += 1;
    return null;
  }
  function Tray() {
    const attachments = useChatAttachmentList();
    return <span>{attachments.length}</span>;
  }
  const view = render(
    <ChatAttachmentsProvider>
      <Actions />
      <Tray />
    </ChatAttachmentsProvider>,
  );
  const image = new File(['image'], 'example.png', { type: 'image/png' });
  act(() => {
    actions.selectAttachments([image]);
  });
  expect(screen.getByText('1')).toBeInTheDocument();
  expect(actionRenders).toBe(1);
  expect(itemAt(actions.getAttachments(), 0).file).toBe(image);

  act(() => {
    useConversationStore.getState().setActiveId('session-b');
  });
  expect(screen.getByText('0')).toBeInTheDocument();
  expect(revoke).toHaveBeenCalledTimes(1);

  act(() => {
    useConversationStore.getState().setActiveId('session-a');
  });
  expect(actions.getAttachments()).toHaveLength(0);
  expect(screen.getByText('0')).toBeInTheDocument();

  act(() => {
    actions.selectAttachments([image]);
  });
  runtime.connectionRevision = 2;
  view.rerender(
    <ChatAttachmentsProvider>
      <Actions />
      <Tray />
    </ChatAttachmentsProvider>,
  );
  expect(screen.getByText('0')).toBeInTheDocument();
  expect(revoke).toHaveBeenCalledTimes(2);
});

it('does not upload a file to a new server after asynchronous image decoding', async ({
  onTestFinished,
}) => {
  setApiServerInstance('first');
  onTestFinished(() => setApiServerInstance(''));
  const decode = Promise.withResolvers<Pick<ImageBitmap, 'width' | 'height' | 'close'>>();
  vi.stubGlobal('createImageBitmap', () => decode.promise);
  const upload = vi.spyOn(mediaApi, 'uploadMedia');
  let actions!: ReturnType<typeof useChatAttachmentActions>;
  function Consumer() {
    actions = useChatAttachmentActions();
    return null;
  }
  render(
    <ChatAttachmentsProvider>
      <Consumer />
    </ChatAttachmentsProvider>,
  );
  act(() => actions.selectAttachments([new File(['private'], 'a.png', { type: 'image/png' })]));
  const pending = actions.uploadAttachments();
  setApiServerInstance('second');
  decode.resolve({ width: 10, height: 20, close: vi.fn() });
  await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
  expect(upload).not.toHaveBeenCalled();
});
