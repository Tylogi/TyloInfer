
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { DocumentPartView, MediaPartView, VideoWithFirstFrame } from '../features/chat/MessageMedia';
import { useChatAttachments } from '../features/chat/hooks/useChatAttachments';
import { mediaApi } from '../shared/api/resources/media';
import { setApiBaseUrl, setApiToken } from '../shared/api/client';

const media = { id: 'protected-media', name: 'notes.md', mimeType: 'image/png', size: 8, createdAt: '' };
const createObjectURL = vi.fn<(blob: Blob) => string>();
const revokeObjectURL = vi.fn<(url: string) => void>();

beforeEach(() => {
  createObjectURL.mockReset().mockReturnValue('blob:protected');
  revokeObjectURL.mockReset();
  vi.stubGlobal('URL', class extends URL {
    static createObjectURL = createObjectURL;
    static revokeObjectURL = revokeObjectURL;
  });
  vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {});
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  setApiBaseUrl('https://studio.example');
  setApiToken('private-token');
});

afterEach(() => {
  cleanup();
  setApiBaseUrl('');
  setApiToken('');
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});


function setVideoMetadata(video: HTMLVideoElement, width = 1920, height = 1080, duration = 1.25) {
  Object.defineProperties(video, {
    videoWidth: { configurable: true, value: width },
    videoHeight: { configurable: true, value: height },
    duration: { configurable: true, value: duration },
  });
}

describe('test_studio_loads_message_media_through_authenticated_blob_urls（行为）', () => {
  it('真实 API 携带鉴权和取消信号，图片使用 Blob URL 并在卸载后释放', async () => {
    const blob = new Blob(['image'], { type: 'image/png' });
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, blob: async () => blob });
    vi.stubGlobal('fetch', fetchMock);
    const view = render(<MediaPartView part={{ type: 'image', mediaId: media.id }} />);
    expect(screen.getByLabelText('Loading media')).toBeInTheDocument();
    const image = await screen.findByAltText('Attached image');
    const [url, options] = fetchMock.mock.calls[0]!;
    expect(url).toBe('https://studio.example/api/media/protected-media');
    expect(options.headers.get('Authorization')).toBe('Bearer private-token');
    expect(options.signal.aborted).toBe(false);
    expect(createObjectURL).toHaveBeenCalledWith(blob);
    expect(image).toHaveAttribute('src', 'blob:protected');
    view.unmount();
    expect(options.signal.aborted).toBe(true);
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:protected');
  });

  it('请求未完成即卸载，不为迟到响应创建对象 URL', async () => {
    let resolveBlob!: (blob: Blob) => void;
    const fetchMedia = vi.spyOn(mediaApi, 'fetchMedia').mockReturnValue(new Promise((resolve) => { resolveBlob = resolve; }));
    const view = render(<MediaPartView part={{ type: 'image', mediaId: media.id }} />);
    view.unmount();
    await act(async () => resolveBlob(new Blob(['late'])));
    expect(fetchMedia.mock.calls[0]![1]!?.aborted).toBe(true);
    expect(createObjectURL).not.toHaveBeenCalled();
  });
});

describe('test_studio_renders_video_first_frame_posters（行为；接线单独标注源码）', () => {
  it('首帧按最大宽度缩放并生成海报，卸载释放海报和离屏解码器', async () => {
    const view = render(<VideoWithFirstFrame src="blob:video" controls />);
    const visibleVideo = view.container.querySelector('video')!;
    const load = vi.mocked(HTMLMediaElement.prototype.load);
    const decoder = load.mock.contexts[0] as HTMLVideoElement;
    setVideoMetadata(decoder);
    const drawImage = vi.fn();
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage } as unknown as CanvasRenderingContext2D);
    const posterBlob = new Blob(['poster'], { type: 'image/jpeg' });
    const toBlob = vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((callback) => callback(posterBlob));
    await act(async () => { decoder.dispatchEvent(new Event('loadeddata')); });
    expect(drawImage).toHaveBeenCalledWith(decoder, 0, 0, 1280, 720);
    expect(toBlob).toHaveBeenCalledWith(expect.any(Function), 'image/jpeg', 0.85);
    expect(createObjectURL).toHaveBeenCalledWith(posterBlob);
    expect(visibleVideo).toHaveAttribute('poster', 'blob:protected');
    expect(visibleVideo).toHaveAttribute('controls');
    view.unmount();
    expect(decoder.onloadeddata).toBeNull();
    expect(decoder.hasAttribute('src')).toBe(false);
    expect(HTMLMediaElement.prototype.pause).toHaveBeenCalled();
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:protected');
  });

  it('消息视频实际展示带控制条的视频组件', async () => {
    vi.spyOn(mediaApi, 'fetchMedia').mockResolvedValue(new Blob(['video']));
    const view = render(<MediaPartView part={{ type: 'video', mediaId: media.id }} />);
    await waitFor(() => expect(view.container.querySelector('video')).toHaveAttribute('src', 'blob:protected'));
    expect(view.container.querySelector('video')).toHaveAttribute('controls');
    expect(view.container.querySelector('video')).toHaveClass('message-media', 'media-video');
  });

  it('过渡源码契约：输入框附件预览复用静音首帧组件（非行为）', () => {
    const composer = readFileSync(resolve(import.meta.dirname, '../features/chat/components/ChatComposer.tsx'), 'utf8');
    expect(composer).toContain('<VideoWithFirstFrame muted src={attachment.previewUrl} />');
  });
});

describe('Studio attachment references', () => {
  it('uploads video bytes and stores only the server media identifier', async () => {
    const { result, unmount } = renderHook(() => useChatAttachments('session', 0, vi.fn()));
    const file = new File(['video'], 'clip.mp4', { type: 'video/mp4' });
    act(() => result.current.selectAttachments([file] as unknown as FileList));
    const upload = vi.spyOn(mediaApi, 'uploadMedia').mockResolvedValue(media);
    await expect(result.current.uploadAttachments()).resolves.toEqual([{ type: 'video', mediaId: media.id }]);
    expect(upload).toHaveBeenCalledExactlyOnceWith(file);
    expect(result.current.attachments).toHaveLength(1);
    unmount();
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:protected');
  });

  it('keeps a failed upload available for retry until removed', async () => {
    const { result } = renderHook(() => useChatAttachments('session', 0, vi.fn()));
    const file = new File(['video'], 'clip.mp4', { type: 'video/mp4' });
    act(() => result.current.selectAttachments([file] as unknown as FileList));
    vi.spyOn(mediaApi, 'uploadMedia').mockRejectedValue(new Error('offline'));
    await expect(result.current.uploadAttachments()).rejects.toThrow('offline');
    expect(result.current.attachments).toHaveLength(1);
    expect(revokeObjectURL).not.toHaveBeenCalled();
    act(() => result.current.removeAttachment(result.current.attachments[0]!.id));
    expect(revokeObjectURL).toHaveBeenCalledExactlyOnceWith('blob:protected');
  });

  it('extracts a document before returning its reference', async () => {
    const { result } = renderHook(() => useChatAttachments('session', 0, vi.fn()));
    const file = new File(['notes'], 'notes.md', { type: 'text/markdown' });
    act(() => result.current.selectAttachments([file] as unknown as FileList));
    vi.spyOn(mediaApi, 'uploadMedia').mockResolvedValue(media);
    const extract = vi.spyOn(mediaApi, 'createDocument').mockResolvedValue({ mediaId: media.id, text: 'notes', extractor: 'text', pages: null });
    await expect(result.current.uploadAttachments()).resolves.toEqual([{ type: 'document', mediaId: media.id }]);
    expect(extract).toHaveBeenCalledExactlyOnceWith(media.id);
  });
});

describe('test_studio_fetches_protected_message_media_and_documents（行为）', () => {
  it('失败媒体展示可访问错误提示', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(mediaApi, 'fetchMedia').mockRejectedValue(new Error('forbidden'));
    render(<MediaPartView part={{ type: 'image', mediaId: media.id }} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('Unable to load attachment');
    expect(screen.queryByAltText('Attached image')).not.toBeInTheDocument();
  });

  it('文档经鉴权下载，使用文件名、挂载并移除链接，延迟释放 URL', async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn().mockImplementation((url: string) => Promise.resolve(url.endsWith('/metadata')
      ? { ok: true, json: async () => media }
      : { ok: true, blob: async () => new Blob(['document']) }));
    vi.stubGlobal('fetch', fetchMock);
    let anchor: HTMLAnchorElement | undefined;
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      anchor = this;
      expect(document.body.contains(this)).toBe(true);
      expect(this.download).toBe('notes.md');
      expect(this.href).toBe('blob:protected');
    });
    render(<DocumentPartView part={{ type: 'document', mediaId: media.id }} />);
    const button = screen.getByRole('button');
    fireEvent.click(button);
    expect(button).toBeDisabled();
    await act(async () => { await Promise.resolve(); });
    const mediaCall = fetchMock.mock.calls.find(([url]) => url === 'https://studio.example/api/media/protected-media');
    expect(mediaCall).toBeDefined();
    expect(mediaCall![1].headers.get('Authorization')).toBe('Bearer private-token');
    expect(anchor).toBeDefined();
    expect(document.body.contains(anchor!)).toBe(false);
    expect(button).toBeEnabled();
    expect(revokeObjectURL).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTimeAsync(1000));
    expect(revokeObjectURL).toHaveBeenCalledExactlyOnceWith('blob:protected');
  });

  it('下载失败后允许重试', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(mediaApi, 'metadata').mockResolvedValue(media);
    const fetchMedia = vi.spyOn(mediaApi, 'fetchMedia').mockRejectedValue(new Error('offline'));
    render(<DocumentPartView part={{ type: 'document', mediaId: media.id }} />);
    fireEvent.click(screen.getByRole('button'));
    expect(await screen.findByText('Download failed — click to retry')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button'));
    await waitFor(() => expect(fetchMedia).toHaveBeenCalledTimes(2));
  });
});
