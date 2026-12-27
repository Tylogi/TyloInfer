import { itemAt } from '../../shared/tests/itemAt.ts';

import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
} from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  DocumentPartView,
  MediaPartView,
  VideoWithFirstFrame,
} from '../features/chat/MessageMedia';
import { mediaMetadata } from '../features/chat/attachments';
import { useChatAttachments } from '../features/chat/hooks/useChatAttachments';
import { mediaApi } from '../shared/api/resources/media';
import { setApiBaseUrl, setApiToken } from '../shared/api/client';

const media = { id: 'protected-media', sha256: 'digest', mime_type: 'image/png', byte_size: 8 };
const createObjectURL = vi.fn<(blob: Blob) => string>();
const revokeObjectURL = vi.fn<(url: string) => void>();
type FetchMock = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;

beforeEach(() => {
  createObjectURL.mockReset().mockReturnValue('blob:protected');
  revokeObjectURL.mockReset();
  vi.stubGlobal(
    'URL',
    class extends URL {
      static createObjectURL = createObjectURL;
      static revokeObjectURL = revokeObjectURL;
    },
  );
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

function loadedDecoder() {
  const decoder = vi.mocked(HTMLMediaElement.prototype.load).mock.contexts[0];
  if (!(decoder instanceof HTMLVideoElement)) throw new Error('Expected a video decoder');
  return decoder;
}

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
    const fetchMock = vi.fn<FetchMock>().mockResolvedValue(new Response(blob));
    vi.stubGlobal('fetch', fetchMock);
    const view = render(<MediaPartView part={{ type: 'image', media }} />);
    expect(screen.getByLabelText('Loading media')).toBeInTheDocument();
    const image = await screen.findByAltText('Attachment');
    const [url, options] = itemAt(fetchMock.mock.calls, 0);
    if (!options?.signal) throw new Error('Expected an abort signal');
    expect(url).toBe('https://studio.example/api/media/protected-media');
    expect(new Headers(options.headers).get('Authorization')).toBe('Bearer private-token');
    expect(options.signal.aborted).toBe(false);
    expect(createObjectURL).toHaveBeenCalledWith(blob);
    expect(image).toHaveAttribute('src', 'blob:protected');
    view.unmount();
    expect(options.signal.aborted).toBe(true);
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:protected');
  });

  it('请求未完成即卸载，不为迟到响应创建对象 URL', async () => {
    let resolveBlob!: (blob: Blob) => void;
    const fetchMedia = vi.spyOn(mediaApi, 'fetchMedia').mockReturnValue(
      new Promise((resolve) => {
        resolveBlob = resolve;
      }),
    );
    const view = render(<MediaPartView part={{ type: 'image', media }} />);
    view.unmount();
    await act(() => {
      resolveBlob(new Blob(['late']));
      return Promise.resolve();
    });
    expect(itemAt(fetchMedia.mock.calls, 0)[1]?.aborted).toBe(true);
    expect(createObjectURL).not.toHaveBeenCalled();
  });
});

describe('test_studio_renders_video_first_frame_posters（行为；接线单独标注源码）', () => {
  it('首帧按最大宽度缩放并生成海报，卸载释放海报和离屏解码器', () => {
    const view = render(<VideoWithFirstFrame src="blob:video" controls />);
    const visibleVideo = view.container.querySelector('video')!;
    const decoder = loadedDecoder();
    setVideoMetadata(decoder);
    const drawImage = vi.fn();
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      drawImage,
    } as unknown as CanvasRenderingContext2D);
    const posterBlob = new Blob(['poster'], { type: 'image/jpeg' });
    const toBlob = vi
      .spyOn(HTMLCanvasElement.prototype, 'toBlob')
      .mockImplementation((callback) => {
        callback(posterBlob);
      });
    act(() => {
      decoder.dispatchEvent(new Event('loadeddata'));
    });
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
    const view = render(<MediaPartView part={{ type: 'video', media }} />);
    await waitFor(() => {
      expect(view.container.querySelector('video')).toHaveAttribute('src', 'blob:protected');
    });
    expect(view.container.querySelector('video')).toHaveAttribute('controls');
    expect(view.container.querySelector('video')).toHaveClass('message-media', 'media-video');
  });

  it('过渡源码契约：输入框附件预览复用静音首帧组件（非行为）', () => {
    const composer = readFileSync(
      resolve(import.meta.dirname, '../features/chat/components/ChatComposer.tsx'),
      'utf8',
    );
    expect(composer).toContain('<VideoWithFirstFrame muted src={attachment.previewUrl} />');
  });
});

describe('test_studio_validates_video_metadata_before_uploading_media（行为）', () => {
  it('元数据就绪前不上传，就绪后携带真实尺寸和时长', async () => {
    const { result } = renderHook(() => useChatAttachments('session', 0, vi.fn()));
    const file = new File(['video'], 'clip.mp4', { type: 'video/mp4' });
    act(() => {
      result.current.selectAttachments([file]);
    });
    const upload = vi.spyOn(mediaApi, 'uploadMedia').mockResolvedValue({ media, created_at: '' });
    const pending = result.current.uploadAttachments();
    const decoder = loadedDecoder();
    expect(upload).not.toHaveBeenCalled();
    expect(HTMLMediaElement.prototype.load).toHaveBeenCalled();
    setVideoMetadata(decoder);
    decoder.dispatchEvent(new Event('loadedmetadata'));
    await expect(pending).resolves.toEqual([
      { type: 'video', media, width: 1920, height: 1080, duration_ms: 1250 },
    ]);
    expect(upload).toHaveBeenCalledExactlyOnceWith(file);
    expect(decoder.onloadedmetadata).toBeNull();
    expect(decoder.hasAttribute('src')).toBe(false);
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:protected');
  });

  it.each(['invalid', 'error', 'timeout'] as const)(
    '%s 元数据阻止上传并释放对象 URL',
    async (failure) => {
      vi.useFakeTimers();
      const { result } = renderHook(() => useChatAttachments('session', 0, vi.fn()));
      const file = new File(['video'], 'bad.mp4', { type: 'video/mp4' });
      act(() => {
        result.current.selectAttachments([file]);
      });
      const upload = vi.spyOn(mediaApi, 'uploadMedia');
      const rejected = expect(result.current.uploadAttachments()).rejects.toThrow(
        'Unable to read video metadata',
      );
      const decoder = loadedDecoder();
      if (failure === 'timeout') {
        await vi.advanceTimersByTimeAsync(15_000);
      } else if (failure === 'error') {
        decoder.dispatchEvent(new Event('error'));
      } else {
        setVideoMetadata(decoder, 0, 1080, Number.NaN);
        decoder.dispatchEvent(new Event('loadedmetadata'));
      }
      await rejected;
      expect(upload).not.toHaveBeenCalled();
      expect(decoder.onerror).toBeNull();
      expect(decoder.onloadedmetadata).toBeNull();
      expect(revokeObjectURL).toHaveBeenCalledWith('blob:protected');
      expect(vi.getTimerCount()).toBe(0);
    },
  );

  it('单独读取元数据也会释放 URL', async () => {
    const pending = mediaMetadata(new File(['video'], 'clip.mp4'), 'video');
    const decoder = loadedDecoder();
    setVideoMetadata(decoder, 640, 480, 2);
    decoder.dispatchEvent(new Event('loadedmetadata'));
    await expect(pending).resolves.toEqual({ width: 640, height: 480, duration_ms: 2000 });
    expect(revokeObjectURL).toHaveBeenCalledExactlyOnceWith('blob:protected');
  });
});

describe('test_studio_fetches_protected_message_media_and_documents（行为）', () => {
  it('失败媒体展示可访问错误提示', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(mediaApi, 'fetchMedia').mockRejectedValue(new Error('forbidden'));
    render(<MediaPartView part={{ type: 'image', media }} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('Unable to load attachment');
    expect(screen.queryByAltText('Attachment')).not.toBeInTheDocument();
  });

  it('文档经鉴权下载，使用文件名、挂载并移除链接，延迟释放 URL', async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn<FetchMock>().mockResolvedValue(new Response(new Blob(['document'])));
    vi.stubGlobal('fetch', fetchMock);
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      expect(document.body.contains(this)).toBe(true);
      expect(this.download).toBe('notes.md');
      expect(this.href).toBe('blob:protected');
    });
    render(<DocumentPartView part={{ type: 'document', media, name: 'notes.md' }} />);
    const button = screen.getByRole('button');
    fireEvent.click(button);
    expect(button).toBeDisabled();
    await act(async () => {
      await Promise.resolve();
    });
    expect(itemAt(fetchMock.mock.calls, 0)[0]).toBe(
      'https://studio.example/api/media/protected-media',
    );
    const request = itemAt(fetchMock.mock.calls, 0)[1];
    if (!request) throw new Error('Expected a media request');
    expect(new Headers(request.headers).get('Authorization')).toBe('Bearer private-token');
    expect(click).toHaveBeenCalledOnce();
    expect(itemAt(click.mock.contexts, 0)).not.toBeInTheDocument();
    expect(button).toBeEnabled();
    expect(revokeObjectURL).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTimeAsync(1000));
    expect(revokeObjectURL).toHaveBeenCalledExactlyOnceWith('blob:protected');
  });

  it('下载失败后允许重试', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const fetchMedia = vi.spyOn(mediaApi, 'fetchMedia').mockRejectedValue(new Error('offline'));
    render(<DocumentPartView part={{ type: 'document', media, name: 'notes.md' }} />);
    fireEvent.click(screen.getByRole('button'));
    expect(await screen.findByText('Download failed — click to retry')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button'));
    await waitFor(() => {
      expect(fetchMedia).toHaveBeenCalledTimes(2);
    });
  });
});
