import { itemAt } from './itemAt.ts';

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
import {
  DocumentPartView,
  MediaPartView,
  VideoWithFirstFrame,
} from '../features/chat/MessageMedia';
import { validateMedia } from '../features/chat/attachments';
import { useChatAttachments } from '../features/chat/hooks/useChatAttachments';
import { mediaApi } from '../api/media';
import { setApiBaseUrl, setApiToken } from '../api/client';

const media = {
  id: 'protected-media',
  name: 'attachment.png',
  mimeType: 'image/png',
  size: 8,
  createdAt: '',
};
const createObjectURL = vi.fn<(blob: Blob) => string>();
const revokeObjectURL = vi.fn<(url: string) => void>();
type FetchMock = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;

const load = vi.fn<() => void>();
const pause = vi.fn<() => void>();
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
  vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(load);
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(pause);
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
  const decoder = load.mock.contexts[0];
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
    const view = render(<MediaPartView part={{ type: 'image', mediaId: media.id }} />);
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
    const view = render(<MediaPartView part={{ type: 'image', mediaId: media.id }} />);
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
    expect(pause).toHaveBeenCalled();
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:protected');
  });

  it('消息视频实际展示带控制条的视频组件', async () => {
    vi.spyOn(mediaApi, 'fetchMedia').mockResolvedValue(new Blob(['video']));
    const view = render(<MediaPartView part={{ type: 'video', mediaId: media.id }} />);
    await waitFor(() => {
      expect(view.container.querySelector('video')).toHaveAttribute('src', 'blob:protected');
    });
    expect(view.container.querySelector('video')).toHaveAttribute('controls');
    expect(view.container.querySelector('video')).toHaveClass('message-media', 'media-video');
  });
});

describe('test_studio_validates_video_metadata_before_uploading_media（行为）', () => {
  it('元数据就绪前不上传，就绪后仅发送媒体 ID', async () => {
    const { result } = renderHook(() => useChatAttachments('session', 0, vi.fn()));
    const file = new File(['video'], 'clip.mp4', { type: 'video/mp4' });
    act(() => {
      result.current.selectAttachments([file]);
    });
    const upload = vi.spyOn(mediaApi, 'uploadMedia').mockResolvedValue(media);
    const pending = result.current.uploadAttachments();
    const decoder = loadedDecoder();
    expect(upload).not.toHaveBeenCalled();
    expect(load).toHaveBeenCalled();
    setVideoMetadata(decoder);
    decoder.dispatchEvent(new Event('loadedmetadata'));
    await expect(pending).resolves.toEqual([{ type: 'video', mediaId: media.id }]);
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
    const pending = validateMedia(new File(['video'], 'clip.mp4'), 'video');
    const decoder = loadedDecoder();
    setVideoMetadata(decoder, 640, 480, 2);
    decoder.dispatchEvent(new Event('loadedmetadata'));
    await expect(pending).resolves.toBeUndefined();
    expect(revokeObjectURL).toHaveBeenCalledExactlyOnceWith('blob:protected');
  });
});

describe('test_studio_fetches_protected_message_media_and_documents（行为）', () => {
  it('plays inline media through blob URLs without sending it to the server', async () => {
    const fetchMedia = vi.spyOn(mediaApi, 'fetchMedia');
    const view = render(
      <>
        <MediaPartView
          part={{ type: 'image_url', image_url: { url: 'data:image/png;base64,YQ==' } }}
        />
        <MediaPartView
          part={{ type: 'video_url', video_url: { url: 'data:video/mp4;base64,YWI=' } }}
        />
        <MediaPartView
          part={{ type: 'input_audio', input_audio: { data: 'YWJj', format: 'wav' } }}
        />
      </>,
    );
    expect(await screen.findByAltText('Attachment')).toHaveAttribute('src', 'blob:protected');
    expect(view.container.querySelector('audio')).toHaveAttribute('src', 'blob:protected');
    expect(view.container.querySelector('video')).toHaveAttribute('src', 'blob:protected');
    expect(createObjectURL.mock.calls.map(([blob]) => [blob.type, blob.size])).toEqual([
      ['image/png', 1],
      ['video/mp4', 2],
      ['audio/wav', 3],
    ]);
    expect(fetchMedia).not.toHaveBeenCalled();
  });

  it.each([
    { type: 'image_url', image_url: { url: 'data:image/png;base64,YQ==' } },
    { type: 'video_url', video_url: { url: 'data:video/mp4;base64,YWI=' } },
    { type: 'input_audio', input_audio: { data: 'YWJj', format: 'wav' } },
  ] as const)('keeps the $type element and blob URL across history refreshes', (part) => {
    const view = render(<MediaPartView part={part} />);
    const element = view.container.firstElementChild;
    expect(element).toHaveAttribute('src', 'blob:protected');
    view.rerender(<MediaPartView part={structuredClone(part)} />);
    expect(view.container.firstElementChild).toBe(element);
    expect(createObjectURL).toHaveBeenCalledOnce();
    expect(revokeObjectURL).not.toHaveBeenCalled();
    view.unmount();
    expect(revokeObjectURL).toHaveBeenCalledExactlyOnceWith('blob:protected');
  });

  it('discards the previous document and its pending download when mediaId changes', async () => {
    const next = { ...media, id: 'next', name: 'next.md', size: 12 };
    const metadata = Promise.withResolvers<typeof next>();
    const pending = Promise.withResolvers<Blob>();
    vi.spyOn(mediaApi, 'getMetadata')
      .mockResolvedValueOnce({ ...media, name: 'old.md' })
      .mockReturnValueOnce(metadata.promise);
    const fetchMedia = vi
      .spyOn(mediaApi, 'fetchMedia')
      .mockReturnValueOnce(pending.promise)
      .mockResolvedValueOnce(new Blob(['new document']));
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    const view = render(<DocumentPartView part={{ type: 'document', mediaId: media.id }} />);
    fireEvent.click(await screen.findByText('old.md'));
    expect(screen.getByRole('button')).toHaveTextContent('Downloading');

    view.rerender(<DocumentPartView part={{ type: 'document', mediaId: next.id }} />);
    expect(itemAt(fetchMedia.mock.calls, 0)[1]?.aborted).toBe(true);
    const button = screen.getByRole('button');
    expect(button).toHaveTextContent('Loading document details');
    expect(button).not.toHaveTextContent('old.md');
    expect(button).toBeDisabled();
    metadata.resolve(next);
    await screen.findByText('next.md');
    expect(button).toHaveTextContent('12 B');
    expect(button).toBeEnabled();
    pending.resolve(new Blob(['late']));
    fireEvent.click(button);
    await waitFor(() => expect(click).toHaveBeenCalledOnce());
    expect(itemAt(click.mock.contexts, 0)).toHaveProperty('download', next.name);
    expect(itemAt(fetchMedia.mock.calls, 1)[0]).toBe(next.id);
  });

  it('does not revive an aborted download on a quick switch back to the same document', async () => {
    vi.spyOn(mediaApi, 'getMetadata')
      .mockResolvedValueOnce({ ...media, name: 'old.md' })
      .mockReturnValue(new Promise(() => {}));
    vi.spyOn(mediaApi, 'fetchMedia').mockReturnValue(new Promise(() => {}));
    const original = <DocumentPartView part={{ type: 'document', mediaId: media.id }} />;
    const view = render(original);
    fireEvent.click(await screen.findByText('old.md'));
    view.rerender(<DocumentPartView part={{ type: 'document', mediaId: 'next' }} />);
    view.rerender(original);
    expect(screen.getByRole('button')).toHaveTextContent('Loading document details');
  });

  it('shows a fallback for unavailable document metadata and aborts on unmount', async () => {
    const read = vi.spyOn(mediaApi, 'getMetadata').mockRejectedValue(new Error('offline'));
    const view = render(<DocumentPartView part={{ type: 'document', mediaId: media.id }} />);
    expect(await screen.findByText('Document details unavailable')).toBeInTheDocument();
    expect(screen.getByRole('button')).toBeEnabled();
    view.unmount();
    expect(itemAt(read.mock.calls, 0)[1]?.aborted).toBe(true);
  });

  it('失败媒体展示可访问错误提示', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(mediaApi, 'fetchMedia').mockRejectedValue(new Error('forbidden'));
    render(<MediaPartView part={{ type: 'image', mediaId: media.id }} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('Unable to load attachment');
    expect(screen.queryByAltText('Attachment')).not.toBeInTheDocument();
  });

  it('文档经鉴权下载，使用文件名、挂载并移除链接，延迟释放 URL', async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn<FetchMock>().mockResolvedValue(new Response(new Blob(['document'])));
    vi.stubGlobal('fetch', fetchMock);
    vi.spyOn(mediaApi, 'getMetadata').mockResolvedValue({ ...media, name: 'notes.md' });
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      expect(document.body.contains(this)).toBe(true);
      expect(this.download).toBe('notes.md');
      expect(this.href).toBe('blob:protected');
    });
    render(<DocumentPartView part={{ type: 'document', mediaId: media.id }} />);
    await act(async () => {
      await Promise.resolve();
    });
    const button = screen.getByRole('button');
    expect(button).toHaveTextContent('notes.md');
    expect(button).toHaveTextContent('8 B');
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
    vi.spyOn(mediaApi, 'getMetadata').mockResolvedValue({ ...media, name: 'notes.md' });
    render(<DocumentPartView part={{ type: 'document', mediaId: media.id }} />);
    await act(async () => {
      await Promise.resolve();
    });
    fireEvent.click(screen.getByRole('button'));
    expect(await screen.findByText('Download failed — click to retry')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button'));
    await waitFor(() => {
      expect(fetchMedia).toHaveBeenCalledTimes(2);
    });
  });
});
