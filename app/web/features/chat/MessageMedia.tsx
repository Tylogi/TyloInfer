import { useEffect, useRef, useState } from 'react';
import { mediaApi } from '../../api/media';
import type { MediaRecord } from '@contracts/api';
import type { MessagePart } from '@contracts/api/protocol';
import { formatNumber } from '@contracts/format/numbers';

interface VideoWithFirstFrameProps {
  className?: string;
  controls?: boolean;
  muted?: boolean;
  src: string;
}

export function VideoWithFirstFrame({
  className,
  controls = false,
  muted = false,
  src,
}: VideoWithFirstFrameProps) {
  const [poster, setPoster] = useState<{ src: string; url: string }>();

  useEffect(() => {
    const video = document.createElement('video');
    let cancelled = false;
    let posterUrl: string | null = null;

    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.onloadeddata = () => {
      video.onloadeddata = null;
      if (cancelled || !video.videoWidth || !video.videoHeight) return;
      const scale = Math.min(1, 1280 / video.videoWidth);
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
      canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
      canvas.getContext('2d')?.drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(
        (blob) => {
          if (cancelled || !blob) return;
          posterUrl = URL.createObjectURL(blob);
          setPoster({ src, url: posterUrl });
        },
        'image/jpeg',
        0.85,
      );
    };
    video.src = src;
    video.load();
    return () => {
      cancelled = true;
      video.onloadeddata = null;
      video.pause();
      video.removeAttribute('src');
      video.load();
      if (posterUrl) URL.revokeObjectURL(posterUrl);
    };
  }, [src]);

  return (
    <video
      className={className}
      controls={controls}
      muted={muted}
      playsInline
      poster={poster?.src === src ? poster.url : undefined}
      preload="metadata"
      src={src}
    >
      <track kind="captions" src="data:text/vtt,WEBVTT" srcLang="en" label="Captions" />
    </video>
  );
}

type MediaPart = Exclude<MessagePart, { type: 'text' | 'document' }>;

function inlineSource(part: Exclude<MediaPart, { mediaId: string }>): string {
  if (part.type === 'image_url') return part.image_url.url;
  if (part.type === 'video_url') return part.video_url.url;
  return `data:audio/${part.input_audio.format};base64,${part.input_audio.data}`;
}

// Server CSP permits blob URLs for playback, but blocks data URLs for audio and video.
function inlineMedia(source: string): Blob {
  const match = /^data:((?:image|video|audio)\/[\w.+-]+);base64,(.+)$/.exec(source);
  if (!match) throw new Error('Invalid inline media');
  const raw = atob(match[2]!);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; ++i) bytes[i] = raw.charCodeAt(i);
  return new Blob([bytes], { type: match[1] });
}

export function MediaPartView({ part }: { part: MediaPart }) {
  const stored = 'mediaId' in part;
  const source = stored ? part.mediaId : inlineSource(part);
  const [loaded, setLoaded] = useState<{ source: string; url: string | null }>();

  useEffect(() => {
    const controller = new AbortController();
    let url: string | undefined;
    async function load() {
      try {
        const blob = stored
          ? await mediaApi.fetchMedia(source, controller.signal)
          : inlineMedia(source);
        if (controller.signal.aborted) return;
        url = URL.createObjectURL(blob);
        setLoaded({ source, url });
      } catch (error) {
        if (controller.signal.aborted) return;
        console.error('Unable to load message media', error);
        setLoaded({ source, url: null });
      }
    }
    void load();
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [source, stored]);

  const src = loaded?.source === source ? loaded.url : undefined;
  if (src === null) {
    return (
      <span className="message-media-status" role="alert">
        Unable to load attachment
      </span>
    );
  }
  if (!src)
    return (
      <span className="message-media-status" aria-label="Loading media">
        Loading attachment…
      </span>
    );
  if (part.type === 'image' || part.type === 'image_url') {
    return <img alt="Attachment" className="message-media media-image" loading="lazy" src={src} />;
  }
  if (part.type === 'video' || part.type === 'video_url') {
    return <VideoWithFirstFrame className="message-media media-video" controls src={src} />;
  }
  return (
    <audio className="message-audio" controls preload="metadata" src={src}>
      <track kind="captions" src="data:text/vtt,WEBVTT" srcLang="en" label="Captions" />
    </audio>
  );
}

interface DocumentPartViewProps {
  part: Extract<MessagePart, { type: 'document' }>;
}

export function DocumentPartView({ part: { mediaId } }: DocumentPartViewProps) {
  const [file, setFile] = useState<{
    mediaId: string;
    metadata: MediaRecord | null;
    download: 'idle' | 'loading' | 'failed';
  }>();
  if (file && file.mediaId !== mediaId) setFile(undefined);
  const metadata = file?.metadata;
  const downloadState = file?.download ?? 'idle';
  const downloadController = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void mediaApi
      .getMetadata(mediaId, controller.signal)
      .catch(() => null)
      .then((metadata) => {
        if (!controller.signal.aborted) setFile({ mediaId, metadata, download: 'idle' });
      });
    return () => {
      controller.abort();
      downloadController.current?.abort();
    };
  }, [mediaId]);

  async function downloadDocument() {
    if (!file || downloadState === 'loading') return;
    setFile({ ...file, download: 'loading' });
    const controller = new AbortController();
    downloadController.current = controller;
    try {
      const blob = await mediaApi.fetchMedia(mediaId, controller.signal);
      if (controller.signal.aborted) return;
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = metadata?.name ?? 'document';
      anchor.hidden = true;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => {
        URL.revokeObjectURL(url);
      }, 1000);
      if (!controller.signal.aborted) setFile({ ...file, download: 'idle' });
    } catch (error) {
      if (!controller.signal.aborted) {
        console.error('Unable to download document', error);
        setFile({ ...file, download: 'failed' });
      }
    } finally {
      if (downloadController.current === controller) downloadController.current = null;
    }
  }

  const detail =
    downloadState === 'loading'
      ? 'Downloading…'
      : downloadState === 'failed'
        ? 'Download failed — click to retry'
        : metadata
          ? `${formatNumber(metadata.size)} B`
          : metadata === null
            ? 'Document details unavailable'
            : 'Loading document details…';
  return (
    <button
      className="message-document"
      disabled={downloadState === 'loading' || metadata === undefined}
      onClick={() => void downloadDocument()}
      type="button"
    >
      <span>DOC</span>
      <div>
        <strong>{metadata?.name ?? 'Document'}</strong>
        <small>{detail}</small>
      </div>
    </button>
  );
}
