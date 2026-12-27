import { useEffect, useState } from 'react';
import { mediaApi } from '../../shared/api/resources/media';
import type { ContentPart } from '@contracts/api';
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

interface MediaPartViewProps {
  part: Extract<ContentPart, { media: unknown }>;
}

export function MediaPartView({ part }: MediaPartViewProps) {
  return <MediaContent key={part.media.id} part={part} />;
}
function MediaContent({ part }: MediaPartViewProps) {
  const [src, setSrc] = useState<string | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    let objectUrl: string | null = null;
    const load = async () => {
      if (!part.media.inline) return mediaApi.fetchMedia(part.media.id, controller.signal);
      const raw = atob(part.media.inline.data);
      const bytes = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; ++i) bytes[i] = raw.charCodeAt(i);
      return new Blob([bytes], { type: part.media.mime_type });
    };
    void load()
      .then((blob) => {
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(blob);
        setLoadFailed(false);
        setSrc(objectUrl);
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          console.error('Unable to load message media', error);
          setLoadFailed(true);
        }
      });
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [part.media.id, part.media.inline, part.media.inline?.data, part.media.mime_type]);

  if (loadFailed) {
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
  if (part.type === 'image') {
    return <img alt="Attachment" className="message-media media-image" loading="lazy" src={src} />;
  }
  if (part.type === 'video') {
    return <VideoWithFirstFrame className="message-media media-video" controls src={src} />;
  }
  return (
    <audio className="message-audio" controls preload="metadata" src={src}>
      <track kind="captions" src="data:text/vtt,WEBVTT" srcLang="en" label="Captions" />
    </audio>
  );
}

interface DocumentPartViewProps {
  part: Extract<ContentPart, { type: 'document' }>;
}

export function DocumentPartView({ part }: DocumentPartViewProps) {
  const [downloadState, setDownloadState] = useState<'idle' | 'loading' | 'failed'>('idle');

  async function downloadDocument() {
    if (downloadState === 'loading') return;
    setDownloadState('loading');
    try {
      const blob = await mediaApi.fetchMedia(part.media.id);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = part.name;
      anchor.hidden = true;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => {
        URL.revokeObjectURL(url);
      }, 1000);
      setDownloadState('idle');
    } catch (error) {
      console.error('Unable to download document', error);
      setDownloadState('failed');
    }
  }

  const detail =
    downloadState === 'loading'
      ? 'Downloading…'
      : downloadState === 'failed'
        ? 'Download failed — click to retry'
        : `${formatNumber(part.media.byte_size)} B`;
  return (
    <button
      className="message-document"
      disabled={downloadState === 'loading'}
      onClick={() => void downloadDocument()}
      type="button"
    >
      <span>DOC</span>
      <div>
        <strong>{part.name}</strong>
        <small>{detail}</small>
      </div>
    </button>
  );
}
