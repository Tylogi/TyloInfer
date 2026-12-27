import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router';
import { useRuntime } from '../../../app/RuntimeProvider';
import { useConnectionScope } from '../../../app/useConnectionScope';
import { voiceApi, type VoiceStatus } from '../../../shared/api/resources/voice';
import { useDownloadStore } from '../../../stores/downloadStore';
import { useSettings } from '../../settings/SettingsProvider';
import { errorMessage, formatBytes } from '@contracts/format/numbers';

export function VoiceInstallation() {
  const { connectionRevision, refreshRuntime } = useRuntime();
  const { tr } = useSettings();
  const connectionScope = useConnectionScope();
  const navigate = useNavigate();
  const [status, setStatus] = useState<VoiceStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [retry, setRetry] = useState(0);
  const [source, setSource] = useState({ connectionRevision, retry });
  if (source.connectionRevision !== connectionRevision || source.retry !== retry) {
    setSource({ connectionRevision, retry });
    setStatus(null);
    setError('');
    setBusy(false);
  }
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const value = await voiceApi.status(controller.signal);
        if (controller.signal.aborted) return;
        setStatus(value);
        setError('');
        if (value.state === 'downloading') timer = setTimeout(() => void refresh(), 3000);
        if (value.state === 'ready') void refreshRuntime();
      } catch (cause) {
        if (!controller.signal.aborted) setError(errorMessage(cause));
      }
    }
    void refresh();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [connectionRevision, retry, refreshRuntime]);

  async function install() {
    if (busy) return;
    const current = connectionScope();
    setBusy(true);
    setError('');
    try {
      const download = await voiceApi.download();
      if (!current()) return;
      useDownloadStore.getState().addDownload(download);
      void navigate('/model-hub?tab=downloads');
    } catch (cause) {
      if (current()) setError(errorMessage(cause));
    } finally {
      if (current()) setBusy(false);
    }
  }
  if (status?.state === 'ready') return null;
  return (
    <aside
      className="voice-component-banner"
      aria-label={tr('语音输出组件', 'Voice output component')}
    >
      {error && <p role="alert">{error}</p>}
      {status?.error && <p role="alert">{status.error}</p>}
      {status && (
        <p>
          {tr(
            '全双工语音需要语音输出组件。',
            'Full duplex voice requires the voice output component.',
          )}{' '}
          {formatBytes(status.totalBytes)}
        </p>
      )}
      {status?.downloadId && (
        <button type="button" onClick={() => void navigate('/model-hub?tab=downloads')}>
          {tr('查看语音下载', 'View voice download')}
        </button>
      )}
      {status && (!status.downloadId || status.state === 'failed') && (
        <button type="button" disabled={busy} onClick={() => void install()}>
          {busy
            ? tr('正在提交…', 'Submitting…')
            : status.state === 'failed'
              ? tr('重试语音下载', 'Retry voice download')
              : tr('安装语音输出', 'Install voice output')}
        </button>
      )}
      {!status &&
        (error ? (
          <button
            type="button"
            onClick={() => {
              setRetry((value) => value + 1);
            }}
          >
            {tr('重试', 'Retry')}
          </button>
        ) : (
          <p role="status">{tr('正在检查语音组件…', 'Checking voice component…')}</p>
        ))}
    </aside>
  );
}
