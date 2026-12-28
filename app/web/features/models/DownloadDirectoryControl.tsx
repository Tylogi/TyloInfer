import { type FormEvent, useEffect, useEffectEvent, useRef, useState } from 'react';
import { errorMessage } from '@contracts/format/numbers';
import { DownloadDirectoryView } from '@ui/features/models/DownloadDirectoryView';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import type { DownloadDirectoryStatus } from '@contracts/api/load';
import { modelsApi } from '../../api/models';
import type { ModelDirectoryList } from '@contracts/api';
import { toast } from '../../stores/toastStore';
import { useSettings } from '../settings/SettingsProvider';
import { ModelDirectoryDialog } from '@ui/features/models/ModelDirectoryDialog';
import { serverCapabilities } from '@contracts/api/capabilities';

/** Browse the server's download folder and expose cache reclamation only when supported. */
interface DownloadDirectoryControlProps {
  onDirectoryChange: (path: string | undefined) => void;
}

export function DownloadDirectoryControl({ onDirectoryChange }: DownloadDirectoryControlProps) {
  const { connectionRevision } = useRuntime();
  return <DirectorySettings key={connectionRevision} onDirectoryChange={onDirectoryChange} />;
}
function DirectorySettings({ onDirectoryChange }: DownloadDirectoryControlProps) {
  const { tr } = useSettings();
  const reportFailure = useEffectEvent((cause: unknown) => toast.error(errorMessage(cause, tr)));
  const capabilities = serverCapabilities();
  const connectionScope = useConnectionScope();
  const [directory, setDirectory] = useState<string | null>(null);
  const [storage, setStorage] = useState<DownloadDirectoryStatus | null>(null);
  const [browser, setBrowser] = useState<ModelDirectoryList | null>(null);
  const [open, setOpen] = useState(false);
  const [path, setPath] = useState('');
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savingReclaim, setSavingReclaim] = useState(false);
  const [error, setError] = useState('');
  const trigger = useRef<HTMLElement | null>(null);
  const request = useRef(0);
  const statusRequest = useRef(0);
  useEffect(() => {
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    onDirectoryChange(undefined);
    async function refresh(initial = false) {
      const revision = ++statusRequest.current;
      try {
        const value = await modelsApi.downloadDirectory();
        if (!disposed && revision === statusRequest.current) {
          setDirectory(value.actual_directory);
          setStorage(value);
          onDirectoryChange(value.actual_directory);
        }
      } catch (cause) {
        if (!disposed && revision === statusRequest.current) {
          if (initial) reportFailure(cause);
        }
      } finally {
        if (!disposed) timer = setTimeout(() => void refresh(), 5000);
      }
    }
    void refresh(true);
    return () => {
      disposed = true;
      clearTimeout(timer);
      request.current += 1;
      statusRequest.current += 1;
    };
  }, [onDirectoryChange]);

  async function browse(id?: string | null, location?: string | null) {
    const current = connectionScope();
    const previousPath = browser?.current_path || directory || '/';
    const revision = ++request.current;
    setLoading(true);
    setError('');
    try {
      const value = await modelsApi.modelDirectories(id, location);
      if (!current() || request.current !== revision) return;
      setBrowser(value);
      setPath(value.current_path || location || '/');
    } catch (cause) {
      if (current() && request.current === revision) {
        setPath(previousPath);
        setError(errorMessage(cause, tr));
      }
    } finally {
      if (current() && request.current === revision) setLoading(false);
    }
  }
  async function choose() {
    if (!browser?.current_id || saving) return;
    const current = connectionScope();
    setSaving(true);
    setError('');
    try {
      const value = await modelsApi.configureDownloadDirectory(browser.current_id);
      if (!current()) return;
      statusRequest.current += 1;
      setDirectory(value.actual_directory);
      setStorage(value);
      onDirectoryChange(value.actual_directory);
      setOpen(false);
      toast.success(tr('下载目录已保存', 'Download directory saved'));
    } catch (cause) {
      if (current()) setError(errorMessage(cause, tr));
    } finally {
      if (current()) setSaving(false);
    }
  }
  async function openDirectory() {
    if (!browser?.current_id) return;
    const current = connectionScope();
    try {
      await modelsApi.openModelDirectory(browser.current_id);
    } catch (cause) {
      if (current()) setError(errorMessage(cause, tr));
    }
  }
  async function jump(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (path.trim()) await browse(null, path.trim());
  }

  async function configureReclaim(enabled: boolean) {
    const current = connectionScope();
    setSavingReclaim(true);
    statusRequest.current += 1;
    try {
      const value = await modelsApi.configureDownloadReclaim(enabled);
      if (current()) {
        statusRequest.current += 1;
        setStorage(value);
      }
    } catch (cause) {
      if (current()) toast.error(errorMessage(cause, tr));
    } finally {
      if (current()) setSavingReclaim(false);
    }
  }

  return (
    <>
      <DownloadDirectoryView
        directory={directory}
        storage={storage}
        saving={saving}
        savingReclaim={savingReclaim}
        reclaimAvailable={capabilities.cacheReclaim}
        onReclaim={(enabled) => void configureReclaim(enabled)}
        onBrowse={(event) => {
          trigger.current = event.currentTarget;
          setOpen(true);
          setPath(directory!);
          void browse(null, directory);
        }}
      />
      <ModelDirectoryDialog
        title={tr('选择下载文件夹', 'Choose download folder')}
        catalog={{
          modelBrowser: browser,
          modelBrowserOpen: open,
          modelBrowserError: error,
          modelBrowserLoading: loading,
          modelFilesMode: false,
          setModelBrowserOpen: setOpen,
          modelBrowserTriggerRef: trigger,
          busy: saving || loading,
          jumpToModelDirectory: jump,
          openModelDirectory: browse,
          modelDirectoryPath: path,
          setModelDirectoryPath: setPath,
          registerCurrentModelDirectory: choose,
          openCurrentDirectory: openDirectory,
        }}
      />
    </>
  );
}
