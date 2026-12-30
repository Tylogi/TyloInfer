import type { DownloadReuse } from '@contracts/services';
import { useEffect, useState } from 'react';
import type { HubDownloadReuseRequest, HubDownloadReuseResponse } from '@contracts/api';

export function useDownloadReuseView(
  payload: HubDownloadReuseRequest | null,
  refreshKey: string,
  read: (
    payload: HubDownloadReuseRequest,
    signal?: AbortSignal,
  ) => Promise<HubDownloadReuseResponse>,
  watchFocus = true,
): DownloadReuse {
  const serialized = payload ? JSON.stringify(payload) : '';
  const [focusRevision, setFocusRevision] = useState(0);
  const key = serialized ? JSON.stringify([serialized, refreshKey, focusRevision]) : '';
  const [result, setResult] = useState({ key: '', reusableFiles: {} });
  useEffect(() => {
    if (!serialized || !watchFocus) return;
    const refresh = () => {
      setFocusRevision((value) => value + 1);
    };
    window.addEventListener('focus', refresh);
    return () => {
      window.removeEventListener('focus', refresh);
    };
  }, [serialized, watchFocus]);
  useEffect(() => {
    if (!serialized) return;
    const controller = new AbortController();
    void read(JSON.parse(serialized) as HubDownloadReuseRequest, controller.signal)
      .then((value) => {
        if (!controller.signal.aborted) setResult({ key, reusableFiles: value.reusable_files });
      })
      .catch(() => {
        if (!controller.signal.aborted) setResult({ key, reusableFiles: {} });
      });
    return () => {
      controller.abort();
    };
  }, [key, serialized, read]);
  return {
    checking: !!key && result.key !== key,
    reusableFiles: result.key === key ? result.reusableFiles : {},
  };
}
