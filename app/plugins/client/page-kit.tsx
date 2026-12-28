import { OUTCOME_UNKNOWN } from '../../contracts/rpc/outcomes.ts';
import type { PageProps } from './client';
import type { PageApi, PageView } from './page-api';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RpcError } from './model-api.ts';
import { PAGE_REFRESH_MS, pageResources } from './page-api.ts';
import { useSharedDisplay } from '@ui/primitives/presentation';
import { ToastItem, ToastList } from '@ui/primitives/Toast';
import { ApiError } from '@contracts/api/error';
import { errorMessage } from '@contracts/format/numbers';

interface CoreErrorProps {
  error: unknown;
  floating?: boolean;
}

export function CoreError({ error, floating = false }: CoreErrorProps) {
  const { tr } = useSharedDisplay();
  const details = error instanceof RpcError ? error.details : undefined;
  const core = details?.core_error;
  const text = errorMessage(core ?? error);
  const translated = core
    ? errorMessage(
        new ApiError(details?.http_status ?? 0, {
          error: { retryable: false, details: {}, ...core },
        }),
        tr,
      )
    : text;
  const message = core && translated === `${core.code}: ${core.message}` ? text : translated;
  const [dismissed, setDismissed] = useState('');
  const dismiss = useCallback(() => {
    setDismissed(message);
  }, [message]);
  if (dismissed && dismissed !== message) setDismissed('');
  if (dismissed === message) return null;

  const toast = { id: 'core-error', revision: 0, type: 'error', message, duration: 5000 } as const;
  const dismissLabel = tr('关闭通知', 'Dismiss notification');
  return floating ? (
    <ToastList
      key={message}
      toasts={[toast]}
      onDismiss={dismiss}
      label={tr('通知提示', 'Notifications')}
      dismissLabel={dismissLabel}
    />
  ) : (
    <ToastItem key={message} toast={toast} onDismiss={dismiss} dismissLabel={dismissLabel} />
  );
}

export function usePageRead(api: PageApi, view: PageView, refreshKey: number, model = '') {
  const initial = useMemo(() => {
    const params =
      view === 'analysis' ? { analysis: { model } } : model ? { status: { model } } : {};
    return { params, refreshKey: -1, values: api.cachedPage(view, params) };
  }, [api, view, model]);
  const [snapshot, setSnapshot] = useState(initial);

  useEffect(() => {
    const controller = new AbortController();
    const polling = ['overview', 'resources', 'downloads'].includes(view);
    let timer = 0;
    let pending = false;

    async function read() {
      if (pending || controller.signal.aborted) return;
      window.clearTimeout(timer);
      if (polling && document.hidden) {
        timer = window.setTimeout(() => void read(), PAGE_REFRESH_MS);
        return;
      }
      pending = true;
      try {
        const values = await api.page(view, initial.params, controller.signal);
        if (controller.signal.aborted) return;
        setSnapshot((previous) => {
          if (previous.params === initial.params) {
            for (const resource of pageResources[view]) {
              const entry = values[resource];
              if (entry?.error && entry.value === undefined)
                entry.value = previous.values[resource]?.value;
            }
          }
          return { params: initial.params, values, refreshKey };
        });
      } finally {
        pending = false;
        if (polling && !controller.signal.aborted)
          timer = window.setTimeout(() => void read(), PAGE_REFRESH_MS);
      }
    }

    function visible() {
      if (!document.hidden) void read();
    }
    if (polling) document.addEventListener('visibilitychange', visible);
    void read();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      if (polling) document.removeEventListener('visibilitychange', visible);
    };
  }, [api, view, initial, refreshKey]);

  const current = snapshot.params === initial.params ? snapshot : initial;
  return { loading: current.refreshKey !== refreshKey, values: current.values };
}

export function useWrite(refresh: () => void, refreshKey: number) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [reviewAfter, setReviewAfter] = useState(() => {
    try {
      if (window.sessionStorage.getItem('tyloinfer.write-review') === 'true') return refreshKey;
    } catch {
      /* Review state remains in memory when session storage is blocked. */
    }
    return -1;
  });
  // A refresh before a write fails cannot confirm its outcome.
  const latestRefresh = useRef(refreshKey);
  React.useLayoutEffect(() => {
    latestRefresh.current = refreshKey;
  }, [refreshKey]);
  const active = useRef(true);
  const pending = useRef(false);
  const blocked = useRef(reviewAfter >= 0);

  function review(value: boolean) {
    try {
      if (value) window.sessionStorage.setItem('tyloinfer.write-review', 'true');
      else window.sessionStorage.removeItem('tyloinfer.write-review');
    } catch {
      /* Review state remains in memory when session storage is blocked. */
    }
  }

  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);

  async function run<T>(request: () => Promise<T>) {
    if (pending.current || blocked.current) return null;
    pending.current = true;
    review(true);
    setBusy(true);
    setError(null);
    try {
      const result = await request();
      review(false);
      if (active.current) refresh();
      return result;
    } catch (cause) {
      if (active.current) {
        blocked.current =
          cause !== null &&
          typeof cause === 'object' &&
          'code' in cause &&
          cause.code === OUTCOME_UNKNOWN;
        review(blocked.current);
        setError(() => cause);
        setReviewAfter(blocked.current ? latestRefresh.current : -1);
      }
      return null;
    } finally {
      pending.current = false;
      if (active.current) setBusy(false);
    }
  }

  function acknowledge() {
    if (refreshKey <= reviewAfter) return;
    blocked.current = false;
    review(false);
    setReviewAfter(-1);
    setError(null);
  }

  return { busy, error, unknown: reviewAfter >= 0, reviewAfter, run, acknowledge };
}

export function WriteStatus({ write, tr, refreshKey, ready }: PageProps) {
  return (
    <>
      {write.busy && <p role="status">{tr('正在等待结果…', 'Waiting for the result…')}</p>}
      {Boolean(write.error) && <CoreError error={write.error} />}
      {write.unknown && (
        <div role="alert">
          <p>
            {tr(
              '结果未知。请刷新并核实状态。请求不会自动重发。',
              'Outcome unknown. Refresh and verify the state. The request will not be retried automatically.',
            )}
          </p>
          <button
            type="button"
            disabled={!ready || write.busy || refreshKey <= write.reviewAfter}
            onClick={write.acknowledge}
          >
            {tr('已核实状态', 'I verified the state')}
          </button>
        </div>
      )}
    </>
  );
}
