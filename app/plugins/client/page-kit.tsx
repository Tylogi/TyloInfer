import React, { useCallback, useEffect, useRef, useState } from 'react';
import { PAGE_REFRESH_MS } from './page-api.ts';
import { useSettings } from './shared-presenters.tsx';
import { ToastItem } from '@shared/ui/ToastItem.tsx';
import { ApiError } from '@shared/types/ApiError.ts';
import { errorMessage } from '@shared/formatters.ts';

export const number = value => Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: 2 }) : '—';
export const bytes = value => !Number.isFinite(value) ? '—' : value >= 2 ** 30 ? `${number(value / 2 ** 30)} GiB` : value >= 2 ** 20 ? `${number(value / 2 ** 20)} MiB` : `${number(value)} B`;

function ErrorNotice({ message, floating, dismissLabel }) {
  const [dismissed, setDismissed] = useState(false);
  const dismiss = useCallback(() => setDismissed(true), []);
  if (dismissed) return null;
  const item = <ToastItem toast={{ id: 'core-error', revision: 0, type: 'error', message, duration: 5000 }}
    onDismiss={dismiss} dismissLabel={dismissLabel} />;
  return floating ? <div className="studio-toast-container">{item}</div> : item;
}

export function CoreError({ error, floating = false }) {
  const { tr } = useSettings();
  const core = error?.details?.core_error ?? error;
  const text = errorMessage(core);
  const translated = typeof core?.code === 'string' ? errorMessage(new ApiError(error?.details?.http_status ?? 0, { error: core }), tr) : text;
  const message = translated === `${core?.code}: ${core?.message}` ? text : translated;
  return <ErrorNotice key={message} message={message} floating={floating} dismissLabel={tr('关闭通知', 'Dismiss notification')} />;
}
export function Facts({ entries }) {
  return <dl className="tylo-page-facts">{entries.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value ?? '—'}</dd></div>)}</dl>;
}
export function DataTable({ columns, items, empty }) {
  const numeric = ([key, _label, format]) => format === number || format === bytes || Boolean(items?.some(item => typeof item[key] === 'number'));
  return !items ? <p role="alert">Invalid list response</p> : !items.length ? <p className="tylo-page-empty">{empty}</p> : <div className="tylo-page-table"><table><thead><tr>{columns.map(column => <th key={column[0]} className={numeric(column) ? 'tylo-numeric' : undefined}>{column[1]}</th>)}</tr></thead>
    <tbody>{items.map((item, index) => <tr key={item.id || item.sequence || index}>{columns.map(column => { const [key, _label, format] = column; return <td key={key} className={numeric(column) ? 'tylo-numeric' : undefined}>{format ? format(item[key], item) : typeof item[key] === 'object' ? JSON.stringify(item[key]) : String(item[key] ?? '—')}</td>; })}</tr>)}</tbody></table></div>;
}
export function CoreSection({ title, entry, children }) {
  return <section className="tylo-page-section"><h2>{title}</h2>{entry?.error ? <CoreError error={entry.error} /> : entry?.value !== undefined ? children(entry.value) : <p role="status">…</p>}</section>;
}
export function EmptyGuidance({ tr, go, title }) {
  return <div className="tylo-page-guidance"><strong>{title || tr('尚未加载模型', 'No model is loaded')}</strong><p>{tr('先登记本地模型，或打开下载页查看执行能力；不会自动加载或下载权重。', 'Register a local model or open Downloads to check available capabilities. No model is loaded or downloaded automatically.')}</p>
    <button type="button" onClick={() => go('models')}>{tr('管理本地模型', 'Manage local models')}</button><button type="button" onClick={() => go('downloads')}>{tr('打开下载', 'Open downloads')}</button></div>;
}
export function usePageRead(api, view, params, refreshKey) {
  const [snapshot, setSnapshot] = useState(null);
  const key = JSON.stringify(params);
  const identity = view + ':' + key;
  useEffect(() => {
    const controller = new AbortController();
    const polling = ['overview', 'resources', 'downloads'].includes(view);
    let timer; let pending = false;
    setSnapshot(previous => previous?.identity === identity ? previous : null);
    async function read() {
      if (pending || controller.signal.aborted) return;
      clearTimeout(timer);
      if (polling && document.hidden) { timer = setTimeout(read, PAGE_REFRESH_MS); return; }
      pending = true;
      try {
        const values = await api.page(view, JSON.parse(key), controller.signal);
        if (!controller.signal.aborted) setSnapshot(previous => {
          if (previous?.identity === identity) {
            for (const [resource, entry] of Object.entries(values)) {
              if (entry.error && entry.value === undefined) entry.value = previous.values[resource]?.value;
            }
          }
          return { values, identity, refreshKey };
        });
      } finally { pending = false; if (polling && !controller.signal.aborted) timer = setTimeout(read, PAGE_REFRESH_MS); }
    }
    function visible() { if (!document.hidden) void read(); }
    if (polling) document.addEventListener('visibilitychange', visible);
    void read();
    return () => { controller.abort(); clearTimeout(timer); if (polling) document.removeEventListener('visibilitychange', visible); };
  }, [api, view, key, refreshKey]);
  if (snapshot?.identity !== identity) return { loading: true, values: api.cachedPage(view, params) };
  return { loading: snapshot.refreshKey !== refreshKey, values: snapshot.values };
}

export function useWrite(refresh, refreshKey) {
  const [state, setState] = useState(() => { let unknown = false; try { unknown = window.sessionStorage.getItem('tyloinfer.write-review') === 'true'; } catch {} return { busy: false, error: null, unknown, reviewAfter: unknown ? refreshKey : -1, result: null }; });
  const active = useRef(true); const pending = useRef(false); const blocked = useRef(state.unknown);
  const review = value => { try { if (value) window.sessionStorage.setItem('tyloinfer.write-review', 'true'); else window.sessionStorage.removeItem('tyloinfer.write-review'); } catch {} };
  useEffect(() => { active.current = true; return () => { active.current = false; }; }, []);
  const run = async request => {
    if (pending.current || blocked.current) return null;
    pending.current = true; review(true); setState(current => ({ ...current, busy: true, error: null, result: null }));
    try { const result = await request(); review(false); if (active.current) { setState(current => ({ ...current, result })); refresh(); } return result; }
    catch (error) { if (active.current) { blocked.current = error.code === 'tyloinfer/outcome-unknown'; review(blocked.current); setState(current => ({ ...current, error, unknown: blocked.current, reviewAfter: refreshKey })); } return null; }
    finally { pending.current = false; if (active.current) setState(current => ({ ...current, busy: false })); }
  };
  return { ...state, run, acknowledge: () => { if (refreshKey > state.reviewAfter) { blocked.current = false; review(false); setState(current => ({ ...current, unknown: false, error: null })); } } };
}
export function WriteStatus({ write, tr, refreshKey, ready }) {
  return <>{write.busy && <p role="status">{tr('正在等待结果…', 'Waiting for the result…')}</p>}{write.error && <CoreError error={write.error} />}{write.unknown && <div role="alert"><p>{tr('结果未知。请刷新并核实状态。请求不会自动重发。', 'Outcome unknown. Refresh and verify the state. The request will not be retried automatically.')}</p><button type="button" disabled={!ready || write.busy || refreshKey <= write.reviewAfter} onClick={write.acknowledge}>{tr('已核实状态', 'I verified the state')}</button></div>}</>;
}
export function ResourceDetails({ value }) {
  if (value === null || value === undefined) return <span>—</span>;
  if (typeof value !== 'object') return <span>{String(value)}</span>;
  if (Array.isArray(value)) return value.length ? <ol>{value.map((item, index) => <li key={index}><ResourceDetails value={item} /></li>)}</ol> : <span>—</span>;
  return <dl className="tylo-page-facts">{Object.entries(value).map(([key, item]) => <div key={key}><dt>{key}</dt><dd>{item && typeof item === 'object' ? <details><summary>{Array.isArray(item) ? item.length : Object.keys(item).length}</summary><ResourceDetails value={item} /></details> : <ResourceDetails value={item} />}</dd></div>)}</dl>;
}
