import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { recommendedCatalog } from './recommendedModels';
import { RecommendedModelsView } from './RecommendedModelsView';
import { RepositoryMetadata } from './repositoryMetadata';
import type { OptimizationServices } from '../../types/contracts/optimizations';
import { OptimizationPackagesView } from '../connections/OptimizationPackagesView';
import DOMPurify from 'dompurify';
import { marked } from 'marked';
import type { Download, DownloadRequest } from '@shared/types/contracts/downloads';
import type { HubFile, HubModel, HubProvider, HubReference, HubSummary, OfficialModels } from '@shared/types/contracts/hub';
import { ModelVendorMark } from '@shared/ui/ModelVendorMark';
import { formatBytes, formatNumber } from '@shared/formatters';

export type ModelBrowserTab = 'official' | 'community' | 'downloads' | 'optimizations';
export type DownloadOrigin = { x: number; y: number };
type Translate = (chinese: string, english: string) => string;
export interface ModelBrowserProps {
  onError(message: string): void;
  onDownloadCreated(download: Download, origin: DownloadOrigin): void;
  downloads?: Download[];
  enabled?: boolean;
  tab: ModelBrowserTab;
  onTabChange(tab: ModelBrowserTab): void;
  downloadQueue?: ReactNode;
  downloadDirectory?: string;
  downloadDirectoryControl?: ReactNode;
  tr: Translate;
}
export interface ModelBrowserServices {
  hub: {
    search(provider: HubProvider, query: string, options?: { cursor?: string; format?: string; sort?: string; signal?: AbortSignal }): Promise<{ models: HubSummary[]; next: string | null }>;
    get(provider: HubProvider, repository: string, revision?: string, signal?: AbortSignal): Promise<HubModel>;
    readme(model: HubReference, signal?: AbortSignal): Promise<string | null>;
    resolve(reference: string, provider: HubProvider, signal?: AbortSignal): Promise<HubReference>;
    official(refresh?: boolean, signal?: AbortSignal): Promise<OfficialModels>;
    officialLocal?(signal?: AbortSignal): Promise<OfficialModels>;
    probe(model: HubReference, paths?: string[], signal?: AbortSignal): Promise<{ files: { path: string; reachable: boolean; status: number | null; size: number | null; ranges: boolean }[] }>;
  };
  createDownload(request: DownloadRequest): Promise<Download | null>;
  reuse(request: DownloadRequest, signal?: AbortSignal): Promise<{ path: string; reusable: boolean; bytes: number }[]>;
  openExternal(url: string): Promise<unknown>;
}

const isWeight = (path: string) => /\.(?:tq|gguf|safetensors|bin)$/i.test(path);
const isCompanion = (path: string) => /(?:^|\/)Engram\//i.test(path);
const isSupport = (path: string) => /\.(?:json|txt|model|tiktoken|jinja)$/i.test(path) || /(?:^|\/)(?:tokenizer|processor|preprocessor)/i.test(path);

function precision(file: HubFile): string {
  const parts = file.path.split('/');
  if (parts.length > 1) return parts[0]!;
  const name = parts[0]!.replace(/\.(?:tq|gguf|safetensors|bin)$/i, '');
  const quantization = name.match(/(?:^|[-_.])((?:IQ|Q|TQ|S|V)\d+(?:[._-][A-Z\d]+)*)(?=[-.]|$)/i)?.[1];
  return quantization ?? name.replace(/-\d{5}-of-\d{5}/, '');
}

export function ModelBrowserView({ onError, onDownloadCreated, downloads = [], enabled = true, tab, onTabChange, downloadQueue, downloadDirectory, downloadDirectoryControl, tr, services, optimizations, autoLoadCatalog = true, autoSearch = true, allowSourceProbe = true, allowRemoteImages = true, manualMetadataActions = false, actionRevision = 0, initialLocalStateReady = true }: ModelBrowserProps & {
  services: ModelBrowserServices; optimizations?: OptimizationServices; autoLoadCatalog?: boolean; autoSearch?: boolean; allowSourceProbe?: boolean; allowRemoteImages?: boolean; manualMetadataActions?: boolean; actionRevision?: number; initialLocalStateReady?: boolean;
}) {
  const [provider, setProvider] = useState<HubProvider>('huggingface');
  const [query, setQuery] = useState('');
  const [format, setFormat] = useState('');
  const [sort, setSort] = useState('downloads');
  const [official, setOfficial] = useState<OfficialModels>({ models: [], fetchedAt: null, errors: [] });
  const [results, setResults] = useState<HubSummary[]>([]);
  const [next, setNext] = useState<string | null>(null);
  const [model, setModel] = useState<HubModel | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const [variant, setVariant] = useState('');
  const [directory, setDirectory] = useState('');
  const [loading, setLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [readme, setReadme] = useState<string | null>(null);
  const [showReadme, setShowReadme] = useState(false);
  const [reusable, setReusable] = useState(new Set<string>());
  const [probe, setProbe] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const request = useRef<AbortController | null>(null);
  const alive = useRef(true);
  const servicesRef = useRef(services); servicesRef.current = services;
  const metadata = useMemo(() => new RepositoryMetadata((...args) => servicesRef.current.hub.get(...args)), [actionRevision]);
  const recommended = useMemo(() => recommendedCatalog(official.models), [official.models]);
  useEffect(() => {
    if (tab === 'official' && autoLoadCatalog && !manualMetadataActions && enabled)
      metadata.preload(recommended.map(item => ({ ...item, provider: item.mirrored ? provider : item.provider })));
  }, [metadata, recommended, tab, autoLoadCatalog, manualMetadataActions, enabled, provider]);
  useEffect(() => () => metadata.cancelPending(), [metadata, provider, enabled]);
  function changeProvider(nextProvider: HubProvider) {
    request.current?.abort();
    setLoading(false);
    setResults([]);
    setNext(null);
    setModel(null);
    setProvider(nextProvider);
  }
  const onErrorRef = useRef(onError); onErrorRef.current = onError;
  const revision = downloads.map(download => `${download.id}:${download.status}`).join('|');
  const variants = useMemo(() => {
    const groups = new Map<string, HubFile[]>();
    for (const file of model?.files ?? []) {
      if (!isWeight(file.path) || isCompanion(file.path)) continue;
      const group = precision(file);
      groups.set(group, [...groups.get(group) ?? [], file]);
    }
    return [...groups].map(([name, files]) => ({ name, files, size: files.reduce((sum, file) => sum + (file.size ?? 0), 0) }));
  }, [model]);
  const downloadRequest: DownloadRequest | null = model ? { provider: model.provider, repository: model.repository, revision: model.revision, directory, files: selected } : null;
  const requestedKey = JSON.stringify(downloadRequest);

  useEffect(() => { alive.current = true; return () => { alive.current = false; request.current?.abort(); }; }, []);
  useEffect(() => {
    const controller = new AbortController();
    const operation = autoLoadCatalog ? servicesRef.current.hub.official(false, controller.signal) : servicesRef.current.hub.officialLocal?.(controller.signal);
    void operation?.then(value => { if (!controller.signal.aborted) setOfficial(value); }).catch(error => { if (!controller.signal.aborted) onErrorRef.current(error.message); });
    return () => controller.abort();
  }, [autoLoadCatalog, actionRevision]);
  useEffect(() => {
    if (!autoSearch || tab !== 'community') return;
    const timer = setTimeout(() => { void search(false); }, 300);
    return () => clearTimeout(timer);
  }, [provider, query, format, sort, tab, autoSearch]);
  useEffect(() => {
    setReusable(new Set());
    if (manualMetadataActions || !downloadRequest || !directory || !selected.length) return;
    const controller = new AbortController();
    void servicesRef.current.reuse(JSON.parse(requestedKey) as DownloadRequest, controller.signal).then(files => { if (!controller.signal.aborted) setReusable(new Set(files.filter(file => file.reusable).map(file => file.path))); }).catch(() => {});
    return () => controller.abort();
  }, [requestedKey, revision, manualMetadataActions]);
  useEffect(() => {
    setReadme(null);
    if (!showReadme || !model) return;
    const controller = new AbortController();
    void servicesRef.current.hub.readme(model, controller.signal).then(async text => {
      if (text === null) { if (!controller.signal.aborted) setReadme(''); return; }
      const html = DOMPurify.sanitize(await marked.parse(text), { FORBID_TAGS: allowRemoteImages ? [] : ['img'] });
      const doc = new DOMParser().parseFromString(html, 'text/html');
      const source = `${model.provider === 'huggingface' ? 'https://huggingface.co/' : 'https://modelscope.cn/models/'}${model.repository}/`;
      for (const element of doc.querySelectorAll('a[href],img[src]')) {
        const attribute = element.tagName === 'A' ? 'href' : 'src';
        const url = new URL(element.getAttribute(attribute)!, source);
        if (!['http:', 'https:'].includes(url.protocol) || attribute === 'src' && url.protocol !== 'https:') element.removeAttribute(attribute);
        else element.setAttribute(attribute, url.href);
        if (attribute === 'href') { element.setAttribute('target', '_blank'); element.setAttribute('rel', 'noopener noreferrer'); }
      }
      if (!controller.signal.aborted) setReadme(doc.body.innerHTML);
    }).catch(error => { if (!controller.signal.aborted) onErrorRef.current(error.message); });
    return () => controller.abort();
  }, [model, showReadme, allowRemoteImages]);

  async function search(more: boolean) {
    request.current?.abort(); const controller = new AbortController(); request.current = controller; setLoading(true);
    try {
      if (query.includes('://') || /^[\w.-]+\/[\w.-]+$/.test(query.trim())) {
        const reference = await services.hub.resolve(query, provider, controller.signal);
        const detail = await services.hub.get(reference.provider, reference.repository, reference.revision, controller.signal);
        if (!controller.signal.aborted) choose(detail);
      } else {
        const page = await services.hub.search(provider, query, { format: format || undefined, sort, ...(more && next ? { cursor: next } : {}), signal: controller.signal });
        if (!controller.signal.aborted) { setResults(current => more ? [...new Map([...current, ...page.models].map(item => [`${item.provider}:${item.repository}`, item])).values()] : page.models); setNext(page.next); }
      }
    } catch (error) { if (!controller.signal.aborted) onError(error instanceof Error ? error.message : String(error)); }
    finally { if (!controller.signal.aborted) setLoading(false); }
  }
  function choose(detail: HubModel) { setModel(detail); setSelected([]); setVariant(''); setDirectory(`${detail.provider}/${detail.repository}`); setShowReadme(false); setProbe(null); }
  async function inspect(item: HubReference) {
    request.current?.abort(); const controller = new AbortController(); request.current = controller; setLoading(true);
    try { const detail = await metadata.read(item); if (!controller.signal.aborted) choose(detail); }
    catch (error) { if (!controller.signal.aborted) onError(error instanceof Error ? error.message : String(error)); }
    finally { if (!controller.signal.aborted) setLoading(false); }
  }
  async function refreshOfficial() {
    request.current?.abort(); const controller = new AbortController(); request.current = controller; setLoading(true);
    try { const value = await services.hub.official(true, controller.signal); if (!controller.signal.aborted) setOfficial(value); }
    catch (error) { if (!controller.signal.aborted) onError(error instanceof Error ? error.message : String(error)); }
    finally { if (!controller.signal.aborted) setLoading(false); }
  }
  async function download(origin: DownloadOrigin) {
    if (!downloadRequest || !selected.length || submitting || !enabled) return;
    setSubmitting(true);
    try { const value = await services.createDownload(downloadRequest); if (alive.current && value) onDownloadCreated(value, origin); }
    catch (error) { if (alive.current) onError(error instanceof Error ? error.message : String(error)); }
    finally { if (alive.current) setSubmitting(false); }
  }
  async function checkSource() {
    if (!model || checking) return;
    setChecking(true);
    try { const value = await services.hub.probe(model, selected.length ? selected.slice(0, 4) : undefined); if (alive.current) setProbe(value.files.every(file => file.reachable) ? tr('下载源可用', 'Download source is available') : tr('部分文件不可访问', 'Some files are unavailable')); }
    catch (error) { if (alive.current) onError(error instanceof Error ? error.message : String(error)); }
    finally { if (alive.current) setChecking(false); }
  }
  async function checkReuse() {
    if (!downloadRequest || checking) return;
    setChecking(true);
    try { const files = await services.reuse(downloadRequest); if (alive.current) setReusable(new Set(files.filter(file => file.reusable).map(file => file.path))); }
    catch (error) { if (alive.current) onError(error instanceof Error ? error.message : String(error)); }
    finally { if (alive.current) setChecking(false); }
  }
  const visible = tab === 'official' ? official.models.filter(item => !recommended.some(repo => repo.repository === item.repository)) : results;
  return <section className="model-browser">
    <header className="model-browser-header"><h2>{tr('模型下载', 'Model browser')}</h2><div className="model-browser-description">{downloadDirectoryControl ?? downloadDirectory}</div></header>
    <div className="model-browser-tabs" role="tablist">{(['official', 'community', 'downloads', 'optimizations'] as const).map(value => value === 'optimizations' && !optimizations ? null : <button key={value} role="tab" type="button" aria-selected={tab === value} onClick={() => onTabChange(value)}>{value === 'official' ? tr('推荐模型', 'Recommended models') : value === 'community' ? tr('模型浏览', 'Model browser') : value === 'optimizations' ? tr('优化包', 'Optimization packages') : tr('下载队列', 'Download queue')}</button>)}</div>
    {tab === 'optimizations' && optimizations ? <OptimizationPackagesView services={optimizations} tr={tr} mode="download" disabled={!enabled} /> : tab === 'downloads' ? downloadQueue : <div className="community-browser">
      {tab === 'official' ? <div className="community-search"><label>{tr('模型来源', 'Model source')}<select value={provider} onChange={event => changeProvider(event.target.value as HubProvider)}><option value="huggingface">Hugging Face</option><option value="modelscope">ModelScope</option></select></label><button type="button" disabled={loading} onClick={() => { void refreshOfficial(); }}>{tr('刷新官方目录', 'Refresh official catalog')}</button>{official.errors.length > 0 && <p role="status">{tr('部分来源暂不可用，保留缓存目录：', 'Some sources are unavailable; showing cached entries: ')}{official.errors.join(', ')}</p>}</div> : <form className="community-search" onSubmit={event => { event.preventDefault(); void search(false); }}>
        <label>{tr('模型来源', 'Model source')}<select value={provider} onChange={event => changeProvider(event.target.value as HubProvider)}><option value="huggingface">Hugging Face</option><option value="modelscope">ModelScope</option></select></label>
        <label>{tr('搜索模型', 'Search models')}<input value={query} onChange={event => setQuery(event.target.value)} placeholder={tr('名称或仓库链接', 'Model name or repository URL')} /></label>
        <label>{tr('格式', 'Format')}<select value={format} onChange={event => setFormat(event.target.value)}><option value="">{tr('全部', 'All')}</option><option value="tq">TQ</option><option value="gguf">GGUF</option><option value="hf">Safetensors</option><option value="mlx">MLX</option></select></label>
        <label>{tr('排序', 'Sort')}<select value={sort} onChange={event => setSort(event.target.value)}><option value="downloads">{tr('下载量', 'Downloads')}</option><option value="likes">{tr('点赞', 'Likes')}</option><option value="updated">{tr('更新时间', 'Updated')}</option></select></label>
        <button type="submit" disabled={loading}>{tr('搜索', 'Search')}</button>
      </form>}
      <div className="community-workspace"><div className="community-results" aria-label={tr('搜索结果', 'Model results')}>
        {tab === 'official' && <RecommendedModelsView models={recommended} selected={model?.repository} tr={tr}
          onSelect={item => void inspect({ ...item, provider: item.mirrored ? provider : item.provider })} />}
        {visible.map(item => <button className="community-result" type="button" key={`${item.provider}:${item.repository}`} disabled={loading} aria-pressed={model?.provider === item.provider && model.repository === item.repository} onClick={() => { void inspect(item); }}><div className="community-result-heading"><strong>{item.repository.split('/').at(-1)}</strong><ModelVendorMark name={item.repository} /></div><span>{item.repository} · {item.provider === 'huggingface' ? 'Hugging Face' : 'ModelScope'}</span><small>{formatNumber(item.downloads)} ↓ · {formatNumber(item.likes)} ♥</small></button>)}
        {tab === 'community' && !visible.length && !loading && <p>{tr('暂无模型', 'No models found')}</p>}{loading && <p role="status">{tr('正在读取', 'Loading')}</p>}
        {tab === 'community' && next && <button type="button" disabled={loading} onClick={() => { void search(true); }}>{tr('加载更多', 'Load more')}</button>}
      </div>{model && <article className="community-inspector">
        <header className="community-inspector-header"><h3>{model.repository}</h3><ModelVendorMark name={model.repository} /><button type="button" onClick={() => { void services.openExternal(`${model.provider === 'huggingface' ? 'https://huggingface.co/' : 'https://modelscope.cn/models/'}${model.repository}`).catch(onError); }}>{tr('打开仓库', 'Open repository')}</button></header>
        <p>{model.description}</p><dl className="model-facts"><dt>{tr('版本', 'Revision')}</dt><dd>{model.revision}</dd>{model.parameters !== undefined && <><dt>{tr('参数量', 'Parameters')}</dt><dd>{formatNumber(model.parameters)}</dd></>}{model.architecture && <><dt>{tr('架构', 'Architecture')}</dt><dd>{model.architecture}</dd></>}{model.license && <><dt>{tr('许可', 'License')}</dt><dd>{model.license}</dd></>}</dl>
        <button type="button" onClick={() => setShowReadme(value => !value)}>{tr('模型说明', 'Model card')}</button>{showReadme && (readme === null ? <p role="status">{tr('正在读取', 'Loading')}</p> : readme ? <div className="community-readme" dangerouslySetInnerHTML={{ __html: readme }} /> : <p>{tr('仓库未提供说明', 'No model card is available')}</p>)}
        {variants.length > 0 && <label>{tr('精度与权重', 'Precision and weights')}<select value={variant} onChange={event => { const value = event.target.value; setVariant(value); const group = variants.find(item => item.name === value); setSelected(group ? model.files.filter(file => group.files.includes(file) || isSupport(file.path) || isCompanion(file.path)).map(file => file.path) : []); }}><option value="">{tr('选择版本或手动选择文件', 'Choose a variant or select files below')}</option>{variants.map(group => <option key={group.name} value={group.name}>{group.name} · {formatBytes(group.size)}</option>)}</select></label>}
        <details className="repository-files" open><summary>{tr(`仓库文件（${model.files.length}）`, `Repository files (${model.files.length})`)}</summary><button type="button" onClick={() => setSelected(model.files.map(file => file.path))}>{tr('全选', 'Select all')}</button><button type="button" onClick={() => setSelected([])}>{tr('清空选择', 'Clear selection')}</button><ul>{model.files.map(file => <li key={file.path}><label><input type="checkbox" checked={selected.includes(file.path)} onChange={event => setSelected(current => event.target.checked ? [...current, file.path] : current.filter(path => path !== file.path))} />{file.path} · {file.size === undefined ? tr('大小未知', 'Unknown size') : formatBytes(file.size)}{reusable.has(file.path) && <span> · {tr('已校验，可复用', 'Verified; reusable')}</span>}</label></li>)}</ul></details>
        <label>{tr('保存到下载目录下', 'Folder within download directory')}<input value={directory} onChange={event => setDirectory(event.target.value)} /></label>
        <p>{selected.length} {tr('个文件', 'files')} · {formatBytes(model.files.filter(file => selected.includes(file.path)).reduce((sum, file) => sum + (file.size ?? 0), 0))}</p>
        {allowSourceProbe && <button type="button" disabled={checking} onClick={() => { void checkSource(); }}>{tr('检查下载源', 'Check download source')}</button>}{probe && <p role="status">{probe}</p>}
        <button type="button" disabled={checking || !selected.length} onClick={() => { void checkReuse(); }}>{tr('检查已有文件', 'Check existing files')}</button>
        <button type="button" disabled={!enabled || !initialLocalStateReady || submitting || !directory || !selected.length} onClick={event => { const box = event.currentTarget.getBoundingClientRect(); void download({ x: box.left + box.width / 2, y: box.top + box.height / 2 }); }}>{submitting ? tr('正在提交', 'Submitting') : tr('下载', 'Download')}</button>
      </article>}</div>
    </div>}
  </section>;
}
