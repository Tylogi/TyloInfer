import type {
  GlobalStandardProps,
  InjectFace,
  Translate as SlotTranslate,
} from '@deepseek-ai/dsh-client-ui-slots/client';
import type { ConnectionHandle } from '@deepseek-ai/dsh-client-connection/client';
import type { ILayout } from '@deepseek-ai/dsh-client-ui-layout/client';
import type { TypertClientRemote } from '@deepseek-ai/dsh-typert-protocol';
import type { GenerationDefaults, ModelDescription } from '../../contracts/api/native.ts';
import type {
  ConfigForms,
  SettingsLauncherOwnerProps,
} from '@deepseek-ai/dsh-client-ui-settings/client';
import type { ThemeRuntime } from '@deepseek-ai/dsh-client-ui-theme/client';
import type { Translate } from '@ui/primitives/presentation';
import type { PageView } from './page-api';
import type { ModelBrowserTab } from '@ui/features/models/ModelBrowserView';
import type React from 'react';
import type { createPortal } from 'react-dom';
import { useCallback, useEffect, useId, useRef, useState, useSyncExternalStore } from 'react';
import stylesheet from './studio.css?inline';
import settingsStyles from './settings.css?inline';
import pagesStyles from './pages.css?inline';
import productStyles from './product-shell.css?inline';
import { createModelManager } from './model-manager.ts';
import { loadContext, loadingJob } from './model-presentation.ts';
import sharedStudioStyles from 'tyloinfer:studio-styles';
import restoredStyles from './restored-pages.css?inline';
import { SharedPresenters } from './shared-presenters.tsx';
import { Icon, ScreenHeader } from '@ui/primitives/display.tsx';
import { ModelsContent } from './models-page.tsx';
import { createPageApi } from './page-api.ts';
import { usePageRead, useWrite, WriteStatus } from './page-kit.tsx';
import { OverviewContent, ResourcesContent, LogsContent } from './runtime-pages.tsx';
import { useLogHistory } from './use-log-history.tsx';
import { LogUpdateControl } from '@ui/features/runtime/LogUpdateControl.tsx';
import { ServiceContent } from './service-page.tsx';
import { ProviderSettings } from './provider-settings.tsx';
import { AnalysisContent } from './analysis-page.tsx';
import { DownloadsContent } from './download-page.tsx';
import {
  BrandMark,
  BrandName,
  HomeMark,
  ProductTitle,
  applyProductIcon,
  productName,
  productVersion,
} from './branding.tsx';

declare const createDSBotPortal: typeof createPortal;

const namespace = 'tyloinfer.studio';
const messages = {
  en: {
    languageCode: 'en',
    engine: 'Inference engine',
    settings: 'Settings',
    overview: 'Overview',
    models: 'Models',
    service: 'Service',
    resources: 'Resources',
    downloads: 'Downloads',
    analysis: 'Analysis',
    logs: 'Logs',
    refresh: 'Refresh',
    loading: 'Loading model settings…',
    disconnected: 'Inference core unavailable',
    back: 'Back to chat',
    light: 'Light',
    dark: 'Dark',
    system: 'Automatic appearance',
    unknownVersion: 'unknown version',
  },
  zh: {
    languageCode: 'zh',
    engine: '推理引擎',
    settings: '设置',
    overview: '概览',
    models: '模型',
    service: '服务',
    resources: '资源',
    downloads: '下载',
    analysis: '分析',
    logs: '日志',
    refresh: '刷新',
    loading: '正在加载模型设置…',
    disconnected: '推理核心不可用',
    back: '返回对话',
    light: '浅色',
    dark: '深色',
    system: '自动明暗',
    unknownVersion: '版本未知',
  },
};
const entries: PageView[] = [
  'overview',
  'models',
  'service',
  'resources',
  'downloads',
  'analysis',
  'logs',
];
const mainKey = 'tyloinfer.inference';

const inferenceIcons = {
  overview: 'gauge',
  models: 'folder',
  service: 'server-rack',
  resources: 'droplet',
  downloads: 'download',
  analysis: 'search',
  logs: 'scroll',
} as const;

interface PluginSlots {
  inject(name: string, callback: () => unknown): unknown;
  register<P extends object>(
    options: Record<string, unknown>,
    component: React.ComponentType<P>,
  ): unknown;
}

interface PluginContext {
  connection: ConnectionHandle;
  configForms: ConfigForms;
  effect(effect: () => void | (() => void)): unknown;
  layout: Pick<ILayout, 'panelInfo'> & {
    selectPanel(panelId: string | null): void;
  };
  locale: {
    register(namespace: string, dictionary: typeof messages): void | (() => void);
  };
  modules: {
    manifest: { release?: { version?: string } };
  };
  on(event: 'theme/change', listener: () => void): () => void;
  remote: TypertClientRemote;
  slots: PluginSlots;
  theme: ThemeRuntime;
}

function createBindings(ctx: PluginContext) {
  const listeners = new Set<() => void>();
  let view: PageView = 'overview';
  const selection = {
    getSnapshot: () => view,
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
  const showInference = (next: PageView) => {
    view = next;
    listeners.forEach((listener) => {
      listener();
    });
    ctx.layout.selectPanel(mainKey);
  };
  let reviewStorage;
  try {
    reviewStorage = window.sessionStorage;
  } catch {
    /* Storage is optional in embedded clients. */
  }
  const modelManager = createModelManager(ctx.connection, reviewStorage);
  const pageApi = createPageApi(ctx.connection);
  const openProductSettings = __TYLOINFER_DSBOT__
    ? undefined
    : () => document.querySelector<HTMLElement>('.tylo-studio-settings')?.click();
  ctx.effect(() => modelManager.dispose);
  const subscribeTheme = (listener: () => void) => ctx.on('theme/change', listener);
  ctx.effect(() => () => {
    listeners.clear();
  });
  const theme = ctx.theme;
  const panelInfo: ILayout['panelInfo'] = ctx.layout.panelInfo;
  const subscribePanelInfo = (listener: () => void) => panelInfo.subscribe(listener);
  return {
    provider: () => {
      const forms: ConfigForms = ctx.configForms;
      const form = forms.get<{ generation: Record<string, GenerationDefaults> }>('tyloinfer-host');
      const remote: TypertClientRemote = ctx.remote;
      return { hooks: { settings: form }, form, remote };
    },
    launcher: () => ({
      hooks: { navSelection: selection },
      showInference,
      hostVersion: ctx.modules.manifest.release?.version,
    }),
    panel: () => ({
      hooks: { selection, modelState: modelManager },
      watchModels: modelManager.watch,
      modelActions: modelManager.actions,
      pageApi,
      showInference,
      openProductSettings,
      theme,
      subscribeTheme,
      backToChat: () => ctx.layout.selectPanel(null),
    }),
    theme: () => ({
      theme,
      subscribeTheme,
      panelInfo,
      subscribePanelInfo,
      setTheme: (value: string) => {
        theme.setTheme(value);
      },
    }),
  };
}

type Bindings = ReturnType<typeof createBindings>;
export type SlotProps<K extends keyof Bindings> = InjectFace<ReturnType<Bindings[K]>> & {
  t: SlotTranslate;
};

function EngineLauncher({
  wide,
  settingsOpen,
  openSettings,
  t,
  showInference,
  hostVersion,
  useNavSelection,
  usePanelInfo,
}: SlotProps<'launcher'> & Partial<SettingsLauncherOwnerProps> & GlobalStandardProps) {
  const [open, setOpen] = useState(true);
  const selected = useNavSelection((value) => value);
  const active = usePanelInfo((info) => info.activePanelId === mainKey);
  const region = useId();
  return (
    <div className={`tylo-studio-launcher ${wide ? '' : 'tylo-studio-rail'}`}>
      <nav id={region} hidden={!open || !wide} aria-label={t('engine')}>
        {entries.map((entry) => (
          <button
            type="button"
            key={entry}
            aria-current={active && selected === entry ? 'page' : undefined}
            onClick={() => {
              showInference(entry);
            }}
          >
            <Icon name={inferenceIcons[entry]} size={17} />
            <span>{t(entry)}</span>
          </button>
        ))}
      </nav>
      <button
        type="button"
        className="tylo-studio-engine"
        aria-expanded={open}
        aria-controls={region}
        aria-label={t('engine')}
        onClick={() => {
          if (!wide) showInference('overview');
          else setOpen((value) => !value);
        }}
      >
        <Icon name="server-rack" size={18} />
        {wide && <span>{t('engine')}</span>}
        {wide && <span className="tylo-studio-triangle" data-open={open} aria-hidden="true" />}
      </button>
      {openSettings && (
        <button
          type="button"
          className="tylo-studio-settings"
          aria-haspopup="dialog"
          aria-expanded={settingsOpen}
          aria-label={t('settings')}
          onClick={() => {
            openSettings();
          }}
        >
          <Icon name="settings" size={18} />
          {wide && <span>{t('settings')}</span>}
        </button>
      )}
      {wide && (
        <div className="tylo-studio-version">
          <span>
            {productName} {productVersion}
          </span>{' '}
          <span>based on DSH {hostVersion || t('unknownVersion')}</span>
        </div>
      )}
    </div>
  );
}

function DSBotEngineLauncher(props: React.ComponentProps<typeof EngineLauncher>) {
  const [placement, setPlacement] = useState<{ mount: HTMLDivElement; wide: boolean } | null>(null);
  useEffect(() => {
    const mount = document.createElement('div');
    mount.className = 'tylo-studio-dsbot-footer';
    const place = () => {
      const footer = document.querySelector('.bt-leftcol:not([data-leaving]) .bt-leftcol-foot');
      if (!footer) {
        mount.remove();
        setPlacement(null);
        return;
      }
      if (mount.nextElementSibling !== footer) footer.before(mount);
      const wide = !footer.classList.contains('bt-leftcol-foot-rail');
      setPlacement((current) => (current?.wide === wide ? current : { mount, wide }));
    };
    const observer = new MutationObserver(place);
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['data-leaving', 'data-left'],
    });
    place();
    return () => {
      observer.disconnect();
      mount.remove();
    };
  }, []);
  if (placement)
    return createDSBotPortal(<EngineLauncher {...props} wide={placement.wide} />, placement.mount);
  return (
    <div className="tylo-studio-dsbot-classic">
      <EngineLauncher {...props} />
    </div>
  );
}

function useInferencePage({
  t,
  useSelection,
  useModelState,
  watchModels,
  modelActions,
  pageApi,
  showInference,
  openProductSettings,
}: SlotProps<'panel'>) {
  const view = useSelection((value) => value);
  const state = useModelState((value) => value);
  const pageElement = useRef<HTMLElement>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const [directoryOpen, setDirectoryOpen] = useState(false);
  const [logsPaused, setLogsPaused] = useState(false);
  const [analysisSelection, setAnalysisSelection] = useState('');
  const [selectedModel, setSelectedModel] = useState('');
  const [downloadTab, setDownloadTab] = useState<ModelBrowserTab>('official');
  const navigate = (page: PageView, tab?: ModelBrowserTab) => {
    if (page === 'downloads') setDownloadTab(tab || 'official');
    showInference(page);
  };
  const [loadProgress, setLoadProgress] = useState<ModelDescription | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      if (!state.pending) return;
      try {
        const value = await pageApi.modelStatus(state.pending, controller.signal);
        if (!controller.signal.aborted) setLoadProgress(value);
      } catch {
        /* Keep the last snapshot and retry on the next poll. */
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(() => void poll(), 500);
      }
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [state.pending, pageApi]);
  const loadingModels =
    loadProgress?.id === state.pending && loadProgress.state === 'loading'
      ? [loadProgress]
      : state.models.filter((model) => model.state === 'loading');
  const jobs = loadingModels.map(loadingJob);
  const readLoadContext = useCallback(
    (name?: string) => loadContext(state.models.find((model) => model.name === name)?.settings),
    [state.models],
  );
  const language = t('languageCode');
  const tr = useCallback<Translate>((zh, en) => (language === 'zh' ? zh : en), [language]);
  const refresh = useCallback(() => {
    pageApi.invalidate();
    void modelActions.refresh();
    setRefreshKey((value) => value + 1);
  }, [modelActions, pageApi]);
  useEffect(watchModels, [watchModels]);
  useEffect(() => {
    pageElement.current?.scrollTo({ top: 0 });
  }, [view]);
  const currentSelectedModel = state.models.some((model) => model.id === selectedModel)
    ? selectedModel
    : state.models.find((model) => model.state === 'loaded')?.id || state.models[0]?.id || '';
  const pageModel =
    view === 'analysis'
      ? analysisSelection
      : ['overview', 'resources', 'service'].includes(view)
        ? currentSelectedModel
        : '';
  const page = usePageRead(pageApi, view, refreshKey, pageModel);
  const history = useLogHistory(pageApi, state.models, view !== 'logs' || logsPaused, refreshKey);
  const write = useWrite(refresh, refreshKey);
  const reviewed =
    view === 'logs'
      ? history.refreshKey === refreshKey && !history.errors.length
      : !page.loading && Object.values(page.values).every((entry) => !entry.error);
  return {
    view,
    pageElement,
    readLoadContext,
    setLogsPaused,
    props: {
      history,
      initialTab: downloadTab,
      openSettings: openProductSettings,
      ready: reviewed && !state.loading && !state.error,
      values: page.values,
      state,
      actions: modelActions,
      models: state.models,
      api: pageApi,
      write,
      tr,
      go: navigate,
      jobs,
      refreshKey,
      refresh,
      directoryOpen: directoryOpen && view === 'models',
      onDirectoryChange: setDirectoryOpen,
      selectedModel: currentSelectedModel,
      selectModel: setSelectedModel,
      loading: page.loading,
      logsPaused,
      analysisSelection,
      setAnalysisSelection,
    },
  };
}

export type PageProps = ReturnType<typeof useInferencePage>['props'];

function InferencePanel(panel: SlotProps<'panel'>) {
  const { t, theme, subscribeTheme, showInference, backToChat } = panel;
  const appearance = useSyncExternalStore(
    subscribeTheme,
    theme.getTheme.bind(theme),
    theme.getTheme.bind(theme),
  );
  const { props, view, pageElement, readLoadContext, setLogsPaused } = useInferencePage(panel);
  const {
    state,
    tr,
    jobs,
    logsPaused,
    loading,
    refresh,
    onDirectoryChange: setDirectoryOpen,
  } = props;
  const subtitles = {
    overview: tr(
      '模型状态、请求统计和 API 地址。',
      'Model state, request metrics and API addresses.',
    ),
    models: tr(
      '管理模型的文件、加载状态和配置。',
      'Manage model files, loading and configuration.',
    ),
    service: tr(
      '服务器连接、模型别名和远程节点。',
      'Server connection, model aliases and remote nodes.',
    ),
    resources: tr('查看服务器容量和模型缓存。', 'Inspect server capacity and model caches.'),
    downloads: tr(
      '浏览模型仓库，下载所选文件。',
      'Browse model repositories and download selected files.',
    ),
    analysis: tr('检查模型结构和权重信息。', 'Inspect model structure and weights.'),
    logs: tr('查看模型日志和请求性能。', 'Inspect model logs and request metrics.'),
  };
  return (
    <section
      ref={pageElement}
      className="tylo-studio-inference"
      aria-label={t('engine')}
      aria-busy={loading}
      data-inference-page={view}
      data-studio-theme={appearance.active?.colorScheme || appearance.preference}
    >
      <SharedPresenters tr={tr} jobs={jobs} readLoadContext={readLoadContext}>
        <div className="tylo-restored-page">
          <ScreenHeader
            title={view === 'downloads' ? tr('模型下载', 'Model downloads') : t(view)}
            subtitle={subtitles[view]}
            trailing={
              <>
                {view === 'logs' && (
                  <LogUpdateControl paused={logsPaused} onChange={setLogsPaused} tr={tr} />
                )}
                {view === 'models' && (
                  <>
                    <button
                      type="button"
                      onClick={() => {
                        showInference('downloads');
                      }}
                    >
                      <Icon name="download" size={14} />
                      {tr('模型下载', 'Model downloads')}
                    </button>
                    <button
                      type="button"
                      className="primary"
                      onClick={() => {
                        setDirectoryOpen(true);
                      }}
                    >
                      <Icon name="folder" size={14} />
                      {tr('添加模型', 'Add model')}
                    </button>
                  </>
                )}
                <button type="button" onClick={backToChat}>
                  {t('back')}
                </button>
                <button type="button" disabled={state.loading || loading} onClick={refresh}>
                  <Icon name="refresh" size={14} />
                  {t('refresh')}
                </button>
              </>
            }
          />
          {state.error && <p role="alert">{state.error.message}</p>}
          <WriteStatus {...props} />
          {view === 'overview' && <OverviewContent {...props} />}
          {view === 'models' && <ModelsContent {...props} />}
          {view === 'service' && <ServiceContent {...props} />}
          {view === 'resources' && <ResourcesContent {...props} />}
          {view === 'downloads' && <DownloadsContent {...props} />}
          {view === 'analysis' && <AnalysisContent {...props} />}
          {view === 'logs' && <LogsContent {...props} />}
        </div>
      </SharedPresenters>
    </section>
  );
}

function ThemeControls({
  t,
  theme,
  subscribeTheme,
  setTheme,
  panelInfo,
  subscribePanelInfo,
}: SlotProps<'theme'>) {
  const snapshot = useSyncExternalStore(subscribeTheme, () => theme.getTheme());
  const panel = useSyncExternalStore(subscribePanelInfo, () => panelInfo.getSnapshot());
  if (panel.activePanelId !== null) return null;
  return (
    <div className="tylo-studio-theme" role="group" aria-label={t('settings')}>
      {['light', 'dark', 'system'].map((value) => (
        <button
          type="button"
          key={value}
          aria-label={t(value)}
          aria-pressed={snapshot.preference === value}
          onClick={() => {
            setTheme(value);
          }}
        >
          {value === 'light' ? '☀' : value === 'dark' ? '☾' : 'Auto'}
        </button>
      ))}
    </div>
  );
}

function applyProductShell(ctx: PluginContext) {
  ctx.effect(() => applyProductIcon(document));
  ctx.slots.inject('sidebar.brand.mark', () =>
    ctx.slots.register({ name: 'sidebar.brand.mark', priority: -100 }, BrandMark),
  );
  ctx.slots.inject('sidebar.brand.name', () =>
    ctx.slots.register({ name: 'sidebar.brand.name', priority: -100 }, BrandName),
  );
  ctx.slots.inject('conversation.hero.brand.mark', () =>
    ctx.slots.register({ name: 'conversation.hero.brand.mark', priority: -100 }, HomeMark),
  );
  ctx.slots.inject('shell.overlay', () =>
    ctx.slots.register({ name: 'shell.overlay', id: 'tyloinfer-title', order: 110 }, ProductTitle),
  );
  ctx.effect(() => {
    document.body.classList.add('tylo-studio-product');
    return () => {
      document.body.classList.remove('tylo-studio-product');
    };
  });
  ctx.effect(() =>
    ctx.theme.overrideTokens(__TYLOINFER_PLUGIN_NAME__, {
      '--dsw-alias-brand-primary': { light: '#9f6232', dark: '#d6aa73' },
      '--dsw-alias-state-business-primary': { light: '#9f6232', dark: '#d6aa73' },
      '--dsw-alias-button-info-fill': { light: '#9f6232', dark: '#895121' },
      '--dsw-alias-button-info-hover': { light: '#895121', dark: '#9f6232' },
      '--dsw-alias-bg-base': { light: '#ffffff', dark: '#222327' },
      '--dsw-specific-sidebar-fill': { light: '#eef0f3', dark: '#1c1d21' },
    }),
  );
}

export const inject = [
  'slots',
  'layout',
  'locale',
  'theme',
  'connection',
  'modules',
  ...(__TYLOINFER_DSBOT__ ? [] : ['configForms', 'remote', 'remote.session']),
];
export function apply(ctx: PluginContext) {
  ctx.effect(() => ctx.locale.register(namespace, messages));
  if (!__TYLOINFER_DSBOT__) applyProductShell(ctx);
  ctx.effect(() => {
    const style = document.createElement('style');
    style.dataset.tyloinferStudio = '';
    style.textContent = (
      __TYLOINFER_DSBOT__
        ? [stylesheet, pagesStyles, sharedStudioStyles, restoredStyles]
        : [
            stylesheet,
            settingsStyles,
            pagesStyles,
            productStyles,
            sharedStudioStyles,
            restoredStyles,
          ]
    ).join('\n');
    document.head.append(style);
    return () => {
      style.remove();
    };
  });
  const bindings = createBindings(ctx);
  const launcher = __TYLOINFER_DSBOT__
    ? { name: 'sidebar.footer.action', id: mainKey, order: 10 }
    : { name: 'settings.launcher', priority: -100 };
  ctx.slots.inject(launcher.name, () =>
    ctx.slots.register(
      { ...launcher, locale: namespace, inject: bindings.launcher },
      __TYLOINFER_DSBOT__ ? DSBotEngineLauncher : EngineLauncher,
    ),
  );
  ctx.slots.inject('main', () =>
    ctx.slots.register(
      { name: 'main', key: mainKey, locale: namespace, inject: bindings.panel },
      InferencePanel,
    ),
  );
  if (!__TYLOINFER_DSBOT__) {
    ctx.slots.inject('settings.models.provider-card', () =>
      ctx.slots.register(
        {
          name: 'settings.models.provider-card',
          key: 'tyloinfer-host',
          locale: namespace,
          inject: bindings.provider,
        },
        ProviderSettings,
      ),
    );
    ctx.slots.inject('shell.overlay', () =>
      ctx.slots.register(
        {
          name: 'shell.overlay',
          id: 'tyloinfer-theme',
          order: 100,
          locale: namespace,
          inject: bindings.theme,
        },
        ThemeControls,
      ),
    );
  }
}
