import { useEffect, useRef, useState } from 'react';
import { useLocation } from 'react-router';
import { useSettings } from '../settings/SettingsProvider';
import { Icon, ScreenHeader } from '@ui/primitives/display';
import { useModelCatalog } from './useModelCatalog';
import { ModelDirectoryDialog } from '@ui/features/models/ModelDirectoryDialog';
import { ModelSettingsDialog } from './ModelSettingsDialog';
import { LocalCheckpoints } from '@ui/features/models/LocalCheckpoints';
import { ModelLibrarySummary } from '@ui/features/models/ModelLibrarySummary';
import { ModelUnloadDialogView } from '@ui/features/models/ModelUnloadDialogView';
import '@ui/styles/configuration-layout.css';

export function ModelsPage() {
  const catalog = useModelCatalog();
  const { tr } = useSettings();
  const [unload, setUnload] = useState<{ id: string; revision: number } | null>(null);
  const [force, setForce] = useState(false);
  const unloadTrigger = useRef<HTMLElement | null>(null);
  const activeUnloadId =
    unload && unload.revision === catalog.connectionRevision ? unload.id : null;
  const unloadModel = catalog.instances.find((instance) => instance.id === activeUnloadId);
  const displayedCatalog = {
    ...catalog,
    unloadInstance: (id: string) => {
      unloadTrigger.current =
        document.activeElement instanceof HTMLElement ? document.activeElement : null;
      setForce(false);
      setUnload({ id, revision: catalog.connectionRevision });
      return Promise.resolve(true);
    },
  };
  const { hash } = useLocation();
  const checkpoints = useRef<HTMLElement | null>(null);
  useEffect(() => {
    if (hash === '#local-checkpoints') checkpoints.current?.scrollIntoView({ block: 'start' });
  }, [hash, catalog.catalogReady]);
  const {
    artifacts,
    busy,
    catalogReady,
    catalogError,
    openStudioPage,
    chooseModelDirectory,
    modelFolderPath,
  } = catalog;
  return (
    <section className="dashboard-view">
      <ScreenHeader
        title={tr('模型', 'Models')}
        subtitle={tr('管理本地模型与运行实例。', 'Manage local models and runtime instances.')}
        trailing={
          <>
            <button type="button" disabled={busy} onClick={() => void catalog.refreshCatalog()}>
              {tr('刷新模型', 'Refresh models')}
            </button>
            <button onClick={() => openStudioPage('lab', 'models')} type="button">
              <Icon name="download" size={14} />
              {tr('模型下载', 'Model downloads')}
            </button>
            <button
              className="primary"
              disabled={busy}
              onClick={() => void chooseModelDirectory()}
              type="button"
            >
              <Icon name="folder" size={14} />
              {tr('添加模型', 'Add model')}
            </button>
          </>
        }
      />
      {catalogError && (
        <p role="alert">
          {tr('无法读取模型列表。', 'Could not read the model list.')} {catalogError}
        </p>
      )}
      {!catalogReady && !catalogError && (
        <p role="status">{tr('正在读取模型列表…', 'Loading models…')}</p>
      )}
      {catalogReady && (
        <>
          <ModelLibrarySummary
            artifacts={artifacts}
            instances={catalog.instances}
            folderPath={modelFolderPath}
            busy={busy}
            onChooseFolder={() => void chooseModelDirectory()}
            tr={tr}
          />
          <section id="local-checkpoints" ref={checkpoints}>
            <LocalCheckpoints catalog={displayedCatalog} />
          </section>
        </>
      )}
      {unloadModel && (
        <ModelUnloadDialogView
          model={unloadModel.model}
          force={force}
          onForceChange={setForce}
          disabled={busy}
          pending={busy}
          onClose={() => {
            setUnload(null);
          }}
          triggerRef={unloadTrigger}
          tr={tr}
          onSubmit={async (event) => {
            event.preventDefault();
            if (await catalog.unloadInstance(unloadModel.id, force)) setUnload(null);
          }}
        />
      )}
      <ModelSettingsDialog
        key={`${catalog.connectionRevision}:${catalog.settingsModel ?? ''}`}
        catalog={catalog}
      />
      <ModelDirectoryDialog catalog={catalog} />
    </section>
  );
}
