import { type Dispatch, type FormEvent, type RefObject, type SetStateAction } from 'react';
import type { ModelArtifact, ModelDeletionPlan, ModelDirectoryList, RuntimeInstance, RuntimeStatus } from './api';
import { type LoadContextDefaults } from './load-context';

export interface ModelDraftSelection { mtpId: string | null; draftId: string | null; enabled?: boolean }

export interface ModelCatalogProps { catalog: ModelCatalog }

export interface ModelCatalog {
    connectionRevision: number;
    runtime: RuntimeStatus | null;
    artifacts: ModelArtifact[];
    busy: boolean;
    pendingLoadId: string | null;
    finishingLoads?: ReadonlyMap<string, string>;
    instances: RuntimeInstance[];
    modelFilter: string;
    setModelFilter: Dispatch<SetStateAction<string>>;
    filteredArtifacts: ModelArtifact[];
    loadPinned: boolean;
    loadContext: LoadContextDefaults;
    loadContextForModel: (model: ModelArtifact) => LoadContextDefaults;
    setLoadContext: (value: LoadContextDefaults) => void;
    loadDeviceIds: string[];
    setLoadDeviceIds: (deviceIds: string[]) => void;
    setLoadPinned: (pinned: boolean) => void;
    loadIdleTtl: number | null;
    setLoadIdleTtl: (idleTtl: number | null) => void;
    modelBrowser: ModelDirectoryList | null;
    modelBrowserOpen: boolean;
    modelFolderPath: string;
    modelBrowserError: string;
    modelBrowserLoading: boolean;
    modelFilesMode: boolean;
    setModelBrowserOpen: (open: boolean) => void;
    modelDirectoryPath: string;
    setModelDirectoryPath: Dispatch<SetStateAction<string>>;
    modelBrowserTriggerRef: RefObject<HTMLElement | null>;
    openStudioPage: (_view: string, page: 'models') => void | Promise<void>;
    chooseModelDirectory: () => Promise<void>;
    jumpToModelDirectory: (event: FormEvent<HTMLFormElement>) => Promise<void>;
    openModelDirectory: (directoryId?: string | null, path?: string | null) => Promise<void>;
    openModelFiles: (modelId: string) => Promise<void>;
    openCurrentDirectory: () => Promise<void>;
    registerCurrentModelDirectory: () => Promise<void>;
    unloadInstance: (id: string) => Promise<boolean | void>;
    loadArtifact: (id: string, companions?: string[], draftId?: string, mtpId?: string | null) => Promise<void>;
    modelDeletion: ModelDeletionPlan | null;
    deletionTriggerRef: RefObject<HTMLElement | null>;
    prepareModelDeletion: (modelId: string) => Promise<void>;
    cancelModelDeletion: () => void;
    confirmModelDeletion: () => Promise<void>;
    settingsModel: string | null;
    setSettingsModel: Dispatch<SetStateAction<string | null>>;
    openModelSettings: (id: string) => void;
    modelSettingsTriggerRef: RefObject<HTMLElement | null>;

}
