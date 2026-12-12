import { optimizationApi } from '../../shared/api/resources/optimizations';
import { downloadsApi } from '../../shared/api/resources/downloads';
import { hubApi } from '../../shared/api/resources/hub';
import { openStudioExternal } from '../../shared/platform/studio';
import { ModelBrowserView, type ModelBrowserProps } from '@shared/features/models/ModelBrowserView';
export type { ModelBrowserTab, DownloadOrigin } from '@shared/features/models/ModelBrowserView';
const services = { hub: hubApi, createDownload: downloadsApi.create, reuse: downloadsApi.reuse, openExternal: openStudioExternal };
export function ModelBrowser(props: ModelBrowserProps) { return <ModelBrowserView {...props} services={services} optimizations={optimizationApi} />; }
