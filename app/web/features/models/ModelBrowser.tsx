import type { ModelBrowserServices } from '@contracts/services';
import { modelsApi } from '../../api/models';
import { jobsApi } from '../../api/jobs';
import { openStudioExternal } from '../../platform/studio';
import { useDownloadReuse } from './useDownloadReuse';
import { ModelBrowserView, type ModelBrowserProps } from '@ui/features/models/ModelBrowserView';
export type { ModelBrowserTab, DownloadOrigin } from '@ui/features/models/ModelBrowserView';
const services = {
  modelsApi,
  createJob: jobsApi.createJob,
  openExternal: openStudioExternal,
  useDownloadReuse,
} satisfies ModelBrowserServices<AbortSignal>;
export function ModelBrowser(props: ModelBrowserProps) {
  return <ModelBrowserView {...props} services={services} />;
}
