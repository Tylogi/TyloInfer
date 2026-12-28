import type { ComponentProps } from 'react';
import { modelsApi } from '../../api/resources/models';
import { jobsApi } from '../../api/resources/jobs';
import { openStudioExternal } from '../../platform/studio';
import { useDownloadReuse } from './useDownloadReuse';
import { CommunityModelBrowserView } from '@ui/features/models/CommunityModelBrowserView';
const services = {
  modelsApi,
  createJob: jobsApi.createJob,
  openExternal: openStudioExternal,
  useDownloadReuse,
};
export function CommunityModelBrowser(
  props: Omit<ComponentProps<typeof CommunityModelBrowserView>, 'services'>,
) {
  return <CommunityModelBrowserView {...props} services={services} />;
}
