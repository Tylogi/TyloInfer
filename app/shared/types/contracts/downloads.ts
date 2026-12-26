export type {
  DownloadSnapshot as Download,
  DownloadEvent,
  DownloadStatus,
} from '../../inference/models/downloads/types';
import type { HubProvider } from './hub';

export interface DownloadRequest {
  provider: HubProvider;
  repository: string;
  revision?: string;
  directory: string;
  files?: string[];
}
