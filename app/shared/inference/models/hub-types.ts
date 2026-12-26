export type HubProvider = 'huggingface' | 'modelscope';
export interface HubFile {
  path: string;
  url: string;
  size?: number;
  sha256?: string;
}
export interface HubReference {
  provider: HubProvider;
  repository: string;
  revision?: string;
}
export interface HubModel extends HubReference {
  revision: string;
  description: string;
  downloads: number;
  likes: number;
  tags: string[];
  files: HubFile[];
  parameters?: number;
  architecture?: string;
  license?: string;
}
export type HubSummary = Omit<HubModel, 'files' | 'revision'>;
export interface OfficialModels {
  models: HubSummary[];
  fetchedAt: string | null;
  errors: string[];
}
