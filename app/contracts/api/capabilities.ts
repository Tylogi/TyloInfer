export const serverCapabilities = () => ({
  resources: true,
  analysis: true,
  runtimeConfiguration: true,
  remoteRouting: true,
  officialCatalog: true,
  hubSearch: true,
  hubReadme: true,
  downloadReuse: true,
  cacheReclaim: true,
  modelDeletion: true,
});
export type ServerCapabilities = ReturnType<typeof serverCapabilities>;

export interface ModelFeatureSet {
  text: boolean;
  image_input: boolean;
  video_input: boolean;
  interleaved_vision?: boolean;
  audio_input: boolean;
  audio_output: boolean;
  full_duplex: boolean;
  mtp: boolean;
}

export interface ModelCapabilities {
  media_processor?: string;
  architecture_family: string;
  source: string;
  features: ModelFeatureSet;
}

export interface RuntimeCapabilities {
  model: string;
  model_type: string;
  model_capabilities: ModelCapabilities;
  decision_capabilities?: ModelCapabilities;
  vision_available: boolean;
  mtp_available: boolean;
  duplex_available: boolean;
}
