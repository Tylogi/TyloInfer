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
