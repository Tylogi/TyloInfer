import { useCallback } from 'react';
import { getApiBaseUrl, getApiToken } from '../../shared/api/client';
import { runtimeApi } from '../../shared/api/resources/runtime';
import { useServingFeed, type ServingReader } from './useServingFeed';

export function useServingStatistics(scope: 'session' | 'alltime', revision: number, model?: string) {
  const endpoint = getApiBaseUrl(), credential = getApiToken();
  const read = useCallback<ServingReader>((scope, model, signal) => runtimeApi.servingStatistics(scope, signal, model), [endpoint, credential]);
  return useServingFeed(read, scope, model, revision);
}
