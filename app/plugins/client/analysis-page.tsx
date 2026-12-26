import type { PageProps } from './client';
import { useEffect } from 'react';
import { AnalysisWorkspaceView } from '@shared/features/analysis/AnalysisWorkspaceView.tsx';
export function AnalysisContent({
  models,
  values,
  tr,
  refresh,
  analysisSelection: selected,
  setAnalysisSelection: setSelected,
}: PageProps) {
  useEffect(() => {
    if (!models.some((item) => item.id === selected && item.source === 'local'))
      setSelected(models.find((item) => item.source === 'local')?.id || '');
  }, [models, selected, setSelected]);
  return (
    <AnalysisWorkspaceView
      models={values.catalog?.value?.data ?? []}
      selected={selected}
      analysis={values.analysis?.value}
      loading={Boolean(selected && !values.analysis)}
      listing={!values.catalog}
      error={values.analysis?.error?.message || values.catalog?.error?.message || ''}
      onSelect={setSelected}
      onRefresh={refresh}
      tr={tr}
    />
  );
}
