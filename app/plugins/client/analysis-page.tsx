import React, { useEffect, useState } from 'react';
import { AnalysisWorkspaceView } from '@shared/features/analysis/AnalysisWorkspaceView.tsx';
import { CoreError } from './page-kit.tsx';
export function AnalysisContent({ models, values, api, tr, refreshKey, refresh, analysisSelection: selected, setAnalysisSelection: setSelected }) {
  const [snapshot, setSnapshot] = useState({ loading: false, value: null, error: null });
  useEffect(() => { if (!models.some(item => item.id === selected && item.source === 'local')) setSelected(models.find(item => item.source === 'local')?.id || ''); }, [models, selected, setSelected]);
  useEffect(() => { const controller = new AbortController(); setSnapshot({ loading: Boolean(selected), value: null, error: null }); if (selected) void api.analysis(selected, controller.signal).then(value => { if (!controller.signal.aborted) setSnapshot({ loading: false, value, error: null }); }).catch(error => { if (!controller.signal.aborted) setSnapshot({ loading: false, value: null, error }); }); return () => controller.abort(); }, [api, selected, refreshKey]);
  return <AnalysisWorkspaceView models={values.catalog?.value?.data ?? []} selected={selected} analysis={snapshot.value}
    loading={snapshot.loading} listing={!values.catalog} error={snapshot.error?.message || values.catalog?.error?.message || ''}
    onSelect={setSelected} onRefresh={refresh} tr={tr} />;
}
