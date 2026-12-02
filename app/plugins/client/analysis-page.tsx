import React, { useEffect, useState } from 'react';
import { ModelAnalysisView } from '@shared/features/analysis/ModelAnalysisView.tsx';
import { CoreError } from './page-kit.tsx';
export function AnalysisContent({ models, api, tr, refreshKey, analysisSelection: selected, setAnalysisSelection: setSelected }) {
  const [snapshot, setSnapshot] = useState({ loading: false, value: null, error: null });
  useEffect(() => { if (!models.some(item => item.id === selected && item.source === 'local')) setSelected(models.find(item => item.source === 'local')?.id || ''); }, [models, selected, setSelected]);
  useEffect(() => { const controller = new AbortController(); setSnapshot({ loading: Boolean(selected), value: null, error: null }); if (selected) void api.analysis(selected, controller.signal).then(value => { if (!controller.signal.aborted) setSnapshot({ loading: false, value, error: null }); }).catch(error => { if (!controller.signal.aborted) setSnapshot({ loading: false, value: null, error }); }); return () => controller.abort(); }, [api, selected, refreshKey]);
  return <><label>{tr('分析模型', 'Analyze model')}<select value={selected} onChange={event => setSelected(event.target.value)}><option value="">—</option>{models.filter(model => model.source === 'local').map(model => <option key={model.id} value={model.id}>{model.name}</option>)}</select></label>{snapshot.loading && <p role="status">{tr('正在读取模型结构…', 'Reading model structure…')}</p>}{snapshot.error && <CoreError error={snapshot.error} />}{snapshot.value && <ModelAnalysisView key={selected + refreshKey} analysis={snapshot.value} tr={tr} />}</>;
}
