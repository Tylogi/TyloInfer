import { useEffect, useState } from 'react';
import { useRuntime } from '../../app/RuntimeProvider';
import { modelObjects, type ModelAnalysis } from '../../shared/api/resources/modelObjects';
import { useSettings } from '../settings/SettingsProvider';
import { ScreenHeader } from '@shared/ui/display';
import { ModelAnalysisView } from '@shared/features/analysis/ModelAnalysisView';
import { errorMessage } from '@shared/formatters';
export function AnalysisPage() {
  const { models, selectedModel, setSelectedModel, connectionRevision } = useRuntime();
  const { tr } = useSettings();
  const local = models.filter(model => model.source === 'local');
  const id = local.some(model => model.id === selectedModel) ? selectedModel : local[0]?.id ?? '';
  const [analysis, setAnalysis] = useState<ModelAnalysis | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    const controller = new AbortController(); setAnalysis(null); setError(''); setLoading(Boolean(id));
    if (id) void modelObjects.analysis(id, controller.signal).then(value => { if (!controller.signal.aborted) setAnalysis(value); }).catch(cause => { if (!controller.signal.aborted) setError(errorMessage(cause)); }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [id, connectionRevision, revision]);
  return <section className="dashboard-view"><ScreenHeader title={tr('模型分析', 'Model analysis')} subtitle={tr('检查模型结构、张量与实际量化精度。', 'Inspect model structure, tensors and measured quantization precision.')} trailing={<button disabled={loading || !id} onClick={() => setRevision(value => value + 1)}>{tr('刷新', 'Refresh')}</button>} /><div className="analysis-checkpoint-bar"><label>{tr('模型', 'Model')}<select value={id} onChange={event => setSelectedModel(event.target.value)}><option value="">{tr('选择模型', 'Choose model')}</option>{local.map(model => <option key={model.id} value={model.id}>{model.name}</option>)}</select></label></div>
    {loading && <p role="status">{tr('正在读取模型…', 'Reading model…')}</p>}{error && <p role="alert">{error}</p>}{!id && <p>{tr('请先登记本地模型。', 'Register a local model first.')}</p>}{analysis && <ModelAnalysisView key={`${id}:${revision}:${connectionRevision}`} analysis={analysis} tr={tr} />}
  </section>;
}
