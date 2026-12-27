import { AnalysisWorkspaceView } from '@shared/features/analysis/AnalysisWorkspaceView';
import { useEffect, useEffectEvent, useState } from 'react';
import { useSearchParams } from 'react-router';
import { errorMessage } from '@contracts/format/numbers';
import { useRuntime } from '../../app/RuntimeProvider';
import { modelsApi } from '../../shared/api/resources/models';
import type { CheckpointAnalysis, ModelArtifact } from '@contracts/api';
import { useSettings } from '../settings/SettingsProvider';

export function AnalysisPage() {
  const { connectionRevision } = useRuntime();
  return <Analysis key={connectionRevision} />;
}
function Analysis() {
  const { tr } = useSettings();
  const { selectedModel } = useRuntime();
  const currentModel = useEffectEvent(() => selectedModel);
  const [search, setSearch] = useSearchParams();
  const [models, setModels] = useState<ModelArtifact[]>([]);
  const [selected, setSelected] = useState(search.get('checkpoint') ?? '');
  const [analysis, setAnalysis] = useState<CheckpointAnalysis | null>(null);
  const [loading, setLoading] = useState(true);
  const [listing, setListing] = useState(true);
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let current = true;
    void modelsApi
      .modelArtifacts(revision > 0)
      .then((items) => {
        if (!current) return;
        setModels(items);
        setLoading(items.length > 0);
        const active = currentModel();
        setSelected((previous) =>
          items.some((item) => item.id === previous)
            ? previous
            : (items.find((item) => item.name === active)?.id ??
              items.find((item) => item.complete)?.id ??
              items[0]?.id ??
              ''),
        );
      })
      .catch((cause) => {
        if (current) {
          setError(errorMessage(cause));
          setLoading(false);
        }
      })
      .finally(() => {
        if (current) {
          setListing(false);
        }
      });
    return () => {
      current = false;
    };
  }, [revision]);
  const checkpoint = models.find((item) => item.id === selected);
  const incomplete = !!checkpoint && !checkpoint.complete;
  useEffect(() => {
    if (listing || !selected || incomplete) return;
    const controller = new AbortController();
    void modelsApi
      .checkpointAnalysis(selected, controller.signal)
      .then((result) => {
        if (!controller.signal.aborted) setAnalysis(result);
      })
      .catch((cause) => {
        if (!controller.signal.aborted) setError(errorMessage(cause));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => {
      controller.abort();
    };
  }, [selected, listing, incomplete]);
  return (
    <AnalysisWorkspaceView
      models={models}
      selected={selected}
      analysis={analysis}
      loading={!incomplete && loading}
      listing={listing}
      error={
        incomplete
          ? tr(
              '分片不完整，补全文件后才能分析模型。',
              'Model shards are incomplete. Restore the missing files before analysis.',
            )
          : error
      }
      onSelect={(id) => {
        if (selected !== id) {
          setAnalysis(null);
          setLoading(true);
          setError('');
          setSelected(id);
        }
        setSearch({ checkpoint: id }, { replace: true });
      }}
      onRefresh={() => {
        setListing(true);
        setLoading(true);
        setError('');
        setModels([]);
        setAnalysis(null);
        setRevision((value) => value + 1);
      }}
      tr={tr}
    />
  );
}
