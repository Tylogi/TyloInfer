import { act, render, screen } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { activeInstanceFor, ModelLoadProgress } from '@shared/features/models/ModelLoadProgress';
import { useJobStore } from '../../stores/jobStore';
import type { JobResource, RuntimeInstance } from '@shared/types/api';

vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));

beforeEach(() => {
  useJobStore.setState({ jobs: [] });
});

function job(progress: number, status: JobResource['status'] = 'running'): JobResource {
  return {
    id: 'load',
    kind: 'model.load',
    payload: { model: 'test-model' },
    progress,
    status,
    cancel_requested: false,
    created_at: '2026-01-01',
    updated_at: '2026-01-01',
  };
}

it('shows an indeterminate bar until the worker reports measurable progress', () => {
  useJobStore.setState({ jobs: [job(0, 'queued')] });
  render(<ModelLoadProgress model="test-model" />);
  expect(screen.getByRole('progressbar')).not.toHaveAttribute('aria-valuenow');
  expect(screen.getByText('Queued')).toBeInTheDocument();
  act(() => {
    useJobStore.setState({ jobs: [job(0.02)] });
  });
  expect(screen.getByRole('progressbar')).not.toHaveAttribute('aria-valuenow');
  expect(screen.getByText('Preparing')).toBeInTheDocument();
  act(() => {
    useJobStore.setState({ jobs: [job(0.25)] });
  });
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '25');
  expect(screen.getByText('25%')).toBeInTheDocument();
  act(() => {
    useJobStore.setState({ jobs: [job(0.75)] });
  });
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '75');
  act(() => {
    useJobStore.setState({ jobs: [job(1, 'succeeded')] });
  });
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
});

it('isolates models and hides terminal jobs', () => {
  useJobStore.setState({ jobs: [job(0.5)] });
  const { rerender } = render(<ModelLoadProgress model="other-model" />);
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
  rerender(<ModelLoadProgress model="test-model" />);
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '50');
  act(() => {
    useJobStore.setState({ jobs: [job(0.5, 'cancelling')] });
  });
  expect(screen.getByText('Cancelling')).toBeInTheDocument();
  act(() => {
    useJobStore.setState({ jobs: [job(0.5, 'failed')] });
  });
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
});

it('displays measured native layer progress and switches to initialization', () => {
  const native = {
    ...job(0),
    payload: { artifact_id: 'artifact-a' },
    progress_data: { phase: 'loading', completed_layers: 0, total_layers: 40 },
  };
  useJobStore.setState({ jobs: [native] });
  render(<ModelLoadProgress model="test-model" artifactId="artifact-a" />);
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '0');
  act(() => {
    useJobStore.setState({
      jobs: [
        {
          ...native,
          progress: 0.4,
          progress_data: { phase: 'loading', completed_layers: 16, total_layers: 40 },
        },
      ],
    });
  });
  expect(screen.getByText('16 / 40 layers · 40%')).toBeInTheDocument();
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '40');
  expect(screen.getByText('Loading weights')).toBeInTheDocument();
  act(() => {
    useJobStore.setState({
      jobs: [
        {
          ...native,
          progress: 1,
          progress_data: { phase: 'initializing', completed_layers: 40, total_layers: 40 },
        },
      ],
    });
  });
  expect(screen.getByText('Initializing')).toBeInTheDocument();
});

it('does not render invalid or excessive percentages', () => {
  useJobStore.setState({ jobs: [job(Number.NaN)] });
  render(<ModelLoadProgress model="test-model" />);
  expect(screen.getByRole('progressbar')).not.toHaveAttribute('aria-valuenow');
  act(() => {
    useJobStore.setState({ jobs: [job(1.5)] });
  });
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '100');
});

it('matches native artifact IDs and reports phases and deferred cancellation without percentages', () => {
  const native = {
    ...job(0.75),
    payload: { artifact_id: 'artifact-a' },
    progress_data: { phase: 'loading' },
  };
  useJobStore.setState({ jobs: [native] });
  render(<ModelLoadProgress model="test-model" artifactId="artifact-a" />);
  expect(screen.getByText('Loading weights')).toBeInTheDocument();
  expect(screen.getByRole('progressbar')).not.toHaveAttribute('aria-valuenow');
  expect(screen.queryByText(/%/)).not.toBeInTheDocument();
  act(() => {
    useJobStore.setState({ jobs: [{ ...native, status: 'cancelling' }] });
  });
  expect(screen.getByText('Cancelling after native loading returns')).toBeInTheDocument();
});

it('selects the live artifact for settings and draft controls when names collide', () => {
  const instances = [
    { id: 'other', model: 'same', state: 'ready' },
    { id: 'main', model: 'same', state: 'failed' },
    { id: 'worker', artifact_id: 'main', model: 'same', state: 'ready' },
  ] as RuntimeInstance[];
  expect(activeInstanceFor(instances, 'main')?.id).toBe('worker');
  expect(activeInstanceFor(instances.slice(0, 2), 'main')).toBeUndefined();
});
