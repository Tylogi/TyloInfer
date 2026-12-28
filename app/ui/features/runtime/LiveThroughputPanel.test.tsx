import { itemAt } from '../../../contracts/tests/itemAt.ts';
import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { ServingStatistics, ServingRequestActivity } from '@contracts/api/serving';
import { LiveThroughputPanel } from './LiveThroughputPanel';
import { ExpertHeatmap } from './ExpertHeatmap';
import { liveThroughput } from './liveThroughput';
import { expertCells, expertRows, sameExperts } from './expertMap';

vi.mock('../../primitives/presentation', () => ({
  useSharedDisplay: () => ({ tr: (_zh: string, en: string) => en, settings: { theme: 'dark' } }),
}));
const request = (id: string, speed: number, peak = speed): ServingRequestActivity => ({
  id,
  phase: 'generating',
  processed_tokens: 100,
  prompt_tokens: 120,
  cached_tokens: 20,
  generated_tokens: 101,
  first_step_tokens: 1,
  prefill_tps: 1000,
  decode_tps: speed,
  average_decode_tps: 75,
  peak_decode_tps: peak,
  elapsed_seconds: 2,
  updated_at: 10,
});
function snapshot(requests = [request('one', 80)]): ServingStatistics {
  return {
    scope: 'session',
    started_at: 1,
    sampled_at: 10,
    totals: {
      completed_requests: 5,
      prompt_tokens: 500,
      prefill_tokens: 500,
      completion_tokens: 500,
      cached_tokens: 0,
      prefill_tps: 2000,
      decode_tps: 40,
      ttft_ms: 100,
      cache_hit_rate: 0,
    },
    activity: [
      {
        model: 'model',
        instance_id: 'instance',
        state: 'loaded',
        active_requests: requests.length,
        queued_requests: 0,
        sample_age_seconds: 0,
        requests,
      },
    ],
  };
}

it('adds simultaneous throughput without adding peaks from unrelated windows', () => {
  const value = liveThroughput(snapshot([request('one', 40, 90), request('two', 50, 100)]));
  expect(value.current).toBe(90);
  expect(value.peak).toBe(100);
  expect(value.generating).toBe(2);
});

it('shows a total beside smaller per-request rates with one aggregate curve', () => {
  const { container, rerender } = render(
    <LiveThroughputPanel data={snapshot([request('one', 40), request('two', 50)])} />,
  );
  expect(screen.getByText('Decode · Total throughput')).toBeInTheDocument();
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('90');
  expect(screen.getAllByLabelText('Request speed')[0]).toHaveTextContent('40');
  expect(screen.getAllByLabelText('Request speed')[1]).toHaveTextContent('50');
  expect(container.querySelector('.throughput-status')).toBeNull();
  const next = snapshot([request('two', 55), request('one', 45)]);
  next.sampled_at = 11;
  rerender(<LiveThroughputPanel data={next} />);
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('100');
  expect(screen.getAllByLabelText('Request speed')[0]).toHaveTextContent('45');
  expect(screen.getAllByLabelText('Request speed')[1]).toHaveTextContent('55');
  expect(container.querySelectorAll('.throughput-line')).toHaveLength(1);
});

it('retains a concurrent run total and its curve after the requests complete separately', () => {
  const first = snapshot([request('one', 40), request('two', 50)]);
  const { container, rerender } = render(<LiveThroughputPanel data={first} />);
  const next = structuredClone(first);
  next.sampled_at = 11;
  rerender(<LiveThroughputPanel data={next} />);
  const remaining = snapshot([request('two', 50)]);
  remaining.sampled_at = 12;
  itemAt(remaining.activity, 0).last_request = {
    ...request('one', 40),
    phase: 'completed',
    average_decode_tps: 40,
  };
  rerender(<LiveThroughputPanel data={remaining} />);
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('50');
  expect(screen.getAllByLabelText('Request speed')).toHaveLength(2);
  const done = snapshot([]);
  done.sampled_at = 13;
  itemAt(done.activity, 0).last_request = {
    ...request('two', 50),
    phase: 'completed',
    average_decode_tps: 50,
  };
  rerender(<LiveThroughputPanel data={done} />);
  expect(container.querySelector('.throughput-status')).toBeNull();
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('76.7');
  expect(screen.getAllByLabelText('Request speed')[0]).toHaveTextContent('40');
  expect(screen.getAllByLabelText('Request speed')[1]).toHaveTextContent('50');
  expect(container.querySelectorAll('.throughput-line')).toHaveLength(1);
  const single = snapshot([request('three', 110)]);
  single.sampled_at = 14;
  rerender(<LiveThroughputPanel data={single} />);
  expect(screen.queryByText('Decode · Total throughput')).toBeNull();
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('110');
});

it('keeps all three request rates as concurrent requests finish and clears them for a new run', () => {
  const streams = [request('one', 40), request('two', 50), request('three', 60)];
  const { container, rerender } = render(<LiveThroughputPanel data={snapshot(streams)} />);
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('150');
  expect(screen.getAllByLabelText('Request speed').map((output) => output.textContent)).toEqual([
    '40',
    '50',
    '60',
  ]);
  for (let completed = 1; completed <= 3; completed++) {
    const data = snapshot(streams.slice(completed));
    data.sampled_at = 10 + completed;
    const finished = itemAt(streams, completed - 1);
    itemAt(data.activity, 0).last_request = {
      ...finished,
      phase: 'completed',
      average_decode_tps: finished.decode_tps,
    };
    rerender(<LiveThroughputPanel data={data} />);
    expect(screen.getAllByLabelText('Request speed').map((output) => output.textContent)).toEqual([
      '40',
      '50',
      '60',
    ]);
    expect(container.querySelectorAll('[title="Finished · Average speed"]')).toHaveLength(
      completed,
    );
    expect(container.querySelectorAll('[title="Generating · Live speed"]')).toHaveLength(
      3 - completed,
    );
    if (completed < 3)
      expect(screen.getByLabelText('Decode speed')).toHaveTextContent(
        completed === 1 ? '110' : '60',
      );
  }
  const next = snapshot([request('four', 70), request('five', 80)]);
  next.sampled_at = 14;
  rerender(<LiveThroughputPanel data={next} />);
  expect(screen.getAllByLabelText('Request speed').map((output) => output.textContent)).toEqual([
    '70',
    '80',
  ]);
});

it('does not join the total curve across stale samples', () => {
  const initial = snapshot([request('one', 40), request('two', 50)]);
  const { container, rerender } = render(<LiveThroughputPanel data={initial} />);
  for (let at = 11; at <= 15; ++at) {
    const next = structuredClone(initial);
    next.sampled_at = at;
    if (at === 13) itemAt(next.activity, 0).sample_age_seconds = 4;
    rerender(<LiveThroughputPanel data={next} />);
    if (at === 13) expect(screen.getAllByLabelText('Request speed')[0]).toHaveTextContent('--');
  }
  expect(container.querySelectorAll('.throughput-line')).toHaveLength(2);
});

it('keeps current, peak and last-request averages distinct as rates fall', () => {
  const { rerender } = render(<LiveThroughputPanel data={snapshot()} />);
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('80');
  expect(screen.getByLabelText('Peak speed')).toHaveTextContent('80');
  const lower = snapshot([request('one', 50, 80)]);
  lower.sampled_at = 11;
  rerender(<LiveThroughputPanel data={lower} />);
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('50');
  expect(screen.getByLabelText('Peak speed')).toHaveTextContent('80');
  const finished = snapshot([]);
  finished.sampled_at = 12;
  itemAt(finished.activity, 0).last_request = { ...request('one', 75, 80), phase: 'completed' };
  rerender(<LiveThroughputPanel data={finished} />);
  expect(screen.getByText('Last request')).toBeInTheDocument();
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('75');
  expect(screen.getByLabelText('Peak speed')).toHaveTextContent('80');
});

it('suppresses stale live rates and includes reused tokens in prefill progress', () => {
  const data = snapshot();
  itemAt(data.activity, 0).sample_age_seconds = 4;
  expect(liveThroughput(data).current).toBeNull();
  const { rerender } = render(<LiveThroughputPanel data={data} />);
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('--');
  const prefill = snapshot([{ ...request('one', 0), phase: 'prefilling' }]);
  rerender(<LiveThroughputPanel data={prefill} />);
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '100');
  rerender(<LiveThroughputPanel data={snapshot()} error="Disconnected" />);
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('--');
});

it('filters live requests and clears an unrelated model peak', () => {
  const { rerender } = render(<LiveThroughputPanel data={snapshot()} model="model" />);
  rerender(<LiveThroughputPanel data={snapshot([])} model="another" />);
  expect(screen.getByLabelText('Peak speed')).toHaveTextContent('--');
  expect(liveThroughput(snapshot(), 'another').current).toBeNull();
});

it('renders reported expert heat and actual residency, with keyboard inspection', () => {
  const data = snapshot();
  itemAt(data.activity, 0).experts = [
    { id: 'layer', layer: 3, device: 0, sampled: true, heat: [10, 20, 0], resident: [255, 0, 128] },
    { id: 'predictor', layer: -1, device: 0, sampled: true, heat: [99], resident: [255] },
  ];
  const { rerender } = render(<ExpertHeatmap data={data} model="model" />);
  expect(screen.getByText('3 / 3 experts')).toBeInTheDocument();
  expect(screen.getByText('33.3')).toBeInTheDocument();
  expect(
    screen.getByRole('combobox', { name: 'Inspect layer' }).querySelectorAll('option'),
  ).toHaveLength(2);
  expect(screen.queryByText('Auxiliary')).toBeNull();
  fireEvent.keyDown(screen.getByRole('img'), { key: 'ArrowRight' });
  expect(screen.getByRole('status')).toHaveTextContent('L3 · E1 · Heat 20 · GPU0 0%');
  fireEvent.click(screen.getByRole('button', { name: 'Residency' }));
  expect(screen.getByRole('button', { name: 'Residency' })).toHaveAttribute('aria-pressed', 'true');
  rerender(<ExpertHeatmap data={data} model="dense" />);
  expect(screen.queryByLabelText('Expert heatmap')).toBeNull();
});

it('samples every layer at stable positions and exposes every expert in a selected layer', () => {
  const data = snapshot();
  itemAt(data.activity, 0).experts = Array.from({ length: 40 }, (_, layer) => ({
    id: String(layer),
    layer,
    device: 0,
    sampled: true,
    heat: Array.from({ length: 256 }, (_, expert) => expert),
    resident: Array(256).fill(255),
  }));
  const rows = expertRows(data);
  const cells = expertCells(rows);
  expect(cells).toHaveLength(640);
  expect(new Set(cells.map((cell) => cell.row.layer)).size).toBe(40);
  expect(new Set(cells.map((cell) => cell.key)).size).toBe(640);
  const changed = structuredClone(data);
  itemAt(itemAt(changed.activity, 0).experts!, 0).heat[0] = 1000;
  expect(expertCells(expertRows(changed)).map((cell) => cell.key)).toEqual(
    cells.map((cell) => cell.key),
  );
  render(<ExpertHeatmap data={data} model="model" />);
  fireEvent.change(screen.getByRole('combobox', { name: 'Inspect layer' }), {
    target: { value: itemAt(rows, 3).key },
  });
  expect(screen.getByText('L3 · 256 experts')).toBeInTheDocument();
  expect(screen.getByRole('img').querySelectorAll('rect')).toHaveLength(256);
});

it('does not redraw the mosaic for speed-only updates or pointer inspection', async () => {
  const data = snapshot();
  itemAt(data.activity, 0).experts = [
    { id: 'layer', layer: 0, device: 0, sampled: true, heat: [1, 2], resident: [255, 0] },
  ];
  const { rerender } = render(<ExpertHeatmap data={data} />);
  const mosaic = screen.getByRole('img');
  const mutations: MutationRecord[] = [];
  const observer = new MutationObserver((records) => mutations.push(...records));
  observer.observe(mosaic, { attributes: true, childList: true, subtree: true });
  const speed = structuredClone(data);
  itemAt(itemAt(speed.activity, 0).requests, 0).decode_tps = 120;
  expect(sameExperts(data, speed)).toBe(true);
  rerender(<ExpertHeatmap data={speed} />);
  fireEvent.pointerMove(mosaic.querySelector('rect')!);
  await Promise.resolve();
  expect(mutations).toHaveLength(0);
  observer.disconnect();
  itemAt(itemAt(speed.activity, 0).experts!, 0).resident[1] = 255;
  expect(sameExperts(data, speed)).toBe(false);
});

it('leaves an empty speed chart free of explanatory text', () => {
  render(<LiveThroughputPanel data={snapshot([])} />);
  expect(screen.queryByText('The chart fills as tokens arrive')).toBeNull();
});

it('retains the full sixty-second window even when refreshes arrive more frequently', () => {
  const { container, rerender } = render(<LiveThroughputPanel data={snapshot()} />);
  for (let i = 1; i <= 150; i++) {
    const data = snapshot();
    data.sampled_at = 10 + i * 0.2;
    rerender(<LiveThroughputPanel data={data} />);
  }
  const path = () => container.querySelector('.throughput-line')!.getAttribute('d')!;
  expect(path().match(/[ML]/g)).toHaveLength(151);
  expect(path()).toMatch(/^M320\.0,/);
  const later = snapshot();
  later.sampled_at = 80;
  rerender(<LiveThroughputPanel data={later} />);
  expect(path().match(/[ML]/g)).toHaveLength(102);
  expect(path()).toMatch(/^M0\.0,/);
});
