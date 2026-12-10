import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { ServingStatistics, ServingRequestActivity } from '../../shared/api/contracts/runtime';
import { LiveThroughputPanel } from './LiveThroughputPanel';
import { ExpertHeatmap } from './ExpertHeatmap';
import { liveThroughput } from './liveThroughput';
import { expertCells, expertRows, sameExperts } from './expertMap';

vi.mock('../settings/SettingsProvider', () => ({ useSettings: () => ({ tr: (_zh: string, en: string) => en, settings: { theme: 'dark' } }) }));
const request = (id: string, speed: number, peak = speed): ServingRequestActivity => ({
  id, phase: 'generating', processed_tokens: 100, prompt_tokens: 120, cached_tokens: 20,
  generated_tokens: 101, first_step_tokens: 1, prefill_tps: 1000, decode_tps: speed,
  average_decode_tps: 75, peak_decode_tps: peak, elapsed_seconds: 2, updated_at: 10,
});
function snapshot(requests = [request('one', 80)]): ServingStatistics {
  return { scope: 'session', started_at: 1, sampled_at: 10,
    totals: { completed_requests: 5, prompt_tokens: 500, prefill_tokens: 500, completion_tokens: 500,
      cached_tokens: 0, prefill_tps: 2000, decode_tps: 40, ttft_ms: 100, cache_hit_rate: 0 },
    activity: [{ model: 'model', instance_id: 'instance', state: 'loaded', active_requests: requests.length,
      queued_requests: 0, sample_age_seconds: 0, requests }],
  };
}

it('adds simultaneous throughput without adding peaks from unrelated windows', () => {
  const value = liveThroughput(snapshot([request('one', 40, 90), request('two', 50, 100)]));
  expect(value.current).toBe(90);
  expect(value.peak).toBe(100);
  expect(value.generating).toBe(2);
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
  finished.activity[0].last_request = { ...request('one', 75, 80), phase: 'completed' };
  rerender(<LiveThroughputPanel data={finished} />);
  expect(screen.getByText('Last request')).toBeInTheDocument();
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('75');
  expect(screen.getByLabelText('Peak speed')).toHaveTextContent('80');
});

it('suppresses stale live rates and includes reused tokens in prefill progress', () => {
  const data = snapshot();
  data.activity[0].sample_age_seconds = 4;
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
  data.activity[0].experts = [
    { id: 'layer', layer: 3, device: 0, sampled: true, heat: [10, 20, 0], resident: [255, 0, 128] },
    { id: 'predictor', layer: -1, device: 0, sampled: true, heat: [99], resident: [255] },
  ];
  const { rerender } = render(<ExpertHeatmap data={data} model="model" />);
  expect(screen.getByText('3 / 3 experts')).toBeInTheDocument();
  expect(screen.getByText('33.3')).toBeInTheDocument();
  expect(screen.getByRole('combobox', { name: 'Inspect layer' }).querySelectorAll('option')).toHaveLength(2);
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
  data.activity[0].experts = Array.from({ length: 40 }, (_, layer) => ({ id: String(layer), layer, device: 0,
    sampled: true, heat: Array.from({ length: 256 }, (_, expert) => expert), resident: Array(256).fill(255) }));
  const rows = expertRows(data);
  const cells = expertCells(rows);
  expect(cells).toHaveLength(640);
  expect(new Set(cells.map(cell => cell.row.layer)).size).toBe(40);
  expect(new Set(cells.map(cell => cell.key)).size).toBe(640);
  const changed = structuredClone(data);
  changed.activity[0].experts![0].heat[0] = 1000;
  expect(expertCells(expertRows(changed)).map(cell => cell.key)).toEqual(cells.map(cell => cell.key));
  render(<ExpertHeatmap data={data} model="model" />);
  fireEvent.change(screen.getByRole('combobox', { name: 'Inspect layer' }), { target: { value: rows[3].key } });
  expect(screen.getByText('L3 · 256 experts')).toBeInTheDocument();
  expect(screen.getByRole('img').querySelectorAll('path')).toHaveLength(256);
});

it('does not redraw the mosaic for speed-only updates or pointer inspection', async () => {
  const data = snapshot();
  data.activity[0].experts = [{ id: 'layer', layer: 0, device: 0, sampled: true, heat: [1, 2], resident: [255, 0] }];
  const { rerender } = render(<ExpertHeatmap data={data} />);
  const mosaic = screen.getByRole('img');
  const mutations: MutationRecord[] = [];
  const observer = new MutationObserver(records => mutations.push(...records));
  observer.observe(mosaic, { attributes: true, childList: true, subtree: true });
  const speed = structuredClone(data);
  speed.activity[0].requests[0].decode_tps = 120;
  expect(sameExperts(data, speed)).toBe(true);
  rerender(<ExpertHeatmap data={speed} />);
  fireEvent.pointerMove(mosaic.querySelector('path')!);
  await Promise.resolve();
  expect(mutations).toHaveLength(0);
  observer.disconnect();
  speed.activity[0].experts![0].resident[1] = 255;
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
    data.sampled_at = 10 + i * .2;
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
