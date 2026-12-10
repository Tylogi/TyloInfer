import { memo, useMemo, useState } from 'react';
import { Icon } from '../../app/display';
import { formatNumber } from '../../app/formatters';
import type { ServingStatistics } from '../../shared/api/contracts/runtime';
import { useSettings } from '../settings/SettingsProvider';
import { expertCells, expertRows, sameExperts, type ExpertCell } from './expertMap';

type Props = { data?: ServingStatistics | null; model?: string };
const roundedDiamond = 'M-.9,-5.1 Q0,-6 .9,-5.1 L5.1,-.9 Q6,0 5.1,.9 L.9,5.1 Q0,6 -.9,5.1 L-5.1,.9 Q-6,0 -5.1,-.9 Z';

const ExpertMosaic = memo(function ExpertMosaic({ cells, mode, onSelect }: {
  cells: ExpertCell[]; mode: 'heat' | 'resident'; onSelect: (key: string | null) => void;
}) {
  const { tr } = useSettings();
  const pitch = 12.7, rowPitch = pitch / 2;
  const preferred = Math.max(8, Math.ceil(Math.sqrt(cells.length * 2.7 / 2)));
  let columns = preferred;
  for (let candidate = Math.max(8, Math.floor(preferred * .75)); candidate <= Math.ceil(preferred * 1.25); candidate++) {
    if (cells.length % candidate === 0 && (cells.length % columns !== 0 || Math.abs(candidate - preferred) < Math.abs(columns - preferred))) columns = candidate;
  }
  const rows = Math.ceil(cells.length / columns);
  const width = columns * pitch + 7, height = (rows - 1) * rowPitch + 14;
  const [focus, setFocus] = useState(0);
  return <svg className="expert-mosaic" viewBox={`0 0 ${width} ${height}`} role="img" tabIndex={0}
    aria-label={tr('专家热力图，方向键可查看具体专家', 'Expert heatmap. Use arrow keys to inspect experts')}
    onPointerMove={event => {
      const key = (event.target as Element).getAttribute('data-expert');
      onSelect(key);
    }}
    onPointerLeave={() => onSelect(null)}
    onBlur={() => onSelect(null)}
    onKeyDown={event => {
      const delta = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns }[event.key];
      if (delta == null) return;
      event.preventDefault();
      const next = Math.max(0, Math.min(cells.length - 1, focus + delta));
      setFocus(next);
      onSelect(cells[next]?.key ?? null);
    }}>
    {cells.map((cell, index) => <path key={cell.key} d={roundedDiamond} data-expert={cell.key}
      transform={`translate(${7 + index % columns * pitch + (Math.floor(index / columns) % 2) * rowPitch},${7 + Math.floor(index / columns) * rowPitch})`}
      className={cell.resident === 255 ? 'is-resident' : cell.resident > 0 ? 'is-partial' : 'is-streamed'}
      fillOpacity={mode === 'resident' ? .8 : .22 + .78 * cell.strength} />)}
  </svg>;
});

export const ExpertHeatmap = memo(function ExpertHeatmap({ data, model }: Props) {
  const { tr } = useSettings();
  const [layer, setLayer] = useState('');
  const [selected, setSelected] = useState<string | null>(null);
  const [mode, setMode] = useState<'heat' | 'resident'>('heat');
  const rows = useMemo(() => expertRows(data, model), [data, model]);
  const selectedLayer = rows.some(row => row.key === layer) ? layer : '';
  const cells = useMemo(() => expertCells(selectedLayer ? rows.filter(row => row.key === selectedLayer) : rows,
    selectedLayer ? Infinity : 640), [rows, selectedLayer]);
  const totals = useMemo(() => {
    let count = 0, resident = 0, partial = 0;
    for (const row of rows) {
      count += row.heat.length;
      for (const value of row.resident) { resident += Number(value === 255); partial += Number(value > 0 && value < 255); }
    }
    return { count, resident, partial, streamed: count - resident - partial };
  }, [rows]);
  if (!rows.length) return null;
  const hovered = selected ? cells.find(cell => cell.key === selected) : null;
  const layerName = (row: typeof rows[number]) => `L${row.layer}`;
  const percent = totals.count ? 100 * totals.resident / totals.count : 0;
  return <section className="expert-heatmap" aria-label={tr('专家热力图', 'Expert heatmap')}>
    <div className="expert-heatmap-heading">
      <h3><Icon name="memory" size={15} />{tr('专家热力图', 'Expert heatmap')}</h3>
      <div className="expert-heatmap-controls">
        <div className="expert-heatmap-modes" role="group" aria-label={tr('热力图显示', 'Heatmap view')}>
          <button type="button" aria-pressed={mode === 'heat'} onClick={() => setMode('heat')}>{tr('热度', 'Heat')}</button>
          <button type="button" aria-pressed={mode === 'resident'} onClick={() => setMode('resident')}>{tr('常驻', 'Residency')}</button>
        </div>
        <select aria-label={tr('查看层', 'Inspect layer')} value={selectedLayer} onChange={event => { setLayer(event.target.value); setSelected(null); }}>
          <option value="">{tr('全部层', 'All layers')}</option>
          {rows.map(row => <option key={row.key} value={row.key}>{!model && new Set(rows.map(row => row.instance)).size > 1 ? `${row.model} · ` : ''}{layerName(row)}</option>)}
        </select>
      </div>
    </div>
    <div className="expert-heatmap-body">
      <div className="expert-residency-summary">
        <div className="expert-residency-number"><strong>{formatNumber(percent, 1)}<small>%</small></strong><span>{tr('显存常驻', 'VRAM resident')}</span></div>
        <div className="expert-residency-bar" aria-hidden="true"><i style={{ width: `${percent}%` }} /><i className="partial" style={{ width: `${100 * totals.partial / totals.count}%` }} /></div>
        <dl className="expert-location-legend">
          <div><dt><i className="resident" />{tr('常驻', 'Resident')}</dt><dd>{formatNumber(totals.resident)}</dd></div>
          {totals.partial > 0 && <div><dt><i className="partial" />{tr('部分常驻', 'Partly resident')}</dt><dd>{formatNumber(totals.partial)}</dd></div>}
          <div><dt><i className="streamed" />{tr('流式', 'Streamed')}</dt><dd>{formatNumber(totals.streamed)}</dd></div>
        </dl>
      </div>
      <div className="expert-mosaic-wrap"><ExpertMosaic cells={cells} mode={mode} onSelect={setSelected} /></div>
    </div>
    <div className="expert-heatmap-footer">
      <span title={tr('总览在各层均匀抽样，位置固定。选择某层可查看该层的全部专家。', 'Overview samples experts evenly across layers at stable positions. Select a layer to inspect all of its experts.')}>
        {selectedLayer ? `${layerName(rows.find(row => row.key === selectedLayer)!)} · ${formatNumber(cells.length)} ${tr('个专家', 'experts')}`
          : tr(`${formatNumber(cells.length)} / ${formatNumber(totals.count)} 个专家`, `${formatNumber(cells.length)} / ${formatNumber(totals.count)} experts`)}
      </span>
      <span className="expert-heatmap-inspector" role="status">{hovered
        ? `${layerName(hovered.row)} · E${hovered.expert} · ${tr('热度', 'Heat')} ${formatNumber(hovered.heat, 1)} · GPU${hovered.row.device} ${formatNumber(hovered.resident / 255 * 100)}%`
        : <span className="expert-heatmap-scale" title={tr('亮度来自按层归一化的路由历史，可能包含启动先验。', 'Brightness follows per-layer routing history and may include startup priors.')}>{tr('冷', 'Cold')}<i />{tr('热', 'Hot')}</span>}</span>
    </div>
  </section>;
}, (previous, next) => previous.model === next.model && sameExperts(previous.data, next.data, next.model));
