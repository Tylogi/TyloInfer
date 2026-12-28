import type { Translate } from '../../primitives/presentation';
import { useEffect, useMemo, useRef, useState } from 'react';
import type {
  ModelAnalysis,
  ModelAnalysisExpert,
  ModelAnalysisGraph,
  ModelAnalysisTensor,
} from '@contracts/api/native';
import { formatBytes, formatNumber } from '@contracts/format/numbers';
import { averagePrecision, expertPrecision, layerPrecision, precisionColor } from './analysis-data';
const bpw = (value: number | null | undefined) =>
  value == null || !Number.isFinite(value) ? '—' : `${value.toFixed(3)} bpw`;
interface StructureProps {
  graph?: ModelAnalysisGraph | null;
  tr: Translate;
}

function Structure({ graph, tr }: StructureProps) {
  const topology = Object.entries(graph?.topology ?? {}).filter(
    ([, count]) => typeof count === 'number' && count > 0,
  );
  return (
    <section className="analysis-panel analysis-architecture">
      <header className="analysis-panel-heading">
        <h2>{tr('模型结构', 'Model structure')}</h2>
      </header>
      {graph?.graph && (
        <p className="architecture-description">
          {graph.graph.kind} · {graph.graph.backbone}
        </p>
      )}
      {topology.length > 0 && (
        <dl className="analysis-advanced-body">
          {topology.map(([name, count]) => (
            <div key={name}>
              <dt>{name}</dt>
              <dd>{count}</dd>
            </div>
          ))}
        </dl>
      )}
      {graph?.components?.map((component) => (
        <article key={component.tensor_root} className="analysis-component">
          <strong>{component.kind}</strong>
          <span>{component.implementation}</span>
          <small>
            {component.tensor_root} · {component.policy}
          </small>
          {component.input_contract && <small>{component.input_contract}</small>}
          {component.position_policy && <small>{component.position_policy}</small>}
          {component.requires?.length ? (
            <small>
              {tr('依赖', 'Requires')}: {component.requires.join(', ')}
            </small>
          ) : null}
        </article>
      ))}
      {graph?.capabilities?.length ? (
        <p className="architecture-description">{graph.capabilities.join(' · ')}</p>
      ) : null}
      {!graph && (
        <p>
          {tr('此检查点没有架构组件数据。', 'This checkpoint has no architecture component data.')}
        </p>
      )}
    </section>
  );
}
interface ExpertMapProps {
  experts: ModelAnalysisExpert[];
  projection?: string;
  title: string;
  tr: Translate;
}

function ExpertMap({ experts, projection, title, tr }: ExpertMapProps) {
  const points = useMemo(() => expertPrecision(experts, projection), [experts, projection]);
  const layers = useMemo(
    () => [...new Set([...points.values()].map((point) => point.layer))].sort((a, b) => a - b),
    [points],
  );
  const columns = useMemo(
    () => [...new Set([...points.values()].map((point) => point.expert))].sort((a, b) => a - b),
    [points],
  );
  const cellWidth = Math.min(4, 4096 / Math.max(1, columns.length)),
    cellHeight = Math.min(10, 2048 / Math.max(1, layers.length));
  const [cell, setCell] = useState({ row: 0, column: 0 });
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = canvas.current?.getContext('2d');
    if (!context || !canvas.current) return;
    context.clearRect(0, 0, canvas.current.width, canvas.current.height);
    const rows = new Map(layers.map((layer, index) => [layer, index])),
      cols = new Map(columns.map((expert, index) => [expert, index]));
    for (const point of points.values()) {
      context.fillStyle = precisionColor(point.bitsPerWeight);
      context.fillRect(
        cols.get(point.expert)! * cellWidth,
        rows.get(point.layer)! * cellHeight,
        Math.max(1, cellWidth - 1),
        Math.max(1, cellHeight - 2),
      );
    }
  }, [points, layers, columns, cellWidth, cellHeight]);
  if (!points.size) return null;
  const row = Math.min(cell.row, Math.max(0, layers.length - 1));
  const column = Math.min(cell.column, Math.max(0, columns.length - 1));
  const selected = points.get(`${layers[row]}:${columns[column]}`),
    average = averagePrecision([...points.values()]);
  return (
    <section className="precision-chart expert-heatmap">
      <header className="precision-chart-heading">
        <h3>{title}</h3>
        <span className="precision-chart-average">
          {tr('平均', 'Average')} {bpw(average)}
        </span>
      </header>
      <div className="precision-legend">
        <span>0</span>
        <i style={{ background: 'linear-gradient(to right, rgb(245,245,245), rgb(35,35,35))' }} />
        <span>8+ bpw</span>
        <small>{tr('空白表示没有数据', 'Blank cells have no data')}</small>
      </div>
      <div className="expert-map-layout">
        <div className="heatmap-y-axis">
          <span>{tr('层', 'Layer')}</span>
          {layers
            .filter((_, index) => index === 0 || index === layers.length - 1 || index % 8 === 0)
            .map((layer) => (
              <i
                key={layer}
                style={{ top: `${((layers.indexOf(layer) + 0.5) / layers.length) * 100}%` }}
              >
                {layer}
              </i>
            ))}
        </div>
        <div className="heatmap-plot">
          <canvas
            ref={canvas}
            role="img"
            aria-label={`${title} · ${tr('层与专家精度', 'layer and expert precision')}`}
            tabIndex={0}
            width={Math.max(4, Math.ceil(columns.length * cellWidth))}
            height={Math.max(10, Math.ceil(layers.length * cellHeight))}
            onMouseMove={(event) => {
              const rect = event.currentTarget.getBoundingClientRect();
              if (!rect.width || !rect.height) return;
              setCell({
                row: Math.max(
                  0,
                  Math.min(
                    layers.length - 1,
                    Math.floor(((event.clientY - rect.top) / rect.height) * layers.length),
                  ),
                ),
                column: Math.max(
                  0,
                  Math.min(
                    columns.length - 1,
                    Math.floor(((event.clientX - rect.left) / rect.width) * columns.length),
                  ),
                ),
              });
            }}
            onKeyDown={(event) => {
              if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
              event.preventDefault();
              setCell((current) => ({
                row: Math.max(
                  0,
                  Math.min(
                    layers.length - 1,
                    current.row +
                      (event.key === 'ArrowDown' ? 1 : event.key === 'ArrowUp' ? -1 : 0),
                  ),
                ),
                column: Math.max(
                  0,
                  Math.min(
                    columns.length - 1,
                    current.column +
                      (event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0),
                  ),
                ),
              }));
            }}
          />
        </div>
        <div className="heatmap-x-axis">
          <span>
            {tr('专家', 'Expert')} {columns[0]}
          </span>
          <span>{columns.at(-1)}</span>
        </div>
      </div>
      <div className="chart-readout" aria-live="polite">
        <strong>
          L{layers[row]} · E{columns[column]}
        </strong>
        <span>{bpw(selected?.bitsPerWeight)}</span>
        {selected && (
          <small>
            {formatNumber(selected.parameters)} {tr('参数', 'parameters')} ·{' '}
            {formatBytes(selected.bytes)}
          </small>
        )}
      </div>
    </section>
  );
}
interface LayerBarsProps {
  tensors: ModelAnalysisTensor[];
  tr: Translate;
}

function LayerBars({ tensors, tr }: LayerBarsProps) {
  const points = useMemo(() => layerPrecision(tensors), [tensors]);
  const [selected, setSelected] = useState<number | null>(null);
  if (!points.length)
    return <p>{tr('没有带层信息的精度数据。', 'No precision data with layer information.')}</p>;
  const width = Math.max(280, points.length * 18),
    height = 180,
    scale = Math.max(8, ...points.map((point) => point.bitsPerWeight)),
    current = points.find((point) => point.layer === selected);
  return (
    <section className="precision-chart projection-bars">
      <header className="precision-chart-heading">
        <h3>{tr('各层投影精度', 'Per-layer projection precision')}</h3>
        <span>
          {tr('平均', 'Average')} {bpw(averagePrecision(points))}
        </span>
      </header>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={tr('各层位宽', 'Bits per weight by layer')}
      >
        <line x1="0" x2={width} y1="150" y2="150" className="chart-gridline" />
        {points.map((point, index) => {
          const x = (index * width) / points.length,
            h = (point.bitsPerWeight / scale) * 130;
          return (
            <g key={point.layer}>
              <rect
                x={x + 2}
                y={150 - h}
                width={Math.max(2, width / points.length - 4)}
                height={h}
                fill={precisionColor(point.bitsPerWeight)}
                tabIndex={0}
                role="button"
                aria-label={`L${point.layer} ${bpw(point.bitsPerWeight)}`}
                onFocus={() => {
                  setSelected(point.layer);
                }}
                onMouseEnter={() => {
                  setSelected(point.layer);
                }}
                onClick={() => {
                  setSelected(point.layer);
                }}
              >
                <title>{`L${point.layer}: ${bpw(point.bitsPerWeight)}`}</title>
              </rect>
              {(index % Math.max(1, Math.ceil(points.length / 24)) === 0 ||
                index === points.length - 1) && (
                <text x={x + 2} y="170">
                  {point.layer}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      {current && (
        <div className="chart-readout">
          <strong>L{current.layer}</strong>
          <span>{bpw(current.bitsPerWeight)}</span>
          <small>
            {formatNumber(current.parameters)} {tr('参数', 'parameters')}
          </small>
        </div>
      )}
    </section>
  );
}
interface ModelAnalysisViewProps {
  analysis: ModelAnalysis;
  tr: Translate;
}

export function ModelAnalysisView({ analysis, tr }: ModelAnalysisViewProps) {
  const [query, setQuery] = useState('');
  const [projection, setProjection] = useState('all');
  const [category, setCategory] = useState('all');
  const [tab, setTab] = useState('experts');
  const [offset, setOffset] = useState(0);
  const tensors = useMemo(() => Object.entries(analysis.tensors ?? {}), [analysis]);
  const experts = analysis.experts ?? [];
  const categories = [
    ...new Set(tensors.map(([, tensor]) => tensor.category).filter(Boolean)),
  ].sort();
  const projections = [
    ...new Set(
      tensors
        .filter(([, tensor]) => category === 'all' || tensor.category === category)
        .map(([, tensor]) => tensor.projection)
        .filter(Boolean),
    ),
  ].sort();
  const expertProjections = [...new Set(experts.map((expert) => expert.projection))].sort();
  const selectedTensors = tensors
    .filter(
      ([, tensor]) =>
        (category === 'all' || tensor.category === category) &&
        (projection === 'all' || tensor.projection === projection),
    )
    .map(([, tensor]) => tensor);
  const matching = tensors.filter(([name, tensor]) =>
    `${name} ${tensor.canonicalName ?? ''} ${tensor.dtype ?? ''} ${tensor.category ?? ''}`
      .toLowerCase()
      .includes(query.toLowerCase()),
  );
  const parameters = tensors.reduce(
    (sum, [, tensor]) => sum + (Number.isFinite(tensor.parameters) ? tensor.parameters : 0),
    0,
  );
  return (
    <div className="analysis-page">
      <div className="analysis-summary">
        <span>{analysis.architecture ?? analysis.graph?.architecture ?? '—'}</span>
        <span>
          {formatNumber(parameters)} {tr('参数', 'parameters')}
        </span>
        <span>
          {formatNumber(tensors.length)} {tr('张量', 'tensors')}
        </span>
        <span>{bpw(averagePrecision(tensors.map(([, tensor]) => tensor)))}</span>
      </div>
      <div className="analysis-layout">
        <Structure graph={analysis.graph} tr={tr} />
        <div className="analysis-main">
          <section className="analysis-panel">
            <header className="analysis-panel-heading">
              <h2>{tr('量化精度', 'Quantization precision')}</h2>
            </header>
            <div
              role="tablist"
              aria-label={tr('精度图表', 'Precision charts')}
              className="analysis-tabs"
            >
              <button
                type="button"
                role="tab"
                aria-selected={tab === 'experts'}
                onClick={() => {
                  setTab('experts');
                }}
              >
                {tr('专家', 'Experts')}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={tab === 'layers'}
                onClick={() => {
                  setTab('layers');
                }}
              >
                {tr('层与投影', 'Layers and projections')}
              </button>
            </div>
            {tab === 'experts' ? (
              <>
                {experts.length ? (
                  <>
                    <ExpertMap
                      experts={experts}
                      title={tr('专家总精度', 'Combined expert precision')}
                      tr={tr}
                    />
                    {expertProjections.map((item) => (
                      <ExpertMap
                        key={item}
                        experts={experts}
                        projection={item}
                        title={item}
                        tr={tr}
                      />
                    ))}
                  </>
                ) : (
                  <p>
                    {tr(
                      '此检查点没有逐专家精度数据。',
                      'This checkpoint has no per-expert precision data.',
                    )}
                  </p>
                )}
              </>
            ) : (
              <>
                <div className="analysis-section-heading">
                  <label>
                    {tr('类别', 'Category')}
                    <select
                      value={category}
                      onChange={(event) => {
                        setCategory(event.target.value);
                        setProjection('all');
                      }}
                    >
                      <option value="all">{tr('全部', 'All')}</option>
                      {categories.map((item) => (
                        <option key={item}>{item}</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    {tr('投影', 'Projection')}
                    <select
                      value={projection}
                      onChange={(event) => {
                        setProjection(event.target.value);
                      }}
                    >
                      <option value="all">{tr('全部', 'All')}</option>
                      {projections.map((item) => (
                        <option key={item}>{item}</option>
                      ))}
                    </select>
                  </label>
                </div>
                <LayerBars tensors={selectedTensors} tr={tr} />
              </>
            )}
            <p className="analysis-method">
              {tr(
                '平均位宽按参数量加权。空白单元格表示缺少数据。',
                'Average bits per weight is weighted by parameter count. Blank cells indicate missing data.',
              )}
            </p>
          </section>
          <details className="analysis-panel analysis-tensor-details">
            <summary>
              {tr('张量详情', 'Tensor details')} <span>{formatNumber(tensors.length)}</span>
            </summary>
            <div className="analysis-tensor-toolbar">
              <label>
                {tr('搜索张量', 'Search tensors')}
                <input
                  value={query}
                  onChange={(event) => {
                    setQuery(event.target.value);
                    setOffset(0);
                  }}
                />
              </label>
              <span>{formatNumber(matching.length)}</span>
            </div>
            <div className="analysis-table-scroll">
              <table>
                <thead>
                  <tr>
                    {[
                      tr('名称', 'Name'),
                      tr('形状', 'Shape'),
                      tr('格式', 'Format'),
                      tr('层', 'Layer'),
                      tr('类别 / 投影', 'Category / projection'),
                      tr('参数', 'Parameters'),
                      tr('大小', 'Size'),
                      'bpw',
                    ].map((label) => (
                      <th key={label}>{label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {matching.slice(offset, offset + 100).map(([name, tensor]) => (
                    <tr key={name}>
                      <td>
                        <strong>{name}</strong>
                        {tensor.canonicalName && tensor.canonicalName !== name && (
                          <span>{tensor.canonicalName}</span>
                        )}
                      </td>
                      <td>{tensor.shape?.join(' × ') || '—'}</td>
                      <td>{tensor.dtype ?? tensor.encoding ?? '—'}</td>
                      <td>{tensor.layer ?? '—'}</td>
                      <td>
                        {tensor.category} / {tensor.projection}
                      </td>
                      <td>{formatNumber(tensor.parameters)}</td>
                      <td>{tensor.nbytes === undefined ? '—' : formatBytes(tensor.nbytes)}</td>
                      <td>{bpw(tensor.bitsPerWeight)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="analysis-pagination">
              <button
                type="button"
                disabled={!offset}
                onClick={() => {
                  setOffset((value) => Math.max(0, value - 100));
                }}
              >
                {tr('上一页', 'Previous')}
              </button>
              <span>
                {Math.min(offset + 1, matching.length)}–{Math.min(offset + 100, matching.length)} /{' '}
                {matching.length}
              </span>
              <button
                type="button"
                disabled={offset + 100 >= matching.length}
                onClick={() => {
                  setOffset((value) => value + 100);
                }}
              >
                {tr('下一页', 'Next')}
              </button>
            </div>
          </details>
          {analysis.config && (
            <details className="analysis-panel">
              <summary>{tr('模型配置', 'Model configuration')}</summary>
              <pre>{JSON.stringify(analysis.config, null, 2)}</pre>
            </details>
          )}
          {analysis.warnings?.length ? (
            <details open className="analysis-panel analysis-warnings">
              <summary>{tr('检查说明', 'Inspection notes')}</summary>
              <ul>
                {analysis.warnings.map((warning, index) => (
                  <li key={index}>{warning}</li>
                ))}
              </ul>
            </details>
          ) : null}
        </div>
      </div>
    </div>
  );
}
