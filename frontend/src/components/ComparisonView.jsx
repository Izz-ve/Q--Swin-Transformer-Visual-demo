import { useMemo, useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid, ResponsiveContainer } from 'recharts'
import { api } from '../api'
import { fmt } from './common'

const COLORS = {
  'QSwin-grid': '#C62828', 'QSwin-ring': '#8E1B1B', SwinTransformer: '#3A3A3A',
  UNet: '#6E6E6E', AttentionUNet: '#9E9E9E', ViT: '#C8C8C8',
}
const NAMES = {
  'QSwin-grid': 'QSwin-grid', 'QSwin-ring': 'QSwin-ring', SwinTransformer: 'Swin (classical)',
  UNet: 'U-Net', AttentionUNet: 'Attention U-Net', ViT: 'ViT',
}
const RATIO = new Set(['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1', 'Macro ROC-AUC'])

export default function ComparisonView({ results, onOpenExplorer }) {
  const [metric, setMetric] = useState('Accuracy')
  const [scope, setScope] = useState('qswin')
  const [ds, setDs] = useState('BloodMNIST')
  if (!results) return <div className="page"><div className="page-inner"><p className="muted">Loading saved results…</p></div></div>
  const datasets = scope === 'qswin' ? results.qswin_datasets : results.datasets
  const models = results.models.slice().sort((a, b) => (results.quantum_models.includes(b) - results.quantum_models.includes(a)))
  const val = (m, d, k = metric) => results.cells[m][d][k]?.value

  const chart = datasets.map((d) => Object.fromEntries([['dataset', d.replace('MNIST', '')], ...models.map((m) => [m, val(m, d)])]))
  const anyValue = chart.some((r) => models.some((m) => r[m] !== null && r[m] !== undefined))

  return (
    <div className="page">
      <div className="page-inner">
        <h2>Model comparison</h2>
        <p className="lede">
          Saved test results from the notebook runs: QSwin next to the classical models. Nothing on this page is executed by the app.
          Missing values show as N/A. Hover a value to see which file or notebook output it came from.
        </p>

        <ModelSize results={results} ds={ds} setDs={setDs} models={models} />

        <div className="panel">
          <div className="ctl-row" style={{ marginTop: 0 }}>
            <label className="field">Metric
              <select value={metric} onChange={(e) => setMetric(e.target.value)}>
                {results.metrics.filter((m) => RATIO.has(m)).map((m) => <option key={m}>{m}</option>)}
              </select>
            </label>
            <div className="seg" role="group" aria-label="datasets shown">
              <button aria-pressed={scope === 'qswin'} onClick={() => setScope('qswin')}>Datasets QSwin ran on</button>
              <button aria-pressed={scope === 'all'} onClick={() => setScope('all')}>All 8 datasets</button>
            </div>
          </div>
          <h3>{metric} by dataset</h3>
          {!anyValue ? <p className="muted">No saved {metric} values yet. Add the results.json files to model_artifacts/ to fill this chart.</p> : (
            <div style={{ height: 320 }}>
              <ResponsiveContainer>
                <BarChart data={chart} margin={{ top: 8, right: 10, left: -10, bottom: 0 }} barCategoryGap="18%">
                  <CartesianGrid stroke="#EEEEEE" vertical={false} />
                  <XAxis dataKey="dataset" fontSize={12} tickLine={false} />
                  <YAxis domain={[0, 1]} fontSize={11} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                  <Tooltip formatter={(v, n) => [v === null || v === undefined ? 'N/A' : `${(v * 100).toFixed(2)}%`, NAMES[n]]} />
                  <Legend formatter={(n) => <span style={{ color: '#222' }}>{NAMES[n]}</span>} wrapperStyle={{ fontSize: 12 }} />
                  {models.map((m) => <Bar key={m} dataKey={m} fill={COLORS[m]} stroke={m === 'ViT' ? '#8A8A8A' : '#fff'} strokeWidth={0.6} isAnimationActive={false} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
          <p className="xs muted">A missing bar means that model was not run on that dataset, or its {metric} was not saved.</p>
        </div>

        <div className="panel" style={{ overflowX: 'auto' }}>
          <h3 style={{ marginTop: 0 }}>{metric}, all models × datasets</h3>
          <table className="data">
            <thead><tr><th>Model</th>{datasets.map((d) => <th key={d}>{d.replace('MNIST', '')}</th>)}</tr></thead>
            <tbody>
              {models.map((m) => (
                <tr key={m} className={results.quantum_models.includes(m) ? 'q' : ''}>
                  <td>{NAMES[m]}</td>
                  {datasets.map((d) => {
                    const v = val(m, d)
                    const col = models.map((x) => val(x, d)).filter((x) => x !== null && x !== undefined)
                    const best = v !== null && v !== undefined && v === Math.max(...col)
                    return <td key={d} className={(v === null || v === undefined ? 'na' : '') + (best ? ' best' : '')}
                      title={results.cells[m][d][metric]?.source || 'not available'}>
                      {v === null || v === undefined ? 'N/A' : `${(v * 100).toFixed(2)}%`}{best ? ' ▲' : ''}</td>
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="xs muted">▲ marks the best saved value per dataset. QSwin rows are marked with a red dot.</p>
        </div>

        <div className="panel" style={{ overflowX: 'auto' }}>
          <div className="ctl-row" style={{ marginTop: 0 }}>
            <h3 style={{ margin: 0 }}>All saved metrics on</h3>
            <select value={ds} onChange={(e) => setDs(e.target.value)}>
              {results.datasets.map((d) => <option key={d}>{d}</option>)}
            </select>
          </div>
          <table className="data">
            <thead><tr><th>Model</th>{results.metrics.map((k) => <th key={k}>{k}</th>)}</tr></thead>
            <tbody>
              {models.map((m) => (
                <tr key={m} className={results.quantum_models.includes(m) ? 'q' : ''}>
                  <td>{NAMES[m]}</td>
                  {results.metrics.map((k) => {
                    const c = results.cells[m][ds][k]
                    const v = c?.value
                    return <td key={k} className={v === null || v === undefined ? 'na' : ''} title={c?.source || 'not available'}>
                      {v === null || v === undefined ? 'N/A' : RATIO.has(k) ? fmt(v, 4) : Number(v).toLocaleString()}</td>
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <Extras results={results} ds={ds} />
          {results.qswin_datasets.includes(ds) && (
            <p className="small" style={{ marginBottom: 0 }}>
              <button className="btn" onClick={() => onOpenExplorer(ds)}>Open QSwin on {ds} in the explorer</button>
            </p>
          )}
        </div>

        {results.figures?.length > 0 && (
          <div className="panel">
            <h3 style={{ marginTop: 0 }}>Figures saved in the notebook</h3>
            <p className="small muted">Exported from the notebook’s cell outputs as they were rendered there, in the notebook’s own colours.</p>
            <div className="fig-grid">
              {results.figures.map((f) => (
                <figure key={f.file}>
                  <a href={api.figure(f.file)} target="_blank" rel="noreferrer"><img src={api.figure(f.file)} alt={f.title} loading="lazy" /></a>
                  <figcaption>{f.title} · {f.source}</figcaption>
                </figure>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

function ModelSize({ results, ds, setDs, models }) {
  const p = (m) => results.cells[m][ds]['Total Params']?.value
  const rows = models.map((m) => ({ m, name: NAMES[m], v: p(m), src: results.cells[m][ds]['Total Params']?.source }))
    .filter((r) => r.v).sort((a, b) => a.v - b.v)
  const q = p('QSwin-ring') ?? p('QSwin-grid')
  const max = Math.max(...rows.map((r) => r.v), 1)
  const pct = (other) => (q && p(other) ? Math.round((1 - q / p(other)) * 100) : null)
  const sc = results.attention_scoring
  return (
    <div className="panel">
      <div className="ctl-row" style={{ marginTop: 0 }}>
        <h3 style={{ margin: 0, fontSize: 18 }}>Model size: QSwin needs fewer parameters</h3>
        <span style={{ flex: 1 }} />
        <label className="field">Dataset
          <select value={ds} onChange={(e) => setDs(e.target.value)}>{results.datasets.map((d) => <option key={d}>{d}</option>)}</select>
        </label>
      </div>
      <p className="small muted" style={{ maxWidth: '75ch' }}>
        Parameters are the numbers a model learns during training. Fewer parameters means a smaller model that needs
        less memory and less computation.
      </p>
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.6fr) minmax(0, 1fr)', gap: 28, alignItems: 'start' }}>
        <div role="img" aria-label="parameter count per model">
          {rows.map((r) => {
            const isQ = results.quantum_models.includes(r.m)
            return (
              <div key={r.m} style={{ display: 'grid', gridTemplateColumns: '130px 1fr 92px', gap: 10, alignItems: 'center', margin: '7px 0' }}
                title={r.src}>
                <span className="small" style={{ fontWeight: isQ ? 600 : 400 }}>{r.name}</span>
                <span style={{ height: 16, background: '#F3F3F3', borderRadius: 2 }}>
                  <i style={{ display: 'block', height: '100%', width: `${(r.v / max) * 100}%`, borderRadius: 2,
                    background: isQ ? '#C62828' : '#9E9E9E' }} />
                </span>
                <span className="mono small" style={{ textAlign: 'right' }}>{r.v.toLocaleString()}</span>
              </div>
            )
          })}
          <p className="xs muted">Counted from the notebook’s own model definitions for {ds} (hover a row for the source).</p>
        </div>
        <div>
          {q && (
            <>
              <div style={{ fontFamily: 'var(--cond)', fontSize: 34, fontWeight: 600, color: '#C62828', lineHeight: 1 }}>{pct('SwinTransformer')}% fewer</div>
              <p className="small" style={{ marginTop: 4 }}>parameters than the classical Swin Transformer it is built on
                ({pct('ViT')}% fewer than ViT, {pct('UNet')}% fewer than U-Net).</p>
            </>
          )}
          {sc && (
            <>
              <div style={{ fontFamily: 'var(--cond)', fontSize: 34, fontWeight: 600, color: '#C62828', lineHeight: 1, marginTop: 18 }}>
                {sc.quantum.toLocaleString()} vs {sc.classical_qk.toLocaleString()}
              </div>
              <p className="small" style={{ marginTop: 4 }}>
                parameters used to decide which patches pay attention to each other, across all {sc.blocks} blocks.
                The quantum circuit does this job with {Math.round((1 - sc.quantum / sc.classical_qk) * 100)}% fewer
                parameters than the classical query/key layers.
              </p>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

function Extras({ results, ds }) {
  const rows = useMemo(() => Object.entries(results.extras || {}).flatMap(([m, byDs]) => (byDs[ds] ? [[m, byDs[ds]]] : [])), [results, ds])
  if (!rows.length) return <p className="xs muted">No per-class reports or confusion matrices saved for {ds}.</p>
  return rows.map(([m, e]) => (
    <div key={m}>
      {e.classification_report && (
        <>
          <h3>{NAMES[m]}: per-class report</h3>
          <table className="data">
            <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
            <tbody>{e.classification_report.rows.map((r) => (
              <tr key={r.class}><td style={{ whiteSpace: 'normal' }}>{r.class}</td><td>{fmt(r.precision, 2)}</td><td>{fmt(r.recall, 2)}</td><td>{fmt(r.f1, 2)}</td><td>{r.support}</td></tr>
            ))}</tbody>
          </table>
          <p className="xs muted">Source: {e.classification_report.source}</p>
        </>
      )}
      {e.confusion && <Confusion m={m} c={e.confusion} />}
    </div>
  ))
}

function Confusion({ m, c }) {
  const k = c.matrix.length
  const norm = c.matrix.map((r) => { const s = r.reduce((a, b) => a + b, 0) || 1; return r.map((v) => v / s) })
  return (
    <>
      <h3>{NAMES[m]}: confusion matrix (row-normalised)</h3>
      <svg width={k * 30 + 30} height={k * 30 + 30} role="img" aria-label="confusion matrix">
        {norm.map((r, i) => r.map((v, j) => (
          <g key={i + '-' + j}>
            <rect x={30 + j * 30} y={30 + i * 30} width={29} height={29} fill={`rgba(198,40,40,${v})`} stroke="#E5E5E5" />
            <text x={45 + j * 30} y={49 + i * 30} fontSize="10" textAnchor="middle" fill={v > 0.55 ? '#fff' : '#222'}>{Math.round(v * 100)}</text>
            <title>{`true ${i}, predicted ${j}: ${c.matrix[i][j]}`}</title>
          </g>
        )))}
        {Array.from({ length: k }, (_, i) => <text key={'r' + i} x={20} y={49 + i * 30} fontSize="10" textAnchor="end" fill="#8A8A8A">{i}</text>)}
        {Array.from({ length: k }, (_, j) => <text key={'c' + j} x={45 + j * 30} y={22} fontSize="10" textAnchor="middle" fill="#8A8A8A">{j}</text>)}
      </svg>
      <p className="xs muted">Rows: true class, columns: predicted. Source: {c.source}</p>
    </>
  )
}
