import { STATUS_TEXT } from '../stages'

/* ---------- colour scales (red / white / charcoal, readable in grayscale) */
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16))
const W = hex('#FFFFFF'), R = hex('#C62828'), RD = hex('#8E1B1B'), K = hex('#3A3A3A'), INK = hex('#222222')
const mix = (a, b, t) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')})`

export function colorFor(v, kind, vmin, vmax) {
  if (v === null || v === undefined || Number.isNaN(v)) return '#F0F0F0'
  if (kind === 'div') {
    const m = Math.max(Math.abs(vmin), Math.abs(vmax)) || 1
    const t = Math.max(-1, Math.min(1, v / m))
    return t >= 0 ? mix(W, R, t) : mix(W, K, -t)
  }
  const t = vmax === vmin ? 0 : Math.max(0, Math.min(1, (v - vmin) / (vmax - vmin)))
  if (kind === 'grey') return mix(W, INK, t)
  return t < 0.75 ? mix(W, R, t / 0.75) : mix(R, RD, (t - 0.75) / 0.25)
}

export function ScaleBar({ kind, vmin, vmax, label }) {
  const stops = kind === 'div'
    ? 'linear-gradient(90deg,#3A3A3A,#fff,#C62828)'
    : kind === 'grey' ? 'linear-gradient(90deg,#fff,#222)' : 'linear-gradient(90deg,#fff,#C62828 75%,#8E1B1B)'
  const lo = kind === 'div' ? -Math.max(Math.abs(vmin), Math.abs(vmax)) : vmin
  const hi = kind === 'div' ? Math.max(Math.abs(vmin), Math.abs(vmax)) : vmax
  return (
    <div className="scale">
      <span>{fmt(lo)}</span><i style={{ background: stops, border: '1px solid #E5E5E5' }} /><span>{fmt(hi)}</span>
      {label && <span>{label}</span>}
    </div>
  )
}

export function fmt(v, d = 3) {
  if (v === null || v === undefined) return 'N/A'
  if (typeof v !== 'number') return String(v)
  if (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) return v.toExponential(2)
  return Number(v.toFixed(d)).toString()
}

export function extent(m) {
  let lo = Infinity, hi = -Infinity
  const walk = (x) => Array.isArray(x) ? x.forEach(walk) : (x !== null && (lo = Math.min(lo, x), hi = Math.max(hi, x)))
  walk(m)
  return [lo, hi]
}

/* ---------- heatmap */
export function Heatmap({ data, kind = 'seq', vmin, vmax, cell = 18, masked, hl, onHover, title, labels = true, showValues = false }) {
  if (!data?.length) return null
  const [lo, hi] = vmin !== undefined ? [vmin, vmax] : extent(data)
  const rows = data.length, cols = data[0].length
  const pad = labels ? 14 : 0
  return (
    <svg width={cols * cell + pad} height={rows * cell + pad} role="img" aria-label={title || 'heatmap'}
      onMouseLeave={() => onHover?.(null)} style={{ display: 'block' }}>
      <defs>
        <pattern id="hatch" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="4" stroke="#BDBDBD" strokeWidth="1.5" />
        </pattern>
      </defs>
      {labels && Array.from({ length: cols }, (_, j) => (
        <text key={'c' + j} x={pad + j * cell + cell / 2} y={10} fontSize="8.5" textAnchor="middle" fill="#8A8A8A">{j + 1}</text>
      ))}
      {labels && Array.from({ length: rows }, (_, i) => (
        <text key={'r' + i} x={8} y={pad + i * cell + cell / 2 + 3} fontSize="8.5" textAnchor="middle" fill="#8A8A8A">{i + 1}</text>
      ))}
      {data.map((row, i) => row.map((v, j) => {
        const isM = masked?.[i]?.[j]
        const on = hl && (hl.row === i || hl.col === j)
        return (
          <g key={i + '-' + j} onMouseEnter={() => onHover?.({ row: i, col: j, value: v })}>
            <rect x={pad + j * cell} y={pad + i * cell} width={cell} height={cell}
              fill={isM ? 'url(#hatch)' : colorFor(v, kind, lo, hi)}
              stroke={hl && hl.row === i && hl.col === j ? '#222' : on ? '#8A8A8A' : '#FFFFFF'}
              strokeWidth={hl && hl.row === i && hl.col === j ? 1.5 : 0.5}>
              <title>{`(${i + 1}, ${j + 1}) = ${isM ? 'masked (−100 added)' : fmt(v, 4)}`}</title>
            </rect>
            {showValues && cell >= 26 && !isM && (
              <text x={pad + j * cell + cell / 2} y={pad + i * cell + cell / 2 + 3} fontSize="8" textAnchor="middle"
                fill={Math.abs((v - lo) / ((hi - lo) || 1)) > 0.6 ? '#fff' : '#222'} pointerEvents="none">{fmt(v, 2)}</text>
            )}
          </g>
        )
      }))}
    </svg>
  )
}

/* ---------- status pill: icon + text, never colour alone */
export function Status({ status = 'idle' }) {
  const s = status
  let icon
  if (s === 'running') icon = <circle className="spin" cx="6" cy="6" r="4.2" fill="none" stroke="currentColor" strokeWidth="1.8" strokeDasharray="14 8" />
  else if (s === 'done') icon = <path d="M2.5 6.3l2.3 2.3 4.7-5" fill="none" stroke="currentColor" strokeWidth="1.8" />
  else if (s === 'failed') icon = <path d="M3 3l6 6M9 3l-6 6" stroke="currentColor" strokeWidth="1.8" />
  else if (s === 'waiting') icon = <path d="M4 3v6M8 3v6" stroke="currentColor" strokeWidth="1.8" />
  else if (s === 'skipped') icon = <path d="M2 6h8" stroke="currentColor" strokeWidth="1.6" />
  else if (s === 'offline') icon = <rect x="2.5" y="2.5" width="7" height="7" fill="none" stroke="currentColor" strokeWidth="1.3" strokeDasharray="2 1.5" />
  else icon = <circle cx="6" cy="6" r="3.5" fill="none" stroke="currentColor" strokeWidth="1.3" />
  return (
    <span className={'status ' + s}>
      <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">{icon}</svg>
      {STATUS_TEXT[s] || s}
    </span>
  )
}

export function shapeStr(meta) {
  if (!meta?.shape) return null
  return `[${meta.shape.join(', ')}]`
}

export function TensorMeta({ meta, title }) {
  if (!meta) return (
    <div><h4>{title}</h4><span className="muted xs">—</span></div>
  )
  return (
    <div>
      <h4>{title}</h4>
      <div className="mono" style={{ fontSize: 12 }}>{shapeStr(meta)}</div>
      <dl className="kv xs" style={{ marginTop: 4 }}>
        <dt>dtype</dt><dd className="mono">{meta.dtype}</dd>
        <dt>device</dt><dd className="mono">{meta.device}</dd>
        {meta.min !== undefined && <><dt>range</dt><dd className="mono">{fmt(meta.min)} … {fmt(meta.max)}</dd></>}
        {meta.mean !== undefined && <><dt>mean ± sd</dt><dd className="mono">{fmt(meta.mean)} ± {fmt(meta.std)}</dd></>}
      </dl>
    </div>
  )
}

export function Bars({ values, labels, max, highlight, height = 70, signed = false }) {
  const w = 100 / values.length
  const m = max ?? Math.max(...values.map(Math.abs), 1e-9)
  return (
    <svg width="100%" height={height} viewBox={`0 0 100 ${height}`} preserveAspectRatio="none" role="img">
      {signed && <line x1="0" x2="100" y1={height / 2} y2={height / 2} stroke="#D2D2D2" strokeWidth="0.4" />}
      {values.map((v, i) => {
        const h = (Math.abs(v) / m) * (signed ? height / 2 : height)
        const y = signed ? (v >= 0 ? height / 2 - h : height / 2) : height - h
        return (
          <rect key={i} x={i * w + w * 0.12} width={w * 0.76} y={y} height={Math.max(h, 0.3)}
            fill={highlight === i ? '#C62828' : v < 0 ? '#3A3A3A' : '#9A9A9A'}>
            <title>{(labels?.[i] ?? i + 1) + ': ' + fmt(v, 4)}</title>
          </rect>
        )
      })}
    </svg>
  )
}
