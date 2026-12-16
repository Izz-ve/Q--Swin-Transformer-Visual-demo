import { Heatmap, ScaleBar, Bars, fmt, extent } from './common'

/** Greedy column packing of CNOTs; order is preserved for gates that share a wire span. */
function packCnots(pairs) {
  const cols = []
  const busyUntil = Array(32).fill(-1)
  let maxCol = -1
  for (const [c, t] of pairs) {
    const lo = Math.min(c, t), hi = Math.max(c, t)
    let col = 0
    for (let q = lo; q <= hi; q++) col = Math.max(col, busyUntil[q] + 1)
    col = Math.max(col, 0)
    for (let q = lo; q <= hi; q++) busyUntil[q] = col
    ;(cols[col] = cols[col] || []).push([c, t])
    maxCol = Math.max(maxCol, col)
  }
  return cols
}

export function CircuitDiagram({ c }) {
  const n = c.n_qubits, dy = 24, dx = 30, x0 = 74, y0 = 18
  const cnotCols = packCnots(c.pairs)
  const columns = []
  columns.push({ kind: 'ry', vals: c.theta, label: 'θ', cls: 'enc' })
  columns.push({ kind: 'rz', vals: c.phi, label: 'φ', cls: 'enc' })
  for (let l = 0; l < c.layers; l++) {
    columns.push({ kind: 'sep', label: `layer ${l + 1}` })
    columns.push({ kind: 'ry', vals: c.ansatz[l], label: 'w', cls: 'ans' })
    cnotCols.forEach((g) => columns.push({ kind: 'cnot', gates: g }))
  }
  columns.push({ kind: 'sep', label: 'measure' })
  columns.push({ kind: 'meas' })
  const width = x0 + columns.length * dx + 20
  const height = y0 + n * dy + 8
  const y = (q) => y0 + q * dy + 10
  const patch = c.grid || []
  return (
    <div style={{ overflowX: 'auto', border: '1px solid #E5E5E5', borderRadius: 6, padding: '6px 4px' }}>
      <svg width={width} height={height} role="img" aria-label="quantum circuit for this window and head">
        {Array.from({ length: n }, (_, q) => (
          <g key={q}>
            <text x={4} y={y(q) + 4} fontSize="11" fill="#222">q{q + 1}</text>
            <text x={26} y={y(q) + 4} fontSize="9.5" fill="#8A8A8A">{patch[q] ? `(${patch[q][0] + 1},${patch[q][1] + 1})` : 'pad'}</text>
            <line x1={x0 - 6} x2={width - 10} y1={y(q)} y2={y(q)} stroke="#BDBDBD" />
          </g>
        ))}
        {columns.map((col, k) => {
          const cx = x0 + k * dx + dx / 2
          if (col.kind === 'sep') return (
            <g key={k}>
              <line x1={cx} x2={cx} y1={y0 - 6} y2={height - 4} stroke="#E5E5E5" strokeDasharray="3 3" />
              <text x={cx + 3} y={y0 - 6} fontSize="9" fill="#8A8A8A">{col.label}</text>
            </g>
          )
          if (col.kind === 'cnot') return (
            <g key={k}>
              {col.gates.map(([ct, tg], i) => (
                <g key={i}>
                  <line x1={cx} x2={cx} y1={y(ct)} y2={y(tg)} stroke="#C62828" strokeWidth="1.4" />
                  <circle cx={cx} cy={y(ct)} r={3.6} fill="#C62828" />
                  <circle cx={cx} cy={y(tg)} r={7} fill="#fff" stroke="#C62828" strokeWidth="1.4" />
                  <path d={`M${cx - 7} ${y(tg)}h14M${cx} ${y(tg) - 7}v14`} stroke="#C62828" strokeWidth="1.4" />
                  <title>{`CNOT control q${ct + 1} → target q${tg + 1}`}</title>
                </g>
              ))}
            </g>
          )
          if (col.kind === 'meas') return (
            <g key={k}>
              {Array.from({ length: n }, (_, q) => (
                <g key={q}>
                  <rect x={cx - 10} y={y(q) - 8} width={20} height={16} rx={2} fill="#fff" stroke="#3A3A3A" />
                  <text x={cx} y={y(q) + 4} fontSize="10" textAnchor="middle" fill="#222">Z</text>
                  <title>{`⟨Z${q + 1}⟩ = ${fmt(c.z[q], 4)}`}</title>
                </g>
              ))}
            </g>
          )
          return (
            <g key={k}>
              {col.vals.map((v, q) => (
                <g key={q}>
                  <rect x={cx - 11} y={y(q) - 8} width={22} height={16} rx={2}
                    fill={col.cls === 'ans' ? '#FCE8E8' : '#fff'} stroke={col.cls === 'ans' ? '#C62828' : '#3A3A3A'} />
                  <text x={cx} y={y(q) + 4} fontSize="9" textAnchor="middle" fill="#222">{col.kind === 'ry' ? 'Ry' : 'Rz'}</text>
                  <title>{`${col.kind.toUpperCase()}(${col.label}) on q${q + 1}: ${fmt(v, 4)} rad`}</title>
                </g>
              ))}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

export default function CircuitView({ c }) {
  if (!c) return null
  const [lo, hi] = extent(c.corr)
  const m = Math.max(Math.abs(lo), Math.abs(hi))
  return (
    <div>
      <p className="small muted" style={{ marginTop: 0 }}>
        Each patch of the window gets one qubit. Its token sets the encoding angles θ and φ; the ansatz angles w
        are learned. {c.topology === 'ring' ? 'A ring' : 'A 3×3 grid'} of {c.pairs.length} CNOTs per layer entangles the qubits,
        {' '}{c.layers} layers deep. Hover a gate for its angle.
      </p>
      <CircuitDiagram c={c} />

      <div className="heat-grid" style={{ marginTop: 14 }}>
        <div className="heat-card">
          <h4>Basis-state probabilities</h4>
          <p>|ψ|² over all 512 states of the final circuit state.</p>
          <Bars values={c.probs} height={64} />
          <table className="trace" style={{ marginTop: 6 }}>
            <tbody>
              {c.top_states.slice(0, 5).map((s) => (
                <tr key={s.index}><td>|{s.bits}⟩</td><td className="mono">{fmt(s.p, 4)}</td></tr>
              ))}
            </tbody>
          </table>
          <p className="xs" style={{ marginTop: 4 }}>Bits listed q1 → q9.</p>
        </div>
        <div className="heat-card">
          <h4>⟨Z⟩ per qubit</h4>
          <p>Single-qubit expectation values, from −1 to 1.</p>
          <Bars values={c.z} max={1} signed height={64} labels={c.z.map((_, i) => 'q' + (i + 1))} />
          <h4 style={{ marginTop: 12 }}>Entanglement per qubit</h4>
          <p>Entropy of each qubit’s reduced state, 0 (unentangled) to 1 bit.</p>
          <Bars values={c.qubit_entropy_bits} max={1} height={50} labels={c.qubit_entropy_bits.map((_, i) => 'q' + (i + 1))} />
        </div>
      </div>

      <h3>Correlator with and without entanglement</h3>
      <p className="small muted" style={{ marginTop: 0 }}>
        C<sub>ij</sub> = ⟨Z<sub>i</sub>Z<sub>j</sub>⟩ − ⟨Z<sub>i</sub>⟩⟨Z<sub>j</sub>⟩ is zero for any product state, so every off-diagonal pair
        score comes from entanglement. Removing the CNOTs (same angles, computed here for comparison, model untouched) shows it.
      </p>
      <div className="heat-grid">
        <div className="heat-card">
          <h4>With {c.pairs.length} CNOTs per layer</h4>
          <p>Largest off-diagonal |C|: {fmt(c.max_offdiag_with_cnots, 4)}</p>
          <Heatmap data={c.corr} kind="div" vmin={-m} vmax={m} />
          <ScaleBar kind="div" vmin={-m} vmax={m} />
        </div>
        <div className="heat-card">
          <h4>CNOTs removed</h4>
          <p>Largest off-diagonal |C|: {fmt(c.max_offdiag_without_cnots, 2)}</p>
          <Heatmap data={c.corr_without_cnots} kind="div" vmin={-m} vmax={m} />
          <ScaleBar kind="div" vmin={-m} vmax={m} />
        </div>
      </div>
      <p className="badge-ok" style={{ marginTop: 8 }}>
        ✓ This re-simulation matches the model’s own <span className="mono">_correlator</span>: max |Δ| = {fmt(c.check_vs_module_correlator_max_abs_diff, 2)}. τ for this head = {fmt(c.tau, 4)}.
      </p>
    </div>
  )
}
