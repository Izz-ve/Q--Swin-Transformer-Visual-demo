import { fmt } from './common'

/** Same image, run with and without entanglement: show both answers side by side. */
export default function EntangleCompare({ compare, current, compact = false }) {
  const on = compare?.on, off = compare?.off
  if (!on && !off) return null
  if (!on || !off) {
    return (
      <p className="xs muted" style={{ margin: '8px 0 0' }}>
        Tip: switch <b>Quantum entanglement</b> to {on ? 'Off' : 'On'} in Execution and run this image again to compare.
      </p>
    )
  }
  const changed = on.pred !== off.pred
  const row = (label, r, active) => (
    <div className={'ec-row' + (active ? ' active' : '')}>
      <span className="ec-label">{label}</span>
      <span className="ec-name" title={r.pred_name}>{r.pred_name}</span>
      <span className="mono small">{fmt(r.confidence * 100, 1)}%</span>
    </div>
  )
  return (
    <div className="ec">
      <div className="small" style={{ fontWeight: 600, marginBottom: 6 }}>Same image, with and without entanglement</div>
      {row('With CNOTs', on, current === true)}
      {row('Without', off, current === false)}
      <p className="xs" style={{ margin: '6px 0 0', color: changed ? '#8E1B1B' : '#666' }}>
        {changed
          ? 'Removing entanglement changed the answer: the quantum links between patches matter for this image.'
          : `Same answer; the probability moved by ${fmt(Math.abs(on.confidence - off.confidence) * 100, 1)} percentage points.`}
      </p>
      {!compact && on.probs && off.probs && (
        <details style={{ marginTop: 6 }}>
          <summary className="xs" style={{ cursor: 'pointer' }}>All classes, both runs</summary>
          <table className="data" style={{ marginTop: 6 }}>
            <thead><tr><th>Class</th><th>With</th><th>Without</th></tr></thead>
            <tbody>{on.probs.map((p, i) => (
              <tr key={i}><td style={{ whiteSpace: 'normal' }}>{on.labels?.[i] ?? i}</td>
                <td>{fmt(p * 100, 1)}%</td><td>{fmt(off.probs[i] * 100, 1)}%</td></tr>
            ))}</tbody>
          </table>
        </details>
      )}
    </div>
  )
}
