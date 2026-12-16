import { useEffect, useState } from 'react'
import { api } from '../api'
import { Heatmap, ScaleBar, Status, fmt, extent } from './common'
import CircuitView from './CircuitView'
import { SUBSTAGES } from '../stages'

const IMG = 28

function WindowMap({ thumb, grid, stageNo, win, setWin, hover }) {
  const S = 7                             // display px per image px
  const patchPx = 4 * 2 ** (stageNo - 1)  // stage 1 tokens = 4×4 px, stage 2 = 8×8 px
  const size = IMG * S
  const owner = {}
  grid.tokens.forEach((toks, w) => toks.forEach((rc, t) => rc && (owner[rc.join(',')] = [w, t])))
  const sel = grid.tokens[win] || []
  return (
    <svg width={size} height={size} role="img" aria-label="window map over the input image" style={{ display: 'block', border: '1px solid #E5E5E5' }}>
      {thumb && <image href={thumb} width={size} height={size} style={{ imageRendering: 'pixelated' }} opacity="0.85" />}
      {Array.from({ length: grid.H }, (_, r) => Array.from({ length: grid.W }, (_, c) => {
        const x = c * patchPx * S, y = r * patchPx * S
        const w = Math.min(patchPx, IMG - c * patchPx) * S, h = Math.min(patchPx, IMG - r * patchPx) * S
        const [ow] = owner[[r, c].join(',')] || [-1]
        return (
          <rect key={r + '-' + c} x={x} y={y} width={w} height={h} fill={ow === win ? 'rgba(198,40,40,.28)' : 'transparent'}
            stroke="rgba(255,255,255,.9)" strokeWidth="1" style={{ cursor: 'pointer' }} onClick={() => ow >= 0 && setWin(ow)}>
            <title>{`token (${r + 1}, ${c + 1}) · window ${ow + 1}`}</title>
          </rect>
        )
      }))}
      {sel.map((rc, t) => {
        if (!rc) return null
        const [r, c] = rc
        const x = c * patchPx * S, y = r * patchPx * S
        const w = Math.min(patchPx, IMG - c * patchPx) * S, h = Math.min(patchPx, IMG - r * patchPx) * S
        const isQ = hover?.row === t, isK = hover?.col === t
        return (
          <g key={t} pointerEvents="none">
            <rect x={x + 1} y={y + 1} width={w - 2} height={h - 2} fill={isK ? 'rgba(198,40,40,.55)' : 'none'}
              stroke={isQ ? '#222' : '#C62828'} strokeWidth={isQ ? 3 : 1.5} />
            <text x={x + 4} y={y + 13} fontSize="11" fontWeight="600" fill="#fff" stroke="#8E1B1B" strokeWidth="2.5" paintOrder="stroke">{t + 1}</text>
          </g>
        )
      })}
    </svg>
  )
}

export default function BlockInspector({ runId, blockId, st, stages, thumb, arch }) {
  const [att, setAtt] = useState(null)
  const [err, setErr] = useState(null)
  const [win, setWin] = useState(4)
  const [head, setHead] = useState(0)
  const [hover, setHover] = useState(null)
  const [circ, setCirc] = useState(null)
  const stageNo = +blockId[1]
  const ready = runId && st?.status === 'done'

  useEffect(() => {
    setAtt(null); setErr(null); setCirc(null)
    if (!ready) return
    let live = true
    api.attention(runId, blockId).then((a) => {
      if (!live) return
      setAtt(a)
      setWin((w) => Math.min(w, a.n_windows - 1))
      setHead((h) => Math.min(h, a.heads - 1))
    }).catch((e) => live && setErr(e.message))
    return () => { live = false }
  }, [runId, blockId, ready])

  useEffect(() => {
    // only fetch once att belongs to this block and win/head are valid for it
    if (!att || !runId || att.block !== blockId || win >= att.n_windows || head >= att.heads) return
    let live = true
    setCirc(null)
    api.circuit(runId, blockId, win, head).then((c) => live && setCirc(c)).catch((e) => live && setErr(e.message))
    return () => { live = false }
  }, [att, win, head, runId, blockId])

  const hp = arch?.hparams
  return (
    <div>
      {hp && (
        <dl className="kv">
          <dt>Attention</dt><dd>{hp.shift_size ? `shifted windows (shift ${hp.shift_size})` : 'regular windows'}, {hp.window_size}×{hp.window_size} tokens</dd>
          <dt>Heads · dim</dt><dd>{hp.num_heads} heads · {hp.dim}</dd>
          <dt>Circuit</dt><dd>{hp.n_qubits} qubits ({hp.amplitudes} amplitudes), {hp.ansatz_layers} layers, {hp.topology} with {hp.cnots_per_layer} CNOTs/layer</dd>
          <dt>Score parameters</dt><dd>{hp.similarity_params.toLocaleString()} (classical Q·K would need {hp.classical_qk_params.toLocaleString()})</dd>
          <dt>τ per head</dt><dd className="mono">{hp.tau.map((t) => fmt(t, 3)).join('  ')}</dd>
        </dl>
      )}

      <h3>Inside the attention module</h3>
      <ul className="timeline">
        {SUBSTAGES.map((s) => {
          const x = stages[`${blockId}.${s.id}`]
          return (
            <li key={s.id} title={s.desc}>
              <span><b>{s.name}</b> <span className="muted xs">{s.desc}</span></span>
              <span className="xs" style={{ textAlign: 'right' }}>
                <Status status={x?.status || 'idle'} />
                {x?.duration !== undefined && <div className="muted">{fmt(x.duration, 2)} ms</div>}
              </span>
            </li>
          )
        })}
      </ul>
      {stages[`${blockId}.circuit`]?.viz?.circuits_simulated && (
        <p className="xs muted" style={{ marginTop: 0 }}>
          {stages[`${blockId}.circuit`].viz.circuits_simulated} circuits simulated in this block (windows × heads).
        </p>
      )}

      {!ready && <div className="empty">Run the pipeline to see this block’s windows, pair scores and circuits.</div>}
      {err && <div className="error-box">{err}</div>}

      {att && att.block === blockId && win < att.n_windows && head < att.heads && (
        <>
          <h3>Windows and heads</h3>
          <div style={{ display: 'flex', gap: 18, flexWrap: 'wrap', alignItems: 'flex-start' }}>
            <div>
              <WindowMap thumb={thumb} grid={att.grid} stageNo={stageNo} win={win} setWin={setWin} hover={hover} />
              <p className="xs muted" style={{ width: 196, margin: '6px 0 0' }}>
                Click a patch to pick its window. Numbers are the token order used in the matrices.
                {att.shift ? ' Shifted windows wrap around the image edge.' : ''}
                {att.grid.tokens[win].some((t) => t === null) && ' This window includes padding tokens.'}
              </p>
            </div>
            <div>
              <div className="small" style={{ marginBottom: 4 }}><b>Attention entropy</b> <span className="muted xs">windows × heads, click to select</span></div>
              <EntropyPicker att={att} win={win} head={head} setWin={setWin} setHead={setHead} />
              <div className="ctl-row">
                <span className="muted">Head</span>
                {Array.from({ length: att.heads }, (_, h) => (
                  <button key={h} className="chip" aria-pressed={h === head} onClick={() => setHead(h)}>{h + 1}</button>
                ))}
              </div>
              <div className="ctl-row">
                <span className="muted">Window</span>
                {Array.from({ length: att.n_windows }, (_, w) => (
                  <button key={w} className="chip" aria-pressed={w === win} onClick={() => setWin(w)}>{w + 1}</button>
                ))}
              </div>
            </div>
          </div>

          <h3>Pair scores, window {win + 1}, head {head + 1}</h3>
          <p className="small muted" style={{ marginTop: 0 }}>
            Rows are queries, columns are keys. Hover a cell to see which two patches it links.
            {hover && <b style={{ color: '#222' }}> Patch {hover.row + 1} → patch {hover.col + 1}: {fmt(hover.value, 4)}</b>}
          </p>
          <ScoreMatrices att={att} win={win} head={head} hover={hover} setHover={setHover} />
          <p className="badge-ok">
            ✓ Recomputed from the window tokens this block received; the attention output matches the model’s real output (max |Δ| = {fmt(att.recompute_check_max_abs_diff, 2)}).
            C is symmetric (max |C − Cᵀ| = {fmt(att.symmetry_max_abs, 2)}).
          </p>

          <h3>Circuit for window {win + 1}, head {head + 1}</h3>
          {!circ || circ.block !== blockId || circ.window !== win || circ.head !== head
            ? <p className="muted small">Simulating…</p> : <CircuitView c={circ} />}
        </>
      )}
    </div>
  )
}

function EntropyPicker({ att, win, head, setWin, setHead }) {
  const cell = 16
  return (
    <svg width={att.heads * cell + 28} height={att.n_windows * cell + 14} role="img" aria-label="attention entropy per window and head">
      {Array.from({ length: att.heads }, (_, h) => <text key={h} x={28 + h * cell + cell / 2} y={10} fontSize="8.5" textAnchor="middle" fill="#8A8A8A">h{h + 1}</text>)}
      {att.entropy.map((row, w) => (
        <g key={w}>
          <text x={0} y={14 + w * cell + 11} fontSize="8.5" fill="#8A8A8A">w{w + 1}</text>
          {row.map((v, h) => {
            const t = v / att.max_entropy
            return (
              <rect key={h} x={28 + h * cell} y={14 + w * cell} width={cell - 1} height={cell - 1}
                fill={`rgba(198,40,40,${0.08 + 0.85 * (1 - t)})`}
                stroke={w === win && h === head ? '#222' : 'none'} strokeWidth="2"
                style={{ cursor: 'pointer' }} onClick={() => { setWin(w); setHead(h) }}>
                <title>{`window ${w + 1}, head ${h + 1}: entropy ${fmt(v, 3)} of max ${fmt(att.max_entropy, 3)} nats (darker = more focused)`}</title>
              </rect>
            )
          })}
        </g>
      ))}
    </svg>
  )
}

function ScoreMatrices({ att, win, head, hover, setHover }) {
  const C = att.corr[win][head], S = att.scaled[win][head], L = att.logits[win][head], A = att.attn[win][head]
  const B = att.bias[head]
  const mask = att.masked?.[win]
  const ext = (m) => { const [a, b] = extent(m); return Math.max(Math.abs(a), Math.abs(b)) }
  const cards = [
    { t: 'Correlator C', d: '⟨ZᵢZⱼ⟩ − ⟨Zᵢ⟩⟨Zⱼ⟩ from the circuit', m: C, k: 'div', v: ext(C) },
    { t: 'Scaled scores C / τ', d: `τ = ${fmt(att.tau[head], 4)} for this head`, m: S, k: 'div', v: ext(S) },
    { t: 'Relative-position bias B', d: 'Learned, shared by all windows', m: B, k: 'div', v: ext(B) },
    { t: 'Logits C/τ + B', d: mask?.some((r) => r.some(Boolean)) ? 'Hatched pairs get −100 (shift mask)' : 'No shift mask in this window', m: L, k: 'div', v: ext(L), mask },
    { t: 'Attention weights A', d: 'softmax over each row; rows sum to 1', m: A, k: 'seq', v: 1, seq: true },
  ]
  return (
    <div className="heat-grid">
      {cards.map((c) => (
        <div key={c.t} className="heat-card">
          <h4>{c.t}</h4>
          <p>{c.d}</p>
          <Heatmap data={c.m} kind={c.k} vmin={c.seq ? 0 : -c.v} vmax={c.v} masked={c.mask} hl={hover} onHover={setHover} />
          <ScaleBar kind={c.k} vmin={c.seq ? 0 : -c.v} vmax={c.v} />
        </div>
      ))}
    </div>
  )
}
