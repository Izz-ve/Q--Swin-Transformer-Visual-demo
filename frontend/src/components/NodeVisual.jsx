// Picture-only contents of the pipeline boxes. Every shape is computed from the real model:
// the window geometry follows _SwinBlock.forward (pad to a multiple of 3, roll by the shift),
// the CNOT links follow _qc_entangle_pairs, and every value drawn after a run (feature maps,
// token maps, logits, probabilities, accuracy) comes from that run's backend events.
import { memo, useEffect, useState } from 'react'

const RED = '#C62828', DARK = '#8E1B1B', INK = '#3A3A3A', GREY = '#C9C9C9'

/** Centre-crop to a square (the upload adapter does the same before resizing to 28 × 28). */
function useSquare(src) {
  const [out, setOut] = useState(null)
  useEffect(() => {
    if (!src) { setOut(null); return }
    let live = true
    const im = new Image()
    im.onload = () => {
      const s = Math.min(im.naturalWidth, im.naturalHeight)
      if (im.naturalWidth === im.naturalHeight) { if (live) setOut(src); return }
      const c = document.createElement('canvas'); c.width = c.height = s
      c.getContext('2d').drawImage(im, (im.naturalWidth - s) / 2, (im.naturalHeight - s) / 2, s, s, 0, 0, s, s)
      if (live) setOut(c.toDataURL('image/png'))
    }
    im.src = src
    return () => { live = false }
  }, [src])
  return out
}

const pix = (image) => (image?.hires ? 'auto' : 'pixelated')
const live = (s) => s === 'running' || s === 'waiting'

function NoImage({ size }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" className="nv-noimg" aria-label="no image chosen">
      <rect x="0.5" y="0.5" width="27" height="27" rx="2" fill="#FAFAFA" stroke={GREY} strokeDasharray="2 1.5" strokeWidth=".6" />
      <circle cx="10" cy="10" r="2.4" fill={GREY} />
      <path d="M4 22 L11 15 L15 19 L19 13 L24 22 Z" fill={GREY} />
    </svg>
  )
}

// ---------------------------------------------------------------- Image
export function ImageVis({ image }) {
  const sq = useSquare(image?.src)
  return (
    <div className="nv nv-center">
      {sq ? <img src={sq} alt="input" className="nv-img" style={{ imageRendering: pix(image) }} /> : <NoImage size={104} />}
    </div>
  )
}

// ---------------------------------------------------------------- Split into patches
function Mini({ data, size }) {      // one 7×7 feature map, shaded by its own range
  if (!data) return <div className="nv-fm empty" style={{ width: size, height: size }} />
  const flat = data.flat(), lo = Math.min(...flat), hi = Math.max(...flat), n = data.length
  return (
    <svg width={size} height={size} viewBox={`0 0 ${n} ${n}`} className="nv-fm" shapeRendering="crispEdges">
      {data.map((row, r) => row.map((v, c) => (
        <rect key={r * n + c} x={c} y={r} width="1" height="1"
          fill={DARK} fillOpacity={hi > lo ? 0.08 + 0.92 * (v - lo) / (hi - lo) : 0.1} />
      )))}
    </svg>
  )
}

export function PatchesVis({ image, st }) {
  const sq = useSquare(image?.src)
  const n = 7, p = 12, status = st.status
  const split = status === 'done' || live(status)
  const fm = st.viz?.feature_maps
  return (
    <div className="nv nv-row">
      {sq ? (
        <div className={`nv-patches ${split ? 'split' : ''} ${live(status) ? 'live' : ''}`}
          style={{ gridTemplateColumns: `repeat(${n}, ${p}px)` }} aria-label="image cut into 7 × 7 patches">
          {Array.from({ length: n * n }, (_, i) => (
            <i key={i} style={{ width: p, height: p, backgroundImage: `url(${sq})`, backgroundSize: `${n * p}px ${n * p}px`,
              backgroundPosition: `-${(i % n) * p}px -${Math.floor(i / n) * p}px`, imageRendering: pix(image) }} />
          ))}
        </div>
      ) : <NoImage size={98} />}
      <svg width="14" height="20" viewBox="0 0 14 20" className="nv-arrow"><path d="M1 10 H11 M7 5 L12 10 L7 15" /></svg>
      <div className="nv-stack" title="Each patch becomes a list of 96 numbers (the first 3 of 96 feature maps)">
        {[0, 1, 2].map((k) => (
          <div key={k} style={{ transform: `translate(${k * 7}px, ${k * 7}px)`, zIndex: 3 - k }}>
            <Mini data={fm?.[k]} size={34} />
          </div>
        ))}
      </div>
    </div>
  )
}

// ---------------------------------------------------------------- Quantum blocks
// token grid side (H), token size in image pixels, window shift, and one fully-real window to highlight
export const BLOCK_GEOM = {
  s1b1: { H: 7, t: 4, shift: 0, hi: 3 },
  s1b2: { H: 7, t: 4, shift: 1, hi: 1 },
  s2b1: { H: 4, t: 8, shift: 0, hi: 0 },
  s2b2: { H: 4, t: 8, shift: 1, hi: 1 },
}

function pairsFor(topology) {   // _qc_entangle_pairs(3, topology)
  if (topology === 'grid') {
    const out = []
    for (let r = 0; r < 3; r++) for (let c = 0; c < 2; c++) out.push([r * 3 + c, r * 3 + c + 1])
    for (let c = 0; c < 3; c++) for (let r = 0; r < 2; r++) out.push([r * 3 + c, (r + 1) * 3 + c])
    return out
  }
  return Array.from({ length: 9 }, (_, i) => [i, (i + 1) % 9])
}

/** 9 qubits (one per patch of a 3 × 3 window) and the CNOT links that entangle them. */
export function QubitGlyph({ topology = 'ring', state = 'idle', off = false, size = 64 }) {
  // grid: the window's 3 × 3 layout; ring: the same 9 qubits around a circle, in index order
  const pos = topology === 'grid'
    ? (q) => [12 + (q % 3) * 20, 12 + Math.floor(q / 3) * 20]
    : (q) => [32 + 26 * Math.sin((q / 9) * 2 * Math.PI), 32 - 26 * Math.cos((q / 9) * 2 * Math.PI)]
  const col = state === 'running' ? RED : state === 'done' ? INK : '#9A9A9A'
  const link = ([a, b], i) => {
    const [x1, y1] = pos(a), [x2, y2] = pos(b)
    return <path key={i} d={`M${x1} ${y1} L${x2} ${y2}`} className={`nv-link ${state}`} stroke={off ? GREY : col}
      strokeDasharray={off ? '2 2.5' : state === 'running' ? '4 3' : 'none'} fill="none" />
  }
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" className={`nv-qubits ${state}`} aria-label={`9 qubits, ${off ? 'no' : topology} entanglement`}>
      {pairsFor(topology).map(link)}
      {Array.from({ length: 9 }, (_, q) => {
        const [x, y] = pos(q)
        return (
          <g key={q}>
            <circle cx={x} cy={y} r="4.6" fill="#fff" stroke={col} strokeWidth="1.4" />
            <circle cx={x} cy={y} r="2.1" fill={col} className="nv-core" style={{ animationDelay: `${q * 0.07}s` }} />
          </g>
        )
      })}
      {off && <path d="M6 58 L58 6" stroke={RED} strokeWidth="1.6" strokeLinecap="round" opacity=".75" />}
    </svg>
  )
}

export function QuantumVis({ image, id, st, topology, off }) {
  const sq = useSquare(image?.src)
  const g = BLOCK_GEOM[id]
  const status = st.status || 'idle'
  const W = 28, cl = (v) => Math.min(W, v)
  // window edges, in token units: every position p (inside the image) with (p - shift) % 3 == 0
  const edges = []
  for (let k = 1; k < g.H; k++) if (((k - g.shift) % 3 + 3) % 3 === 0) edges.push(k * g.t)
  const tok = st.viz?.token_norm
  let lo = 0, hi = 1
  if (tok) { const f = tok.flat(); lo = Math.min(...f); hi = Math.max(...f) }
  const hx = g.hi * g.t, hw = cl((g.hi + 3) * g.t) - hx
  return (
    <div className="nv nv-row">
      <svg width="96" height="96" viewBox="-0.5 -0.5 29 29" className="nv-win" aria-label="image divided into 3 × 3 windows">
        {sq ? <image href={sq} x="0" y="0" width="28" height="28" preserveAspectRatio="none" style={{ imageRendering: pix(image) }} />
          : <rect x="0" y="0" width="28" height="28" fill="#F3F3F3" />}
        {tok && tok.map((row, r) => row.map((v, c) => (
          <rect key={`h${r}-${c}`} x={c * g.t} y={r * g.t} width={cl((c + 1) * g.t) - c * g.t} height={cl((r + 1) * g.t) - r * g.t}
            fill={RED} fillOpacity={hi > lo ? 0.5 * (v - lo) / (hi - lo) : 0} className="nv-heat" />
        )))}
        {Array.from({ length: g.H - 1 }, (_, k) => (k + 1) * g.t).map((x) => (
          <g key={x} stroke="#fff" strokeOpacity=".7" strokeWidth=".25">
            <line x1={x} y1="0" x2={x} y2={W} /><line x1="0" y1={x} x2={W} y2={x} />
          </g>
        ))}
        {edges.map((x) => (
          <g key={'e' + x} stroke={RED} strokeWidth=".9">
            <line x1={x} y1="0" x2={x} y2={W} /><line x1="0" y1={x} x2={W} y2={x} />
          </g>
        ))}
        <rect x={hx} y={hx} width={hw} height={hw} fill="none" stroke="#fff" strokeWidth="1.6" />
        <rect x={hx} y={hx} width={hw} height={hw} fill="none" stroke={DARK} strokeWidth=".9"
          className={live(status) ? 'nv-pulse' : ''} />
        <rect x="0" y="0" width="28" height="28" fill="none" stroke={RED} strokeWidth=".9" />
      </svg>
      <svg width="12" height="20" viewBox="0 0 12 20" className="nv-arrow"><path d="M1 10 H9 M5 5 L10 10 L5 15" /></svg>
      <QubitGlyph topology={topology} off={off} state={live(status) ? 'running' : status === 'done' ? 'done' : 'idle'} />
    </div>
  )
}

// ---------------------------------------------------------------- Decision
export function DecisionVis({ st, labels }) {
  const status = st.status || 'idle'
  const logits = st.viz?.logits
  const merging = live(status) || status === 'done'
  const n = logits?.length
  const m = logits ? Math.max(...logits.map(Math.abs)) || 1 : 1
  const best = logits ? logits.indexOf(Math.max(...logits)) : -1
  return (
    <div className="nv nv-row">
      <svg width="54" height="54" viewBox="0 0 54 54" className={`nv-merge ${merging ? 'go' : ''}`} aria-label="16 patches averaged into one">
        {Array.from({ length: 16 }, (_, i) => {
          const x = 2 + (i % 4) * 13, y = 2 + Math.floor(i / 4) * 13
          return <rect key={i} x={x} y={y} width="11" height="11" rx="1.5"
            style={{ '--dx': `${21.5 - x}px`, '--dy': `${21.5 - y}px` }} />
        })}
        <rect x="19.5" y="19.5" width="15" height="15" rx="2" className="nv-avg" />
      </svg>
      <svg width="12" height="20" viewBox="0 0 12 20" className="nv-arrow"><path d="M1 10 H9 M5 5 L10 10 L5 15" /></svg>
      <svg width="84" height="96" viewBox="0 0 78 70" aria-label="one score per possible answer">
        <line x1="0" y1="35" x2="78" y2="35" stroke={GREY} strokeWidth="1" />
        {logits ? logits.map((v, i) => {
          const w = 78 / n, h = (Math.abs(v) / m) * 33
          return (
            <rect key={i} x={i * w + w * 0.15} width={w * 0.7} y={v >= 0 ? 35 - h : 35} height={Math.max(h, 0.8)}
              fill={i === best ? RED : '#8A8A8A'} rx="1">
              <title>{`${labels?.[i] ?? i}: score ${v.toFixed(2)}`}</title>
            </rect>
          )
        }) : Array.from({ length: 6 }, (_, i) => (
          <rect key={i} x={i * 13 + 2} y="14" width="9" height="42" fill="none" stroke="#E2E2E2" strokeDasharray="2 2" rx="1" />
        ))}
      </svg>
    </div>
  )
}

// ---------------------------------------------------------------- Probabilities
export function ProbVis({ st }) {
  const probs = st.viz?.probs, labels = st.viz?.labels
  const best = probs ? probs.indexOf(Math.max(...probs)) : -1
  const rows = probs || Array(5).fill(null)
  const bh = Math.min(11, Math.floor(100 / rows.length) - 3)
  return (
    <div className="nv nv-bars" aria-label="probability of each answer">
      {rows.map((p, i) => (
        <div key={i} className="nv-bar" style={{ height: bh }} title={p != null ? `${labels?.[i] ?? i}: ${(p * 100).toFixed(1)}%` : undefined}>
          <span style={{ width: p != null ? `${Math.max(p * 100, 1.5)}%` : 0, background: i === best ? RED : '#9A9A9A' }} />
        </div>
      ))}
    </div>
  )
}

// ---------------------------------------------------------------- Prediction
export function PredictionVis({ image, st }) {
  const sq = useSquare(image?.src)
  const v = st.viz
  return (
    <div className="nv nv-row nv-pred">
      <div className="nv-pimg">
        {sq ? <img src={sq} alt="input" style={{ imageRendering: pix(image) }} /> : <NoImage size={74} />}
        {!v && <span className="nv-q">?</span>}
      </div>
      <div className="nv-ans">
        {v ? <><b title={v.pred_name}>{String(v.pred_name).split('(')[0].trim()}</b><span>{(v.confidence * 100).toFixed(0)}%</span></> : <i />}
      </div>
    </div>
  )
}

// ---------------------------------------------------------------- How good is it?
export function EvalVis({ st }) {
  const v = st.viz
  const acc = v?.saved_metrics?.Accuracy?.value
  const ok = v?.this_sample?.correct
  const own = v?.same_run === true          // saved accuracy confirmed to belong to this checkpoint
  const r = 26, C = 2 * Math.PI * r
  return (
    <div className="nv nv-row nv-eval">
      <div className={`nv-mark ${ok === true ? 'ok' : ok === false ? 'no' : ''}`}
        title={ok == null ? 'This image has no known answer' : ok ? 'Right for this image' : 'Wrong for this image'}>
        {ok === true ? (
          <svg viewBox="0 0 24 24"><path d="M5 12.5 L10 17 L19 7" /></svg>
        ) : ok === false ? (
          <svg viewBox="0 0 24 24"><path d="M6 6 L18 18 M18 6 L6 18" /></svg>
        ) : <svg viewBox="0 0 24 24"><path d="M7 12 H17" /></svg>}
      </div>
      <svg width="70" height="70" viewBox="0 0 70 70" className="nv-gauge"
        aria-label="saved test accuracy of the trained model">
        <title>{acc == null ? 'Saved test accuracy' : own ? `This checkpoint: right on ${(acc * 100).toFixed(1)}% of the test images` : `Saved notebook accuracy ${(acc * 100).toFixed(1)}%, not confirmed to be this checkpoint's (click for details)`}</title>
        <circle cx="35" cy="35" r={r} fill="none" stroke="#EFEFEF" strokeWidth="8" />
        {acc != null && (
          <circle cx="35" cy="35" r={r} fill="none" stroke={own ? RED : '#B5B5B5'} strokeWidth="8" strokeLinecap="butt"
            strokeDasharray={`${acc * C} ${C}`} transform="rotate(-90 35 35)" className="nv-arc" />
        )}
        <text x="35" y="39.5" textAnchor="middle" fontSize="13" fontWeight="700" fill={acc != null ? INK : '#BDBDBD'}>
          {acc != null ? `${Math.round(acc * 100)}%` : '–'}
        </text>
      </svg>
    </div>
  )
}

export const ModelVis = memo(function ModelVis({ topology, status, off }) {
  return (
    <div className="nv nv-center">
      <QubitGlyph topology={topology} size={84} off={off} state={live(status) ? 'running' : status === 'done' ? 'done' : 'idle'} />
    </div>
  )
})
