// Header decoration between the QuGEN title and the institute logos: a chain of 7 qubits in layered
// glass cubes. The cubes, light streaks and beams are a static drawing (public/qubit_strip.svg,
// made by tools/make_strip.py); this layer draws the links and qubits on top and animates them:
// a pulse travels from the left end to the right, each qubit lights up as it passes, and faint
// dashes keep flowing along the links. Purely decorative.
import { useEffect, useState } from 'react'

const W = 900, H = 72, N = 7, CY = H / 2, DUR = 4.8, TRAVEL = 0.8   // pulse crosses in 80% of the loop
const XS = Array.from({ length: N }, (_, i) => (W * (i + 0.5)) / N)
const RED = '#E0234A', DARK = '#8E1B1B', LINK = '#3B4A66'

const chain = XS.slice(1).reduce((d, x, i) => `${d} Q ${(XS[i] + x) / 2} ${CY - 9} ${x} ${CY}`, `M ${XS[0]} ${CY}`)

/** keyTimes / values for a value that peaks when the pulse reaches fraction f of the loop. */
function peakAt(f, base, peak) {
  if (f <= 0) return { keyTimes: '0;0.09;1', values: `${peak};${base};${base}` }
  const a = Math.max(f - 0.015, 0.001), b = Math.min(f + 0.09, 0.999)
  return { keyTimes: `0;${a.toFixed(3)};${f.toFixed(3)};${b.toFixed(3)};1`, values: `${base};${base};${peak};${base};${base}` }
}

function useReducedMotion() {
  const [r, setR] = useState(false)
  useEffect(() => {
    const m = window.matchMedia?.('(prefers-reduced-motion: reduce)')
    if (!m) return
    setR(m.matches)
    const on = (e) => setR(e.matches)
    m.addEventListener?.('change', on)
    return () => m.removeEventListener?.('change', on)
  }, [])
  return r
}

export default function QubitStrip() {
  const still = useReducedMotion()
  return (
    <div className="qstrip" aria-hidden="true">
      <img src="/qubit_strip.svg" alt="" />
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid meet">
        <defs>
          <filter id="qs-glow" x="-200%" y="-200%" width="500%" height="500%">
            <feGaussianBlur stdDeviation="2.6" result="b" />
            <feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
        </defs>

        {/* entanglement links between neighbouring qubits */}
        {XS.slice(0, -1).map((x, i) => {
          const x1 = x + 14, x2 = XS[i + 1] - 14, mid = (x1 + x2) / 2
          return (
            <g key={i} fill="none" strokeLinecap="round">
              <path d={`M${x1} ${CY} Q ${mid} ${CY - 9} ${x2} ${CY}`} stroke={LINK} strokeWidth="1" opacity=".5" />
              <path d={`M${x1} ${CY} Q ${mid} ${CY + 9} ${x2} ${CY}`} stroke={LINK} strokeWidth="1" opacity=".5" />
              <path d={`M${x1} ${CY} Q ${mid} ${CY - 9} ${x2} ${CY}`} stroke={RED} strokeWidth="1.3"
                strokeDasharray="2 7" opacity=".55" className={still ? '' : 'qs-flow'} />
              <path d={`M${x1} ${CY} Q ${mid} ${CY + 9} ${x2} ${CY}`} stroke={RED} strokeWidth="1.3"
                strokeDasharray="2 7" opacity=".35" className={still ? '' : 'qs-flow slow'} />
            </g>
          )
        })}

        {/* qubits: light up as the pulse reaches them */}
        {XS.map((x, i) => {
          const r = i === (N >> 1) ? 4.2 : 3.2
          const f = (TRAVEL * i) / (N - 1)
          const halo = peakAt(f, 0, 0.6), core = peakAt(f, r, r * 1.9), halor = peakAt(f, r + 3, r + 11)
          return (
            <g key={i}>
              <circle cx={x} cy={CY} r={r + 3} fill={RED} opacity="0">
                {!still && <>
                  <animate attributeName="opacity" dur={`${DUR}s`} repeatCount="indefinite" calcMode="linear" {...halo} />
                  <animate attributeName="r" dur={`${DUR}s`} repeatCount="indefinite" calcMode="linear" {...halor} />
                </>}
              </circle>
              <circle cx={x} cy={CY} r={r} fill={DARK} filter="url(#qs-glow)">
                {!still && <animate attributeName="r" dur={`${DUR}s`} repeatCount="indefinite" calcMode="linear" {...core} />}
              </circle>
            </g>
          )
        })}

        {/* the travelling pulse, with a short fading tail */}
        {!still && [0, 1, 2, 3].map((k) => (
          <circle key={k} r={4.8 - k * 0.9} fill={RED} opacity={1 - k * 0.25} filter={k ? undefined : 'url(#qs-glow)'}>
            <animateMotion dur={`${DUR}s`} begin={`${-k * 0.05}s`} repeatCount="indefinite" path={chain}
              keyPoints="0;1;1" keyTimes={`0;${TRAVEL};1`} calcMode="linear" />
            <animate attributeName="opacity" dur={`${DUR}s`} begin={`${-k * 0.05}s`} repeatCount="indefinite"
              keyTimes={`0;0.02;${TRAVEL - 0.02};${TRAVEL};1`} values={`0;${1 - k * 0.25};${1 - k * 0.25};0;0`} />
          </circle>
        ))}
      </svg>
    </div>
  )
}
