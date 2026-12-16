import { useEffect, useState } from 'react'

// Figures from the project slides (Quantum_CNN-Based_Biomedical_Image_Classification.pptx),
// cropped to the diagram and stored in frontend/public/explain/.
const SRC = (name) => `/explain/${name}.jpg`

/** One slide figure with a one-line caption. Click to see it large. */
export function Figure({ name, caption, alt }) {
  const [open, setOpen] = useState(false)
  useEffect(() => {
    if (!open) return
    const onKey = (e) => e.key === 'Escape' && setOpen(false)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open])
  return (
    <>
      <figure className="fig">
        <button className="fig-btn" onClick={() => setOpen(true)} aria-label={`Enlarge: ${alt || caption}`}>
          <img src={SRC(name)} alt={alt || caption} loading="lazy" />
          <span className="fig-zoom" aria-hidden="true">Enlarge</span>
        </button>
        {caption && <figcaption>{caption}</figcaption>}
      </figure>
      {open && (
        <div className="lightbox" role="dialog" aria-modal="true" aria-label={alt || caption} onClick={() => setOpen(false)}>
          <img src={SRC(name)} alt={alt || caption} />
          {caption && <p>{caption}</p>}
          <button className="btn" onClick={() => setOpen(false)}>Close</button>
        </div>
      )}
    </>
  )
}

/** Step-by-step figures for one quantum block. */
export function QuantumSteps({ blockId, topology }) {
  const first = {
    s1b1: { tab: 'Windows', name: 'windows', cap: 'The 49 patches are split into 3×3 windows. Attention happens inside each window.' },
    s1b2: { tab: 'Shifted windows', name: 'shifted', cap: 'This block shifts the windows by one patch, so patches A and B now share a window.' },
    s2b1: { tab: 'Zoom out', name: 'merge_classify', cap: 'First, every 2×2 group of patches is merged into one, then the same quantum attention runs on the smaller grid.' },
    s2b2: { tab: 'Shifted windows', name: 'shifted', cap: 'Shifted windows again, now on the zoomed-out grid.' },
  }[blockId]
  const steps = [
    first,
    { tab: 'Overview', name: 'quantum_block', cap: 'A 9-qubit circuit replaces the classical query and key layers. Everything else stays the same.' },
    { tab: '1 Encode', name: 'encoding', cap: 'Each patch sets the rotation of one qubit: 9 patches, 9 qubits.' },
    { tab: '2 Entangle', name: topology === 'grid' ? 'entangle_grid' : 'entangle_ring',
      cap: topology === 'grid' ? 'CNOT gates link each qubit to its row and column neighbours (12 CNOTs).' : 'CNOT gates link each qubit to the next, in a loop (9 CNOTs).' },
    { tab: '3 Measure', name: 'measurement', cap: 'Measuring the qubits gives a score for how strongly every pair of patches is linked.' },
    { tab: '4 Attention', name: 'attention_output', cap: 'The scores become attention weights, and each patch is updated with what it pays attention to.' },
  ].filter(Boolean)
  const [i, setI] = useState(0)
  useEffect(() => setI(0), [blockId])
  const s = steps[Math.min(i, steps.length - 1)]
  return (
    <div className="steps">
      <div className="steps-tabs" role="tablist" aria-label="how this block works">
        {steps.map((x, k) => (
          <button key={x.tab} role="tab" aria-selected={k === i} className="chip" aria-pressed={k === i} onClick={() => setI(k)}>{x.tab}</button>
        ))}
      </div>
      <Figure key={s.name + blockId} name={s.name} caption={s.cap} />
    </div>
  )
}
