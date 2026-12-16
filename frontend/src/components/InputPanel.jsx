import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { PIPELINE, MODEL_STAGES, displayNode } from '../stages'

const NAMES = Object.fromEntries([...PIPELINE, ...MODEL_STAGES].map((s) => [s.id, s.name]))
const NAME = new Proxy({}, { get: (_, id) => (id === 's1merge' ? 'Merging patches (between block 2 and 3)' : NAMES[displayNode(id)]) })

export default function InputPanel({ dataset, dsInfo, source, setSource, exec, setExec, run, onRun, onStep, onCancel, onReset }) {
  const [tab, setTab] = useState('test')
  const [samples, setSamples] = useState(null)
  const [offset, setOffset] = useState(0)
  const [cls, setCls] = useState('')
  const [over, setOver] = useState(false)
  const fileRef = useRef()
  const N = 16

  useEffect(() => { setOffset(0); setCls('') }, [dataset])
  useEffect(() => {
    let live = true
    setSamples(null)
    api.samples(dataset, offset, N, cls).then((s) => {
      if (!live) return
      setSamples(s)
      if (s.available && s.samples.length && (source?.type !== 'test' || source.dataset !== dataset))
        setSource({ type: 'test', index: s.samples[0].index, dataset, thumb: s.samples[0].thumb })
    }).catch((e) => live && setSamples({ available: false, error: e.message }))
    return () => { live = false }
  }, [dataset, offset, cls])   // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (samples && !samples.available) setTab('upload')
  }, [samples])

  const readFile = (f) => {
    if (!f) return
    const r = new FileReader()
    r.onload = () => setSource({ type: 'upload', image: r.result, name: f.name, dataset })
    r.readAsDataURL(f)
  }

  const running = run.status === 'running'
  const canRun = source && source.dataset === dataset && !running
  const labels = dsInfo?.labels || []

  return (
    <>
      <div className="rail-section">
        <h2>Input</h2>
        <div className="seg" role="group" aria-label="input source">
          <button aria-pressed={tab === 'test'} onClick={() => setTab('test')}>Test set</button>
          <button aria-pressed={tab === 'upload'} onClick={() => setTab('upload')}>Upload image</button>
        </div>

        {tab === 'test' && (
          samples === null ? <p className="muted small">Loading test images…</p>
            : !samples.available ? (
              <div className="info">
                The test split isn’t on disk yet. Put <span className="mono">{dataset.toLowerCase()}_70_30_split.npz</span> in
                <div className="mono xs" style={{ wordBreak: 'break-all', marginTop: 4 }}>{samples.expected_path || '(see backend/config.py)'}</div>
                or upload an image instead.
              </div>
            ) : (
              <>
                <div className="field" style={{ marginTop: 10 }}>
                  <label htmlFor="cls">Class</label>
                  <select id="cls" value={cls} onChange={(e) => { setCls(e.target.value); setOffset(0) }} style={{ flex: 1, minWidth: 0 }}>
                    <option value="">All classes</option>
                    {labels.map((l, i) => <option key={i} value={i}>{l}</option>)}
                  </select>
                </div>
                <div className="thumbs">
                  {samples.samples.map((s) => (
                    <button key={s.index} className="thumb" aria-pressed={source?.type === 'test' && source.index === s.index && source.dataset === dataset}
                      onClick={() => setSource({ type: 'test', index: s.index, dataset, thumb: s.thumb })}
                      title={`#${s.index} · ${s.label_name ?? s.label}`}>
                      <img src={s.thumb} alt={`test image ${s.index}, label ${s.label_name}`} />
                      <span className="lbl">{s.label_name ?? s.label}</span>
                    </button>
                  ))}
                </div>
                <div className="btn-row">
                  <button className="btn" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - N))}>Previous</button>
                  <button className="btn" disabled={samples.samples.length < N} onClick={() => setOffset(offset + N)}>Next</button>
                </div>
              </>
            )
        )}

        {tab === 'upload' && (
          <div style={{ marginTop: 10 }}>
            <div className={'drop' + (over ? ' over' : '')} role="button" tabIndex={0}
              onClick={() => fileRef.current.click()} onKeyDown={(e) => e.key === 'Enter' && fileRef.current.click()}
              onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
              onDrop={(e) => { e.preventDefault(); setOver(false); readFile(e.dataTransfer.files[0]) }}>
              {source?.type === 'upload' && source.dataset === dataset && <img src={source.image} alt="uploaded" />}
              {source?.type === 'upload' && source.dataset === dataset ? source.name : 'Drop an image or click to choose'}
            </div>
            <p className="muted xs" style={{ marginTop: 6 }}>
              Uploaded pictures are resized to 28×28 {dsInfo?.channels === 1 ? 'grayscale' : 'colour'} first, to match the
              images the model was trained on.
            </p>
            <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => readFile(e.target.files[0])} />
          </div>
        )}
      </div>

      <div className="rail-section">
        <h2>Execution</h2>
        <div className="seg" role="group" aria-label="execution mode">
          {[['paced', 'Paced'], ['step', 'Step'], ['realtime', 'Full speed']].map(([k, l]) => (
            <button key={k} aria-pressed={exec.mode === k} onClick={() => setExec({ ...exec, mode: k })} disabled={running}>{l}</button>
          ))}
        </div>
        {exec.mode === 'paced' && (
          <div style={{ marginTop: 10 }}>
            <label className="small muted" htmlFor="pace">Pause before each stage: {exec.pace} ms</label>
            <input id="pace" className="range" type="range" min="100" max="1500" step="50" value={exec.pace}
              onChange={(e) => setExec({ ...exec, pace: +e.target.value })} disabled={running} />
          </div>
        )}
        <div style={{ marginTop: 14 }}>
          <div className="small" style={{ fontWeight: 600, marginBottom: 6 }}>Quantum entanglement</div>
          <div className="seg" role="group" aria-label="quantum entanglement">
            <button aria-pressed={exec.entangle} onClick={() => setExec({ ...exec, entangle: true })} disabled={running}>On (normal)</button>
            <button aria-pressed={!exec.entangle} onClick={() => setExec({ ...exec, entangle: false })} disabled={running}>Off (experiment)</button>
          </div>
          <p className="muted xs" style={{ margin: '6px 0 0' }}>
            {exec.entangle
              ? 'The CNOT gates link the qubits, as in the trained model.'
              : 'Removes every CNOT gate in all four quantum blocks for the next run. Run the same image both ways to compare.'}
          </p>
        </div>
        <p className="muted xs" style={{ margin: '12px 0 0' }}>
          {exec.mode === 'paced' && 'The backend really waits between stages so you can follow along. Waits are excluded from timings.'}
          {exec.mode === 'step' && 'The backend stops before each stage until you click Run next stage.'}
          {exec.mode === 'realtime' && 'No pauses. The whole pass takes well under a second.'}
        </p>
        <div className="btn-row">
          {!running
            ? <button className="btn primary" disabled={!canRun} onClick={onRun}>Run pipeline</button>
            : exec.mode === 'step'
              ? <button className="btn primary" disabled={!run.waitingFor} onClick={onStep}>Run next stage</button>
              : <button className="btn" onClick={onCancel}>Stop</button>}
          <button className="btn" onClick={onReset} disabled={run.status === 'idle'}>Reset</button>
        </div>
        {running && exec.mode === 'step' && <button className="btn block" style={{ marginTop: 8 }} onClick={onCancel}>Stop</button>}
        <p className="small" style={{ margin: '10px 0 0' }} aria-live="polite">
          {run.status === 'running' && (run.waitingFor ? `Paused before: ${NAME[run.waitingFor] ?? run.waitingFor}` : `Running: ${NAME[run.active] ?? run.active ?? ''}`)}
          {run.status === 'done' && 'Run finished.'}
          {run.status === 'cancelled' && 'Run stopped.'}
          {run.status === 'failed' && <span style={{ color: '#8E1B1B' }}>Run failed{run.error?.stage ? ` at ${NAME[run.error.stage] ?? run.error.stage}` : ''}: {run.error?.message}</span>}
        </p>
      </div>
    </>
  )
}
