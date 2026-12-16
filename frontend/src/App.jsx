import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import { useRun } from './useRun'
import QubitStrip from './components/QubitStrip'
import PipelineGraph from './components/PipelineGraph'
import NodeDetails from './components/NodeDetails'
import InputPanel from './components/InputPanel'
import PredictionPanel from './components/PredictionPanel'
import ArchitectureView from './components/ArchitectureView'
import ComparisonView from './components/ComparisonView'
import { Status } from './components/common'
import InflowParticles from './components/InflowParticles'
import { displayNode, PAUSE_AT } from './stages'

export default function App() {
  const [config, setConfig] = useState(null)
  const [cfgErr, setCfgErr] = useState(null)
  const [tab, setTab] = useState('pipeline')
  const [dataset, setDataset] = useState('BloodMNIST')
  const [variant, setVariant] = useState('QSwin-ring')
  const [archRes, setArchRes] = useState(null)
  const [results, setResults] = useState(null)
  const [source, setSource] = useState(null)
  const [exec, setExec] = useState({ mode: 'paced', pace: 350, entangle: true })
  const [history, setHistory] = useState({})      // results per image, with and without entanglement
  const [selected, setSelected] = useState('model')
  const [follow, setFollow] = useState(true)
  const [expanded, setExpanded] = useState(true)
  const [wide, setWide] = useState(false)
  const { state: run, start, step, cancel, reset } = useRun()
  const flowRef = useRef(null)

  useEffect(() => {
    api.config().then(setConfig).catch((e) => setCfgErr(e.message))
    api.results().then(setResults).catch(() => setResults(null))
  }, [])

  useEffect(() => {
    setArchRes(null)
    reset()
    api.architecture(dataset, variant).then(setArchRes).catch((e) => setArchRes({ error: e.message }))
  }, [dataset, variant, reset])

  useEffect(() => {
    const n = displayNode(run.active)
    if (follow && n) setSelected(n)
  }, [run.active, follow])
  useEffect(() => {        // after a run, land on the prediction
    if (follow && run.status === 'done') setSelected('prediction')
  }, [run.status])          // eslint-disable-line react-hooks/exhaustive-deps

  const dsInfo = config?.datasets?.find((d) => d.dataset === dataset)
  const meta = archRes?.meta
  // per dataset / variant: the trained checkpoint when its file exists (auto mode), random weights otherwise
  const random = meta ? meta.weights === 'random' : !!dsInfo?.variants?.[variant]?.use_random_weights
  const params = (m) => results?.cells?.[m]?.[dataset]?.['Total Params']?.value
  const pct = (a, b) => (a && b ? Math.round((1 - a / b) * 100) : null)
  const q = params(variant), sw = pct(q, params('SwinTransformer')), vt = pct(q, params('ViT'))
  const paramNote = q ? `${q.toLocaleString()} parameters${sw !== null ? ` · ${sw}% fewer than classical Swin` : ''}${vt !== null ? `, ${vt}% fewer than ViT` : ''}` : ''

  // what to show for an input: the original upload at full resolution, or the 28×28 test image
  const pickDisplay = (src) => (!src ? null : src.type === 'upload'
    ? { src: src.image, hires: true, name: src.name } : { src: src.thumb, hires: false })
  const inputImage = run.status !== 'idle' && run.display ? run.display : pickDisplay(source)
  const srcKey = source ? `${dataset}|${variant}|${source.type === 'test' ? 't' + source.index : 'u' + source.name}` : null
  const onRun = () => {
    if (!source) return
    setFollow(true)
    const src = source.type === 'test' ? { type: 'test', index: source.index } : { type: 'upload', image: source.image }
    start({ dataset, variant, source: src, mode: exec.mode, pace_ms: exec.pace, pause_at: PAUSE_AT,
      entangle: exec.entangle, key: srcKey, display: pickDisplay(source) })
  }
  useEffect(() => {          // remember each finished result so with/without entanglement can be compared
    if (run.status !== 'done' || !run.prediction || !run.key) return
    const sm = run.stages.softmax?.viz
    setHistory((h) => ({ ...h, [run.key]: { ...(h[run.key] || {}),
      [run.entangle ? 'on' : 'off']: { ...run.prediction, probs: sm?.probs, labels: sm?.labels } } }))
  }, [run.status])           // eslint-disable-line react-hooks/exhaustive-deps
  const compare = srcKey ? history[srcKey] : null

  return (
    <div className="app">
      <div className="banner">
        <h1 className="banner-title">QuGEN</h1>
        <QubitStrip />
        <img className="banner-logos" src="/iit_logos.png" alt="IIT (ISM) Dhanbad, IIT (BHU) Varanasi, IIT Roorkee" />
      </div>
      <header className="topbar">
        <nav className="tabs" role="tablist">
          <button className="tab" role="tab" aria-selected={tab === 'pipeline'} onClick={() => setTab('pipeline')}>Pipeline</button>
          <button className="tab" role="tab" aria-selected={tab === 'architecture'} onClick={() => setTab('architecture')}>Architecture</button>
          <span style={{ width: 1, background: '#E5E5E5', margin: '16px 8px' }} aria-hidden="true" />
          <button className="tab" role="tab" aria-selected={tab === 'compare'} onClick={() => setTab('compare')}>Model comparison</button>
        </nav>
        <div className="spacer" />
        {(tab === 'pipeline' || tab === 'architecture') && (
          <>
            <label className="field">Dataset
              <select value={dataset} onChange={(e) => setDataset(e.target.value)}>
                {(config?.datasets || [{ dataset }]).map((d) => <option key={d.dataset}>{d.dataset}</option>)}
              </select>
            </label>
            <label className="field">Variant
              <select value={variant} onChange={(e) => setVariant(e.target.value)}>
                {(config?.variants || [variant]).map((v) => <option key={v}>{v}</option>)}
              </select>
            </label>
          </>
        )}
        {config && (
          <span className={'weights-pill' + (random ? '' : ' trained')} tabIndex={0}>
            {random ? 'Random weights' : 'Trained weights'}
            <span className="pop" role="tooltip">
              {random ? (
                <>
                  <b>The model is randomly initialised.</b> Shapes, circuits and attention maps are the real output of the
                  notebook’s code, but the predictions mean nothing.
                  <br /><br />No checkpoint for {variant} on {dataset}. To use one, put it at
                  <br /><code>{dsInfo?.variants?.[variant]?.checkpoint_path}</code><br />and restart the app; it is picked up automatically.
                </>
              ) : (
                <>Loaded from <code>{meta?.checkpoint_path}</code></>
              )}
              <br /><br />Device: <code>{config.device}</code> · PyTorch {config.torch}
            </span>
          </span>
        )}
      </header>

      {random && tab !== 'compare' ? (
        <div className="notice"><strong>Random weights.</strong> Everything shown is computed live by the real model code; the predictions are not meaningful until the trained checkpoints are loaded.</div>
      ) : tab === 'compare' ? (
        <div className="notice" style={{ background: '#F7F7F7', color: '#666', borderColor: '#E5E5E5' }}>Saved results only. No model on this page is run by the app.</div>
      ) : <div />}

      {cfgErr && <div className="error-box" style={{ margin: 20 }}>Can’t reach the backend: {cfgErr}. Start it with <span className="mono">python backend/app.py</span>.</div>}

      {tab === 'pipeline' && (
        <main className="explorer">
          <aside className="rail" aria-label="input and execution">
            <div className="rail-scroll">
              <InputPanel dataset={dataset} dsInfo={dsInfo} source={source} setSource={setSource} exec={exec} setExec={setExec}
                run={run} onRun={onRun} onStep={step} onCancel={cancel} onReset={reset} />
              <PredictionPanel run={run} weights={meta?.weights} compare={compare} />
            </div>
          </aside>

          <section className="canvas" aria-label="pipeline graph">
            <div className="canvas-strip">
              <label className="field">
                <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} style={{ accentColor: '#C62828' }} />
                Follow the running stage
              </label>
              {archRes?.error && <span className="error-box" style={{ margin: 0 }}>{archRes.error}</span>}
              <span style={{ flex: 1 }} />
              <div className="legend" aria-label="legend">
              <Status status="running" /><Status status="done" /><Status status="waiting" /><Status status="failed" />
              <span><svg width="26" height="8"><line x1="0" x2="26" y1="4" y2="4" stroke="#A8A8A8" strokeWidth="1.6" strokeDasharray="7 4" style={{ animation: 'flowdash 1.6s linear infinite' }} /></svg>path</span>
              <span><svg width="26" height="8"><line x1="0" x2="26" y1="4" y2="4" stroke="#C62828" strokeWidth="2.6" strokeDasharray="7 4" style={{ animation: 'flowdash .45s linear infinite' }} /><circle cx="13" cy="4" r="3" fill="#C62828" /></svg>data moving now</span>
              <span><svg width="26" height="8"><line x1="0" x2="26" y1="4" y2="4" stroke="#3A3A3A" strokeWidth="1.8" strokeDasharray="7 4" /></svg>data has passed</span>
              <span><svg width="6" height="14"><rect width="3" height="14" fill="#C62828" /></svg>uses quantum circuits</span>
            </div>
            </div>
            <div className="canvas-flow" ref={flowRef}>
              <InflowParticles containerRef={flowRef} active={run.status === 'running'} />
            <PipelineGraph run={run} arch={archRes} meta={meta} selected={selected} expanded={expanded} setExpanded={setExpanded}
              inputImage={inputImage}
              paramNote={run.entangle === false && run.status !== 'idle' ? 'Entanglement OFF: every CNOT gate removed in this run (experiment)' : paramNote}
              offMode={run.entangle === false && run.status !== 'idle'} onSelect={(id) => { setSelected(id); if (run.status === 'running') setFollow(false) }} />
            </div>
          </section>

          <aside className={'inspector' + (wide ? ' wide' : '')} aria-label="node details">
            <NodeDetails id={selected} run={run} arch={archRes} meta={meta} config={config} results={results}
              dataset={dataset} variant={variant} wide={wide} setWide={setWide} paramNote={paramNote} compare={compare} source={source} />
          </aside>
        </main>
      )}

      {tab === 'architecture' && <ArchitectureView arch={archRes?.layers ? archRes : null} meta={meta} />}
      {tab === 'compare' && <ComparisonView results={results} onOpenExplorer={(d) => { setDataset(d); setTab('pipeline') }} />}
    </div>
  )
}
