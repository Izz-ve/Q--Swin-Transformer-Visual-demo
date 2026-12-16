import { useEffect, useState } from 'react'
import { LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, Legend, ResponsiveContainer } from 'recharts'
import { PIPELINE, MODEL_STAGES, combinedStage } from '../stages'
import { Status, TensorMeta, Heatmap, ScaleBar, Bars, fmt, extent } from './common'
import BlockInspector from './BlockInspector'
import EntangleCompare from './EntangleCompare'
import { Figure, QuantumSteps } from './Explain'

const ALL = Object.fromEntries([...PIPELINE, ...MODEL_STAGES].map((s) => [s.id, s]))

export default function NodeDetails({ id, run, arch, meta, config, results, dataset, variant, wide, setWide, paramNote, compare, source }) {
  const def = ALL[id]
  const st = combinedStage(id, run.stages)
  const isBlock = /^s\db\d$/.test(id)
  const layer = arch?.layers?.find((l) => l.id === id)
  useEffect(() => { if (!isBlock && wide) setWide(false) }, [id])   // eslint-disable-line react-hooks/exhaustive-deps

  if (!def) return <div className="inspector-body"><div className="empty">Select a node to inspect it.</div></div>
  const status = def.offline ? 'offline' : st.status || 'idle'
  return (
    <>
      <div className="inspector-head">
        <div className="top">
          <h2>{id === 'model' ? variant : def.name}</h2>
          <Status status={status} />
          {isBlock && <button className="icon-btn" onClick={() => setWide(!wide)}>{wide ? 'Narrow panel' : 'Widen panel'}</button>}
        </div>
        <div className="small muted" style={{ marginTop: 4 }}>{def.desc}</div>
        <div className="src-ref">
          {`Notebook: ${def.cell}`}
          {layer?.params !== undefined && id !== 'head' && ` · ${layer.params.toLocaleString()} parameters`}
          {st.duration !== undefined && ` · ${fmt(st.duration, 2)} ms`}
        </div>
      </div>
      <div className="inspector-body">
        {st.error && <div className="error-box"><b>{st.error.type || 'Error'}:</b> {st.error.message}</div>}
        {!def.offline && id !== 'raw_input' && id !== 'prediction' && (st.input || st.output || layer) && (
          <div className="io">
            <TensorMeta title="Input" meta={st.input || (layer?.in && { shape: layer.in, dtype: 'float32', device: meta?.device })} />
            <TensorMeta title="Output" meta={st.output || (layer?.out && { shape: id === 'patch_embed' ? layer.tokens_out : layer.out, dtype: 'float32', device: meta?.device })} />
          </div>
        )}
        {!st.output && layer && !def.offline && <p className="xs muted">Shapes before a run come from a traced forward pass on a zero image.</p>}
        <Body id={id} st={st} run={run} arch={arch} layer={layer} meta={meta} config={config} results={results}
          dataset={dataset} variant={variant} paramNote={paramNote} compare={compare} source={source} />
      </div>
    </>
  )
}

function Body({ id, st, run, arch, layer, meta, config, results, dataset, variant, paramNote, compare, source }) {
  const v = st.viz || {}
  const rawThumb = run.stages.raw_input?.viz?.thumb
  const adapterThumb = run.stages.adapter?.viz?.thumb
  if (/^s\db\d$/.test(id)) return (
    <>
      <QuantumSteps blockId={id} topology={layer?.hparams?.topology} />
      {v.token_norm && <TokenMaps v={v} />}
      <BlockInspector runId={run.runId} blockId={id} st={st} stages={run.stages} thumb={adapterThumb || rawThumb} arch={layer} />
    </>
  )
  switch (id) {
    case 'raw_input':
      return <ImageNode run={run} st={st} source={source} />
    case 'adapter':
      return st.status !== 'done' ? <Empty /> : (
        <>
          <div className="caveat">{v.note}</div>
          <ol className="small">{v.steps?.map((s, i) => <li key={i}>{s}</li>)}</ol>
          <img src={v.thumb} alt="adapted input" style={{ width: 196, imageRendering: 'pixelated', border: '1px solid #E5E5E5' }} />
        </>
      )
    case 'validation':
      return !v.checks ? <Empty /> : (
        <ul className="checks">{v.checks.map((c) => (
          <li key={c.check}><span aria-hidden="true">{c.ok ? '✓' : '✗'}</span><b style={{ minWidth: 120 }}>{c.check}</b>
            <span className={c.ok ? 'muted' : ''} style={c.ok ? undefined : { color: '#8E1B1B' }}>{c.ok ? '' : 'Failed: '}{c.detail}</span></li>
        ))}</ul>
      )
    case 'preprocess':
      return !v.trace ? <Empty /> : (
        <>
          <h3>What BiomedDataset.__getitem__ did</h3>
          <table className="trace"><tbody>{v.trace.map((t, i) => <tr key={i}><td>{t.op}</td><td>{t.out}</td></tr>)}</tbody></table>
          <h3>Tensor channels after preprocessing</h3>
          <div className="maps">
            {v.channels.map((ch, i) => (
              <figure key={i}>
                <Heatmap data={ch} kind="grey" vmin={0} vmax={1} cell={6} labels={false} />
                <figcaption>{v.channels.length === 3 ? ['R', 'G', 'B'][i] : 'gray'} · mean {fmt(v.channel_stats[i].mean, 3)}</figcaption>
              </figure>
            ))}
          </div>
          <ScaleBar kind="grey" vmin={0} vmax={1} />
          <p className="xs muted">The notebook applies no mean/std normalisation; values stay in [0, 1].</p>
        </>
      )
    case 'dataset':
      return !v.class ? <Empty /> : (
        <dl className="kv"><dt>Class</dt><dd className="mono">{v.class}</dd><dt>Length</dt><dd>{v.len}</dd>
          <dt>augment</dt><dd className="mono">{String(v.augment)}</dd><dt>Item</dt><dd>{v.item}</dd></dl>
      )
    case 'dataloader':
      return !v.device ? <Empty /> : (
        <>
          <dl className="kv"><dt>batch_size</dt><dd>{v.batch_size}</dd><dt>shuffle</dt><dd>{String(v.shuffle)}</dd>
            <dt>num_workers</dt><dd>{v.num_workers}</dd><dt>pin_memory</dt><dd>{String(v.pin_memory)}</dd>
            <dt>device</dt><dd className="mono">{v.device}</dd></dl>
          <div className="info">The notebook evaluates in batches of {v.notebook_batch_size}; here one image is classified at a time.
            QSwin has no BatchNorm and runs in eval mode, so the result doesn’t depend on batch size (checked in the tests).</div>
        </>
      )
    case 'training':
      return <Training config={config} results={results} dataset={dataset} variant={variant} meta={meta} />
    case 'model':
      return <ModelSummary meta={meta} config={config} st={st} arch={arch} paramNote={paramNote} />
    case 'patch_embed':
      return (
        <>
          <Figure name="patches" caption="Each 4×4 patch of the image is turned into a list of 96 numbers." />
          {!v.feature_maps ? <Empty /> : <>
          <h3>Convolution output, first 16 of {v.conv_out_shape?.[1]} channels</h3>
          <FeatureMaps maps={v.feature_maps} />
          <TokenMaps v={v} noDelta />
          </>}
        </>
      )
    case 's1merge':
      return !v.token_norm ? <Empty /> : (
        <>
          <p className="small">Token grid {v.in_hw?.join('×')} is padded to even size, each 2×2 group concatenated (4×96 = 384), normalised and projected to 192.</p>
          <TokenMaps v={v} noDelta />
        </>
      )
    case 'norm':
      return <Empty done={st.status === 'done'} text="LayerNorm over each of the 16 tokens; statistics above." />
    case 'pool':
      return !v.vector ? <Empty /> : (
        <>
          <h3>Pooled feature vector ({v.vector.length} values)</h3>
          <Bars values={v.vector} signed height={80} />
        </>
      )
    case 'head':
      return (
        <>
          <Figure name="merge_classify" caption="The 16 patch summaries are averaged, and one final layer gives each possible answer a score." />
          {!run.stages.head?.viz?.logits ? <Empty /> : (
            <><h3>Score for each answer</h3><LabeledBars values={run.stages.head.viz.logits} labels={arch?.labels} signed /></>
          )}
        </>
      )
    case 'softmax':
      return (
        <>
          <p className="small">Softmax turns the scores into percentages that add up to 100%.</p>
          {!v.probs ? <Empty /> : <LabeledBars values={v.probs} labels={v.labels} max={1} pct />}
        </>
      )
    case 'prediction': {
      if (!st.viz) return <Empty />
      const img = run.display?.src || (run.stages.adapter?.status === 'done' ? run.stages.adapter.viz.thumb : run.stages.raw_input?.viz?.thumb)
      const sm = run.stages.softmax?.viz
      return (
        <>
          <div className="pred-card">
            {img && <img src={img} alt="the image the model classified" className={run.display?.hires ? 'hires' : ''} />}
            <div>
              <div className="small muted">The model thinks this is</div>
              <div className="pred-big" style={{ fontSize: 'var(--t-xl)' }}>{v.pred_name}</div>
              <div className="small" style={{ marginTop: 4 }}>{fmt(v.confidence * 100, 1)}% sure</div>
              <div className="bar" style={{ height: 8, background: '#EEEEEE', borderRadius: 2, marginTop: 4, overflow: 'hidden' }}>
                <i style={{ display: 'block', height: '100%', width: `${v.confidence * 100}%`, background: '#C62828' }} />
              </div>
              {v.true_label_name && (
                <p className="small" style={{ marginBottom: 0 }}>
                  Correct answer: <b>{v.true_label_name}</b><br />
                  <span style={{ color: v.correct ? '#222' : '#8E1B1B', fontWeight: 600 }}>{v.correct ? '✓ Right' : '✗ Wrong'}</span>
                </p>
              )}
            </div>
          </div>
          {run.entangle === false && <div className="caveat">Experiment: entanglement (all CNOT gates) was switched off for this run.</div>}
          {v.weights === 'random' && <div className="caveat">Random weights: not a trained model’s prediction.</div>}
          <EntangleCompare compare={compare} current={run.entangle} />
          {sm?.probs && (
            <>
              <h3>All possible answers</h3>
              <LabeledBars values={sm.probs} labels={sm.labels} max={1} pct />
            </>
          )}
        </>
      )
    }
    case 'evaluation':
      return !v.saved_metrics ? <Empty /> : (
        <>
          {v.this_sample?.correct !== null && v.this_sample?.correct !== undefined &&
            <p>This sample: <b>{v.this_sample.correct ? '✓ correct' : '✗ incorrect'}</b> (label {v.this_sample.true_label_name})</p>}
          <h3>Saved test metrics, {variant} on {dataset}</h3>
          <table className="data"><tbody>
            {Object.entries(v.saved_metrics).map(([k, m]) => (
              <tr key={k}><td>{k}</td><td className={m.value === null ? 'na' : ''} title={m.source || ''}>{m.value === null ? 'N/A' : fmt(m.value, 4)}</td></tr>
            ))}
          </tbody></table>
          <div className={v.same_run ? 'info' : 'caveat'}>{v.note}</div>
        </>
      )
    default:
      return null
  }
}

function ImageNode({ run, st, source }) {
  const raw = run.stages.raw_input?.viz
  const ad = run.stages.adapter
  const val = run.stages.validation
  const pre = run.stages.preprocess?.viz
  if (!raw) {
    if (st.status === 'failed') return null
    const pick = source?.type === 'upload' ? source.image : source?.thumb
    return pick ? (
      <>
        <img src={pick} alt="selected input image" className={'input-img' + (source?.type === 'upload' ? ' hires' : '')} />
        <p className="small muted">Selected input. Run the pipeline to send it through the model.</p>
      </>
    ) : <Empty />
  }
  const shown = run.display?.src || (ad?.status === 'done' ? ad.viz.thumb : raw.thumb)
  return (
    <>
      <img src={shown} alt="input image" className={'input-img' + (run.display?.hires ? ' hires' : '')} />
      {ad?.status === 'done' && (
        <div className="adapt">
          <img src={ad.viz.thumb} alt="what the model receives, 28 by 28" />
          <span className="small">What the model actually receives: the same picture shrunk to 28 × 28 pixels.</span>
        </div>
      )}
      <dl className="kv"><dt>Source</dt><dd>{raw.description}</dd>
        {raw.true_label_name && <><dt>Correct answer</dt><dd>{raw.true_label_name}</dd></>}</dl>
      {ad?.status === 'done' && <p className="xs muted">Resizing steps: {ad.viz.steps.slice(1).join('; ')}.</p>}
      {val?.viz?.checks && (
        <p className="small">{val.viz.checks.every((c) => c.ok) ? '✓ Checked: right size, colours and value range.' : '✗ The image did not pass the checks.'}</p>
      )}
      {pre?.channels && (
        <>
          <h3>How the computer sees it</h3>
          <p className="small" style={{ marginTop: 0 }}>
            To a computer the picture is just numbers: one grid per colour, each pixel from 0 (dark) to 1 (bright).
            These grids are what goes into the model.
          </p>
          <div className="maps">
            {pre.channels.map((ch, i) => (
              <figure key={i}>
                <Heatmap data={ch} kind="grey" vmin={0} vmax={1} cell={5} labels={false} />
                <figcaption>{pre.channels.length === 3 ? ['red', 'green', 'blue'][i] : 'brightness'}</figcaption>
              </figure>
            ))}
          </div>
        </>
      )}
      {st.output && <p className="xs muted">Sent to the model as a tensor of shape <span className="mono">[{st.output.shape.join(', ')}]</span> on {st.output.device}.</p>}
    </>
  )
}

const Empty = ({ done, text }) => <div className="empty">{done ? text : 'Run the pipeline to fill in this stage.'}</div>

function TokenMaps({ v, noDelta }) {
  const [, hi] = extent(v.token_norm)
  return (
    <>
      <h3>Token map ({v.H}×{v.W})</h3>
      <div className="maps">
        <figure><Heatmap data={v.token_norm} kind="seq" vmin={0} vmax={hi} cell={v.H > 5 ? 20 : 30} labels={false} />
          <figcaption>‖token‖ after this layer</figcaption></figure>
        {!noDelta && v.delta_norm && (
          <figure><Heatmap data={v.delta_norm} kind="seq" vmin={0} vmax={extent(v.delta_norm)[1]} cell={v.H > 5 ? 20 : 30} labels={false} />
            <figcaption>‖output − input‖ (what the block added)</figcaption></figure>
        )}
      </div>
    </>
  )
}

function FeatureMaps({ maps }) {
  const [lo, hi] = extent(maps)
  return (
    <>
      <div className="maps">{maps.map((m, i) => (
        <figure key={i}><Heatmap data={m} kind="div" vmin={lo} vmax={hi} cell={7} labels={false} /><figcaption>ch {i + 1}</figcaption></figure>
      ))}</div>
      <ScaleBar kind="div" vmin={lo} vmax={hi} />
    </>
  )
}

function LabeledBars({ values, labels, signed, max, pct }) {
  const m = max ?? Math.max(...values.map(Math.abs), 1e-9)
  const top = values.indexOf(Math.max(...values))
  return values.map((v, i) => (
    <div key={i} className={'prob-row' + (i === top ? ' top' : '')}>
      <div>
        <div className="name" title={labels?.[i]}>{labels?.[i] ?? `class ${i}`}</div>
        <div className="bar" style={signed ? { position: 'relative' } : undefined}>
          <i style={signed
            ? { width: `${(Math.abs(v) / m) * 50}%`, marginLeft: v >= 0 ? '50%' : `${50 - (Math.abs(v) / m) * 50}%`, background: v < 0 ? '#3A3A3A' : undefined }
            : { width: `${(v / m) * 100}%` }} />
        </div>
      </div>
      <span className="mono" style={{ textAlign: 'right' }}>{pct ? fmt(v * 100, 1) + '%' : fmt(v, 3)}</span>
    </div>
  ))
}

function ModelSummary({ meta, config, st, arch, paramNote }) {
  if (!meta) return null
  return (
    <>
      <Figure name="methodology" caption="From image to answer in six steps. Step 5 is where the quantum circuits work." />
      {paramNote && <div className="info" style={{ color: '#8E1B1B', borderLeftColor: '#C62828' }}>{paramNote}</div>}
      <dl className="kv">
        <dt>Weights</dt><dd>{meta.weights === 'random' ? 'Random initialisation' : 'Trained checkpoint'}</dd>
        <dt>Parameters</dt><dd>{meta.total_params?.toLocaleString()}</dd>
        <dt>Device</dt><dd className="mono">{meta.device}</dd>
        <dt>Input</dt><dd>{meta.in_chans} × {meta.image_size} × {meta.image_size}</dd>
        <dt>Classes</dt><dd>{meta.num_classes}</dd>
        {st.duration !== undefined && <><dt>Forward pass</dt><dd>{fmt(st.duration, 2)} ms (incl. any pauses)</dd></>}
      </dl>
      <div className={meta.weights === 'random' ? 'caveat' : 'info'}>{meta.weights_note}</div>
      <p className="xs muted">Every layer, shape and setting is listed on the Architecture tab.</p>
    </>
  )
}

function Training({ config, results, dataset, variant, meta }) {
  const tc = config?.training_config
  const h = results?.extras?.[variant]?.[dataset]?.history
  const ck = meta?.checkpoint_meta
  return (
    <>
      <div className="info">Training is not executed by this app. It ran in the notebook and saved the checkpoint the model node loads.</div>
      <dl className="kv">
        <dt>Weights in use</dt><dd>{meta?.weights === 'random' ? 'Random (checkpoint not loaded)' : 'Checkpoint'}</dd>
        <dt>Checkpoint path</dt><dd className="mono xs" style={{ wordBreak: 'break-all' }}>{meta?.checkpoint_path}</dd>
        <dt>File present</dt><dd>{meta?.checkpoint_exists ? 'Yes' : 'No'}</dd>
        {ck && <><dt>Best epoch</dt><dd>{ck.best_epoch}</dd><dt>Best val loss</dt><dd>{fmt(ck.best_val_loss, 5)}</dd></>}
      </dl>
      {tc && (
        <>
          <h3>Training setup</h3>
          <dl className="kv small">
            <dt>Loss</dt><dd>{tc.loss}</dd><dt>Optimiser</dt><dd>{tc.optimizer}</dd><dt>Schedule</dt><dd>{tc.scheduler}</dd>
            <dt>Batch size</dt><dd>{tc.batch_size}</dd><dt>Early stopping</dt><dd>patience {tc.early_stopping_patience}</dd>
            <dt>Gradient clip</dt><dd>{tc.grad_clip}</dd><dt>Augmentation</dt><dd>{tc.augmentation}</dd>
          </dl>
          <p className="xs muted">{tc.source}</p>
        </>
      )}
      <h3>Training curve</h3>
      {!h ? <p className="small muted">No saved history for {variant} on {dataset}. Add {dataset.toLowerCase()}_{variant.toLowerCase()}_history.csv to the model folder to show it.</p> : (
        <>
          <div style={{ height: 210 }}>
            <ResponsiveContainer>
              <LineChart data={h.rows} margin={{ top: 6, right: 10, left: -18, bottom: 0 }}>
                <CartesianGrid stroke="#EEEEEE" />
                <XAxis dataKey="epoch" fontSize={11} />
                <YAxis fontSize={11} domain={[0, 'auto']} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line dataKey="train_acc" name="train acc" stroke="#9A9A9A" dot={false} strokeWidth={2} />
                <Line dataKey="val_acc" name="val acc" stroke="#C62828" dot={false} strokeWidth={2} />
                <Line dataKey="val_loss" name="val loss" stroke="#3A3A3A" strokeDasharray="4 3" dot={false} strokeWidth={1.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="xs muted">Source: {h.source}</p>
        </>
      )}
    </>
  )
}
