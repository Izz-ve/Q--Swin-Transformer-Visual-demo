import { fmt } from './common'
import EntangleCompare from './EntangleCompare'

export default function PredictionPanel({ run, weights, compare }) {
  const sm = run.stages.softmax?.viz
  const p = run.prediction
  return (
    <div className="rail-section">
      <h2>Prediction</h2>
      {!p ? <p className="muted small" style={{ margin: 0 }}>Run the pipeline to see the predicted class and every class probability.</p> : (
        <>
          <div className="pred-big">{p.pred_name}</div>
          <div className="small muted" style={{ marginTop: 2 }}>
            {(p.confidence * 100).toFixed(1)}% probability
            {p.true_label !== null && p.true_label !== undefined && (
              <> · label <b style={{ color: '#222' }}>{p.true_label_name}</b> · {p.correct ? '✓ correct' : '✗ incorrect'}</>
            )}
          </div>
          {run.entangle === false && <div className="caveat">Experiment: entanglement was switched off for this run.</div>}
          {weights === 'random' && (
            <div className="caveat">Random weights: this prediction says nothing about the trained model.</div>
          )}
          <EntangleCompare compare={compare} current={run.entangle} compact />
          <div style={{ marginTop: 8 }}>
            {sm?.probs?.map((v, i) => (
              <div key={i} className={'prob-row' + (i === p.pred ? ' top' : '')}>
                <div>
                  <div className="name" title={sm.labels[i]}>{sm.labels[i]}{i === p.true_label ? ' (label)' : ''}</div>
                  <div className="bar"><i style={{ width: `${v * 100}%` }} /></div>
                </div>
                <span className="mono" style={{ textAlign: 'right' }}>{fmt(v * 100, 1)}%</span>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}
