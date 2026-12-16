import { Fragment, useMemo, useState } from 'react'
import { ReactFlow, Background, Handle, Position, MarkerType, ReactFlowProvider } from '@xyflow/react'

function ANode({ data }) {
  return (
    <div className={'anode ' + (data.kind || '')} title={data.tip}>
      <Handle type="target" position={Position.Top} />
      <Handle type="target" position={Position.Left} id="l" />
      <b>{data.title}</b>
      {data.sub && <span className="mono">{data.sub}</span>}
      <Handle type="source" position={Position.Bottom} />
      <Handle type="source" position={Position.Right} id="r" />
    </div>
  )
}
const nodeTypes = { a: ANode }
const sh = (s) => (s ? `[${(Array.isArray(s[0]) ? s[0] : s).join(', ')}]` : '')

function blockGraph(l) {
  const hp = l.hparams, io = l.sub, C = hp.dim
  const attnIn = io.attn.io?.in, attnOut = io.attn.io?.out
  const steps = [
    ['in', 'Block input', sh(l.in), ''],
    ['n1', 'LayerNorm', `norm1 (${C})`, ''],
    ['pad', 'Reshape to grid, pad', `to a multiple of ${hp.window_size}`, 'op'],
    ...(hp.shift_size ? [['roll', 'Cyclic shift', `torch.roll by −${hp.shift_size}, build −100 mask`, 'op']] : []),
    ['part', 'Window partition', sh(attnIn), 'op'],
    ['ang', 'Encoding angles', `to_θ, to_φ: Linear(${C}→${hp.num_heads}), π·tanh`, 'q'],
    ['enc', 'Angle encoding', `RZ(φ)·RY(θ)|0⟩ on ${hp.n_qubits} qubits`, 'q'],
    ['ans', `Ansatz × ${hp.ansatz_layers}`, `RY(w) + ${hp.cnots_per_layer} CNOTs (${hp.topology})`, 'q'],
    ['meas', 'Measure correlator', 'C = ⟨ZZ⟩ − ⟨Z⟩⟨Z⟩  (9×9 per head)', 'q'],
    ['soft', 'Scores → weights', `C/τ + B${hp.shift_size ? ' + mask' : ''} → softmax`, 'q'],
    ['agg', 'A·V, output projection', `proj: Linear(${C}→${C}) → ${sh(attnOut)}`, ''],
    ['rev', 'Merge windows', `reverse${hp.shift_size ? ', unshift' : ''}, crop padding`, 'op'],
    ['res1', 'Residual add', `+ DropPath(${hp.drop_path.toFixed(3)})`, 'op'],
    ['n2', 'LayerNorm', `norm2 (${C})`, ''],
    ['mlp', 'MLP', `Linear(${C}→${hp.mlp_hidden}) · GELU · Linear(${hp.mlp_hidden}→${C})`, ''],
    ['res2', 'Residual add', sh(l.out), 'op'],
  ]
  const nodes = steps.map(([id, title, sub, kind], i) => ({ id, type: 'a', position: { x: 0, y: i * 62 }, data: { title, sub, kind } }))
  const idx = steps.findIndex((s) => s[0] === 'part')
  nodes.push({ id: 'v', type: 'a', position: { x: 290, y: (idx + 3) * 62 }, data: { title: 'Values V', sub: `v: Linear(${C}→${C})` } })
  const mk = (a, b, extra = {}) => ({ id: a + b, source: a, target: b, markerEnd: { type: MarkerType.ArrowClosed, color: extra.q ? '#C62828' : '#8A8A8A' },
    style: { stroke: extra.q ? '#C62828' : '#8A8A8A', strokeDasharray: extra.dash ? '4 3' : undefined }, ...extra.h })
  const edges = steps.slice(1).map((s, i) => mk(steps[i][0], s[0], { q: s[3] === 'q' }))
  edges.push(mk('part', 'v', { dash: true, h: { sourceHandle: 'r' } }))
  edges.push(mk('v', 'agg', { dash: true }))
  edges.push(mk('in', 'res1', { dash: true, h: { sourceHandle: 'r', targetHandle: 'l' } }))
  return { nodes, edges }
}

export default function ArchitectureView({ arch, meta }) {
  const [blk, setBlk] = useState('s1b1')
  const layer = arch?.layers?.find((l) => l.id === blk)
  const g = useMemo(() => (layer ? blockGraph(layer) : null), [layer])
  if (!arch) return <div className="page"><div className="page-inner"><p className="muted">Loading architecture…</p></div></div>
  return (
    <div className="page">
      <div className="page-inner" style={{ maxWidth: 1400 }}>
        <h2>{meta?.variant} architecture</h2>
        <p className="lede">
          Read from the PyTorch modules, with every shape taken from a traced forward pass. {meta?.total_params?.toLocaleString()} parameters.
          Pick a quantum block to see the path a token takes through it.
        </p>
        <div className="arch-grid">
          <div className="panel" style={{ overflowX: 'auto' }}>
            <table className="data">
              <thead><tr><th>Layer</th><th>Module</th><th>Input</th><th>Output</th><th>Params</th></tr></thead>
              <tbody>
                {arch.layers.map((l) => {
                  const isB = /^s\db\d$/.test(l.id)
                  return (
                    <tr key={l.id} className={isB ? 'q' : ''} style={isB ? { cursor: 'pointer', background: l.id === blk ? '#FCE8E8' : undefined } : undefined}
                      onClick={() => isB && setBlk(l.id)} tabIndex={isB ? 0 : undefined} onKeyDown={(e) => isB && e.key === 'Enter' && setBlk(l.id)}>
                      <td>{l.name}</td>
                      <td className="mono xs" style={{ whiteSpace: 'normal', maxWidth: 170 }}>{l.type}</td>
                      <td className="mono xs">{sh(l.in)}</td>
                      <td className="mono xs">{sh(l.id === 'patch_embed' ? l.tokens_out : l.out)}</td>
                      <td>{l.params.toLocaleString()}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
            {layer && (
              <>
                <h3>{layer.name}</h3>
                <dl className="kv">
                  {Object.entries(layer.hparams).map(([k, v]) => (
                    <Fragment key={k}><dt>{k.replaceAll('_', ' ')}</dt><dd className="mono xs">{Array.isArray(v) ? v.join(', ') : String(v)}</dd></Fragment>
                  ))}
                  <dt>entangling pairs</dt><dd className="mono xs">{layer.entangle_pairs.map(([a, b]) => `${a + 1}→${b + 1}`).join('  ')}</dd>
                </dl>
              </>
            )}
            <p className="xs muted">Patch embedding, merging and head parameters are classical. Red rows hold quantum window attention.</p>
          </div>
          <div className="flow-box">
            {g && (
              <ReactFlowProvider>
                <ReactFlow key={blk} nodes={g.nodes} edges={g.edges} nodeTypes={nodeTypes} fitView fitViewOptions={{ padding: 0.05 }}
                  nodesDraggable={false} nodesConnectable={false} elementsSelectable={false} proOptions={{ hideAttribution: true }}
                  panOnScroll zoomOnScroll={false}>
                  <Background gap={24} size={1} color="#EEEEEE" />
                </ReactFlow>
              </ReactFlowProvider>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
