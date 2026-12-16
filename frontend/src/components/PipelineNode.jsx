import { Handle, Position, BaseEdge, getSmoothStepPath } from '@xyflow/react'
import { memo } from 'react'
import { Status } from './common'
import { ImageVis, PatchesVis, QuantumVis, DecisionVis, ProbVis, PredictionVis, EvalVis, ModelVis, BLOCK_GEOM } from './NodeVisual'

function Handles() {
  return (
    <>
      {/* side handles at a fixed height so arrows between boxes of different heights stay straight */}
      <Handle type="target" position={Position.Left} id="l" style={{ top: 34 }} />
      <Handle type="target" position={Position.Top} id="t" />
      <Handle type="target" position={Position.Right} id="rt" style={{ top: 34 }} />
      <Handle type="source" position={Position.Right} id="r" style={{ top: 34 }} />
      <Handle type="source" position={Position.Bottom} id="b" />
      <Handle type="source" position={Position.Left} id="ls" style={{ top: 34 }} />
    </>
  )
}

function Visual({ id, data, st }) {
  const v = data.vis || {}
  if (id === 'raw_input') return <ImageVis image={data.image} />
  if (id === 'patch_embed') return <PatchesVis image={data.image} st={st} />
  if (BLOCK_GEOM[id]) return <QuantumVis id={id} image={data.image} st={st} topology={v.topology} off={v.off} />
  if (id === 'head') return <DecisionVis st={st} labels={v.labels} />
  if (id === 'softmax') return <ProbVis st={st} />
  if (id === 'prediction') return <PredictionVis image={data.image} st={st} />
  if (id === 'evaluation') return <EvalVis st={st} />
  if (id === 'model') return <ModelVis topology={v.topology} status={st.status} off={v.off} />
  return null
}

export const PipelineNode = memo(function PipelineNode({ data }) {
  const { def, st = {}, selected, onToggle, collapsedProgress } = data
  const status = def.offline ? 'offline' : st.status || 'idle'
  const cls = ['pnode', 'pic', 's-' + status, selected && 'selected', def.offline && 'offline',
    def.appOnly && 'app-only', def.quantum && 'quantum'].filter(Boolean).join(' ')
  return (
    <div className={cls} title={def.desc}>
      <Handles />
      <div className="row">
        <div className="name">{data.label || def.name}</div>
        {data.tag && <span className="tag">{data.tag}</span>}
        <Status status={status} />
      </div>
      <Visual id={def.id} data={data} st={st} />
      {collapsedProgress && (
        <>
          <div className="subbar" aria-label="model layers">
            {collapsedProgress.map((p, i) => <i key={i} className={p} />)}
          </div>
          <div className="foot">
            <span />
            <button className="icon-btn" onClick={(e) => { e.stopPropagation(); onToggle() }}>Show layers</button>
          </div>
        </>
      )}
    </div>
  )
})

export const GroupNode = memo(function GroupNode({ data }) {
  const { st = {}, title, note, onToggle, selected, titleLeft = 14 } = data
  return (
    <div className="group-frame" style={selected ? { borderColor: '#C62828', borderWidth: 2 } : undefined}>
      <Handles />
      <div className="group-title" style={{ left: titleLeft, flexWrap: 'wrap', rowGap: 2 }}>
        <b>{title}</b>
        <Status status={st.status || 'idle'} />
        <span style={{ flex: 1 }} />
        <button className="icon-btn" onClick={(e) => { e.stopPropagation(); onToggle() }}>Hide layers</button>
        {note && <span className="xs" style={{ flexBasis: '100%', color: '#8E1B1B' }}>{note}</span>}
      </div>
    </div>
  )
})

/** Edge with a travelling red pulse while data is moving along it. */
export function FlowEdge({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data, markerEnd }) {
  const [path, lx, ly] = getSmoothStepPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, borderRadius: 10 })
  const state = data?.state || 'idle'
  // Always-moving dashes show the direction data flows. Grey while idle, dark once data has
  // passed, and red, thicker and faster while data is moving along this arrow right now.
  const look = {
    idle:   { track: '#EBEBEB', stroke: '#A8A8A8', width: 1.6, speed: '1.6s', trackW: 3 },
    done:   { track: '#E0E0E0', stroke: '#3A3A3A', width: 1.8, speed: '1.2s', trackW: 3 },
    active: { track: '#F6CFCF', stroke: '#C62828', width: 2.8, speed: '0.45s', trackW: 6 },
  }[state] || { track: '#EBEBEB', stroke: '#BDBDBD', width: 1.5, speed: '2s', trackW: 3 }
  return (
    <>
      <path d={path} fill="none" stroke={look.track} strokeWidth={look.trackW} strokeLinecap="round"
        style={{ transition: 'stroke .15s, stroke-width .15s' }} />
      <BaseEdge id={id} path={path} markerEnd={markerEnd}
        style={{ stroke: look.stroke, strokeWidth: look.width, strokeDasharray: '7 4',
          animation: `flowdash ${look.speed} linear infinite`, transition: 'stroke .15s' }} />
      {state === 'active' && (
        <circle r="4.5" fill="#C62828" stroke="#fff" strokeWidth="1.5">
          <animateMotion dur="0.9s" repeatCount="indefinite" path={path} />
        </circle>
      )}
      {data?.label && (
        <g transform={`translate(${lx}, ${ly})`}>
          <title>Patch merging: every 2×2 group of patches is combined into one</title>
          <rect x={-34} y={-10} width={68} height={20} rx={10} fill="#fff"
            stroke={state === 'active' ? '#C62828' : '#D2D2D2'} />
          <text textAnchor="middle" y={4} fontSize="11" fill={state === 'active' ? '#8E1B1B' : '#666'}>{data.label}</text>
        </g>
      )}
    </>
  )
}
