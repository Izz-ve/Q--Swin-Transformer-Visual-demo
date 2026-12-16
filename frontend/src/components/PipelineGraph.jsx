import { useEffect, useMemo } from 'react'
import { ReactFlow, Background, Controls, MarkerType, useReactFlow, ReactFlowProvider, useNodesState, useNodesInitialized } from '@xyflow/react'
import { PipelineNode, GroupNode, FlowEdge } from './PipelineNode'
import { PIPELINE, MODEL_STAGES, EDGE_STAGES, combinedStage } from '../stages'

const nodeTypes = { stage: PipelineNode, modelgroup: GroupNode }
const edgeTypes = { flow: FlowEdge }
const DX = 226, ROWGAP = 196, NODE_H = 156
const marker = (c) => ({ type: MarkerType.ArrowClosed, width: 16, height: 16, color: c })
const DEFS = Object.fromEntries([...PIPELINE, ...MODEL_STAGES].map((p) => [p.id, p]))

function edgeState(target, stages, via) {
  const v = via && stages[via]
  if (v && (v.incoming || v.status === 'running' || v.status === 'waiting')) return 'active'
  const cs = combinedStage(target, stages), s = cs.status
  if (stages[target]?.incoming || s === 'running' || s === 'waiting') return 'active'
  if (s === 'done' || s === 'failed') return 'done'
  return 'idle'
}

function Graph({ run, arch, meta, selected, onSelect, expanded, setExpanded, paramNote, offMode, inputImage }) {
  const stages = run.stages
  const { fitView } = useReactFlow()

  const { nodes, edges } = useMemo(() => {
    const nodes = [], edges = []
    const mk = (id, x, y, extra = {}) => nodes.push({
      id, type: 'stage', position: { x, y },
      data: { def: DEFS[id], st: combinedStage(id, stages), selected: selected === id, image: inputImage, vis, ...extra },
      ...(extra.parentId ? { parentId: extra.parentId, extent: 'parent' } : {}),
    })
    const link = (a, b, sh = 'r', th = 'l', extra = {}) => {
      const state = edgeState(b, stages, EDGE_STAGES[`${a}->${b}`])
      const c = state === 'active' ? '#C62828' : state === 'done' ? '#3A3A3A' : '#A8A8A8'
      edges.push({ id: `${a}->${b}`, source: a, target: b, sourceHandle: sh, targetHandle: th, type: 'flow', zIndex: 2,
        data: { state, label: extra.label }, markerEnd: marker(c) })
    }
    const variant = meta?.variant || 'QSwin'
    const topology = arch?.layers?.find((l) => l.hparams?.topology)?.hparams?.topology
      || (/grid/i.test(variant) ? 'grid' : 'ring')
    const vis = { topology, off: !!offMode, labels: stages.softmax?.viz?.labels }
    if (!expanded) {
      const prog = MODEL_STAGES.map((m) => {
        const s = combinedStage(m.id, stages).status
        return s === 'done' ? 'done' : s === 'running' || s === 'waiting' ? 'running' : ''
      })
      mk('raw_input', 0, 0)
      mk('model', DX, 0, { label: variant, onToggle: () => setExpanded(true), collapsedProgress: prog })
      ;['softmax', 'prediction', 'evaluation'].forEach((id, i) => mk(id, (i + 2) * DX, 0))
      link('raw_input', 'model'); link('model', 'softmax'); link('softmax', 'prediction'); link('prediction', 'evaluation')
    } else {
      // vertical: image on top, the model (2 rows of 3) in the middle, results below
      const pad = 18, top = 66, gx = 0, gy = 175
      const gw = 3 * DX - (DX - 196) + 2 * pad, gh = top + ROWGAP + NODE_H + pad
      nodes.push({ id: 'model', type: 'modelgroup', position: { x: gx, y: gy }, style: { width: gw, height: gh },
        data: { title: variant, note: paramNote, st: stages.model, onToggle: () => setExpanded(false),
          selected: selected === 'model', titleLeft: pad + DX - 4 } })
      const rowA = ['patch_embed', 's1b1', 's1b2'], rowB = ['s2b1', 's2b2', 'head']
      const tag = (id) => (offMode && /^s\db\d$/.test(id) ? 'CNOTs off' : null)
      rowA.forEach((id, i) => mk(id, pad + i * DX, top, { parentId: 'model', tag: tag(id) }))
      rowB.forEach((id, i) => mk(id, pad + i * DX, top + ROWGAP, { parentId: 'model', tag: tag(id) }))
      mk('raw_input', gx + pad, 0)
      link('raw_input', 'patch_embed', 'b', 't')
      rowA.slice(1).forEach((id, i) => link(rowA[i], id))
      link('s1b2', 's2b1', 'b', 't')     // patch merging happens on this arrow (it lights up while it runs)
      rowB.slice(1).forEach((id, i) => link(rowB[i], id))
      const y3 = gy + gh + 50
      ;['softmax', 'prediction', 'evaluation'].forEach((id, i) => mk(id, gx + pad + i * DX, y3))
      link('head', 'softmax', 'b', 't')
      link('softmax', 'prediction'); link('prediction', 'evaluation')
    }
    return { nodes, edges }
  }, [stages, selected, arch, expanded, meta, setExpanded, paramNote, offMode, inputImage])

  // keep React Flow's measured sizes between renders (otherwise nodes are hidden until re-measured)
  const [rfNodes, setRfNodes, onNodesChange] = useNodesState([])
  useEffect(() => {
    setRfNodes((prev) => {
      const old = Object.fromEntries(prev.map((n) => [n.id, n]))
      return nodes.map((n) => (old[n.id]?.measured && old[n.id].type === n.type ? { ...n, measured: old[n.id].measured } : n))
    })
  }, [nodes, setRfNodes])

  // fit once every node has been measured, and again when the layout changes
  const initialized = useNodesInitialized()
  useEffect(() => {
    if (!initialized) return
    const fit = () => fitView({ padding: 0.05, duration: 250 })
    const t1 = setTimeout(fit, 30), t2 = setTimeout(fit, 450)
    document.fonts?.ready?.then(() => setTimeout(fit, 60))      // text reflows once web fonts arrive
    return () => { clearTimeout(t1); clearTimeout(t2) }
  }, [initialized, expanded, fitView])
  useEffect(() => {
    const onResize = () => fitView({ padding: 0.05 })
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [fitView])

  return (
    <ReactFlow nodes={rfNodes} onNodesChange={onNodesChange} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
      onNodeClick={(_, n) => onSelect(n.id)}
      nodesDraggable={false} nodesConnectable={false} elementsSelectable={false}
      fitView fitViewOptions={{ padding: 0.05 }} minZoom={0.3} maxZoom={1.6} proOptions={{ hideAttribution: true }}>
      <Background gap={24} size={1.2} color="rgba(34,34,34,0.09)" bgColor="transparent" />
      <Controls showInteractive={false} position="bottom-right" />
    </ReactFlow>
  )
}

export default function PipelineGraph(props) {
  return <ReactFlowProvider><Graph {...props} /></ReactFlowProvider>
}
