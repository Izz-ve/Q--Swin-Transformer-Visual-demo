// What the Pipeline page shows. Node ids match the backend's event `stage` field.
// The page is written for a general audience (e.g. school students); the
// Architecture page keeps the full technical names.

export const PIPELINE = [
  { id: 'raw_input', name: 'Image', cell: 'CELL 7 / 9',
    desc: 'A small 28×28 picture of cells or tissue.' },
  { id: 'model', name: 'QSwin', cell: 'CELL 12Q', quantum: true,
    desc: 'A Swin Transformer that uses quantum circuits to decide which parts of the image matter.' },
  { id: 'softmax', name: 'Probabilities', cell: 'CELL 15',
    desc: 'How likely each possible answer is.' },
  { id: 'prediction', name: 'Prediction', cell: 'CELL 15',
    desc: 'The answer with the highest probability.' },
  { id: 'evaluation', name: 'How good is it?', cell: 'CELL 16',
    desc: 'Was this answer right, and how often is the model right overall?' },
]

export const MODEL_STAGES = [
  { id: 'patch_embed', name: 'Split into patches', cell: 'CELL 12Q · _PatchEmbed',
    desc: 'Cuts the image into 49 small squares and turns each into a list of numbers.' },
  { id: 's1b1', name: 'Quantum block 1', cell: 'CELL 12Q · stage 1, block 1', block: true, quantum: true,
    desc: 'Each group of 9 patches becomes 9 qubits. The circuit decides which patches should look at each other.' },
  { id: 's1b2', name: 'Quantum block 2', cell: 'CELL 12Q · stage 1, block 2', block: true, quantum: true,
    desc: 'Same idea, with the groups shifted so neighbouring groups can share information.' },
  { id: 's2b1', name: 'Quantum block 3', cell: 'CELL 12Q · stage 2, block 1', block: true, quantum: true,
    desc: 'First merges every 2×2 group of patches into one, so each patch now covers a bigger area.' },
  { id: 's2b2', name: 'Quantum block 4', cell: 'CELL 12Q · stage 2, block 2', block: true, quantum: true,
    desc: 'Shifted groups again, on the zoomed-out view.' },
  { id: 'head', name: 'Decision', cell: 'CELL 12Q · norm, mean, head',
    desc: 'Combines what all patches learned and gives each possible answer a score.' },
]

// Steps that really run but are not drawn as their own node. Their status and
// timing are shown on the node they belong to, so nothing executes invisibly.
export const ABSORBED = {
  raw_input: ['adapter', 'validation', 'preprocess', 'dataset', 'dataloader'],
  head: ['norm', 'pool'],
}
// Patch merging runs between block 2 and block 3: drawn as that edge ("zoom out").
export const EDGE_STAGES = { 's1b2->s2b1': 's1merge', 'raw_input->model': 'patch_embed' }

const OWNER = {}
for (const [node, list] of Object.entries(ABSORBED)) for (const s of list) OWNER[s] = node
/** The node on screen that represents a backend stage (null for edge-only stages). */
export function displayNode(stageId) {
  if (!stageId) return null
  if (stageId === 's1merge') return null
  return OWNER[stageId] || stageId
}

// Stages the backend may pause before in Paced / Step mode (the visible ones).
export const PAUSE_AT = ['raw_input', 'patch_embed', 's1b1', 's1b2', 's2b1', 's2b2', 'head', 'softmax', 'prediction', 'evaluation']

export const SUBSTAGES = [
  { id: 'angles', short: 'θ,φ', name: 'Encoding angles', desc: 'to_θ / to_φ linear layers, mapped with π·tanh.' },
  { id: 'circuit', short: 'circuit', name: 'Circuit → softmax', desc: 'Simulate each window’s 9-qubit circuit, read the correlator, scale by τ, add bias and mask, softmax.' },
  { id: 'value', short: 'V', name: 'Values', desc: 'Linear value projection of the tokens.' },
  { id: 'aggregate', short: 'A·V', name: 'Aggregate + proj', desc: 'Attention-weighted sum of values, then output projection.' },
]

export const ALL_MODEL_IDS = MODEL_STAGES.map((s) => s.id)

export const STATUS_TEXT = {
  idle: 'Not run', waiting: 'Waiting', running: 'Running', done: 'Done',
  failed: 'Failed', skipped: 'Skipped', offline: 'Offline',
}

/** Combined status of a node and the steps it absorbs. */
export function combinedStage(id, stages) {
  const ids = [id, ...(ABSORBED[id] || [])]
  const parts = ids.map((x) => stages[x]).filter(Boolean).filter((s) => s.status !== 'skipped')
  if (!parts.length) return stages[id] || {}
  const base = { ...(stages[id] || {}) }
  const has = (st) => parts.some((p) => p.status === st)
  const failed = parts.find((p) => p.status === 'failed')
  base.status = failed ? 'failed' : has('running') ? 'running' : has('waiting') ? 'waiting'
    : parts.every((p) => p.status === 'done') ? 'done' : (base.status || 'idle')
  if (failed) base.error = failed.error
  const d = parts.reduce((a, p) => a + (p.duration || 0), 0)
  if (parts.some((p) => p.duration !== undefined)) base.duration = d
  // the node's output is what leaves its last step: the image leaves after its preparation steps,
  // the decision leaves from the classifier head itself (its absorbed steps run before it)
  const order = id === 'raw_input' ? [...ids].reverse() : [id]
  const last = order.map((x) => stages[x]).find((s) => s?.output)
  if (last) base.output = last.output
  return base
}
