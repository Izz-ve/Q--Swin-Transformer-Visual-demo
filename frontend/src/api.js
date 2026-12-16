const BASE = import.meta.env.VITE_API_BASE || ''

async function getJSON(path) {
  const r = await fetch(BASE + path)
  const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(j.error || `${r.status} ${r.statusText}`)
  return j
}

export const api = {
  config: () => getJSON('/api/config'),
  architecture: (d, v) => getJSON(`/api/architecture?dataset=${d}&variant=${v}`),
  samples: (d, offset = 0, n = 24, cls = '') => getJSON(`/api/samples?dataset=${d}&offset=${offset}&n=${n}&cls=${cls}`),
  results: () => getJSON('/api/results'),
  attention: (run, block) => getJSON(`/api/runs/${run}/attention?block=${block}`),
  circuit: (run, block, w, h) => getJSON(`/api/runs/${run}/circuit?block=${block}&window=${w}&head=${h}`),
  step: (run) => fetch(`${BASE}/api/runs/${run}/step`, { method: 'POST' }),
  cancel: (run) => fetch(`${BASE}/api/runs/${run}/cancel`, { method: 'POST' }),
  figure: (f) => `${BASE}/api/figures/${f}`,

  /** POST /api/run and call onEvent for each NDJSON line as it arrives. */
  async run(body, onEvent, signal) {
    const r = await fetch(BASE + '/api/run', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
    })
    if (!r.ok) {
      const j = await r.json().catch(() => ({}))
      throw new Error(j.error || `${r.status} ${r.statusText}`)
    }
    const reader = r.body.getReader()
    const dec = new TextDecoder()
    let buf = ''
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buf += dec.decode(value, { stream: true })
      let i
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim()
        buf = buf.slice(i + 1)
        if (line) onEvent(JSON.parse(line))
      }
    }
  },
}
