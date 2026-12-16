import { useCallback, useReducer, useRef } from 'react'
import { api } from './api'

// One id per browser tab: a new run cancels only this tab's previous run.
const CLIENT = (() => {
  try {
    let id = sessionStorage.getItem('qswin-client')
    if (!id) { id = Math.random().toString(36).slice(2) + Date.now().toString(36); sessionStorage.setItem('qswin-client', id) }
    return id
  } catch { return Math.random().toString(36).slice(2) }
})()

const initial = {
  runId: null, status: 'idle', stages: {}, active: null, waitingFor: null,
  prediction: null, error: null, log: [], mode: null, weights: null,
}

function reducer(s, a) {
  switch (a.type) {
    case 'reset':
      return { ...initial }
    case 'begin':
      return { ...initial, status: 'running', mode: a.mode, entangle: a.entangle !== false, key: a.key, display: a.display }
    case 'error':
      return { ...s, status: 'failed', error: a.error, active: null, waitingFor: null }
    case 'event': {
      const e = a.e
      const log = s.log.length > 400 ? [...s.log.slice(-300), e] : [...s.log, e]
      const st = { ...s, log }
      if (e.stage === 'run') {
        if (e.event === 'run_started') return { ...st, runId: e.run_id }
        if (e.event === 'run_completed') return { ...st, status: 'done', active: null, waitingFor: null, prediction: e.viz?.prediction }
        if (e.event === 'run_failed') return { ...st, status: 'failed', active: null, waitingFor: null, error: e.error }
        if (e.event === 'run_cancelled') return { ...st, status: 'cancelled', active: null, waitingFor: null }
        return st
      }
      const prev = s.stages[e.stage] || {}
      const next = { ...prev }
      if (e.event === 'incoming') {
        next.incoming = true                      // paced pause: data travelling to this stage
      } else if (e.event === 'started') {
        Object.assign(next, { status: 'running', incoming: false, input: e.input ?? prev.input, startedAt: e.t_ms })
        if (e.viz) next.viz = { ...(prev.viz || {}), ...e.viz }
        st.waitingFor = null
        if (!e.stage.includes('.')) st.active = e.stage
      } else if (e.event === 'completed') {
        Object.assign(next, {
          status: 'done', output: e.output, duration: e.duration_ms, endedAt: e.t_ms,
          input: e.input ?? prev.input, viz: { ...(prev.viz || {}), ...(e.viz || {}) },
        })
      } else if (e.event === 'failed') {
        Object.assign(next, { status: 'failed', error: e.error, viz: { ...(prev.viz || {}), ...(e.viz || {}) } })
      } else if (e.event === 'waiting') {
        next.status = 'waiting'
        next.incoming = true
        st.waitingFor = e.stage
        st.active = e.stage
      } else if (e.event === 'skipped') {
        Object.assign(next, { status: 'skipped', viz: e.viz })
      }
      st.stages = { ...s.stages, [e.stage]: next }
      if (e.stage === 'prediction' && e.event === 'completed') st.prediction = e.viz
      return st
    }
    default:
      return s
  }
}

export function useRun() {
  const [state, dispatch] = useReducer(reducer, initial)
  const abort = useRef(null)
  const runIdRef = useRef(null)

  const start = useCallback(async (body) => {
    abort.current?.abort()
    const ctrl = new AbortController()
    abort.current = ctrl
    dispatch({ type: 'begin', mode: body.mode, entangle: body.entangle, key: body.key, display: body.display })
    try {
      const { key, display, ...payload } = body      // display-only fields stay in the browser
      await api.run({ ...payload, client: CLIENT }, (e) => {
        if (e.event === 'run_started') runIdRef.current = e.run_id
        dispatch({ type: 'event', e })
      }, ctrl.signal)
    } catch (err) {
      if (err.name !== 'AbortError') dispatch({ type: 'error', error: { message: String(err.message || err) } })
    }
  }, [])

  const step = useCallback(() => runIdRef.current && api.step(runIdRef.current), [])
  const cancel = useCallback(() => {
    if (runIdRef.current) api.cancel(runIdRef.current)
  }, [])
  const reset = useCallback(() => {
    if (runIdRef.current) api.cancel(runIdRef.current)
    abort.current?.abort()
    dispatch({ type: 'reset' })
  }, [])

  return { state, start, step, cancel, reset }
}
