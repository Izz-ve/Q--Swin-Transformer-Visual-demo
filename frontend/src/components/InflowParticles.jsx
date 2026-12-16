import { useEffect, useRef } from 'react'
import { createRenderer, loop } from './inflowRender'

/**
 * Decorative layer behind the pipeline graph: faint red guide lines converge on the QSwin frame
 * and small red dots stream along them into it (like data flowing into the model). Busier while a
 * run is in progress.
 *
 * The drawing runs in a Web Worker on an OffscreenCanvas where the browser supports it, so the dots
 * keep moving smoothly while the main thread is busy with a run; otherwise it runs here. This
 * component only measures where the model frame is on screen and passes that along.
 */
const workerOK = typeof OffscreenCanvas !== 'undefined' && typeof Worker !== 'undefined'
  && typeof HTMLCanvasElement !== 'undefined' && 'transferControlToOffscreen' in HTMLCanvasElement.prototype

export default function InflowParticles({ containerRef, active = false }) {
  const hostRef = useRef(null)
  const api = useRef(null)          // { resize, frame, active } — posts to the worker or calls the renderer

  useEffect(() => {
    const wrap = hostRef.current, host = containerRef.current
    if (!wrap || !host) return
    // a canvas can be handed to a worker only once, so every mount makes its own
    const canvas = document.createElement('canvas')
    wrap.appendChild(canvas)
    const reduce = !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    const size = () => {
      const r = host.getBoundingClientRect()
      canvas.style.width = r.width + 'px'; canvas.style.height = r.height + 'px'
      return { w: r.width, h: r.height, dpr: Math.min(window.devicePixelRatio || 1, 2) }
    }

    let worker = null, stopLocal = null
    let s = size()
    if (workerOK) {
      try {
        worker = new Worker(new URL('./inflowWorker.js', import.meta.url), { type: 'module' })
        const off = canvas.transferControlToOffscreen()
        worker.postMessage({ type: 'init', canvas: off, reduce, ...s }, [off])
        api.current = {
          resize: (v) => worker.postMessage({ type: 'resize', ...v }),
          frame: (f) => worker.postMessage({ type: 'frame', frame: f }),
          active: (a) => worker.postMessage({ type: 'active', active: a }),
        }
      } catch {
        worker?.terminate(); worker = null
      }
    }
    if (!worker) {
      const r = createRenderer(canvas.getContext('2d'))
      r.setReduce(reduce)
      r.resize(s.w, s.h, s.dpr)
      stopLocal = loop(requestAnimationFrame, cancelAnimationFrame, r.draw)
      api.current = { resize: (v) => r.resize(v.w, v.h, v.dpr), frame: r.setFrame, active: r.setActive }
    }
    api.current.active(active)

    const ro = new ResizeObserver(() => { s = size(); api.current.resize(s) })
    ro.observe(host)

    // measure the model frame every animation frame (one rect read) and send it only when it moved
    let raf = 0, prev = ''
    const measure = () => {
      raf = requestAnimationFrame(measure)
      const el = host.querySelector('.react-flow__node[data-id="model"]')
      let f = null
      if (el) {
        const r = el.getBoundingClientRect(), c = host.getBoundingClientRect()
        f = { x: r.left - c.left, y: r.top - c.top, w: r.width, h: r.height }
      }
      const key = f ? `${f.x.toFixed(1)},${f.y.toFixed(1)},${f.w.toFixed(1)},${f.h.toFixed(1)}` : ''
      if (key !== prev) { prev = key; api.current.frame(f) }
    }
    raf = requestAnimationFrame(measure)

    return () => {
      cancelAnimationFrame(raf); ro.disconnect()
      if (worker) { worker.postMessage({ type: 'stop' }); worker.terminate() }
      stopLocal?.()
      canvas.remove()
      api.current = null
    }
  }, [containerRef])

  useEffect(() => { api.current?.active(active) }, [active])

  return <div ref={hostRef} className="inflow" aria-hidden="true" />
}
