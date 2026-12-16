// Runs the inflow particle animation off the main thread on an OffscreenCanvas.
import { createRenderer, loop } from './inflowRender'

let r = null, stop = null
self.onmessage = ({ data: m }) => {
  if (m.type === 'init') {
    r = createRenderer(m.canvas.getContext('2d'))
    r.setReduce(m.reduce)
    r.resize(m.w, m.h, m.dpr)
    // requestAnimationFrame in workers is missing in some browsers; a 60 Hz timer is the fallback
    const raf = self.requestAnimationFrame ? self.requestAnimationFrame.bind(self) : (cb) => setTimeout(() => cb(performance.now()), 1000 / 60)
    const caf = self.cancelAnimationFrame ? self.cancelAnimationFrame.bind(self) : clearTimeout
    stop = loop(raf, caf, r.draw)
  } else if (!r) {
    return
  } else if (m.type === 'resize') r.resize(m.w, m.h, m.dpr)
  else if (m.type === 'frame') r.setFrame(m.frame)
  else if (m.type === 'active') r.setActive(m.active)
  else if (m.type === 'stop') stop?.()
}
