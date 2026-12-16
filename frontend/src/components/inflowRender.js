// Renderer for the inflow particles (red dots streaming into the QSwin frame). Pure canvas code with
// no DOM access, so it runs either in a Web Worker on an OffscreenCanvas (smooth even while the
// page is busy handling a run) or, where that isn't supported, on the main thread.
//
// Smoothness: positions are integrated every frame from real elapsed time; the target frame (where the
// model sits on screen) is approached exponentially instead of jumping; and the run/idle change eases
// the speed and the number of visible particles instead of switching them.

const RAYS = 30, MAX = 90, IDLE_SHARE = 0.5

export function createRenderer(ctx) {
  let W = 0, H = 0, dpr = 1
  let target = null, frame = null              // target: latest measured frame; frame: smoothed
  let active = false, boost = 1, density = IDLE_SHARE
  let reduce = false
  const rays = Array.from({ length: RAYS }, (_, i) => (i / RAYS) * Math.PI * 2 + (Math.random() - 0.5) * 0.12)
  const spawn = (t0 = 0) => ({ ray: (Math.random() * RAYS) | 0, t: t0, speed: 0.10 + Math.random() * 0.12, size: 1.3 + Math.random() * 1.1, a: 0 })
  const parts = Array.from({ length: MAX }, () => spawn(Math.random()))
  parts.forEach((p) => { p.a = 1 })
  const pulses = []

  const toEdge = (cx, cy, dx, dy, x0, y0, x1, y1) => {
    const tx = dx > 0 ? (x1 - cx) / dx : dx < 0 ? (x0 - cx) / dx : Infinity
    const ty = dy > 0 ? (y1 - cy) / dy : dy < 0 ? (y0 - cy) / dy : Infinity
    return Math.min(tx, ty)
  }
  const ease = (cur, to, dt, tau) => cur + (to - cur) * (1 - Math.exp(-dt / tau))

  function draw(dt) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, W, H)
    if (!target) return
    if (!frame) frame = { ...target }
    for (const k of ['x', 'y', 'w', 'h']) {
      // glide toward the measured frame; snap when it's far (a tab switch or a big relayout)
      frame[k] = Math.abs(target[k] - frame[k]) > 400 ? target[k] : ease(frame[k], target[k], dt, 0.09)
    }
    boost = ease(boost, active ? 2.6 : 1, dt, 0.5)
    density = ease(density, active ? 1 : IDLE_SHARE, dt, 0.6)

    const f = frame, cx = f.x + f.w / 2, cy = f.y + f.h / 2, pad = 6
    const seg = rays.map((a) => {
      const dx = Math.cos(a), dy = Math.sin(a)
      const inner = toEdge(cx, cy, dx, dy, f.x - pad, f.y - pad, f.x + f.w + pad, f.y + f.h + pad)
      const outer = toEdge(cx, cy, dx, dy, 0, 0, W, H)
      return { dx, dy, inner, outer, ok: outer > inner + 20 }
    })

    const busy = (boost - 1) / 1.6                     // 0 idle … 1 running, eased
    ctx.lineWidth = 1
    ctx.strokeStyle = `rgba(142,27,27,${0.11 + 0.07 * busy})`
    ctx.beginPath()
    for (const s of seg) {
      if (!s.ok) continue
      ctx.moveTo(cx + s.dx * s.outer, cy + s.dy * s.outer)
      ctx.lineTo(cx + s.dx * s.inner, cy + s.dy * s.inner)
    }
    ctx.stroke()
    if (reduce) return

    const tail = 10 + 8 * boost
    for (let i = 0; i < MAX; i++) {
      const p = parts[i]
      const s = seg[p.ray]
      // the second half of the particles only shows while running; they fade in and out
      const want = i < MAX * IDLE_SHARE ? 1 : Math.max(0, Math.min(1, (density - IDLE_SHARE) / (1 - IDLE_SHARE)))
      p.a = ease(p.a, want, dt, 0.35)
      p.t += p.speed * boost * dt
      if (!s.ok) { if (p.t >= 1) parts[i] = Object.assign(spawn(), { a: p.a }); continue }
      if (p.t >= 1) {
        if (p.a > 0.05) pulses.push({ x: cx + s.dx * s.inner, y: cy + s.dy * s.inner, life: p.a })
        parts[i] = Object.assign(spawn(), { a: p.a })
        continue
      }
      const alpha = p.a * Math.min(1, p.t * 5) * Math.min(1, (1 - p.t) * 12)   // fade in at the edge, out at the frame
      if (alpha < 0.01) continue
      const d = s.outer + (s.inner - s.outer) * p.t
      const x = cx + s.dx * d, y = cy + s.dy * d
      ctx.strokeStyle = `rgba(198,40,40,${0.35 * alpha})`
      ctx.lineWidth = p.size
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + s.dx * tail, y + s.dy * tail); ctx.stroke()
      ctx.fillStyle = `rgba(198,40,40,${0.16 * alpha})`
      ctx.beginPath(); ctx.arc(x, y, p.size * 2.6, 0, 6.2832); ctx.fill()
      ctx.fillStyle = `rgba(142,27,27,${0.95 * alpha})`
      ctx.beginPath(); ctx.arc(x, y, p.size, 0, 6.2832); ctx.fill()
    }

    for (let i = pulses.length - 1; i >= 0; i--) {
      const q = pulses[i]
      q.life -= dt * 2.2
      if (q.life <= 0) { pulses.splice(i, 1); continue }
      ctx.strokeStyle = `rgba(198,40,40,${0.5 * q.life})`
      ctx.lineWidth = 1.2
      ctx.beginPath(); ctx.arc(q.x, q.y, 2 + (1 - q.life) * 9, 0, 6.2832); ctx.stroke()
    }
  }

  return {
    resize(w, h, ratio) {
      W = w; H = h; dpr = ratio
      ctx.canvas.width = Math.round(w * ratio); ctx.canvas.height = Math.round(h * ratio)
    },
    setFrame(r) { target = r; if (!r) frame = null },
    setActive(a) { active = a },
    setReduce(r) { reduce = r },
    draw,
  }
}

/** rAF loop with real elapsed time (clamped so a stalled tab doesn't fling particles). */
export function loop(raf, caf, step) {
  let last = 0, id = 0
  const tick = (now) => {
    id = raf(tick)
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60
    last = now
    step(dt)
  }
  id = raf(tick)
  return () => caf(id)
}
