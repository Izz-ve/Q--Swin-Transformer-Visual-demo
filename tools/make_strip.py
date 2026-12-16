"""Static layer of the header strip (frontend/public/qubit_strip.svg): layered glass cubes, beams and light
streaks, viewBox 900 x 72. The qubits, links and their animation are drawn by components/QubitStrip.jsx.
Run:  python tools/make_strip.py"""
import math, random, os

OUT = os.path.dirname(os.path.abspath(__file__))
W, H = 900, 72


def iso_cube(cx, cy, s):
    a, b = s * 0.866, s * 0.5
    V = {"T": (cx, cy - s), "TR": (cx + a, cy - b), "BR": (cx + a, cy + b), "B": (cx, cy + s),
         "BL": (cx - a, cy + b), "TL": (cx - a, cy - b), "C": (cx, cy)}
    edges = [("T", "TR"), ("TR", "BR"), ("BR", "B"), ("B", "BL"), ("BL", "TL"), ("TL", "T"),
             ("C", "TL"), ("C", "TR"), ("C", "B")]
    hidden = [("C", "T"), ("C", "BL"), ("C", "BR")]
    return V, [(*V[p], *V[q]) for p, q in edges], [(*V[p], *V[q]) for p, q in hidden]


def prism(x1, y1, x2, y2, pal, w=1.0, spread=1.2, op=1.0, core=None):
    dx, dy = x2 - x1, y2 - y1
    n = math.hypot(dx, dy) or 1
    px, py = -dy / n, dx / n
    out = []
    for col, k in zip(pal["fringe"], (-1.5, -0.5, 0.5, 1.5)):
        o = k * spread
        out.append(f'<line x1="{x1+px*o:.2f}" y1="{y1+py*o:.2f}" x2="{x2+px*o:.2f}" y2="{y2+py*o:.2f}" '
                   f'stroke="{col}" stroke-width="{w}" opacity="{pal["fop"]*op:.2f}"/>')
    out.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{core or pal["core"]}" '
               f'stroke-width="{w*0.8:.2f}" opacity="{pal["cop"]*op:.2f}"/>')
    return "".join(out)


PAL = {
    "dark": dict(bg=True, fringe=["#FF3B5C", "#FFB000", "#2BE4FF", "#3B6BFF"], fop=.75, core="#F2FAFF", cop=.95,
                 streak=["#2BE4FF", "#3B6BFF", "#9FD8FF", "#FF3B5C", "#FFB000", "#FFFFFF"], sop=(.16, .55),
                 qubit="#FFFFFF", glow="#7FE9FF", link="#9FD8FF", blend="screen"),
    "light": dict(bg=False, fringe=["#E0234A", "#E89A00", "#0FB6D8", "#2F55E0"], fop=.55, core="#24324A", cop=.75,
                  streak=["#0FB6D8", "#2F55E0", "#E0234A", "#E89A00", "#8AA8D8"], sop=(.08, .22),
                  qubit="#8E1B1B", glow="#E0234A", link="#3B4A66", blend="multiply"),
}


def strip(mode, static_only=False):
    P = PAL[mode]
    random.seed(11)
    s = []
    s.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" preserveAspectRatio="xMidYMid meet">')
    s.append(f'''<defs>
<linearGradient id="fade{mode}" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".12" stop-color="#fff"/><stop offset=".88" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
<mask id="m{mode}"><rect width="{W}" height="{H}" fill="url(#fade{mode})"/></mask>
<radialGradient id="bg{mode}" cx="50%" cy="50%" r="70%"><stop offset="0" stop-color="#13284A"/><stop offset="1" stop-color="#050A15"/></radialGradient>
<filter id="g{mode}" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="2.4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
<clipPath id="c{mode}"><rect width="{W}" height="{H}" rx="14"/></clipPath>
</defs>''')
    s.append(f'<g clip-path="url(#c{mode})">')
    if P["bg"]:
        s.append(f'<rect width="{W}" height="{H}" fill="url(#bg{mode})"/>')
    s.append(f'<g mask="url(#m{mode})">')
    # light streaks, low angle like the reference
    s.append(f'<g style="mix-blend-mode:{P["blend"]}">')
    for _ in range(90):
        x = random.uniform(-150, W)
        y = random.uniform(-10, H + 10)
        L = random.uniform(80, 340)
        ang = math.radians(random.uniform(-24, -16))
        col = random.choice(P["streak"])
        s.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x+L*math.cos(ang):.1f}" y2="{y+L*math.sin(ang):.1f}" '
                 f'stroke="{col}" stroke-width="{random.uniform(.3, 1.3):.2f}" opacity="{random.uniform(*P["sop"]):.2f}"/>')
    s.append('</g>')
    # a lattice of thin horizontal / vertical glass beams
    s.append(f'<g style="mix-blend-mode:{P["blend"]}">')
    for y in (14, 58):
        s.append(prism(0, y, W, y, P, w=.6, spread=.9, op=.45))
    for x in range(70, W, 130):
        s.append(prism(x, 0, x, H, P, w=.5, spread=.8, op=.3))
    s.append('</g>')

    # qubit chain: each qubit sits in nested glass cubes (layers); the middle one is the deepest
    n = 7
    xs = [W * (i + 0.5) / n for i in range(n)]
    cy = H / 2
    # entanglement links between neighbours (a ring, like QSwin-ring): wavy double line
    if static_only:
        pass
    else:
      s.append(f'<g fill="none" stroke="{P["link"]}" stroke-linecap="round">')
      for i in range(n - 1):
        x1, x2 = xs[i] + 14, xs[i + 1] - 14
        mid = (x1 + x2) / 2
        for k, op in ((-1, .55), (1, .55)):
            s.append(f'<path d="M{x1:.1f} {cy:.1f} Q {mid:.1f} {cy + k*9:.1f} {x2:.1f} {cy:.1f}" stroke-width="1" opacity="{op}"/>')
      s.append('</g>')
    s.append(f'<g style="mix-blend-mode:{P["blend"]}">')
    for i, x in enumerate(xs):
        depth = 3 - min(abs(i - n // 2), 2)          # 3 layers in the middle, 1 at the ends
        for d in range(depth):
            size = 26 - d * 7
            V, edges, hidden = iso_cube(x, cy, size)
            for e in hidden:
                s.append(prism(*e, P, w=.5, spread=.6, op=.25))
            for e in edges:
                s.append(prism(*e, P, w=.9 if d == 0 else .7, spread=1.1 if d == 0 else .8, op=1 - d * .2))
    s.append('</g>')
    for i, x in enumerate([] if static_only else xs):
        r = 4.2 if i == n // 2 else 3.2
        s.append(f'<circle cx="{x:.1f}" cy="{cy:.1f}" r="{r+3:.1f}" fill="{P["glow"]}" opacity=".25" filter="url(#g{mode})"/>')
        s.append(f'<circle cx="{x:.1f}" cy="{cy:.1f}" r="{r}" fill="{P["qubit"]}" filter="url(#g{mode})"/>')
    s.append('</g></g></svg>')
    return "\n".join(s)


if __name__ == "__main__":
    dest = os.path.join(os.path.dirname(OUT), "frontend", "public", "qubit_strip.svg")
    open(dest, "w").write(strip("light", static_only=True))
    print("wrote", dest)
