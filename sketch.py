
import math
import random

import matplotlib.pyplot as plt
import numpy as np

W, H = 60, 30                 # design space: 60 columns x 30 rows, rows are drawn 2x tall
INK, PAPER, TIP = "#2f2f33", "#fbf7ee", "#6b6b70"


def solid(c, z=1.0):          # dark fills only (eyes, nose): sit under the pencil lines
    return (c, 1.0, z)


# ------------------------------------------------------------- stroke building blocks
def stroke(kind, pts, fill=None, ink=True):
    return {"kind": kind, "pts": pts, "fill": fill, "ink": ink}


def jit(rng, x, y, s=0.8):
    """A point nudged by a small random amount."""
    return (x + rng.gauss(0, s), y + rng.gauss(0, s * 0.5))


def ellipse(cx, cy, rx, ry, rng, n=14, fill=None, ink=True):
    """A closed smooth loop through n slightly uneven points, starting at a random spot."""
    a0 = rng.uniform(0, 2 * math.pi)
    pts = []
    for i in range(n):
        k = rng.uniform(0.96, 1.04)                        # each point sits a little off the perfect oval
        a = a0 + 2 * math.pi * i / n
        pts.append((cx + rx * k * math.cos(a), cy + ry * k * math.sin(a)))
    return stroke("loop", pts, fill, ink)


def line(*pts, fill=None):
    """Straight segments with sharp corners (ears, legs, nose)."""
    return stroke("line", list(pts), fill)


def curve(*pts):
    """A smooth open curve through the points (tail, whiskers, antennae)."""
    return stroke("curve", list(pts))


def body_arc(cx, cy, rx, ry, rng, n=14):
    """A body outline that is open at the top, so the head sits right on it with no lines crossing.
    Its two ends are at (cx +/- rx/2, cy - 0.87*ry), which is where the head's outline passes."""
    pts = []
    for i in range(n):
        a = math.radians(-120 - 300 * i / (n - 1))
        k = rng.uniform(0.97, 1.03)
        pts.append((cx + rx * k * math.cos(a), cy + ry * k * math.sin(a)))
    return stroke("curve", pts)


def hatch(cx, cy, rx, ry, rng, n):
    """Short parallel pencil-shading strokes inside an oval."""
    out = []
    for k in range(n):
        t = -0.7 + 1.4 * (k + rng.uniform(0.2, 0.8)) / n
        x, h = cx + rx * t, ry * math.sqrt(max(1 - t * t, 0)) * 0.85
        out.append(line((x - 0.5, cy + h), (x + 0.5, cy - h)))
    return out


def _spline(pts, closed, per=12):
    """Catmull-Rom spline: passes through every control point, curving smoothly between them."""
    n = len(pts)
    P = np.array([pts[-1]] + pts + [pts[0], pts[1]] if closed else [pts[0]] + pts + [pts[-1]], float)
    out = []
    for i in range(1, n + 1 if closed else n):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, per, endpoint=False):
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[1] if closed else P[-2])
    return np.array(out)


def densify(s, rng):
    """Turn control points into a dense path in plot coordinates (rows doubled)."""
    if s["kind"] == "line":
        P = np.array(s["pts"], float)
        path = np.vstack([np.linspace(a, b, 12, endpoint=False) for a, b in zip(P, P[1:])] + [P[-1:]])
    else:
        path = _spline(s["pts"], closed=(s["kind"] == "loop"))
    path = path + np.random.default_rng(rng.randint(0, 10 ** 9)).normal(0, 0.04, path.shape)
    path[:, 1] *= 2
    return path


# ------------------------------------------------------------- the animals
def _leg(rng, x, y, dy=3.0):
    """A leg with a small paw at the bottom: returns (leg stroke, paw stroke)."""
    ex, ey = jit(rng, x + rng.uniform(-0.3, 0.3), y + dy, 0.3)
    return line((x, y), (ex, ey)), ellipse(ex, ey + 0.3, 1.5, 0.55, rng, 6)


def _eye(rng, x, y):
    """A big dark eye with a shiny highlight (the highlight has no outline of its own)."""
    return [ellipse(x, y, 1.5, 0.85, rng, 8, fill=solid(INK)),
            ellipse(x + 0.5, y - 0.35, 0.5, 0.26, rng, 5, fill=solid(PAPER, 1.5), ink=False)]


def draw_cat(rng):
    hx, hy = jit(rng, 30, 11, 1.0)            # head centre (anchor)
    bx, by = jit(rng, hx, hy + 8.8, 0.6)      # body sits right under the head, so they connect
    strokes = [ellipse(hx, hy, 10, 5.5, rng, 16), body_arc(bx, by, 12, 5, rng)]
    for side in (-1, 1):
        tip = jit(rng, hx + side * 8.5, hy - 9.5)
        strokes.append(line((hx + side * 3.5, hy - 4.9), tip, (hx + side * 9, hy - 2.2)))                # ear
        strokes.append(line((hx + side * 5.2, hy - 5.0), (tip[0] - side * 0.5, tip[1] + 1.8),
                            (hx + side * 8.4, hy - 3.4)))                                                # inner ear
        strokes += _eye(rng, hx + side * 4, hy - 1)
        strokes += hatch(hx + side * 6.5, hy + 2.6, 1.9, 0.9, rng, 3)                                    # rosy cheek shading
        for k in range(rng.choice([2, 3])):                                                             # whiskers
            y0 = hy + 2 + k * 1.1
            end = jit(rng, hx + side * (14 + rng.uniform(0, 2)), y0 + (k - 1) * 1.8)
            mid = ((hx + side * 5 + end[0]) / 2, (y0 + end[1]) / 2 + 0.4)
            strokes.append(curve((hx + side * 5, y0), mid, end))
        strokes.append(curve((hx, hy + 3.4), (hx + side * 1.5, hy + 4.3), (hx + side * 3, hy + 3.8)))   # smile
        strokes.extend(_leg(rng, bx + side * 6, by + 4.5))
    strokes.append(line((hx - 1.2, hy + 1.6), (hx, hy + 2.5), (hx + 1.2, hy + 1.6), (hx - 1.2, hy + 1.6),
                        fill=solid(INK)))                                                               # nose
    strokes.append(line((hx, hy + 2.5), (hx, hy + 3.4)))
    for off in rng.sample([-9.5, -7.8, 7.8, 9.5], 3):                                                   # tabby stripes
        top = by - 5 * math.sqrt(max(1 - (off / 12) ** 2, 0)) + 0.3
        strokes.append(curve((bx + off, top), (bx + off * 0.97 + 0.4, top + 1.5), (bx + off - 0.2, top + 2.6)))
    d = rng.choice([-1, 1])                                  # tail: S-shape from low on the body, flicking out
    tx = bx + d * 10.2
    strokes.append(curve((tx, by + 2.5), jit(rng, tx + d * 4, by + 3.2, 0.4), jit(rng, tx + d * 8, by + 0.8, 0.4),
                         jit(rng, tx + d * 9, by - 3.5, 0.4), jit(rng, tx + d * 8.2, by - 7, 0.4),
                         jit(rng, tx + d * 9.6, by - 8.6, 0.3)))
    return strokes


def draw_dog(rng):
    hx, hy = jit(rng, 30, 12, 1.0)
    bx, by = jit(rng, hx, hy + 8.4, 0.6)      # body right under the head: no long neck
    strokes = [ellipse(hx, hy, 9, 5.5, rng, 16), body_arc(bx, by, 12, 5, rng),
               ellipse(hx, hy + 2.3, 2.0, 1.1, rng, 8, fill=solid(INK)),                              # nose
               ellipse(hx - 0.7, hy + 1.9, 0.6, 0.25, rng, 5, fill=solid(PAPER, 1.5), ink=False),      # nose shine
               line((hx, hy + 3.4), (hx, hy + 4.2))]                                                  # nose to mouth
    for side in (-1, 1):
        strokes.append(curve((hx, hy + 4.2), (hx + side * 1.6, hy + 5.0), (hx + side * 3.2, hy + 4.2)))  # smile
        strokes.append(ellipse(hx + side * 10, hy + 2, 2.6, 4.5, rng, 10))                           # floppy ear
        strokes += hatch(hx + side * 10, hy + 2, 2.6, 4.5, rng, 4)                                   # ear shading
        strokes += _eye(rng, hx + side * 3.5, hy - 2)
        strokes.append(curve((hx + side * 2.2, hy - 4.0), (hx + side * 3.6, hy - 4.6), (hx + side * 5, hy - 4.0)))
        strokes += hatch(hx + side * 6, hy + 2.6, 1.8, 0.85, rng, 3)                                 # cheek shading
        strokes.extend(_leg(rng, bx + side * 5, by + 4.5))
        strokes.extend(_leg(rng, bx + side * 9, by + 3.5, 3.6))
    px = bx + rng.choice([-1, 1]) * 5                                                                # body patch
    strokes.append(ellipse(px, by - 0.5, 3.0, 2.0, rng, 8))
    strokes += hatch(px, by - 0.5, 3.0, 2.0, rng, 5)
    if rng.random() < 0.5:                                   # sometimes the tongue is out
        strokes.append(ellipse(hx + 0.3, hy + 6.4, 1.2, 1.5, rng, 8))
        strokes.append(line((hx + 0.3, hy + 5.4), (hx + 0.3, hy + 6.9)))
    d = rng.choice([-1, 1])
    tx = bx + d * 11.5                                       # tail sticks well out from the body
    strokes.append(curve((tx, by - 1.5), jit(rng, tx + d * 4.5, by - 3, 0.4), jit(rng, tx + d * 8.5, by - 6.5, 0.4),
                         jit(rng, tx + d * 10, by - 10.5, 0.4)))
    return strokes


def draw_butterfly(rng):
    cx, cy = jit(rng, 30, 15, 0.8)            # body centre (anchor)
    strokes = [ellipse(cx, cy, 1.2, 7.5, rng, 10, fill=solid(INK)),
               ellipse(cx, cy - 8.5, 1.6, 1.1, rng, 8, fill=solid(INK))]
    for side in (-1, 1):
        strokes.append(ellipse(cx + side * 11, cy - 4, 10, 6.5, rng, 18))                          # upper wing
        strokes.append(ellipse(cx + side * 8, cy + 5, 7, 4.5, rng, 14))                            # lower wing
        strokes.append(ellipse(cx + side * 8, cy + 5, 3.5, 2.2, rng, 8))                           # wing pattern
        for ex, ey in ((13.5, -8.2), (17, -3.5)):                                                  # wing veins
            e = jit(rng, cx + side * ex, cy + ey, 0.4)
            strokes.append(curve((cx + side * 1.8, cy - 2), ((cx + side * 1.8 + e[0]) / 2, (cy - 2 + e[1]) / 2 - 0.8), e))
        ax, ay = cx + side * 6, cy - 14                                                             # antenna
        strokes.append(curve((cx + side * 0.8, cy - 9.2), jit(rng, ax - side * 2, ay + 4),
                             jit(rng, ax, ay), jit(rng, ax + side * 1.2, ay + 1.0, 0.3)))
        for _ in range(rng.randint(1, 3)):                                                          # wing spots
            strokes.append(ellipse(cx + side * rng.uniform(8, 15), cy - 4 + rng.uniform(-2, 2),
                                   rng.uniform(0.8, 1.6), rng.uniform(0.5, 1.0), rng, 7))
    return strokes


SKETCHES = {"Butterfly": draw_butterfly, "Cat": draw_cat, "Dog": draw_dog}


# ------------------------------------------------------------- pencil engine
def make_paths(name, rng):
    """Returns (outline paths in drawing order, dark fills as (path, (colour, alpha, z)))."""
    dense = [(densify(s, rng), s) for s in SKETCHES[name](rng)]
    fills = [(p, s["fill"]) for p, s in dense if s["fill"]]
    paths = [p for p, s in dense if s["ink"]]
    todo, pen, ordered = list(range(len(paths))), None, []
    d = lambda a, b: float(np.hypot(*(a - b)))
    while todo:
        if pen is None:                                     # random start stroke, random end
            i, flip = rng.choice(todo), rng.random() < 0.5
        else:                                               # otherwise: nearest unfinished stroke
            i = min(todo, key=lambda i: min(d(pen, paths[i][0]), d(pen, paths[i][-1])))
            flip = d(pen, paths[i][-1]) < d(pen, paths[i][0])
        todo.remove(i)
        p = paths[i][::-1] if flip else paths[i]
        ordered.append(p)
        pen = p[-1]
    return ordered, fills


def _draw(ax, name, rng, frames=140, tick=None):
    """Draw onto ax. tick() is called after every animation frame; with tick=None it draws instantly."""
    inks, fills = make_paths(name, rng)
    patches = [(ax.fill(p[:, 0], p[:, 1], facecolor=c, edgecolor="none", alpha=0, zorder=z)[0], a)
               for p, (c, a, z) in fills]
    step = max(sum(len(p) for p in inks) // frames, 1)      # points revealed per frame
    tip, = ax.plot([], [], "o", color=TIP, ms=4, zorder=5)
    for p in inks:
        ghost = p + [rng.uniform(-0.35, 0.35), rng.uniform(-0.5, 0.5)]    # faint second pass
        main, = ax.plot([], [], color=INK, lw=rng.uniform(1.3, 2.0), solid_capstyle="round", zorder=2)
        faint, = ax.plot([], [], color=INK, lw=0.7, alpha=0.35, zorder=2)
        for i in (range(step, len(p) + step, step) if tick else [len(p)]):
            j = min(i, len(p))
            main.set_data(p[:j, 0], p[:j, 1])
            faint.set_data(ghost[:j, 0], ghost[:j, 1])
            if tick:
                tip.set_data([p[j - 1, 0]], [p[j - 1, 1]])
                tick()
    tip.remove()
    for level in ([k / 6 for k in range(1, 7)] if tick else [1.0]):         # eyes and nose fill in
        for poly, a in patches:
            poly.set_alpha(a * level)
        if tick:
            tick()
    ax.set_title(name, style="italic", color=INK)


_fig = None


def _canvas():
    """One reusable window: cleared and redrawn for each new animal."""
    global _fig
    if _fig is None or not plt.fignum_exists(_fig.number):
        plt.ion()
        _fig = plt.figure(figsize=(5.5, 5.5))
        _fig.add_subplot(111)
    ax = _fig.axes[0]
    ax.clear()
    ax.set_xlim(0, W)
    ax.set_ylim(2 * H, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    _fig.patch.set_facecolor(PAPER)
    return _fig, ax


def sketch_animal(name, frames=140, delay=0.05, block=False):
    """Draw a freshly randomised sketch of 'Butterfly', 'Cat' or 'Dog' in a live window."""
    fig, ax = _canvas()
    _draw(ax, name, random.Random(), frames, lambda: plt.pause(delay))
    fig.canvas.draw_idle()
    plt.pause(0.1)
    if block:
        plt.show(block=True)
