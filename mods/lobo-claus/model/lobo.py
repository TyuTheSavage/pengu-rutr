"""Our own low-poly penguin after PengVIn's logo, sculpted by hand, facet by facet.

Meters, +x his right, +y the way he looks, +z up; the ground is at z = -0.300. One facet is one polygon with one normal and one color.
"""
import math

import numpy as np

GROUND = -0.300
COLORS = {
    'black': (17, 17, 17), 'coal': (41, 41, 41), 'ridge': (64, 64, 64), 'white': (255, 255, 255), 'pale': (222, 222, 222), 'grey': (200, 199, 200),
    'orange': (255, 158, 45), 'rust': (217, 113, 25), 'red': (200, 16, 46), 'darkred': (142, 11, 33), 'rose': (228, 58, 82),
    'fur': (244, 239, 232), 'furshade': (217, 210, 201), 'vi': (209, 20, 48), 'eye': (21, 22, 26),
}
# The logo's VI, straight from its wordmark (x right, y down).
V = [(1772.65, 1017.7), (1961.36, 518.69), (1867, 518.69), (1772.65, 796.35), (1681.21, 518.69), (1583.72, 518.69)]
I = [(1992.49, 578.63), (2079.38, 442.93), (2079.38, 902.6), (1992.49, 902.6)]
# The same two letters in convex pieces.
VI = [[V[0], V[1], V[2], V[3]], [V[0], V[3], V[4], V[5]], I]


class Model:
    def __init__(self):
        self.faces = []  # (color, part, points (n, 3), normal)

    def add(self, color, part, pts, away_from=None, toward=None, normal=None):
        """A facet that looks away from the point `away_from`, or into the direction `toward`."""
        p = np.array(pts, float)
        n = newell(p)
        size = np.linalg.norm(n)
        if size < 1e-12:
            return
        n = n / size
        look = p.mean(0) - np.array(away_from, float) if away_from is not None else np.array(toward, float)
        if n @ look < 0:
            p, n = p[::-1], -n
        self.faces.append((color, part, p, n if normal is None else np.array(normal, float)))

    def mirrored(self, color, part, pts, away_from=None, toward=None):
        flip = np.array([-1.0, 1, 1])
        self.add(color, part, pts, away_from, toward)
        other = part.replace('_r', '_l')
        self.add(color, other, np.array(pts, float) * flip, None if away_from is None else np.array(away_from) * flip, None if toward is None else np.array(toward) * flip)

    def triangles(self):
        """color, part, (3, 3) points, normal; a facet is cut into a fan from the corner that keeps it flattest."""
        for color, part, p, n in self.faces:
            for t in fan(p, n):
                yield color, part, p[list(t)], n


def newell(p):
    q = np.roll(p, -1, 0)
    return np.array([((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])).sum(), ((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])).sum(), ((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])).sum()])


def fan(p, n):
    k = len(p)
    if k == 3:
        return [(0, 1, 2)]
    best = None
    for s in range(k):
        ts = [(s, (s + i) % k, (s + i + 1) % k) for i in range(1, k - 1)]
        low = 1e9
        for a, b, c in ts:
            m = np.cross(p[b] - p[a], p[c] - p[a])
            size = np.linalg.norm(m)
            low = min(low, m @ n / size if size > 1e-12 else -1)
        if best is None or low > best[0] + 1e-9:
            best = (low, ts)
    return best[1]


def clip(poly, a, b, c):
    """The part of the convex 2D polygon `poly` inside the triangle a, b, c."""
    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if abs(area) < 1e-12:
        return []
    if area < 0:
        b, c = c, b
    for p, q in ((a, b), (b, c), (c, a)):
        side = lambda s: (q[0] - p[0]) * (s[1] - p[1]) - (q[1] - p[1]) * (s[0] - p[0])
        out = []
        for i in range(len(poly)):
            s, e = poly[i], poly[(i + 1) % len(poly)]
            ds, de = side(s), side(e)
            if ds >= 0:
                out.append(s)
            if (ds >= 0) != (de >= 0):
                t = ds / (ds - de)
                out.append((s[0] + (e[0] - s[0]) * t, s[1] + (e[1] - s[1]) * t))
        poly = out
        if not poly:
            return []
    return poly


def halves(poly, p, q):
    """The convex 2D polygon `poly` left of the line from p to q, and right of it."""
    d = [(q[0] - p[0]) * (s[1] - p[1]) - (q[1] - p[1]) * (s[0] - p[0]) for s in poly]
    d = [0.0 if abs(x) < 1e-9 else x for x in d]
    left, right = [], []
    for i, s in enumerate(poly):
        j = (i + 1) % len(poly)
        if d[i] >= 0:
            left.append(s)
        if d[i] <= 0:
            right.append(s)
        if d[i] * d[j] < 0:
            t, e = d[i] / (d[i] - d[j]), poly[j]
            cut = (s[0] + (e[0] - s[0]) * t, s[1] + (e[1] - s[1]) * t)
            left.append(cut)
            right.append(cut)
    return left, right


def surface(poly):
    return sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(poly, poly[1:] + poly[:1])) / 2


def carve(poly, piece):
    """What of the convex polygon `poly` is inside the convex `piece`, and the convex rest."""
    if surface(piece) < 0:
        piece = piece[::-1]
    rest = []
    for p, q in zip(piece, piece[1:] + piece[:1]):
        poly, out = halves(poly, p, q)
        if len(out) > 2 and abs(surface(out)) > 1e-9:
            rest.append(out)
        if len(poly) < 3 or abs(surface(poly)) < 1e-9:
            return [], rest
    return poly, rest


def letters(m, where, height, middle):
    """The VI, cut into the facets of the belly or the back: nothing is under it that could come through as he bends."""
    xs = [x for p in VI for x, _ in p]
    ys = [y for p in VI for _, y in p]
    # his middle is the middle of the two letters, not of the V
    cx, cy, s = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, height / (max(ys) - min(ys))
    front = where == 'belly'
    # read from the front his left is on the right; +x is his right, so the front runs the other way
    turn = -1 if front else 1
    pieces = [[((x - cx) * s * turn, middle - (y - cy) * s) for x, y in p] for p in VI]
    faces = []
    for color, part, p, n in m.faces:
        if part != 'body' or (n[1] <= 0.15 if front else n[1] >= -0.15):
            faces.append((color, part, p, n))
            continue
        for t in fan(p, n):
            q = p[list(t)]
            g = np.cross(q[1] - q[0], q[2] - q[0])
            up = lambda f: np.array([[x, q[0][1] - (g[0] * (x - q[0][0]) + g[2] * (z - q[0][2])) / g[1], z] for x, z in f])
            left, red = [[(float(c[0]), float(c[2])) for c in q]], []
            for piece in pieces:
                rest = []
                for f in left:
                    inside, outside = carve(f, piece)
                    if inside and abs(surface(inside)) > 2e-7:
                        red.append(inside)
                        rest += outside
                    else:
                        rest.append(f)
                left = rest
            if red:
                faces += [('vi', part, up(f), n) for f in red] + [(color, part, up(f), n) for f in left]
            else:
                faces.append((color, part, q, n))
    m.faces = sewn(faces)


def leaning(t, n):
    """How much a triangle looks where `n` does, -1 when it has no surface."""
    g = np.cross(t[1] - t[0], t[2] - t[0])
    size = np.linalg.norm(g)
    return g @ n / size if size > 1e-8 else -1


def sewn(faces):
    """Every corner that lies on another facet's edge becomes a corner of that one too, or the two would come apart."""
    body = [i for i, f in enumerate(faces) if f[1] == 'body']
    # corners that rounding has moved apart are one
    spots = []
    for i in body:
        color, part, p, n = faces[i]
        p = p.copy()
        for k, c in enumerate(p):
            for o in spots:
                if np.abs(o - c).max() < 2e-5:
                    p[k] = o
                    break
            else:
                spots.append(c.copy())
        faces[i] = (color, part, p, n)
    spots = np.array(spots)
    out = [f for f in faces if f[1] != 'body']
    for i in body:
        color, part, p, n = faces[i]
        ring = []
        for a, b in zip(p, np.roll(p, -1, 0)):
            ab = b - a
            long = ab @ ab
            if long < 1e-12:
                continue
            t = (spots - a) @ ab / long
            off = np.linalg.norm(spots - a - t[:, None] * ab, axis=1)
            on = [k for k in np.argsort(t) if 1e-4 < t[k] < 1 - 1e-4 and off[k] < 3e-5]
            ring += [a] + [spots[k] for k in on]
        ring = np.array(ring)
        if len(ring) > 3 and min(leaning(ring[list(t)], n) for t in fan(ring, n)) < 0.9:
            # no corner sees all the others: from the middle, then
            c = ring.mean(0)
            out += [(color, part, np.array([a, b, c]), n) for a, b in zip(ring, np.roll(ring, -1, 0))]
        elif len(ring) > 2:
            out.append((color, part, ring, n))
    return out


def body(m, detail):
    r = lambda color, *pts, away=(0, 0.045, None): m.mirrored(color, 'body', pts, away_from=(away[0], away[1], np.mean([p[2] for p in pts]) if away[2] is None else away[2]))
    c = lambda color, *pts, away=(0, 0.045, None): m.add(color, 'body', [q for p in pts for q in [p]] + [(-p[0], p[1], p[2]) for p in reversed(pts)], away_from=(away[0], away[1], np.mean([p[2] for p in pts]) if away[2] is None else away[2]))
    # the strip down his front, the edge of the white, his side, the back of his side, the strip down his back
    a0, a1, a3, a4 = (0.034, 0.118, -0.274), (0.058, 0.203, -0.158), (0.060, 0.202, 0.052), (0.044, 0.153, 0.160)
    b0, b1, b2, b3, b4 = (0.066, 0.064, -0.285), (0.122, 0.092, -0.216), (0.139, 0.106, -0.142), (0.126, 0.131, 0.020), (0.092, 0.092, 0.134)
    c0, c1, c2, c3 = (0.072, 0.004, -0.286), (0.147, -0.004, -0.214), (0.163, 0.034, -0.086), (0.146, 0.046, 0.038)
    d0, d1, d2, d3, d4 = (0.052, -0.048, -0.272), (0.106, -0.082, -0.200), (0.126, -0.078, -0.070), (0.113, -0.064, 0.056), (0.086, -0.046, 0.172)
    e0, e1, e2, e3, e4 = (0.034, -0.074, -0.252), (0.044, -0.120, -0.156), (0.055, -0.117, -0.096), (0.053, -0.104, 0.036), (0.040, -0.074, 0.166)
    k1, k2, k3, k4, k5, km = (0.036, 0.141, 0.214), (0.040, 0.138, 0.282), (0.086, 0.068, 0.292), (0.100, -0.002, 0.242), (0.097, 0.032, 0.152), (0.107, 0.080, 0.206)
    t1, t2, t3 = (0.032, 0.096, 0.334), (0.036, 0.014, 0.346), (0.042, -0.046, 0.292)
    low, tail = (0, 0.020, -0.292), (0, -0.180, -0.216)
    peak = (0, 0.150, 0.262)  # the black comes down between his eyes, as on the chick
    chin, throat = (0, 0.141, 0.204), (0, 0.143, 0.178)

    # his white front
    c('white', a1, a3)
    c('white', a3, a4)
    r('white', a1, b1, b2)
    r('white', a1, b2, b3, a3)
    r('white', a3, b3, b4, a4)
    c('pale', a0, a1)
    r('pale', a0, b0, b1, a1)
    r('grey', b0, c0, c1, b1)
    r('grey', b1, c1, c2, b2)
    # his sides and back
    r('black', b2, c2, c3, b3)
    r('black', b3, c3, k5, b4)
    r('coal', c0, d0, d1, c1)
    r('black', c1, d1, d2, c2)
    r('black', c2, d2, d3, c3)
    r('coal', c3, d3, d4, k5)
    r('black', d0, e0, e1, d1)
    r('black', d1, e1, e2, d2)
    r('coal', d2, e2, e3, d3)
    r('black', d3, e3, e4, d4)
    c('black', e2, e3)
    c('coal', e3, e4)
    # the bottom
    r('grey', a0, b0, low, away=(0, 0.045, 0))
    m.add('grey', 'body', [a0, (-a0[0], a0[1], a0[2]), low], away_from=(0, 0.045, 0))
    r('coal', b0, c0, low, away=(0, 0.045, 0))
    r('coal', c0, d0, low, away=(0, 0.045, 0))
    r('coal', d0, e0, low, away=(0, 0.045, 0))
    m.add('coal', 'body', [e0, (-e0[0], e0[1], e0[2]), low], away_from=(0, 0.045, 0))
    # his tail
    r('black', e1, tail, e0, away=(0, -0.10, -0.19))
    m.add('coal', 'tail', [e1, (-e1[0], e1[1], e1[2]), tail], away_from=(0, -0.10, -0.26))
    m.add('black', 'tail', [e0, (-e0[0], e0[1], e0[2]), tail], away_from=(0, -0.10, -0.10))
    c('black', e1, e2)
    # the black collar below his face
    H = 'head'
    h = lambda color, *pts, away=(0, 0.045, 0.24): m.mirrored(color, H, pts, away_from=away)
    h('black', a4, b4, k5, away=(0, 0.045, 0.12))
    h('black', a4, k5, k1)
    m.add('black', H, [a4, (-a4[0], a4[1], a4[2]), throat], away_from=(0, 0.045, 0.2))
    h('black', a4, throat, k1)
    h('black', throat, chin, k1)
    # his white cheeks, two shades below as in the logo
    h('white', k1, k2, k3, km)
    h('white', k3, k4, km)
    h('grey', k1, km, k5)
    h('pale', km, k4, k5)
    # the lighter panel over his forehead, the black behind it
    h('coal', peak, t1, k2)
    m.add('coal', H, [peak, t1, (-t1[0], t1[1], t1[2])], away_from=(0, 0.045, 0.24))
    h('coal', k2, t1, t2, k3)
    m.add('coal', H, [t1, t2, (-t2[0], t2[1], t2[2]), (-t1[0], t1[1], t1[2])], away_from=(0, 0.045, 0.24))
    h('black', k3, t2, t3, k4)
    m.add('black', H, [t2, t3, (-t3[0], t3[1], t3[2]), (-t2[0], t2[1], t2[2])], away_from=(0, 0.045, 0.24))
    h('black', k4, t3, e4, d4)
    h('black', k4, d4, k5)
    m.add('coal', H, [t3, e4, (-e4[0], e4[1], e4[2]), (-t3[0], t3[1], t3[2])], away_from=(0, 0.045, 0.24))
    # behind the beak
    h('black', peak, k2, k1)
    h('black', peak, k1, chin)
    # the beak: light above, dark below
    top, side, under, tip = (0, 0.146, 0.262), (0.034, 0.136, 0.236), (0, 0.140, 0.212), (0, 0.232, 0.232)
    h('orange', top, side, tip, away=(0, 0.150, 0.236))
    h('rust', side, under, tip, away=(0, 0.150, 0.236))
    # round eyes with a glint, on the front corner of his cheeks
    if detail:
        eye(m, eye_at((k1, k2, k3, km), 0.0610, 0.2535), None, 0.0195)


def eye_at(facet, x, z):
    """The point of a facet at x and z, and the way it looks."""
    p = np.array(facet, float)
    for t in fan(p, newell(p) / np.linalg.norm(newell(p))):
        a, b, c = p[list(t)]
        if len(clip([(x - 1e-5, z - 1e-5), (x + 1e-5, z - 1e-5), (x, z + 1e-5)], (a[0], a[2]), (b[0], b[2]), (c[0], c[2]))) >= 3:
            g = np.cross(b - a, c - a)
            y = a[1] - (g[0] * (x - a[0]) + g[2] * (z - a[2])) / g[1]
            g = g / np.linalg.norm(g)
            return np.array([x, y, z]), g if g[1] > 0 else -g
    raise ValueError('not on the facet')


def eye(m, at, look, size):
    at, n = at if look is None else (at, np.array(look) / np.linalg.norm(look))
    u = np.cross((0, 0, 1), n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    at = np.array(at)
    ring = [at + size * (math.cos(a) * u + math.sin(a) * v) - n * 0.004 for a in (math.radians(22.5 + 45 * k) for k in range(8))]
    inner = [at + size * 0.62 * (math.cos(a) * u + math.sin(a) * v) + n * 0.004 for a in (math.radians(22.5 + 45 * k) for k in range(8))]
    back = at - n * 0.03
    for k in range(8):
        j = (k + 1) % 8
        m.mirrored('eye', 'head', [ring[k], ring[j], inner[j], inner[k]], away_from=back)
    m.mirrored('eye', 'head', inner, toward=n)
    # the glint is up on the same side in both eyes, as light falls
    for s in (1, -1):
        f = np.array([s, 1, 1])
        g = (at + n * 0.0052) * f
        uu, vv = u * f, v * f
        d = np.array([-1.0, 0, 0])
        d = d - (d @ (n * f)) * (n * f)
        d /= np.linalg.norm(d)
        g = g + d * size * 0.24 + np.array([0, 0, 1]) * size * 0.30
        m.add('white', 'head', [g + size * 0.27 * (math.cos(a) * uu + math.sin(a) * vv) for a in (math.radians(60 * k) for k in range(6))], toward=n * f)


def flipper(m):
    T, U, W = (0.100, 0.046, 0.146), (0.126, -0.034, 0.086), (0.216, 0.026, -0.148)
    X, Y = (0.156, 0.088, 0.014), (0.178, -0.010, -0.012)
    M = (0.176, 0.034, 0.024)
    inner = lambda p, d: (p[0] - d, p[1], p[2] - d * 0.3)
    f = lambda color, *pts, toward: m.mirrored(color, 'flipper_r', pts, toward=toward)
    out = (1, 0, 0.25)
    f('coal', T, X, M, toward=out)
    f('coal', X, W, M, toward=out)
    f('black', T, M, U, toward=out)
    f('black', U, M, Y, toward=out)
    f('black', M, W, Y, toward=out)
    t, u, w, x, y = inner(T, 0.030), inner(U, 0.030), inner(W, 0.010), inner(X, 0.022), inner(Y, 0.022)
    f('pale', x, w, y, toward=(-1, 0, 0))
    f('grey', t, x, y, u, toward=(-1, 0, 0))
    f('black', T, X, x, t, toward=(0, 1, 0))
    f('black', X, W, w, x, toward=(0, 1, -0.2))
    f('coal', U, Y, y, u, toward=(0, -1, 0))
    f('coal', Y, W, w, y, toward=(0, -1, -0.2))


def foot(m):
    cx, turn = 0.070, math.radians(-14)
    at = lambda x, y, z: (cx + x * math.cos(turn) - y * math.sin(turn), 0.012 + x * math.sin(turn) + y * math.cos(turn), z)
    outline = [(-0.020, -0.046), (0.020, -0.046), (0.030, 0.020), (0.052, 0.072), (0.024, 0.068), (0.002, 0.096), (-0.024, 0.066), (-0.046, 0.074), (-0.028, 0.020)]
    n = len(outline)
    low, up = [at(x, y, GROUND) for x, y in outline], [at(x, y, GROUND + 0.010) for x, y in outline]
    ankle = at(0, -0.018, GROUND + 0.040)
    mid = at(0, 0.01, GROUND + 0.004)
    for i in range(n):
        j = (i + 1) % n
        m.mirrored('rust', 'foot_r', [low[i], low[j], up[j], up[i]], away_from=mid)
        m.mirrored('orange' if i % 2 else 'rust' if i in (0,) else 'orange', 'foot_r', [up[i], up[j], ankle], away_from=(mid[0], mid[1], GROUND - 0.2))
    m.mirrored('rust', 'foot_r', low, toward=(0, 0, -1))
    # a short leg, up into his body
    leg = [(-0.016, -0.030), (0.016, -0.030), (0.016, 0.0), (-0.016, 0.0)]
    lo, hi = [at(x, y, GROUND + 0.012) for x, y in leg], [(0.066 + x, -0.004 + y, -0.215) for x, y in leg]
    for i in range(4):
        j = (i + 1) % 4
        m.mirrored('rust', 'leg_r', [lo[i], lo[j], hi[j], hi[i]], away_from=(0.068, -0.012, -0.25))


# From this ring of the cap on, it swings: around the middle of that ring.
TIP, TIP_AT = 2, (-0.020, -0.052, 0.398)


def hat(m, detail=True):
    """The logo's Santa hat: a white band that sits a little back, and a red cap that falls over behind."""
    axis = np.array([0, -0.20, 1.0])
    axis /= np.linalg.norm(axis)
    side = np.array([1.0, 0, 0])
    fwd = np.cross(axis, side) * -1
    if fwd[1] < 0:
        fwd = -fwd
    mid = np.array([0, 0.036, 0.296])
    seg = 8 if detail else 6
    ang = [2 * math.pi * (k + 0.5) / seg for k in range(seg)]
    ring = lambda c, rx, ry, up=axis, front=fwd: [np.array(c) + side * rx * math.sin(a) + front * ry * math.cos(a) for a in ang]
    # the band
    lo_out, hi_out = ring(mid - axis * 0.020, 0.108, 0.118), ring(mid + axis * 0.019, 0.101, 0.112)
    lo_in, hi_in = ring(mid - axis * 0.016, 0.082, 0.092), ring(mid + axis * 0.021, 0.078, 0.088)
    core = mid
    for i in range(seg):
        j = (i + 1) % seg
        m.add('fur' if i % 2 else 'furshade', 'hat', [lo_out[i], lo_out[j], hi_out[j], hi_out[i]], away_from=core)
        m.add('fur', 'hat', [hi_out[i], hi_out[j], hi_in[j], hi_in[i]], toward=axis)
        m.add('furshade', 'hat', [lo_out[i], lo_out[j], lo_in[j], lo_in[i]], toward=-axis)
    # the cap: rings along a line that bends back and to his left
    path = [(mid + axis * 0.018, 0.088, 0.098), (np.array([-0.004, 0.012, 0.374]), 0.066, 0.068), (np.array(TIP_AT), 0.040, 0.042), (np.array([-0.046, -0.110, 0.366]), 0.026, 0.026), (np.array([-0.062, -0.136, 0.316]), 0.013, 0.013)]
    dirs = [axis]
    for k in range(1, len(path)):
        d = path[min(k + 1, len(path) - 1)][0] - path[k - 1][0]
        dirs.append(d / np.linalg.norm(d))
    dirs[-1] = path[-1][0] - path[-2][0]
    dirs[-1] /= np.linalg.norm(dirs[-1])
    rings = []
    for (c, rx, ry), d in zip(path, dirs):
        f = np.cross(d, side)
        f /= np.linalg.norm(f)
        if f @ fwd < 0 and d @ axis > 0.2:
            f = -f
        rings.append((c, rx, ry, d, f))
    # carry the first ring's front along, so that the rings do not twist
    f = fwd
    turned = []
    for c, rx, ry, d, _ in rings:
        f = f - (f @ d) * d
        f /= np.linalg.norm(f)
        s = np.cross(f, d)
        turned.append([c + s * rx * math.sin(a) + f * ry * math.cos(a) for a in ang])
    for k in range(len(turned) - 1):
        c = (rings[k][0] + rings[k + 1][0]) / 2
        for i in range(seg):
            j = (i + 1) % seg
            q = [turned[k][i], turned[k][j], turned[k + 1][j], turned[k + 1][i]]
            look = np.mean(q, 0) - c
            color = 'rose' if look[2] > 0.030 and k < 2 and i in (0, seg - 1, 1) else 'darkred' if (look[2] < 0.0 or k >= 3 or i in (seg // 2 - 1, seg // 2)) and k > 0 else 'red'
            m.add(color, 'hat' if k < TIP else 'tip', q, away_from=c)
    # the ball at its end
    ball(m, turned[-1], rings[-1][0] + rings[-1][3] * 0.022, 0.031, *((7, 4) if detail else (5, 3)))


def ball(m, _, at, r, seg, rows):
    rs = []
    for k in range(1, rows):
        t = math.pi * k / rows
        rs.append([at + r * np.array([math.sin(t) * math.cos(2 * math.pi * (i + k * 0.5) / seg), math.sin(t) * math.sin(2 * math.pi * (i + k * 0.5) / seg), math.cos(t)]) for i in range(seg)])
    top, low = at + (0, 0, r), at - (0, 0, r)
    for i in range(seg):
        j = (i + 1) % seg
        m.add('fur', 'tip', [rs[0][i], rs[0][j], top], away_from=at)
        m.add('furshade', 'tip', [rs[-1][i], rs[-1][j], low], away_from=at)
        for k in range(rows - 2):
            a, b = rs[k], rs[k + 1]
            m.add('fur' if k == 0 else 'furshade', 'tip', [a[i], a[j], b[i]], away_from=at)
            m.add('fur' if k == 0 else 'furshade', 'tip', [a[j], b[j], b[i]], away_from=at)


def build(santa=False, vi=None, detail=True):
    m = Model()
    body(m, detail)
    if vi in ('belly', 'both'):
        letters(m, 'belly', 0.190, -0.052)
    if vi in ('back', 'both'):
        letters(m, 'back', 0.190, 0.012)
    flipper(m)
    foot(m)
    if santa:
        hat(m, detail)
    return m


def open_edges(m, parts):
    """Edges that only one facet has, or that two run through the same way: holes and wrong turns."""
    seen = {}
    key = lambda p: tuple(np.round(p, 5))
    for color, part, p, n in m.faces:
        if part.split('_')[0] not in parts or color in ('eye', 'orange', 'rust'):
            continue
        if color == 'white' and len(p) == 6:
            continue
        for i in range(len(p)):
            e = (key(p[i]), key(p[(i + 1) % len(p)]))
            seen[e] = seen.get(e, 0) + 1
    return [e for e, c in seen.items() if c > 1 or (e[1], e[0]) not in seen]


if __name__ == '__main__':
    for name, kw in (('plain', {}), ('santa', dict(santa=True, vi='both'))):
        m = build(**kw)
        ts = list(m.triangles())
        bad = open_edges(m, ('body', 'head', 'tail'))
        allp = np.concatenate([t[2] for t in ts])
        print(name, len(m.faces), 'facets', len(ts), 'triangles; box', allp.min(0).round(3), allp.max(0).round(3), '; loose edges', len(bad))
        for e in bad[:12]:
            print('   ', e)
