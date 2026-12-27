"""Writes his pieces as props of their own, from nothing: every byte comes from this file and the sculpture (lobo.py).

    python3 -I model/prop.py <out folder>

A prop is a resource in two blocks: the structures (references 0x5...), then points, triangles and the color chart
(references 0x6...). How they are laid out is written down in docs/FORMAT.md of vicerpf (MIT).
"""
import os
import struct
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lobo

STRUCTURES, DATA = 0x50000000, 0x60000000


def joaat(text):
    h = 0
    for c in text.lower().encode():
        h = (h + c) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= h >> 11
    return (h + (h << 15)) & 0xFFFFFFFF


class Block:
    def __init__(self, base):
        self.base, self.d = base, bytearray()

    def room(self, size, align=16):
        self.d += bytes(-len(self.d) % align)
        at = len(self.d)
        self.d += bytes(size)
        return at

    def add(self, data, align=16):
        at = self.room(len(data), align)
        self.d[at:at + len(data)] = data
        return at

    def put(self, at, form, *values):
        struct.pack_into('<' + form, self.d, at, *values)

    def point(self, at, to):
        self.put(at, 'Q', self.base + to)

    def ends(self):
        self.d += bytes(-len(self.d) % 16)
        assert len(self.d) < 0x10000, 'a block of more than one page'
        return bytes(self.d)


# The title's plain material for props: what it is called, its pictures and its numbers, by the hashes of their names.
MATERIAL = 0xBCF03FC1
PICTURES = [0xC8E8C282, 0x739E3D0D, 0x2C8D7182, 0x0CD27763, 0xC6F46E79, 0x1E77BF4C]
SHINE = 4  # the picture that says how it takes the light
NUMBERS = [
    (0xFDD796CF, 0, 0), (0x98C98378, -1), (0xBCDFE0E9, 0.6), (0x58A8634F, 0), (0x52894254, 0), (0x73099393, 0),
    (0x8F296EC1, -0.3), (0x5269C0C9, 0), (0xB5FE3ACB, 0), (0x8B8582AC, 0), (0x7C379C56, 0), (0xFF11711D, 1, 0, 0),
    None, (0xF08653A5, 1, 1, 1, 0), (0x48A892C5, 1), (0x9FE5F2B2, 0), (0xD6659424, 0), (0x3E9E055F, 0), (0x37120671, 0),
    (0x3942822D, 0), (0x1B5A9556, 0), (0xF6712B81, 0), (0xC68DC426, 0), (0xE9437406, 0), (0xC48F7509, 1),
    (0x80C30539, 0), (0xA6934C16, 0), (0xA31BF40F, 1), (0x5CE9B178, 0), (0x042A8B79, 0), (0xD87B4F49, 0),
    (0xFB382D27, 2), (0x381999F3, 0), (0x73511514, 0), (0xB1B16AAF, 1, 1, 1), (0x088A4EF3, 0),
    (0x6022028B, 0, 0, 24, 24), (0x8FA99D25, -1), (0x24FFD0A6, -1), (0xA0C4E2D4, 0), (0x5698FF22, 0), (0xC21F39D4, 0),
    (0xC5101D8D, 0), (0x7068D742, 0), (0xA2B41C3C, 0), (0x0A5F0620, 0), (0x85FFF0BD, 0), (0x8AA471C5, 0),
    (0xB4830056, 0),
]
CHANNELS = (0xA6B9E97A, 0xF0, (0xE4E4E4E4, 0xFFAA5500, 0))


def material(v, own):
    table = struct.pack('<BBHI', 1, len(PICTURES), 0, 0)
    table = bytearray(table)
    for i, name in enumerate(PICTURES):
        table += struct.pack('<II', name, 4 * i)
    values, at = bytearray(0x100), 0
    for n in NUMBERS:
        if n is None:
            at += 4
            continue
        name, *x = n
        table += struct.pack('<II', name, len(x) << 22 | at << 8 | 3)
        struct.pack_into(f'<{len(x)}f', values, at, *x)
        at += 4 * len(x)
    name, at, x = CHANNELS
    table += struct.pack('<II', name, len(x) << 22 | at << 8 | 3)
    struct.pack_into('<3I', values, at, *x)
    count = (len(table) - 8) // 8
    table[4] = count
    table[7] = 8
    t = v.add(table)
    # the numbers, then the pictures right behind them
    p = v.room(0x158)
    v.point(p, p + 8)
    v.d[p + 8:p + 0x108] = values
    v.point(p + 0x108, called(v, CHART))
    v.point(p + 0x108 + 8 * SHINE, called(v, MATTE))
    s = v.room(0x40)
    v.put(s, 'I4s', MATERIAL, b'atem')
    v.point(s + 8, p)
    v.point(s + 0x10, p + 0x108)
    v.point(s + 0x20, t)
    v.put(s + 0x3A, 'HBB', 0x158, 1, 0xFF)
    shaders = v.room(8)
    v.point(shaders, s)
    g = v.room(0x40)
    v.point(g + 8, own)
    v.point(g + 0x10, shaders)
    v.put(g + 0x18, 'HH', 1, 1)
    return g


SIDE, CELL, CHART, MATTE = 32, 8, 'lobo_chart', 'lobo_matte'
ORDER = 'xxyyyxyxyx'
NAMES = list(lobo.COLORS)
assert len(NAMES) <= (SIDE // CELL) ** 2


def spread(faces):
    """Where on the chart each corner of each face is: on its color, but never all on one point.

    From how the picture runs over a face the title takes which way the face lies. With all corners on one point it
    guesses, and what should be one clean color gets dark smudges.
    """
    n = SIDE // CELL
    flats = {}
    for k, (color, three, normal) in enumerate(faces):
        flats.setdefault((color, tuple(np.round(normal, 3))), []).append(k)
    out = [None] * len(faces)
    for (color, _), mine in flats.items():
        up = faces[mine[0]][2]
        along = np.cross((0.0, 0.0, 1.0) if abs(up[2]) < 0.9 else (0.0, 1.0, 0.0), up)
        along /= np.linalg.norm(along)
        across = np.cross(up, along)
        at = np.array([[(q @ along, -(q @ across)) for q in faces[k][1]] for k in mine])
        low, high = at.min((0, 1)), at.max((0, 1))
        i = NAMES.index(color)
        middle = np.array(((i % n + 0.5) / n, (i // n + 0.5) / n))
        # the middle half of the color, so that its neighbors never shine through
        at = middle + (at - (low + high) / 2) / (high - low).max() * 0.5 / n
        for k, uv in zip(mine, at):
            out[k] = uv
    return out


def color_at(x, y):
    return lobo.COLORS[NAMES[min(y // CELL * (SIDE // CELL) + x // CELL, len(NAMES) - 1)]]


def picture(v, p, name, color):
    """One picture of 32 x 32 pixels, in the one tile the title keeps it in."""
    pixels = bytearray(SIDE * SIDE * 4)
    for y in range(SIDE):
        for x in range(SIDE):
            left, at = {'x': x, 'y': y}, 0
            for bit, axis in enumerate(ORDER):
                at |= (left[axis] & 1) << bit
                left[axis] >>= 1
            pixels[4 * at:4 * at + 4] = bytes(color(x, y)) + b'\xff'
    data = p.add(pixels, 4096)
    label = v.room(0x20)
    v.d[label + 8:label + 8 + len(name)] = name.encode()
    t = v.room(0x70)
    v.put(t + 8, 'IHHQ', SIDE * SIDE, 4, 8, 0x980)
    v.put(t + 0x18, 'Q', DATA + data)
    v.point(t + 0x28, t + 0x50)
    v.point(t + 0x30, label)
    v.put(t + 0x38, 'HHHBBBBB', SIDE, SIDE, 1, 1, 29, 5, 0, 1)
    v.d[t + 0x43:t + 0x50] = bytes.fromhex('00000001000000000002000000')
    v.d[t + 0x60:t + 0x68] = bytes.fromhex('4102ffffffffffff')
    return t


def pictures(v, p):
    """A prop's own pictures: the color chart, a square of 8 x 8 pixels for each color, and how it takes the light.

    That one is green alone: rough all over. Any other way, his flat faces mirror each other in dark spots and streaks.
    """
    made = sorted((joaat(name), picture(v, p, name, color)) for name, color in ((CHART, color_at), (MATTE, lambda x, y: (0, 255, 0))))
    n = len(made)
    pointers = v.room(8 * n)
    for i, (_, t) in enumerate(made):
        v.point(pointers + 8 * i, t)
    d = v.room(0x40)
    v.put(d + 0x18, 'Q', 1)
    v.point(d + 0x20, v.add(struct.pack(f'<{n}I', *(h for h, _ in made))))
    v.put(d + 0x28, 'HH', n, n)
    v.point(d + 0x30, pointers)
    v.put(d + 0x38, 'HH', n, n)
    return d


def called(v, text):
    """What a material has for a picture: its name, by which the title looks in the prop's own pictures too."""
    name = v.add(struct.pack('<QQ', 6, joaat(text)))
    t = v.room(0x50)
    v.put(t + 0x10, 'Q', 0x980)
    v.point(t + 0x30, name)
    v.put(t + 0x38, 'QQ', 0x1000100000000, 0x10000000100FF)
    return t


def flat(n):
    """A direction in 32 bits: its place on an unfolded octahedron."""
    n = n / np.abs(n).sum()
    x, y = n[0], n[1]
    if n[2] < 0:
        x, y = (1 - abs(y)) * (1 if x >= 0 else -1), (1 - abs(x)) * (1 if y >= 0 else -1)
    q = [round((c + 1) / 2 * 1023) for c in (x, y)]
    return 0xC0000000 | q[1] << 10 | q[0]


def buffer(v, data, units, low, kind, more=0):
    b = v.room(0x50)
    v.put(b + 8, 'IHHQ', units, 4, low, kind)
    v.put(b + 0x18, 'Q', DATA + data)
    held = v.room(0x20)
    v.d[held + 0x10:held + 0x18] = bytes.fromhex('1402ffffffffffff')
    v.point(b + 0x28, held)
    if more:
        v.point(b + 0x40, more)
    return b


# The four kinds of data of a point: slot, bytes, format, and its word in the data's head with that word's code.
STREAMS = [(0, 8, 0x10, 0, 0x42), (4, 4, 0x29, 2, 0x21), (24, 4, 0x1C, 1, 0x26), (28, 4, 0x26, 3, 0x28)]


def points(v, p, where, normals, uvs):
    n = len(where)
    low, high = where.min(0), where.max(0)
    steps = np.maximum(high - low, 1e-3) / np.array([0xFFFFFF, 0xFFFFFF, 0xFFFF])
    kinds = {0: b'', 4: b'', 24: b'\xff\x00\xff\xff' * n, 28: b''}
    for q, m, uv in zip(where, normals, uvs):
        a, b, c = (int(round(x)) for x in (q - low) / steps)
        kinds[0] += struct.pack('<Q', c << 48 | (b >> 8) << 32 | a << 8 | b & 0xFF)
        kinds[4] += struct.pack('<I', flat(m))
        kinds[28] += struct.pack('<hh', *(round(x * 8192) for x in uv))
    decl, data = bytearray(0x140), bytearray(0x80)
    struct.pack_into('<52I', decl, 0, *[0x80] * 52)
    words = [0] * 24
    words[23] = 0x200
    for slot, size, form, word, code in STREAMS:
        at = len(data)
        data += kinds[slot]
        struct.pack_into('<I', decl, 4 * slot, at)
        decl[0xD0 + slot], decl[0x104 + slot] = size, form
        words[word] = at // 2 << 8 | code
    struct.pack_into('<24I', data, 0, *words)
    struct.pack_into('<3fI3ff', data, 0x60, *low, 2, *steps, 4.0)
    struct.pack_into('<I', decl, 0x138, n << 10 | 4 * sum(s[1] for s in STREAMS) + 1)
    d = v.add(decl)
    return buffer(v, p.add(data), len(data) // 4, 9, 0x1601, d)


def clusters(v, p, triangles, reach):
    """The triangles in clusters of up to 128 points and 128 triangles, none of which is ever left out."""
    groups, seen = [[]], {}
    for t in triangles:
        fresh = [i for i in dict.fromkeys(t) if i not in seen]
        if len(seen) + len(fresh) > 128 or len(groups[-1]) == 128:
            groups.append([])
            seen = {}
        for i in t:
            seen.setdefault(i, len(seen))
        groups[-1].append((t, [seen[i] for i in t], list(seen)))
    # seen as a ball around the middle, with room for the middle's own rounding
    ball = np.float16(reach + 0.1).tobytes()
    heads, words, refs = b'', b'', []
    for k, g in enumerate(groups):
        used = g[-1][2]
        heads += struct.pack('<H', (len(g) - 1) << 7 | len(used) - 1) + ball
        heads += struct.pack('<HH', len(refs), len(words) // 4) + bytes.fromhex('fff77f00ff070000')
        words += b''.join(struct.pack('<I', k << 21 | c[2] << 14 | c[1] << 7 | c[0]) for _, c, _ in g)
        refs += used
    data = struct.pack('<HHII', len(groups), 0x8000, len(triangles), len(refs)) + heads + words
    data += struct.pack(f'<{len(refs)}H', *refs)
    data += bytes(-len(data) % 16)
    b = buffer(v, p.add(data), len(data) // 4, 8, 0x1380)
    m = v.room(0x30)
    v.point(m, b)
    v.put(m + 8, 'HHI', len(groups), len(triangles), len(refs) << 8)
    return m


def prop(name, faces):
    """A whole prop file: `faces` are (color, three points, normal)."""
    seen, where, normals, uvs, triangles, area = {}, [], [], [], [], 0.0
    faces = list(faces)
    for (color, three, n), uv in zip(faces, spread(faces)):
        turn = np.cross(three[1] - three[0], three[2] - three[0])
        area += np.linalg.norm(turn) / 2
        if turn @ n < 0:
            three, uv = three[::-1], uv[::-1]
        t = []
        for q, u in zip(three, uv):
            key = (color, tuple(np.round(q, 6)), tuple(np.round(n, 3)))
            if key not in seen:
                seen[key] = len(where)
                where.append(q)
                normals.append(n)
                uvs.append(u)
            t.append(seen[key])
        if len(set(t)) == 3:
            triangles.append(t)
    where = np.array(where)
    low, high = where.min(0), where.max(0)
    middle, radius = (low + high) / 2, np.linalg.norm(high - low) / 2
    v, p = Block(STRUCTURES), Block(DATA)
    d = v.room(0xE0)
    v.point(d + 8, v.add(bytes(8) + bytes([1, 1]) + bytes(22)))
    v.point(d + 0x10, material(v, pictures(v, p)))
    v.put(d + 0x20, '4f', *middle, radius)
    v.put(d + 0x30, '3fI3fI', *low, 0, *high, 0)
    v.put(d + 0x70, '4f', *[9998.0] * 4)
    v.put(d + 0x80, 'I', 0xFF01)
    v.point(d + 0xA8, v.add(f'{name}.#dr'.encode() + b'\0'))
    v.put(d + 0xB8, 'I', 0x103)

    g = v.room(0x60)
    v.point(g + 8, points(v, p, where, normals, uvs))
    v.put(g + 0x30, 'Q', joaat(name) << 32 | joaat(name[::-1]) & 0xFFFFFF00)
    v.point(g + 0x40, clusters(v, p, triangles, np.linalg.norm(where, axis=1).max()))
    pieces = v.room(8)
    v.point(pieces, g)
    m = v.room(0x40)
    v.point(m + 8, pieces)
    v.put(m + 0x10, 'HHHH', 1, 1, 0, 1)
    v.point(m + 0x18, v.add(struct.pack('<8f', *low, low[0], *high, high[0])))
    v.point(m + 0x20, v.room(0x10))
    v.d[m + 0x30:m + 0x38] = bytes.fromhex('00240000ff020100')
    models = v.room(8)
    v.point(models, m)
    level = v.room(0x10)
    v.point(level, models)
    v.put(level + 8, 'HH', 1, 1)
    v.point(d + 0x50, level)

    e = v.room(0x70)
    v.point(d + 0xB0, e)
    box = struct.pack('<8f', *low, 0, *high, 0) + struct.pack('<12f', 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)
    for at, data, count in ((0, struct.pack('<4f', area, 0, 0, 0), 4), (0x10, struct.pack('<4I', 0x10000, 0, 0, 0), 1), (0x20, struct.pack('<4I', 0x10000, 0, 0, 0), 1), (0x30, struct.pack('<4I', 0x10000, 0, 0, 0), 1), (0x40, box, 1)):
        v.point(e + at, v.add(data))
        v.put(e + at + 8, 'HH', count, count)
    a, b = v.ends(), p.ends()
    print(f'{name:12} {len(where):4} points {len(triangles):4} triangles {len(a) + len(b):6} bytes')
    return b'RSC8' + struct.pack('<BBHII', 0xB1, 0x1F, 0, len(a) | 0xB, len(b) | 1) + a + b, (low, high, middle, radius)


# What the title's records of props are made of: member, place, kind (and what it is of).
RECORD = [
    (0x8BFB6095, 0x08, 0x54F, 0), (0x3594390A, 0x10, 0x24F, 0), (0x4101BA4D, 0x18, 0x64F, 0), (0x99D56B7B, 0x20, 0x34F, 0),
    (0xD76AC020, 0x28, 0x74F, 0), (0xC067A638, 0x30, 0x17, 0), (0xBF74DFA7, 0x38, 0x21, 0), (0x6C1523E4, 0x3C, 0x15, 0),
    (0xD9EF8236, 0x40, 0x32, 0), (0xE78AA618, 0x4C, 0x32, 0), (0xD61872FF, 0x58, 0x32, 0), (0x82E8C5DE, 0x64, 0x21, 0),
    (0x67D26872, 0x68, 0x15, 0), (0x8F215E15, 0x6C, 0x15, 0), (0xAD5D5B4C, 0x70, 0x21, 0), (0x66D9CB52, 0x74, 0x4A, 0),
    (0xE6E17F14, 0x78, 0x4A, 0), (0x19471791, 0x7C, 0x4A, 0), (0xD3C717FC, 0x80, 0x4A, 0), (0x069004B2, 0x84, 0x62, 0x76BAF7C7),
    (0x9A77C7C5, 0x88, 0x4A, 0), (0x96B4753E, 0x8C, 0x4A, 0), (0x100, 0, 7, 0), (0xF17E7F28, 0x90, 0x160052, 0),
    (0x9A7B6E6D, 0xA0, 0x17, 0), (0x1B60404D, 0xA8, 8, 0), (0x07D164A8, 0xB0, 0x62, 0x079525DA),
]
ROOT = [
    (0x100, 0, 7, 0), (0xF17E7F28, 0x08, 0x52, 0), (0x100, 0, 7, 0), (0x018A3B1B, 0x18, 0x20052, 0), (0xE6E17F14, 0x28, 0x4A, 0),
    (0x100, 0, 0x4A, 0), (0x3C6F8844, 0x30, 0x50052, 0), (0x100, 0, 5, 0x46AD6DFF), (0x65E9D4EB, 0x40, 0x70052, 0),
]
CHOICES = [
    (0x76BAF7C7, 0x5D19BE6B, list(enumerate([0x0B4F1FED, 0x22097FE7, 0x07C0CB71, 0x5E2F6A14, 0xF8051E71]))),
    (0x079525DA, 0xB80EC510, list(enumerate([0x9B931532, 0xAD1EED63, 0x19341C87, 0x7CD164E4, 0x70069A13, 0x2BE5C1FB, 0x65D4F74A, 0x830170E5]))),
]


def name64(text):
    """The title's 64-bit name of a file: the low half of MurmurHash3 x64_128 of its name."""
    whole, one, two = (1 << 64) - 1, 0x87C37B91114253D5, 0x4CF5AD432745937F
    turn = lambda x, n: (x << n | x >> 64 - n) & whole
    data, h1, h2 = text.lower().encode(), 0, 0
    first = lambda k: turn(k * one & whole, 31) * two & whole
    second = lambda k: turn(k * two & whole, 33) * one & whole
    for i in range(0, len(data) // 16 * 16, 16):
        k1, k2 = struct.unpack_from('<QQ', data, i)
        h1 = ((turn(h1 ^ first(k1), 27) + h2) * 5 + 0x52DCE729) & whole
        h2 = ((turn(h2 ^ second(k2), 31) + h1) * 5 + 0x38495AB5) & whole
    left = data[len(data) // 16 * 16:].ljust(16, b'\0')
    k1, k2 = struct.unpack('<QQ', left)
    h2, h1 = h2 ^ second(k2) ^ len(data), h1 ^ first(k1) ^ len(data)

    def last(k):
        k = (k ^ k >> 33) * 0xFF51AFD7ED558CCD & whole
        k = (k ^ k >> 33) * 0xC4CEB9FE1A85EC53 & whole
        return k ^ k >> 33

    h1 = (h1 + h2) & whole
    h2 = (h2 + h1) & whole
    return (last(h1) + last(h2)) & whole


# What the title's movable props have here: without it the picture smears where they move.
MOVES = 0x1120000


def types(props):
    """The file that tells the title of the props: their names, how large they are and how far off they are drawn."""
    v = Block(STRUCTURES)
    v.room(0x60)
    records = v.room(0xB8 * len(props))
    for i, (name, (low, high, middle, radius)) in enumerate(props):
        r, short, long = records + 0xB8 * i, joaat(name), name64(name)
        v.put(r + 8, 'Q', long)
        v.put(r + 0x20, 'Q', long)
        v.put(r + 0x30, 'I', MOVES)
        v.put(r + 0x38, 'f', 120.0)
        v.put(r + 0x40, '3f3f3ff', *low, *high, *middle, radius)
        v.put(r + 0x68, 'IIf', MOVES, 16, 11.0)
        v.put(r + 0x74, 'II', short, short)
        v.put(r + 0x80, 'III', short, 2, short)
        v.put(r + 0xA0, 'QQI', long ^ short, long ^ short, 1)
    top = v.room(0x50)
    v.put(top + 0x18, 'QHH', 2, len(props), len(props))
    pointers = v.add(struct.pack(f'<{len(props)}Q', *[0xB8 * i << 20 | 3 for i in range(len(props))]))
    regions = v.room(0x30)
    for i, (kind, size, at) in enumerate(((0xD98BB561, 0x50, top), (7, 8 * len(props), pointers), (0x82D6FC83, 0xB8 * len(props), records))):
        v.put(regions + 16 * i, 'II', kind, size)
        v.point(regions + 16 * i + 8, at)
    kinds = v.room(0x40)
    for i, (name, key, size, of) in enumerate(((0xD98BB561, 0x5F69E035, 0x50, ROOT), (0x82D6FC83, 0x5EA0EAC2, 0xB8, RECORD))):
        members = v.add(b''.join(struct.pack('<4I', *m) for m in of))
        v.put(kinds + 32 * i, 'III', name, key, 0x300)
        v.point(kinds + 32 * i + 16, members)
        v.put(kinds + 32 * i + 24, 'IHH', size, 0, len(of))
    choices = v.room(0x30)
    for i, (name, key, of) in enumerate(CHOICES):
        values = v.add(b''.join(struct.pack('<QQ', k, x) for k, x in of))
        v.put(choices + 24 * i, 'II', name, key)
        v.point(choices + 24 * i + 8, values)
        v.put(choices + 24 * i + 16, 'I', len(of))
    v.point(8, v.add(bytes(8) + bytes([1, 0]) + bytes(22)))
    v.d[0x10:0x18] = b'0DRP\x7a\0\0\0'
    v.put(0x20, 'Q', 1)
    for at, to in ((0x28, kinds), (0x30, choices), (0x38, regions), (0x40, v.room(0x10)), (0x50, v.add(struct.pack('<IQQ', 1, name64('lobo'), name64('claus'))))):
        v.point(at, to)
    v.put(0x48, 'HHHH', 2, 2, 3, 0)
    a = v.ends()
    return b'RSC8' + struct.pack('<BBHII', 0x03, 0x1F, 0, len(a), 3) + a


# Each piece, the parts of the sculpture in it, and what it turns about.
HIP, SHOULDER, NECK = (0.066, -0.010, -0.215), (0.098, 0.027, 0.125), (0.0, 0.020, 0.135)
PIECES = {
    'body': (('body', 'tail'), (0, 0, 0)),
    'head': (('head', 'hat'), NECK),
    'tip': (('tip',), lobo.TIP_AT),
    'wing_l': (('flipper_l',), (-SHOULDER[0], *SHOULDER[1:])),
    'wing_r': (('flipper_r',), SHOULDER),
    'foot_l': (('foot_l', 'leg_l'), (-HIP[0], *HIP[1:])),
    'foot_r': (('foot_r', 'leg_r'), HIP),
}


def bulb(color, middle, radius, turns=10):
    """What fills the bend of his hat, so that nobody looks into it."""
    c, r = np.array(middle), np.array(radius)
    ring = lambda a: [c + r * (np.cos(t) * np.cos(a), np.sin(t) * np.cos(a), np.sin(a)) for t in np.arange(turns) * 2 * np.pi / turns]
    rings = [ring(a) for a in np.radians((-80, -35, 0, 35, 80))]
    for low, high in zip(rings, rings[1:]):
        for i in range(turns):
            j = (i + 1) % turns
            for t in ((low[i], low[j], high[j]), (low[i], high[j], high[i])):
                t = np.array(t)
                n = np.cross(t[1] - t[0], t[2] - t[0])
                yield color, t, n / np.linalg.norm(n)


def collar(faces, about, up):
    """What closes the neck when he moves his head: from the edge the body and the head share, on into the other of the two."""
    parts = [{tuple(q.round(4)) for _, part, three, _ in faces if part == p for q in three} for p in ('body', 'head')]
    edge = np.array([q for q in parts[0] & parts[1] if q[2] > 0.1]) - about
    edge = edge[np.argsort(np.arctan2(edge[:, 1], edge[:, 0]))]
    rings = [edge]
    for wide, high in ((0.93, 0.035), (0.72, 0.065), (0.0, 0.075)):
        ring = edge * (wide, wide, 1)
        far = np.linalg.norm(ring[:, :2], axis=1, keepdims=True)
        # no farther out than his sides, or it would show there when he looks around
        ring[:, :2] *= np.minimum(1, 0.092 / np.maximum(far, 1e-6))
        ring[:, 2] = ring[:, 2] * wide + (high if up else -high)
        rings.append(ring)
    for low, high in zip(rings, rings[1:]):
        for i in range(len(edge)):
            j = (i + 1) % len(edge)
            for t in ((low[i], low[j], high[j]), (low[i], high[j], high[i])):
                t = np.array(t)
                n = np.cross(t[1] - t[0], t[2] - t[0])
                if np.linalg.norm(n) > 1e-9:
                    n = n / np.linalg.norm(n)
                    yield 'black', t, n if n @ (t.mean(0) - (0, 0, edge[:, 2].mean())) > 0 else -n


def main(out):
    os.makedirs(out, exist_ok=True)
    made = []

    def write(name, faces):
        data, box = prop(name, faces)
        open(f'{out}/{name}.zdr', 'wb').write(data)
        made.append((name, box))

    faces = list(lobo.build(santa=True, vi='belly').triangles())
    for piece, (parts, about) in PIECES.items():
        mine = [(c, p - about, n) for c, part, p, n in faces if part in parts]
        if piece == 'body':
            mine += collar(faces, about, up=True)
        if piece == 'head':
            mine += collar(faces, about, up=False)
        if piece == 'tip':
            mine += bulb('red', (0, 0, 0), (0.039, 0.036, 0.039))
        write(f'lobo_claus_{piece}', mine)
    # the others in one piece, but for their wings: those are the same as his
    write('pengu_claus', [(c, p, n) for c, part, p, n in lobo.build().triangles() if not part.startswith('flipper')])
    open(f'{out}/lobo_claus.ztyp', 'wb').write(types(made))
    for name, _ in made:
        print(f'{name:18} {name64(name):#018x}')
    beak = max((p for c, part, three, _ in faces if part == 'head' and c == 'orange' for p in three), key=lambda p: p[1])
    print('beak, from the neck', (beak - NECK).round(3))


if __name__ == '__main__':
    main(sys.argv[1])
