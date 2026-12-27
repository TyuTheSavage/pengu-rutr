"""His voice, made from two calls of a real penguin (model/birds, CC0), and his bells and wings, which are made up.

    python3 model/voice.py          writes sounds/*.wav (44.1 kHz, one channel, 16 bits)
"""
import os
import subprocess
import wave

import numpy as np

RATE = 44100
HERE = os.path.dirname(os.path.abspath(__file__))
# how high the penguin calls, in Hz
PITCH = 262.0
rng = np.random.default_rng(6)


def curve(points, n):
    """A line through (part of the time, value)."""
    x, y = zip(*points)
    return np.interp(np.linspace(0, 1, n), x, y)


def recording(name):
    """The call without the wind below it and the quiet around it."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', os.path.join(HERE, 'birds', name + '.flac'), '-ac', '1', '-ar', str(RATE), '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(float)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    x = np.fft.irfft(np.fft.rfft(x) * np.clip((f - 120) / 80, 0, 1), len(x))
    loud = np.sqrt(np.convolve(x * x, np.ones(441) / 441, 'same'))
    there = np.flatnonzero(loud > loud.max() * 0.05)
    return level(x[there[0]:there[-1]], 1.0)


CALLS = None


def call(which, high, gain=1.0, long=None, soft=0.0, start=0.0):
    """The penguin, `high` times as high and as fast (or a curve of that), cut off after `long` seconds."""
    global CALLS
    CALLS = CALLS or [recording('penguin_01'), recording('penguin_02')]
    x = CALLS[which]
    high = high if isinstance(high, tuple) else ((0, high), (1, high))
    top = max(h for _, h in high)
    # what would fold back is taken out, and what sits between two samples is found on a line four times as fine
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    limit = min(0.47 * RATE / top, 20000 * (1 - soft) + 1100 * soft)
    spectrum = np.fft.rfft(x) * np.clip((limit * 1.1 - f) / (limit * 0.1), 0, 1)
    fine = np.fft.irfft(np.pad(spectrum, (0, len(x) * 2 + 1 - len(spectrum))), len(x) * 4) * 4
    speed = curve(high, int(len(x) / min(h for _, h in high)))
    at = start * len(x) + np.cumsum(speed)
    out = np.interp(at[at < len(x) - 1] * 4, np.arange(len(fine)), fine)
    if long:
        out = out[: int(long * RATE)]
    edge = min(int(0.03 * RATE), len(out) // 3)
    out[:edge // 3] *= np.linspace(0, 1, edge // 3)
    out[-edge:] *= np.linspace(1, 0, edge) ** 2
    return level(out, gain)


def level(x, top):
    return x * (top / max(np.abs(x).max(), 1e-9))


def noise(long, low, high, loud):
    n = int(long * RATE)
    f = np.fft.rfftfreq(n, 1 / RATE)
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * np.exp(-((np.log(np.maximum(f, 1) / np.sqrt(low * high)) / np.log(high / low)) ** 2) * 3), n)
    return level(x * curve(loud, n), 1.0)


def bell(long=0.28):
    """A shake of small bells."""
    t = np.arange(int(long * RATE)) / RATE
    out = np.zeros(len(t))
    for _ in range(5):
        start, f = rng.uniform(0, 0.035), rng.uniform(4300, 7200)
        s = np.maximum(t - start, 0)
        out += (t > start) * np.exp(-s * 22) * (np.sin(2 * np.pi * f * s) + 0.5 * np.sin(2 * np.pi * f * 1.52 * s))
    return level(out, 1.0)


def mix(long, *parts):
    out = np.zeros(int(long * RATE))
    for at, gain, x in parts:
        a = int(at * RATE)
        x = x[: len(out) - a]
        out[a : a + len(x)] += gain * x
    return out


def step():
    return noise(0.07, 120, 700, ((0, 1), (0.2, 0.6), (1, 0)))


def munch():
    """A dry cookie between two hard halves of a beak: one crack, and crumbs."""
    parts = [(0.0, 0.9, noise(0.035, 900, 4200, ((0, 1), (0.25, 0.35), (1, 0))))]
    for k in range(9):
        at = 0.03 + 0.022 * k + rng.uniform(0, 0.012)
        parts.append((at, rng.uniform(0.18, 0.5) * (1 - k / 12), noise(rng.uniform(0.010, 0.022), 1400, 5200, ((0, 1), (1, 0)))))
    return level(mix(0.32, *parts), 0.75)


def song():
    """Jingle Bells (James Pierpont, 1857), in time with his feet: 16 steps to the second line's end."""
    beat, e = 1 / 3.2, 329.63
    c, d, g = e * 2 ** (-4 / 12), e * 2 ** (-2 / 12), e * 2 ** (3 / 12)
    notes = [(0, e), (1, e), (2, e), (4, e), (5, e), (6, e), (8, e), (9, g), (10, c), (11.5, d), (12, e)]
    parts = []
    for i, (at, f) in enumerate(notes):
        off = rng.uniform(-0.012, 0.012)
        parts.append((beat * (1 + at) + off, rng.uniform(0.62, 0.75), call(i % 2, f / PITCH, long=beat * (0.55 if at == 11.5 else 1.3), start=0.12)))
    # the last note is a happy little run
    for k, h in enumerate((1.26, 1.34, 1.5)):
        parts.append((beat * (14.2 + 0.7 * k), 0.6, call(k % 2, h, long=0.22, start=0.15)))
    for k in range(18):
        parts.append((beat * k, 0.10 if k % 2 else 0.16, bell()))
        parts.append((beat * k, 0.16, step()))
    return mix(6.0, *parts)


SOUNDS = {
    'mep': lambda: call(0, ((0, 1.35), (0.4, 1.5), (1, 1.3)), 0.8, long=0.24, start=0.2),
    'wawek': lambda: mix(0.72, (0, 0.65, call(1, 1.25, long=0.2, start=0.15)), (0.23, 0.85, call(0, ((0, 1.2), (0.4, 1.42), (1, 1.15))))),
    'honk': lambda: mix(1.1, (0, 0.85, call(0, 0.98)), (0.52, 0.75, call(1, 1.04))),
    'coo': lambda: mix(3.0, (0.1, 0.42, call(1, ((0, 0.72), (1, 0.85)), soft=0.9)), (0.95, 0.42, call(0, ((0, 0.75), (1, 0.9)), soft=0.9)), (1.9, 0.5, call(1, ((0, 0.8), (0.6, 1.0), (1, 1.15)), soft=0.75))),
    'song': song,
    'huh': lambda: call(1, ((0, 1.05), (0.4, 1.15), (1, 1.75)), 0.8),
    'whee': lambda: mix(1.7, *((at, g, call(k % 2, h, long=0.34, start=0.12)) for k, (at, g, h) in enumerate(((0, 0.7, ((0, 1.2), (1, 1.5))), (0.27, 0.8, ((0, 1.45), (1, 1.7))), (0.52, 0.8, ((0, 1.65), (1, 1.85))), (0.76, 0.75, ((0, 1.7), (1, 1.6))), (1.02, 0.6, ((0, 1.55), (1, 1.3))), (1.3, 0.45, ((0, 1.3), (1, 1.1))))))),
    'flap': lambda: 0.5 * noise(0.20, 180, 1100, ((0, 0), (0.35, 1), (1, 0))),
    'plop': lambda: mix(0.6, (0, 0.55, noise(0.12, 60, 320, ((0, 1), (0.3, 0.5), (1, 0)))), (0.16, 0.7, call(1, 1.3, long=0.26, start=0.15))),
    'munch': munch,
    'hey': lambda: mix(1.0, *((0.27 * k, 0.85, call(k % 2, 1.3 + 0.1 * k, long=0.25, start=0.15)) for k in range(3))),
    'bells': lambda: level(mix(1.25, *((0.3 * k + rng.uniform(0, 0.012), 0.9 if k % 2 == 0 else 0.55, bell(0.34)) for k in range(4))), 0.5),
}

if __name__ == '__main__':
    to = os.path.join(HERE, '..', 'sounds')
    os.makedirs(to, exist_ok=True)
    for name, make in SOUNDS.items():
        x = np.clip(make(), -1, 1)
        with wave.open(os.path.join(to, name + '.wav'), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes((x * 32000).astype('<i2').tobytes())
        print(f'{name:6} {len(x) / RATE:.2f} s, top {np.abs(x).max():.2f}, mean {np.sqrt((x * x).mean()):.3f}')
