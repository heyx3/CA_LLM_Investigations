"""Larger than Life: outer-totalistic 2D rules on large windows, counted by FFT.

Larger than Life (LtL, Evans) is Life with a large neighbourhood.  A rule is

  window    which cells around a cell are counted, and how much each counts (`Window`)
  birth     count ranges in which an empty cell becomes alive
  survive   count ranges in which a live cell stays alive
  states    2: plain birth and survival.  More: Generations, as in the LtL notation's
            C: a live cell that fails to survive spends states - 2 steps refractory
            (not counted, cannot be born) before it is empty again

Bosco's rule, R5,C0,M1,S34..58,B34..45,NM in Golly's notation, counts the 11 x 11 box
around a cell, the cell itself included (M1): birth at 34-45, survival at 34-58.

Windows.  Offsets are (dy, dx), rows downwards; r is the radius.  The letter is the
neighbourhood's in LifeViewer's HROT notation, where it has one:

  moore        M  the (2r+1)^2 box; `r` may be (ry, rx) for a rectangle
  von_neumann  N  the diamond |dy| + |dx| <= r
  circle       C  dy^2 + dx^2 <= r^2 + r (within half a cell of radius r)
  euclidean    2  dy^2 + dx^2 <= r^2
  octagon         the box with its corners cut: |dy| + |dx| <= r + r // 2
  hexagon      H  |dy|, |dx|, |dy - dx| <= r: a hexagon on a hexagonal lattice drawn
                  sheared onto the square one
  cross        +  the row and column through the cell
  saltire      X  the two diagonals
  star         *  cross and saltire
  hash         #  the rows and columns one cell either side of the cell's own
  checker      B  the cells of the box an odd number of steps away (dy + dx odd)
  aligned      D  the cells of the box an even number of steps away (dy + dx even)
  gaussian     G  the box, each cell weighted (r + 1 - |dy|) * (r + 1 - |dx|)
  frame           the box less the box of radius `inner` (default r // 2)
  ring            the circle less the circle of radius `inner` (default r // 2)
  custom          `cells`: (dy, dx, weight) triples

`middle` says whether the cell itself is counted (M1 in the notation, the LtL default);
when it is, it counts 1 whatever the window's weights.
`offset` moves the whole window off centre by (dy, dx): a cell then reads a patch
beside it, so whatever the rule draws drifts the other way, a steady lean in a
space-time volume.

Counting.  A cell's count is the sum of the window's weights over the live cells
under it.  Done for every cell at once that is a correlation of the live lattice with
the window, and the convolution theorem turns it into a product of Fourier
transforms: the window, written into a lattice-sized array with each offset d at -d
(mod the lattice), is transformed once and kept; each step transforms the live
lattice, multiplies and transforms back.  The cost, n^2 log n per step, is the same
for every window whatever its radius or shape; the sums are rounded back to integers.
The transforms are real (half the spectrum: the other half is its conjugate) and in
single precision, about twice as fast as double; the error is far below the 0.5 that
rounding allows (around 1e-5 on a 512 x 512 lattice), and a lattice and window large
enough that a worst-case bound on it nears 0.25 are counted in double.  The
transform wraps
around, so the default boundary is a torus; any other boundary (boundaries.py) pads
the lattice by the window's reach first and keeps the inside.

Rules taking turns.  `spacetime` runs a list of rules under a `Schedule` saying which
runs at each step, and stacks the live cells into a volume [rows, cols, time].  The
lattice is shared.  A two-state rule has no refractory states, so when it runs every
refractory cell is empty (and may be born at once); a Generations rule ages the
refractory states it has, and a cell beyond its last one (left by a rule with more
states) is empty after the step.

Notation.  `parse` reads Golly's LtL and LifeViewer's HROT text (R, C, M, S, B, N;
ranges a..b or a-b, several ranges after one letter); `Rule.text` writes it back, with
N[...] for the windows that have no letter (it is for reading; parse does not take it).

All lattice functions act on the last two axes, so a stack (B, H, W) steps at once
under one rule.
"""
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import scipy.fft

from .boundaries import interior, is_wrap, pad

LETTERS = {'M': 'moore', 'N': 'von_neumann', 'C': 'circle', '2': 'euclidean', 'H': 'hexagon', '+': 'cross',
           'X': 'saltire', '*': 'star', '#': 'hash', 'B': 'checker', 'D': 'aligned', 'G': 'gaussian'}
KIND_LETTER = {kind: letter for letter, kind in LETTERS.items()}
KINDS = tuple(LETTERS.values()) + ('octagon', 'frame', 'ring', 'custom')


@dataclass(frozen=True)
class Window:
    """Which cells around a cell are counted (module docstring, Windows)."""
    kind: str = 'moore'
    r: object = 1                     # radius, or (ry, rx) for a 'moore' rectangle
    middle: bool = True               # count the cell itself
    offset: tuple = (0, 0)            # (dy, dx) the window is moved by
    inner: int | None = None          # the hole's radius, for 'frame' and 'ring'
    cells: tuple = ()                 # (dy, dx, weight) triples, for 'custom'

    def weights(self):
        """{(dy, dx): weight} of every counted cell, the offset applied."""
        if self.kind == 'custom':
            out = {(int(dy), int(dx)): int(w) for dy, dx, w in self.cells}
        else:
            out = self._shape()
        out.pop((0, 0), None)
        if self.middle:
            out[(0, 0)] = 1
        oy, ox = self.offset
        return {(dy + oy, dx + ox): w for (dy, dx), w in out.items() if w}

    def _shape(self):
        ry, rx = (self.r, self.r) if np.isscalar(self.r) else self.r
        if self.kind != 'moore' and ry != rx:
            raise ValueError(f"only 'moore' takes two radii, not {self.kind!r}")
        r = ry
        dy, dx = np.mgrid[-ry:ry + 1, -rx:rx + 1]
        ay, ax = np.abs(dy), np.abs(dx)
        d2 = dy ** 2 + dx ** 2
        inner = r // 2 if self.inner is None else self.inner
        masks = {
            'moore': np.ones_like(dy, bool),
            'von_neumann': ay + ax <= r,
            'circle': d2 <= r * r + r,
            'euclidean': d2 <= r * r,
            'octagon': ay + ax <= r + r // 2,
            'hexagon': np.abs(dy - dx) <= r,
            'cross': (dy == 0) | (dx == 0),
            'saltire': ay == ax,
            'star': (dy == 0) | (dx == 0) | (ay == ax),
            'hash': (ay == 1) | (ax == 1),
            'checker': (dy + dx) % 2 == 1,
            'aligned': (dy + dx) % 2 == 0,
            'gaussian': np.ones_like(dy, bool),
            'frame': np.maximum(ay, ax) > inner,
            'ring': (d2 <= r * r + r) & (d2 > inner * inner + inner),
        }
        if self.kind not in masks:
            raise ValueError(f'unknown window kind {self.kind!r}')
        w = masks[self.kind].astype(np.int64)
        if self.kind == 'gaussian':
            w = (r + 1 - ay) * (r + 1 - ax)
        return {(int(y), int(x)): int(v) for y, x, v in zip(dy.ravel(), dx.ravel(), w.ravel()) if v}

    @property
    def size(self):
        """The largest possible count: the sum of the weights."""
        return sum(self.weights().values())

    @property
    def reach(self):
        """How far from a cell the window reaches, per axis (dy, dx)."""
        w = self.weights()
        return (max(abs(dy) for dy, _ in w), max(abs(dx) for _, dx in w))

    @property
    def text(self):
        letter = KIND_LETTER.get(self.kind)
        plain = letter is not None and self.offset == (0, 0) and np.isscalar(self.r)
        if plain:
            return f'N{letter}'
        extra = [f'r={self.r}'] if not np.isscalar(self.r) else []
        if self.inner is not None:
            extra.append(f'inner={self.inner}')
        if tuple(self.offset) != (0, 0):
            extra.append(f'offset={tuple(self.offset)}')
        return f"N[{self.kind}{' ' if extra else ''}{' '.join(extra)}]"


@lru_cache(maxsize=256)
def _window_fft(window, shape):
    """(dtype, spectrum): the window written for an FFT correlation on a lattice of
    `shape` (H, W), transformed: weight w at offset d goes at -d, wrapped.  The dtype
    is float32 unless the worst-case rounding error of a single-precision count,
    eps log2(HW) sqrt(HW) |weights|, could reach 0.25."""
    k = np.zeros(shape)
    for (dy, dx), w in window.weights().items():
        k[(-dy) % shape[0], (-dx) % shape[1]] += w
    cells = shape[0] * shape[1]
    bound = np.finfo(np.float32).eps * np.log2(cells) * np.sqrt(cells) * np.linalg.norm(k)
    dtype = np.float32 if bound < 0.25 else np.float64
    return dtype, scipy.fft.rfft2(k.astype(dtype))


def counts(alive, window, boundary='wrap', t=0):
    """Each cell's count: the window's weights summed over the live cells under it.
    `alive` is bool or 0/1 (..., H, W); returns int32 of the same shape."""
    alive = np.asarray(alive)
    if is_wrap(boundary, 2):
        field_ = alive
        inside = None
    else:
        halo = window.reach
        field_ = pad(alive.astype(np.uint8), boundary, halo, ndim=2, t=t)
        inside = interior(field_, halo, ndim=2)
    shape = field_.shape[-2:]
    dtype, spectrum = _window_fft(window, shape)
    out = scipy.fft.irfft2(scipy.fft.rfft2(field_.astype(dtype)) * spectrum, s=shape)
    out = np.rint(out).astype(np.int32)
    return out if inside is None else out[inside]


def parse_ranges(text):
    """'34..45' or '2-3,5' -> ((34, 45),) or ((2, 3), (5, 5))."""
    out = []
    for part in filter(None, re.split(r'\s*,\s*', str(text).strip())):
        lo, _, hi = part.replace('..', '-').partition('-')
        out.append((int(lo), int(hi or lo)))
    return tuple(out)


def _ranges_text(ranges):
    return ','.join(f'{lo}..{hi}' if hi != lo else f'{lo}' for lo, hi in ranges)


@dataclass(frozen=True)
class Rule:
    """A Larger than Life rule (module docstring).  birth and survive are tuples of
    inclusive (lo, hi) count ranges, or text ('34..45', '2-3,5')."""
    window: Window = field(default_factory=Window)
    birth: tuple = ((3, 3),)
    survive: tuple = ((2, 3),)
    states: int = 2

    def __post_init__(self):
        for name in ('birth', 'survive'):
            value = getattr(self, name)
            if isinstance(value, str):
                value = parse_ranges(value)
            object.__setattr__(self, name, tuple((int(lo), int(hi)) for lo, hi in value))

    def tables(self):
        """(born, stays): bool lookup tables indexed by count, 0..window.size."""
        return _tables(self)

    @property
    def text(self):
        w = self.window
        r = w.r if np.isscalar(w.r) else max(w.r)
        return (f"R{r},C{self.states if self.states > 2 else 0},M{int(w.middle)},"
                f"S{_ranges_text(self.survive)},B{_ranges_text(self.birth)},{w.text}")


@lru_cache(maxsize=256)
def _tables(rule):
    top = rule.window.size
    born, stays = np.zeros(top + 1, bool), np.zeros(top + 1, bool)
    for table, ranges in ((born, rule.birth), (stays, rule.survive)):
        for lo, hi in ranges:
            table[max(lo, 0):min(hi, top) + 1] = True          # counts the window cannot reach do nothing
    return born, stays


def parse(text):
    """A Rule from Golly LtL or LifeViewer HROT text: 'R5,C0,M1,S34..58,B34..45,NM'.
    Fields: R radius, C states (0 or 2: two states), M 0/1 (count the cell itself),
    S and B count ranges, N the neighbourhood letter (LETTERS)."""
    fields, current = {}, None
    for token in filter(None, (s.strip() for s in text.split(','))):
        if token[0].isalpha():
            current, value = token[0].upper(), token[1:]
            fields[current] = [value] if value else []
        elif current is not None:
            fields[current].append(token)
        else:
            raise ValueError(f'cannot read {text!r}')
    r = int(fields.get('R', ['1'])[0])
    states = int(fields.get('C', ['0'])[0])
    middle = bool(int(fields.get('M', ['1'])[0]))
    kind = LETTERS[fields.get('N', ['M'])[0]]
    return Rule(Window(kind, r, middle), ','.join(fields.get('B', [])), ','.join(fields.get('S', [])),
                max(states, 2))


def step(states, rule, boundary='wrap', t=0):
    """One step of `rule` on uint8 states (..., H, W): 0 empty, 1 alive, 2.. refractory."""
    states = np.asarray(states, np.uint8)
    if rule.states == 2:
        states = (states == 1).astype(np.uint8)
    alive = states == 1
    n = counts(alive, rule.window, boundary, t)
    born, stays = rule.tables()
    n = np.clip(n, 0, len(born) - 1)
    new = np.zeros_like(states)
    new[(states == 0) & born[n]] = 1
    keep = alive & stays[n]
    new[keep] = 1
    if rule.states > 2:
        new[alive & ~keep] = 2
        ageing = (states >= 2) & (states < rule.states - 1)
        new[ageing] = states[ageing] + 1
    return new


@dataclass(frozen=True)
class Schedule:
    """Which of K rules runs at step t.

      cycle   rule j for lengths[j] steps, in turn, repeating: lengths (1, 1) is a
              different rule every step, (8, 8) blocks of 8, (6, 5) uneven turns
      strata  the run cut into len(lengths) bands of time, rule j in band j; the
              bands' lengths are in proportion to `lengths`
    """
    kind: str = 'cycle'
    lengths: tuple = (1,)

    @classmethod
    def alternate(cls, k):
        return cls('cycle', (1,) * k)

    @classmethod
    def blocks(cls, k, length):
        return cls('cycle', (int(length),) * k)

    @classmethod
    def strata(cls, k):
        return cls('strata', (1,) * k)

    def rule_at(self, t, total):
        """The rule index at step t of a run of `total` steps (hidden steps included)."""
        lengths = self.lengths
        if self.kind == 'cycle':
            t %= sum(lengths)
            for j, length in enumerate(lengths):
                if t < length:
                    return j
                t -= length
        if self.kind != 'strata':
            raise ValueError(f'unknown schedule kind {self.kind!r}')
        edges = np.cumsum(lengths) / sum(lengths) * total
        return int(min(len(lengths) - 1, np.searchsorted(edges, t, side='right')))

    @property
    def text(self):
        if self.kind == 'strata':
            return 'strata ' + '/'.join(map(str, self.lengths)) if len(set(self.lengths)) > 1 else 'strata'
        if set(self.lengths) == {1}:
            return 'alternate'
        if len(set(self.lengths)) == 1:
            return f'blocks of {self.lengths[0]}'
        return 'turns ' + '/'.join(map(str, self.lengths))


def spacetime(rules, schedule, start, steps, skip=0, boundary='wrap'):
    """Run `rules` under `schedule` from `start` (uint8 (H, W)); returns the live cells
    of `steps` steps after `skip` hidden ones as bool [rows, cols, time], time up.
    The schedule counts the hidden steps too (step 0 is the first one run)."""
    rules = list(rules)
    if not isinstance(schedule, Schedule):
        schedule = Schedule(*schedule)
    st = np.asarray(start, np.uint8)
    total = skip + steps
    vol = np.empty(st.shape + (steps,), bool)
    for t in range(total):
        if t >= skip:
            vol[..., t - skip] = st == 1
        st = step(st, rules[schedule.rule_at(t, total)], boundary, t)
    return vol
