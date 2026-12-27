"""Larger than Life space-time volumes in which several rules take turns
(rulesets/larger_than_life.py).

A 2D LtL rule run from a soup and stacked in time mostly dies, boils, or settles into
a still pattern that extrudes into vertical prisms.  Letting 2-3 rules take turns on
the same lattice keeps many more draws moving (in screens of 300-400 random draws,
about three times as many mixes as single rules stayed lively), and each switch shows
in the volume: stacked caps, slabs, overhangs, leaning plumes, a change of texture at
each band.

Draws (for scripts/search_ltl.py):
  draw_window  a window of one of the given kinds, radius 2-8 (a 'moore' window
               sometimes a rectangle), off centre if asked
  draw_rule    birth and survival ranges as fractions of the window's size, from one
               of three regions of rule space: 'bugs' (narrow birth around a third
               full, survival wider: Bosco-like moving blobs), 'majority' (both from
               about half up: smoothing, coarsening) or 'wide' (anywhere)
  draw_schedule  alternate, blocks of 2-16, uneven turns of 1-12 each, or strata
  lively       a run's late half: density 0.02-0.6 and 0.2-15% of cells changing per
               step (not dead, not frozen into prisms, not boiling)

BORDERS names the boundaries mixes are compared under (wrap, dead, live, mirror,
tube, noise, flicker); `run` takes a name or any boundary.

EXEMPLARS are liked mixes stored as exact data; `build(name)` makes one.  Their runs:
a soup of density `soup` from default_rng(seed) on a wrapping n x n lattice, `skip`
hidden steps (the soup itself is not shown), then `steps` steps stacked.
"""
import numpy as np

from ..rulesets import larger_than_life as ltl
from ..rulesets.boundaries import Constant, Edges, Mirror, Noise, Pattern, Wrap


def soup(n, p, seed):
    """Each cell alive with probability p, from default_rng(seed): uint8 (n, n)."""
    return (np.random.default_rng(seed).random((n, n)) < p).astype(np.uint8)


def draw_window(rng, kinds=('moore', 'von_neumann', 'circle'), offset=0.0, shift=(0.0, 0.5)):
    """A random window: one of `kinds`, radius 2-8.  A 'moore' window is a rectangle
    (two radii) one time in four.  With probability `offset` the window is moved off
    centre: along one axis (either) by `shift` = (lo, hi) times its radius there, either
    way, and along the other by anything up to hi times its radius.  lo above 1 puts
    the cell outside its own window, which then reads a patch some way off."""
    kind = str(rng.choice(list(kinds)))
    r = int(rng.integers(2, 9))
    radius = (r, int(rng.integers(1, 9))) if kind == 'moore' and rng.random() < 0.25 else r
    inner = int(rng.integers(1, max(2, r - 1))) if kind in ('frame', 'ring') else None
    moved = (0, 0)
    if rng.random() < offset:
        lo, hi = shift
        radii = (radius, radius) if np.isscalar(radius) else radius
        axis = int(rng.integers(2))
        far = max(1, int(round(rng.uniform(lo, hi) * radii[axis]))) * int(rng.choice([-1, 1]))
        span = int(round(hi * radii[1 - axis]))
        other = int(rng.integers(-span, span + 1))
        moved = (far, other) if axis == 0 else (other, far)
    return ltl.Window(kind, radius, True, moved, inner)


def draw_rule(rng, window, states=(2,)):
    """A random rule on `window` (module docstring, Draws); `states` are the numbers
    of states to choose from (2: plain LtL)."""
    N = window.size
    region = rng.choice(['bugs', 'majority', 'wide'], p=[0.35, 0.2, 0.45])
    if region == 'bugs':
        b1 = rng.uniform(0.22, 0.36)
        b2 = b1 + rng.uniform(0.03, 0.12)
        s1 = rng.uniform(0.18, b1 + 0.02)
        s2 = rng.uniform(0.45, 0.65)
    elif region == 'majority':
        b1 = rng.uniform(0.45, 0.6)
        b2 = rng.uniform(0.75, 1.0)
        s1 = rng.uniform(0.35, b1)
        s2 = rng.uniform(0.85, 1.0)
    else:
        b1 = rng.uniform(0.1, 0.6)
        b2 = b1 + rng.uniform(0.02, 0.3)
        s1 = rng.uniform(0.05, 0.6)
        s2 = s1 + rng.uniform(0.05, 0.5)
    birth = ((int(b1 * N), int(b2 * N)),)
    survive = ((int(s1 * N), int(s2 * N)),)
    return ltl.Rule(window, birth, survive, int(rng.choice(list(states))))


def draw_schedule(rng, k):
    kind = str(rng.choice(['alternate', 'blocks', 'blocks', 'uneven', 'strata']))
    if kind == 'alternate':
        return ltl.Schedule.alternate(k)
    if kind == 'blocks':
        return ltl.Schedule.blocks(k, int(rng.integers(2, 17)))
    if kind == 'uneven':
        return ltl.Schedule('cycle', tuple(int(rng.integers(1, 13)) for _ in range(k)))
    return ltl.Schedule.strata(k)


def lively(vol):
    """(density, change, passes) of a space-time volume's late half."""
    late = vol[..., vol.shape[-1] // 2:]
    density = float(late.mean())
    change = float((late[..., 1:] != late[..., :-1]).mean())
    return density, change, 0.02 <= density <= 0.6 and 0.002 <= change <= 0.15


def to_json(rule):
    """A rule as JSON-ready data that `from_json` rebuilds exactly (any window)."""
    w = rule.window
    return {'window': {'kind': w.kind, 'r': list(w.r) if not np.isscalar(w.r) else w.r, 'middle': w.middle,
                       'offset': list(w.offset), 'inner': w.inner, 'cells': [list(c) for c in w.cells]},
            'birth': [list(b) for b in rule.birth], 'survive': [list(s) for s in rule.survive],
            'states': rule.states}


def from_json(d):
    w = d['window']
    window = ltl.Window(w['kind'], tuple(w['r']) if isinstance(w['r'], list) else w['r'], w['middle'],
                        tuple(w['offset']), w['inner'], tuple(tuple(c) for c in w['cells']))
    return ltl.Rule(window, tuple(map(tuple, d['birth'])), tuple(map(tuple, d['survive'])), d['states'])


def short(rule):
    """A short caption: 'R4 circle B38-67 S32-68 C6 +(0,2)'."""
    w = rule.window
    r = w.r if np.isscalar(w.r) else 'x'.join(map(str, w.r))
    ranges = lambda rs: ','.join(f'{lo}-{hi}' if hi != lo else f'{lo}' for lo, hi in rs)    # noqa: E731
    out = f"R{r} {w.kind}{f' /{w.inner}' if w.inner is not None else ''} B{ranges(rule.birth)} S{ranges(rule.survive)}"
    out += f' C{rule.states}' if rule.states > 2 else ''
    return out + (f' +{tuple(w.offset)}' if tuple(w.offset) != (0, 0) else '')


def run(rules, schedule, n, steps, p, seed, skip=10, boundary='wrap'):
    """The space-time volume bool [rows, cols, time] of a mix from a soup; `boundary`
    is a BORDERS name or any boundary (boundaries.py)."""
    rules = [ltl.parse(r) if isinstance(r, str) else r for r in rules]
    if not isinstance(schedule, ltl.Schedule):
        schedule = ltl.Schedule(schedule[0], tuple(schedule[1]))
    boundary = BORDERS[boundary] if isinstance(boundary, str) else boundary
    return ltl.spacetime(rules, schedule, soup(n, p, seed), steps, skip, boundary)


# What lies beyond the lattice's edges (boundaries.py), by name.  The live cells
# beyond an edge are counted like any others; nothing beyond an edge is stepped.
BORDERS = {
    'wrap': Wrap(),                                         # a torus (the default)
    'dead': Constant(0),                                    # empty all round
    'live': Constant(1),                                    # alive all round
    'mirror': Mirror(),                                     # the lattice reflected at each edge
    'tube': Edges(Wrap(), Constant(0)),                     # rows wrap, the left and right edges empty
    'noise': Pattern(Noise(0.3, 1)),                        # a fixed 30% live noise all round
    'flicker': Pattern(Noise(0.3, 1, every=1)),             # that noise redrawn every step
}


# Liked mixes (screen mix1, 2026-10-24): circle and diamond windows and Generations
# rules among them.
EXEMPLARS = {
    'mix1_000': dict(rules=['R4,C0,M1,S10..20,B10..15,NN', 'R7,C0,M1,S49..95,B60..78,NC'],
                     schedule=('cycle', (6, 5)), soup=0.23, seed=0),
    'mix1_029': dict(rules=['R4,C0,M1,S32..68,B38..67,NC', 'R3,C6,M1,S13..32,B17..30,NC'],
                     schedule=('strata', (1, 1)), soup=0.51, seed=29),
    'mix1_039': dict(rules=['R2,C0,M1,S8..18,B4..5,NM', 'R8,C0,M1,S44..69,B43..53,NN'],
                     schedule=('cycle', (13, 13)), soup=0.3, seed=39),
    'mix1_041': dict(rules=['R5,C0,M1,S20..53,B21..27,NC', 'R3,C0,M1,S11..20,B8..10,NN'],
                     schedule=('cycle', (10, 7)), soup=0.55, seed=41),
    'mix1_045': dict(rules=['R3,C6,M1,S13..32,B17..30,NC', 'R6,C0,M1,S32..65,B35..43,NC'],
                     schedule=('cycle', (7, 7)), soup=0.36, seed=45),
    'mix1_052': dict(rules=['R3,C6,M1,S13..32,B17..30,NC', 'R4,C0,M1,S32..68,B38..67,NC',
                            'R5,C4,M1,S70..78,B59..68,NM'],
                     schedule=('strata', (1, 1, 1)), soup=0.34, seed=52),
    'mix1_146': dict(rules=['R3,C0,M1,S5..14,B6..9,NN', 'R6,C4,M1,S40..76,B47..70,NN'],
                     schedule=('cycle', (10, 10)), soup=0.54, seed=146),
    'mix1_261': dict(rules=['R3,C6,M1,S13..32,B17..30,NC', 'R7,C5,M1,S74..166,B82..153,NC'],
                     schedule=('cycle', (7, 7)), soup=0.4, seed=261),
}
for _e in EXEMPLARS.values():
    _e.update(n=128, steps=128, skip=10)


def build(name, boundary='wrap'):
    """An exemplar's volume, bool [rows, cols, time] (liked under 'wrap')."""
    e = EXEMPLARS[name]
    return run(e['rules'], e['schedule'], e['n'], e['steps'], e['soup'], e['seed'], e['skip'], boundary)
