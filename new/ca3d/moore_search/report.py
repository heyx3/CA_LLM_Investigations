"""Pictures of a rule database (search_rules.py report): one sheet per family, in
`folder`/families/.

    first rows    density (across) by compactness (down): a random rule from each cell
    other rows    each of the family's own parameters, low to high, with the others near typical

Each picture is one rule run alone, time upward, from the first step.  A 'friendly' row shows
the handover test instead, with its standing buildings, and 'regrowth' a sparse start.

Unstable rules are laid out by stability (across) and vigor (down) instead, and each rule is shown
twice, one picture above the other:

    flooded    from the middle of the densities it survives, with the half nearer the camera filled up
               partway through: that half collapses, and the other shows both what the rule does
               undisturbed and whether it grows back in
    ramp       the starting density rises from 0 on the far side to 1 on the near side, so that the
               densities it survives stand up as a band
"""
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..analysis.dynamics import Assay
from ..render3D import render, sheets
from ..rulesets import life
from ..rulesets.lattice import time_last
from . import families

COLUMNS, EDGE = 8, 64
JOBS = 6                                            # each process holds a few hundred MB
DENSITY = (0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6)    # where the columns begin, after the first,
STABILITY = (0.6, 0.65, 0.7, 0.75, 0.8, 0.84, 0.88)             # and for unstable
COMPACTNESS = ((-1, 0.1), (0.1, 0.4), (0.4, 0.6), (0.6, 1.01))
VIGOR = ((0, 0.65), (0.65, 0.85), (0.85, 0.96), (0.96, 1.01))
FLOOD_STEP, FLOOD_DENSITY = 28, 0.85                # as dense as the start that makes a rule unstable


def sweep(values, name):
    """Indices of COLUMNS different rules with `name` evenly spaced over the range found (all
    but the outer 1% at each end), the family's other parameters as near typical as possible."""
    x = values[name]
    low, high = np.percentile(x, [1, 99])
    odd = sum(np.abs(v - np.median(v)) / max(np.ptp(np.percentile(v, [10, 90])), 1e-6)
              for k, v in values.items() if k != name)
    picked = []
    for target in np.linspace(low, high, COLUMNS)[:len(x)]:
        cost = 20 * np.abs(x - target) / max(high - low, 1e-6) + odd
        cost[picked] = np.inf
        picked.append(int(cost.argmin()))
    return picked


def grow(table, chance, flood=False, seed=7):
    """(EDGE, EDGE, EDGE) record of a run in which each cell starts alive with probability `chance` (a
    number, or an array that fits the lattice).  With `flood`, random cells are added at
    FLOOD_STEP to the half nearer the camera until it is FLOOD_DENSITY dense."""
    rng = np.random.default_rng(seed)
    state, steps = (rng.random((EDGE, EDGE)) < chance).astype(np.uint8), []
    for step in range(EDGE):
        if flood and step == FLOOD_STEP:
            half = state[EDGE // 2:]                # a view: this fills `state`
            empty = 1 - half.mean()
            half |= rng.random(half.shape) < 1 - (1 - FLOOD_DENSITY) / max(empty, 1 - FLOOD_DENSITY)
        steps.append(state)
        state = life.step_moore(state, table)
    return time_last(np.array(steps))


def volume(table, shown, p0):
    if shown == 'flooded':
        return grow(table, p0, flood=True)
    if shown == 'ramp':
        return grow(table, np.linspace(0, 1, EDGE)[:, None])
    if shown == 'friendly':                         # only unstable rules get a start here
        return families.handover_run(table, *([] if p0 else [families.HANDOVER_RESTLESS]))[0]
    start = {'p0': 0.05} if shown == 'regrowth' else {'p0': p0} if p0 else {'init': 'coin'}
    return Assay(n=EDGE, steps=EDGE, burn=0, seed=7, **start).run(families.MOORE, table[None], record=True).history[0]


def _render(job):
    packed, shown, p0, path = job
    render.Scene(volume(np.unpackbits(packed, count=512), shown, p0).astype(bool)).save(path, size=330)


def text(name, value):
    return f'{name} {value:.2f}'


def write(folder, jobs=None):
    folder = Path(folder)
    with np.load(folder / 'database.npz') as data:
        tables, group, dense = data['tables'], data['family'], data['from dense']
    _, parameters = families.read_database(folder / 'database.npz')
    out, rng, work, pages = folder / 'families', np.random.default_rng(0), [], []
    out.mkdir(exist_ok=True)
    flooded = f'front half filled to {FLOOD_DENSITY} dense at step {FLOOD_STEP}'
    with tempfile.TemporaryDirectory() as scratch:
        def entry(family, i, first, shown):
            rule, values = np.flatnonzero(group == families.FAMILIES.index(family))[i], parameters[family]
            path = Path(scratch) / f'{len(work)}.png'
            # half full, unless it only works from another start
            p0 = float(values['stability'][i] + 1 - values['vigor'][i]) / 2 if family == 'unstable' else 0.85 if dense[rule] else None
            work.append((tables[rule], shown, p0, path))
            others = [text(k, v[i]) for k, v in values.items() if k != first]
            return (path, text(first, values[first][i]), '  '.join(others[:2]), '  '.join(others[2:]))

        for family, values in parameters.items():
            unstable = family == 'unstable'
            across, columns, down, bands = (('stability', STABILITY, 'vigor', VIGOR) if unstable else
                                            ('density', DENSITY, 'compactness', COMPACTNESS))
            rows, column = [], np.searchsorted(columns, values[across], side='right')
            for k, (low, high) in enumerate(bands):
                inside = (values[down] >= low) & (values[down] < high)
                cells = [np.flatnonzero(inside & (column == c)) for c in range(COLUMNS)]
                picked = [rng.choice(c) if len(c) else None for c in cells]
                label = f'{down} below {high}' if k == 0 else f'{down} {low} to {min(high, 1)}'
                for shown, what in ((('flooded', f'; {flooded}'),
                                     ('ramp', '; the same rules, starting density rising from 0 (far side) to 1 (near side)'))
                                    if unstable else ((across, ''),)):
                    rows.append((label + what, [None if i is None else entry(family, i, across, shown) for i in picked]))
            for name in values:
                if name not in (across, down):
                    shown, what = ('flooded', f' ({flooded})') if unstable and name != 'friendly' else (name, '')
                    rows.append((f'{name}, low to high: {families.PARAMETERS[family][name]}{what}',
                                 [entry(family, i, name, shown) for i in sweep(values, name)]))
            pages.append((family, rows, f'{len(column):,} rules, {across} left to right'))
        with ProcessPoolExecutor(jobs or JOBS) as pool:
            list(pool.map(_render, work))
        for family, rows, about in pages:
            sheets.labelled_sheet(rows, out / f'{family}.png', f'{family}: {about}.  {families.FAMILY_TOOLTIPS[family]}', thumb=250)
    print(f'wrote {out}')
