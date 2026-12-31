"""Pictures of a rule database (search_rules.py report): one sheet per family, in
`folder`/families/.

    first rows    density (across) by compactness (down): a random rule from each cell
    other rows    each of the family's own parameters, low to high, with the others near typical

Each picture is one rule run alone, time upward, from the first step.  A 'friendly' row shows
the handover test instead, with its standing buildings, and 'regrowth' a sparse start.  Unstable
rules start at the density they last best from.
"""
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..analysis.dynamics import Assay
from ..render3D import render, sheets
from . import families

COLUMNS, EDGE = 8, 64
JOBS = 6                                            # each process holds a few hundred MB
DENSITY = (0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6)    # where the columns begin, after the first,
UNSTABLE_DENSITY = (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)      # and for unstable
COMPACTNESS = ((-1, 0.1), (0.1, 0.4), (0.4, 0.6), (0.6, 1.01))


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


def volume(table, shown, p0):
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
    with tempfile.TemporaryDirectory() as scratch:
        def entry(family, i, first):
            rule, values = np.flatnonzero(group == families.FAMILIES.index(family))[i], parameters[family]
            path = Path(scratch) / f'{len(work)}.png'
            # half full, unless it only works from another start
            p0 = float(values['density'][i]) if family == 'unstable' else 0.85 if dense[rule] else None
            work.append((tables[rule], first, p0, path))
            others = [text(k, v[i]) for k, v in values.items() if k != first]
            return (path, text(first, values[first][i]), '  '.join(others[:2]), '  '.join(others[2:]))

        for family, values in parameters.items():
            rows, column = [], np.searchsorted(
                UNSTABLE_DENSITY if family == 'unstable' else DENSITY, values['density'], side='right')
            for low, high in COMPACTNESS:
                inside = (values['compactness'] >= low) & (values['compactness'] < high)
                cells = [np.flatnonzero(inside & (column == c)) for c in range(COLUMNS)]
                rows.append((f'compactness {low if low >= 0 else "below"} to {min(high, 1)}'.replace('below to', 'below'),
                             [entry(family, rng.choice(c), 'density') if len(c) else None for c in cells]))
            for name in values:
                if name not in ('density', 'compactness'):
                    rows.append((f'{name}, low to high: {families.PARAMETERS[family][name]}',
                                 [entry(family, i, name) for i in sweep(values, name)]))
            pages.append((family, rows, len(column)))
        with ProcessPoolExecutor(jobs or JOBS) as pool:
            list(pool.map(_render, work))
        for family, rows, count in pages:
            sheets.labelled_sheet(rows, out / f'{family}.png', f'{family}: {count:,} rules, density left to right.  {families.FAMILY_TOOLTIPS[family]}', thumb=250)
    print(f'wrote {out}')
