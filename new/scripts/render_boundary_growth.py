"""Explore Boundary Growth (ca3d/rulesets/boundary_growth.py): run rules from a Moore
family on permanent solids (or between noise walls) and render them on one sheet.

    python scripts/render_boundary_growth.py                          # 12 varied unstable rules
    python scripts/render_boundary_growth.py --family wacky --count 8
    python scripts/render_boundary_growth.py --limit friendly 0 0.4   # calm unstable rules only
    python scripts/render_boundary_growth.py --family level --limit density 0 0.02     # rules that empty from any start
    python scripts/render_boundary_growth.py --pick 15 58 "B4/S3"     # pool indices or rules
    python scripts/render_boundary_growth.py --pick 15 --sweep pulse_period 0 4 16 48
    python scripts/render_boundary_growth.py --pick 168 --sweep solid_kind boxes stepped arches
    python scripts/render_boundary_growth.py --solid-density 0 --border-density 0.5   # walls only
    python scripts/render_boundary_growth.py --solid-density 0 --boundary stripes    # a design of studies/boundary_driven

Without --pick, the whole family (within its --limit ranges) is run small, and the sheet
shows rules that differ most from each other in what they build, from those that only
dress the surfaces to those that fill the box.  Rules that build nothing are left out, and
so are rules with births from nothing, which fill the box without being fed.
"""
import argparse
import inspect
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ca3d.render3D import sheets                          # noqa: E402
from ca3d.rulesets import boundary_growth, life           # noqa: E402
from ca3d.moore_search import families                                  # noqa: E402
from ca3d.studies import boundary_driven, scenes                        # noqa: E402

# the parameters of boundary_growth.surroundings and their defaults
PARAMETERS = {name: p.default for name, p in inspect.signature(boundary_growth.surroundings).parameters.items()
              if name not in ('n', 'steps', 'seed')}
PARAMETERS['boundary'] = 'none'     # here by name, one of CHOICES
CHOICES = {'solid_kind': boundary_growth.SOLID_KINDS, 'boundary': list(boundary_driven.DESIGNS)}
SURVEY_N, SURVEY_STEPS = 64, 96     # the size every rule is compared at
BUILDS = 0.001                      # grown density under which a rule counts as building nothing
REACHED = 0.004                     # density at which material counts as having reached a depth


def features(volume, solid, depth):
    """What one grown (n, n, steps) volume is like, as numbers of similar size: how much
    grew, how far from the solids (`depth`, each cell's distance), how much it changes in
    time and along each lattice axis, and how lopsided it is around the solids.
    `solid` includes the live cells of the walls: (n + 2, n + 2, steps)."""
    share = max(volume.mean(), 1e-6)
    grown = np.bincount(depth[volume], minlength=depth.max() + 1)
    reach = np.flatnonzero(grown > REACHED * np.bincount(depth.ravel())).max(initial=0)
    edges = [(np.diff(volume, axis=a) != 0).mean() / share for a in range(3)]
    sides = np.array([volume[np.roll(solid, move, axis)[1:-1, 1:-1] & ~solid[1:-1, 1:-1]].mean()
                      for axis in (0, 1) for move in (-1, 1)])
    return [np.log10(share), np.sqrt(reach), *edges, sides.std() / max(sides.mean(), 1e-6)]


def settings(params):
    """`params` with the boundary's name replaced by the boundary (boundary_driven.DESIGNS)."""
    name = params['boundary']
    return {**params, 'boundary': 'dead' if name == 'none' else boundary_driven.DESIGNS[name].make(2, 1)}


def survey(job):
    tables, params, seed = job
    init, fed, solid, boundary = boundary_growth.surroundings(SURVEY_N, SURVEY_STEPS, seed=seed, **settings(params))
    around = boundary_growth.wall_cells(boundary, SURVEY_N, SURVEY_STEPS)
    around[1:-1, 1:-1] = solid
    depth = np.round(ndimage.distance_transform_edt(~around)).astype(int)[1:-1, 1:-1]
    return [features(v, around, depth) for v in boundary_growth.spacetime(tables, init, fed, solid, boundary)]


def varied(values, count):
    """Indices of `count` rows far from each other: start with the densest, then keep
    adding the row farthest from every row taken so far."""
    z = (values - values.mean(axis=0)) / (values.std(axis=0) + 1e-9)
    chosen = [int(np.argmax(values[:, 0]))]
    distance = np.linalg.norm(z - z[chosen[0]], axis=1)
    while len(chosen) < min(count, len(z)):
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.linalg.norm(z - z[chosen[-1]], axis=1))
    return chosen


def render(job):
    table, params, n, steps, seed, res, path = job
    run = boundary_growth.grow(table, n, steps, seed=seed, **settings(params))
    scenes.boundary_scene(run).save(path, size=res)
    return float(run.volume.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--family', default='unstable', choices=families.FAMILIES)
    p.add_argument('--limit', nargs=3, action='append', default=[], metavar=('PARAMETER', 'LO', 'HI'),
                   help=f'only rules with this parameter in the range; {", ".join(families.ALL_PARAMETERS)}')
    p.add_argument('--count', type=int, default=12)
    p.add_argument('--pick', nargs='+', metavar='RULE',
                   help='these rules instead: positions in the family pool, or rules as life.format_bank writes them')
    p.add_argument('--sweep', nargs='+', metavar=('PARAMETER', 'VALUE'),
                   help='one row per rule, one column per value of this parameter')
    for name, value in PARAMETERS.items():
        p.add_argument('--' + name.replace('_', '-'), type=type(value), default=value,
                       choices=CHOICES.get(name))
    p.add_argument('--n', type=int, default=112, help='lattice edge')
    p.add_argument('--steps', type=int, default=None, help='height (default: a cube)')
    p.add_argument('--seed', type=int, default=0, help='seed of the walls and the start')
    p.add_argument('--res', type=int, default=600, help='size of each image in pixels')
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--out', type=Path, default=Path('out') / 'boundary_growth')
    p.add_argument('--name', default=None, help='name of the sheet (default: the family)')
    args = p.parse_args()
    params = {k: getattr(args, k) for k in PARAMETERS}
    if args.sweep and args.sweep[0] not in PARAMETERS:
        p.error(f'--sweep takes one of {", ".join(PARAMETERS)}')

    pool = families.load_pools()[args.family]
    with ProcessPoolExecutor(args.jobs) as executor:
        if args.pick:
            rules = [(f'{args.family} #{r}', pool[int(r)]) if r.isdigit() else ('', life.parse_bank(r))
                     for r in args.pick]
        else:
            limits = {name: (float(lo), float(hi)) for name, lo, hi in args.limit}
            index = families.allowed(args.family, limits) if limits else np.arange(len(pool))
            fed = index[pool[index, 0] == 0]
            chunks = np.array_split(fed, max(1, len(fed) // 16))
            values = np.array(sum(executor.map(survey, [(pool[c], params, args.seed) for c in chunks]), []))
            builds = np.flatnonzero(values[:, 0] > np.log10(BUILDS))
            print(f'{args.family}: {len(index)} rules, {len(index) - len(fed)} with births from nothing, '
                  f'{len(builds)} build something')
            if not len(builds):
                p.error('no rule builds anything here; try a higher --solid-density or --pulse-duty')
            chosen = builds[varied(values[builds], args.count)]
            chosen = chosen[np.argsort(values[chosen, 1], kind='stable')]        # shallow to deep
            rules = [(f'{args.family} #{fed[i]}', pool[fed[i]]) for i in chosen]

        sweep, sweep_values = (args.sweep[0], [type(PARAMETERS[args.sweep[0]])(v) for v in args.sweep[1:]]) if args.sweep else (None, [None])
        name = args.name or args.family + (f'_{sweep}' if sweep else '')
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        jobs, captions = [], []
        for k, (label, table) in enumerate(rules):
            for value in sweep_values:
                used = params if sweep is None else {**params, sweep: value}
                file = folder / (f'{k:02}' + ('' if sweep is None else f'_{value}') + '.png')
                jobs.append((table, used, args.n, args.steps, args.seed, args.res, file))
                text = life.format_bank(table)
                captions.append([label or text, text if label else ''] if sweep is None else [f'{sweep} {value}'])
        entries = [(job[-1], *caption, f'density {density:.3f}')
                   for job, caption, density in zip(jobs, captions, executor.map(render, jobs))]

    title = f'{name}  ' + ', '.join(f'{k} {v}' for k, v in params.items() if k != sweep and v != PARAMETERS[k])
    sheet = args.out / f'{name}.png'
    if sweep:
        w = len(sweep_values)
        rows = [(f'{label}  {life.format_bank(table)}'.strip(), entries[k * w:(k + 1) * w])
                for k, (label, table) in enumerate(rules)]
        sheets.labelled_sheet(rows, sheet, title)
    else:
        sheets.contact_sheet(entries, sheet, title)
    print('wrote', sheet, 'and', len(entries), 'images in', folder)


if __name__ == '__main__':
    main()
