"""Screen random Larger than Life rules, then mixes of them taking turns
(ca3d/studies/ltl_mixes.py), and draw what passes.

    python scripts/search_ltl.py --tag win1
    python scripts/search_ltl.py --tag win2 --kinds circle hexagon ring --offset 0.3 --states 2 3 4
    python scripts/search_ltl.py --tag win1 --show 17 --res 1600      # one mix, large
    python scripts/search_ltl.py --tag far1 --offset 1 --shift 1.2 2.5  # cells outside their windows
    python scripts/search_ltl.py --tag borders1 --borders mix1_000 far1:12 --designs wrap dead live

Stage 1 draws --singles rules (windows of --kinds, off centre with probability
--offset by --shift times the radius (ltl_mixes.draw_window), numbers of states from
--states; the defaults are plain two-state LtL on every window kind, centred) and
screens each, under --boundary (a ltl_mixes.BORDERS name), on a 96^2 lattice for 96
steps with
ltl_mixes.lively.  Stage 2 draws --mixes mixes of 2-3 of them (each a stage-1 pass
with probability 0.6, otherwise any stage-1 draw) with a random schedule, screened
the same way.  Every row is kept; the first 16 passes of each stage and 8 random mix
rejects are rendered at 128^2 for 128 steps (10 hidden first), unfiltered.

Output (out/ltl/<tag>/): singles.jsonl and rows.jsonl (each row's rules rebuild
exactly: ltl_mixes.from_json), singles.png, sheet.png, renders/.

--borders draws mixes under each of --designs (default every BORDERS name) instead,
one row per mix: an exemplar's name or TAG:I (row I of an earlier run's rows.jsonl),
into out/ltl/<tag>/borders.png.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ca3d.render3D import sheets                                            # noqa: E402
from ca3d.render3D.render import Camera, ColorMode, Scene, cut_if_dense    # noqa: E402
from ca3d.rulesets import larger_than_life as ltl                           # noqa: E402
from ca3d.studies import ltl_mixes as study                                 # noqa: E402

OUT_ROOT = Path(__file__).resolve().parent.parent / 'out' / 'ltl'
ALL_KINDS = ('moore', 'von_neumann', 'circle', 'euclidean', 'octagon', 'hexagon', 'cross', 'saltire', 'star',
             'hash', 'checker', 'aligned', 'gaussian', 'frame', 'ring')


def schedule_of(row):
    return ltl.Schedule(row['schedule'][0], tuple(row['schedule'][1]))


def screen(row):
    rules = [study.from_json(r) for r in row['rules']]
    vol = study.run(rules, schedule_of(row), 96, 96, row['soup'], row['seed'], boundary=row.get('boundary', 'wrap'))
    density, change, ok = study.lively(vol)
    return {**row, 'density': density, 'change': change, 'pass': ok}


def render(args):
    row, path, res = args
    rules = [study.from_json(r) for r in row['rules']]
    vol = study.run(rules, schedule_of(row), 128, 128, row['soup'], row['seed'],
                    boundary=row.get('boundary', 'wrap'))
    shown = cut_if_dense(vol)
    supersample = 2 if res > 900 else 1
    image = Scene(shown, ColorMode.height(), Camera(res * supersample, res * supersample)).render()
    image = Image.fromarray(image)
    if supersample > 1:
        image = image.resize((res, res), Image.LANCZOS)
    image.save(path)
    return str(path), bool(shown is not vol), float(vol.mean())


def caption(row):
    rules = [study.from_json(r) for r in row['rules']]
    if len(rules) == 1:
        return [f"{row['i']}: {study.short(rules[0])}"]
    return [f"{row['i']}: {schedule_of(row).text}, " + ' + '.join(f"#{k}" for k in row['ids']),
            ' | '.join(study.short(r) for r in rules)]


def border_row(spec):
    """A mix to draw under each border: an exemplar's name or TAG:I."""
    if spec in study.EXEMPLARS:
        e = study.EXEMPLARS[spec]
        return {'i': spec, 'ids': [], 'rules': [study.to_json(ltl.parse(r)) for r in e['rules']],
                'schedule': [e['schedule'][0], list(e['schedule'][1])], 'soup': e['soup'], 'seed': e['seed']}
    tag, i = spec.rsplit(':', 1)
    rows = {r['i']: r for r in map(json.loads, (OUT_ROOT / tag / 'rows.jsonl').open())}
    return {**rows[int(i)], 'i': spec}


def draw_borders(args, out):
    rows = [border_row(spec) for spec in args.borders]
    jobs = [({**row, 'boundary': d}, out / 'renders' / f"{str(row['i']).replace(':', '_')}_{d}.png", args.res)
            for row in rows for d in args.designs]
    with ProcessPoolExecutor() as ex:
        drawn = list(ex.map(render, jobs))
    lines, k = [], 0
    for row in rows:
        entries = []
        for d in args.designs:
            path, cut, density = drawn[k]
            k += 1
            entries.append((path, d, f"density {density:.3f}" + ('; cut' if cut else '')))
        rules = [study.from_json(r) for r in row['rules']]
        label = f"{row['i']}: {schedule_of(row).text}  " + ' | '.join(study.short(r) for r in rules)
        lines.append((label, entries))
    sheets.labelled_sheet(lines, out / 'borders.png', f'LtL mixes under each border ({args.tag})', thumb=300)
    print(out / 'borders.png')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tag', required=True)
    p.add_argument('--singles', type=int, default=400)
    p.add_argument('--mixes', type=int, default=400)
    p.add_argument('--kinds', nargs='*', default=list(ALL_KINDS))
    p.add_argument('--offset', type=float, default=0.0, help='probability a window is off centre')
    p.add_argument('--shift', type=float, nargs=2, default=[0.0, 0.5], metavar=('LO', 'HI'),
                   help='how far off centre, in radii (above 1: the cell is outside its window)')
    p.add_argument('--boundary', default='wrap', choices=sorted(study.BORDERS))
    p.add_argument('--borders', nargs='*', help='draw these mixes under each of --designs')
    p.add_argument('--designs', nargs='*', default=list(study.BORDERS), choices=sorted(study.BORDERS))
    p.add_argument('--states', nargs='*', type=int, default=[2])
    p.add_argument('--show', type=int, nargs='*', help='render these mix rows of an earlier run at --res')
    p.add_argument('--res', type=int, default=480)
    args = p.parse_args()
    out = OUT_ROOT / args.tag
    (out / 'renders').mkdir(parents=True, exist_ok=True)

    if args.show:
        rows = {r['i']: r for r in map(json.loads, (out / 'rows.jsonl').open())}
        with ProcessPoolExecutor() as ex:
            jobs = [(rows[i], out / 'renders' / f'mix_{i:03d}_{args.res}.png', args.res) for i in args.show]
            for path, *_ in ex.map(render, jobs):
                print(path)
        return
    if args.borders:
        draw_borders(args, out)
        return

    rng = np.random.default_rng(sum(map(ord, args.tag)))
    singles = []
    for i in range(args.singles):
        rule = study.draw_rule(rng, study.draw_window(rng, args.kinds, args.offset, tuple(args.shift)), args.states)
        singles.append({'i': i, 'rules': [study.to_json(rule)], 'schedule': ['cycle', [1]],
                        'soup': float(np.round(rng.uniform(0.2, 0.55), 2)), 'seed': i, 'boundary': args.boundary})
    with ProcessPoolExecutor() as ex:
        singles = list(ex.map(screen, singles, chunksize=4))
        passes = [r for r in singles if r['pass']]
        mixes = []
        for i in range(args.mixes):
            k = int(rng.choice([2, 2, 3]))
            picks = []
            for _ in range(k):
                source = passes if passes and rng.random() < 0.6 else singles
                picks.append(source[int(rng.integers(len(source)))])
            s = study.draw_schedule(rng, k)
            mixes.append({'i': i, 'ids': [r['i'] for r in picks], 'rules': [r['rules'][0] for r in picks],
                          'schedule': [s.kind, list(s.lengths)],
                          'soup': float(np.round(rng.uniform(0.2, 0.55), 2)), 'seed': i,
                          'boundary': args.boundary})
        rows = list(ex.map(screen, mixes, chunksize=4))
        mix_passes = [r for r in rows if r['pass']]
        rejects = [r for r in rows if not r['pass']]
        picked = rng.choice(len(rejects), min(8, len(rejects)), replace=False) if rejects else []
        shown = mix_passes[:16] + [rejects[j] for j in sorted(picked)]
        jobs = ([(r, out / 'renders' / f"single_{r['i']:03d}.png", args.res) for r in passes[:16]]
                + [(r, out / 'renders' / f"mix_{r['i']:03d}.png", args.res) for r in shown])
        drawn = list(ex.map(render, jobs))
    for r, (path, cut, _) in zip(passes[:16] + shown, drawn):
        r['render'], r['cut'] = path, cut
    for name, table in (('singles.jsonl', singles), ('rows.jsonl', rows)):
        with (out / name).open('w') as f:
            for r in table:
                f.write(json.dumps(r) + '\n')

    def entry(r):
        stats = (f"{'pass' if r['pass'] else 'REJECT'}; soup {r['soup']}; density {r['density']:.3f}, "
                 f"change {r['change']:.3f}" + ('; cut' if r['cut'] else ''))
        return (r['render'], *caption(r), stats)

    sheets.contact_sheet([entry(r) for r in passes[:16]], out / 'singles.png',
                         f'LtL single rules ({args.tag}): first 16 of {len(passes)} passes / {args.singles}', cols=4)
    sheets.contact_sheet([entry(r) for r in shown], out / 'sheet.png',
                         f'LtL rules taking turns ({args.tag}): first 16 of {len(mix_passes)} passes / '
                         f'{args.mixes}, then 8 random rejects', cols=4)
    print(f'{len(passes)} single passes of {args.singles}; {len(mix_passes)} mix passes of {args.mixes}')


if __name__ == '__main__':
    main()
