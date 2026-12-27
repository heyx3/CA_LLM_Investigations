"""Pictures of a rule database (search_rules.py report): how evenly each family covers its
traits, beside today's pools, and what its rules look like.

    coverage.png   per family, how many rules have each density (across) and activity (up)
    samples.png    per family, rules spread over everything its members do, each run alone
                   and stood up in time

A table of the coverage is printed as well.  Its cells are those the budget is dealt
over, 0.1 of density x spindly x activity; the picture adds up the spindly ones.
"""
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ca3d.render3D import render, sheets
from ca3d.studies import moore_families as families
from ca3d.studies import rule_database, rule_search

# One hue, dark (few) to light (many), over the sheets' dark background
RAMP = np.array([[0x17, 0x57, 0xac], [0x25, 0x7d, 0xe0], [0x51, 0x9c, 0xed], [0x84, 0xb9, 0xf3], [0xcc, 0xe3, 0xfd]], float)
EMPTY = (34, 36, 46)
BINS, SQUARE = 10, 15                   # steps per trait, and pixels per step
SAMPLES, EDGE, STEPS = 7, 64, 64        # renders per family, and the size of each run


def shade(share):
    """The ramp's colour for each value 0-1."""
    at = np.clip(share, 0, 1) * (len(RAMP) - 1)
    low = np.minimum(at.astype(int), len(RAMP) - 2)
    return tuple(int(c) for c in np.rint(RAMP[low] + (RAMP[low + 1] - RAMP[low]) * (at - low)))


def coverage(traits):
    """(cells reached, share of the rules in the busiest cell) of one family's traits."""
    values = np.column_stack([traits[t] for t in families.TRAITS])
    counts = np.unique(rule_search.trait_cells(values, BINS), return_counts=True)[1]
    return len(counts), counts.max() / counts.sum()


def _heatmap(draw, x, y, traits, most):
    size = BINS * SQUARE
    counts = np.zeros((BINS, BINS), int)
    if traits is not None:
        across, up = (np.clip(traits[t] * BINS, 0, BINS - 1).astype(int) for t in ('density', 'activity'))
        np.add.at(counts, (up, across), 1)
    for up in range(BINS):
        for across in range(BINS):
            n = counts[up, across]
            left, top = x + across * SQUARE, y + size - (up + 1) * SQUARE
            draw.rectangle([left, top, left + SQUARE - 3, top + SQUARE - 3],
                           fill=shade(np.log(n) / np.log(max(most, 2))) if n else EMPTY)


def coverage_sheet(path, now, new, title):
    """`now` and `new`: {family: {trait: values}}, drawn side by side for each family."""
    names = [g for g in rule_search.GROUPS if g in new or g in now]
    size, columns, gap = BINS * SQUARE, 3, 34
    card_w, card_h = 2 * size + 3 * gap, size + 96
    rows = -(-len(names) // columns)
    sheet = Image.new('RGB', (columns * card_w + 20, 100 + rows * card_h), sheets.BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 12), title, fill=sheets.TEXT, font=sheets.font(20))
    draw.text((20, 40), 'Each square: rules with that density (across, 0 to 1) and activity (up, 0 to 1). '
              'Left: today\'s pools. Right: this database.', fill=sheets.DIM, font=sheets.font(14))
    most = 1
    for group in list(now.values()) + list(new.values()):
        both = np.clip(np.column_stack([group['density'], group['activity']]) * BINS, 0, BINS - 1).astype(int)
        most = max(most, int(np.unique(both, axis=0, return_counts=True)[1].max()))
    for i in range(120):
        draw.rectangle([60 + i, 66, 61 + i, 78], fill=shade(i / 119))
    draw.text((20, 64), '1 rule', fill=sheets.DIM, font=sheets.font(12))
    draw.text((186, 64), f'{most} (log scale)', fill=sheets.DIM, font=sheets.font(12))
    for i, name in enumerate(names):
        x, y = 20 + (i % columns) * card_w, 100 + (i // columns) * card_h
        draw.text((x, y), name, fill=sheets.TEXT, font=sheets.font(16))
        for k, source in enumerate((now, new)):
            left = x + k * (size + gap)
            _heatmap(draw, left, y + 26, source.get(name), most)
            text = 'none today' if name not in source else '{:,} rules, {} cells'.format(
                len(source[name]['density']), coverage(source[name])[0])
            draw.text((left, y + 30 + size), text, fill=sheets.DIM, font=sheets.font(12))
    sheet.save(path)


def _render(job):
    table, family, path = job
    assay = families.FAMILIES[family].stages[0].assay if family in families.FAMILIES else families.COIN
    run = replace(assay, n=EDGE, steps=STEPS, burn=0, seed=7).run(families.MOORE, table[None], record=True)
    render.Scene(run.history[0]).save(path, size=300)


def samples_sheet(path, database, pools, folder):
    """A row of renders per family: rules as unlike each other as its members allow."""
    group, jobs, rows = database['group'], [], []
    points = rule_database.comparable(database['metrics'])
    for g, name in enumerate(rule_search.GROUPS):
        inside = np.flatnonzero(group == g)
        if not len(inside):
            continue
        entries = []
        for k, i in enumerate(inside[rule_database.spread(points[inside], SAMPLES)]):
            file = Path(folder) / f'{g:02}_{k}.png'
            jobs.append((np.unpackbits(database['tables'][i], count=512), name, file))
            d, s, a = database['traits'][i]
            entries.append((file, f'density {d:.2f}  activity {a:.2f}', rule_search.SOURCES[database['source'][i]]))
        rows.append((name, entries))
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 3) - 2)) as pool:
        list(pool.map(_render, jobs))
    sheets.labelled_sheet(rows, path, 'Rules of each family, run alone and stood up in time', thumb=230)


def write(folder, log=print):
    folder = Path(folder)
    pools, new = rule_database.load(folder / 'database.npz')
    now = families.load_traits()
    log(f'{"family":10}{"rules now":>10}{"cells":>7}{"busiest":>9}{"rules new":>12}{"cells":>7}{"busiest":>9}')
    for name in rule_search.GROUPS:
        line = f'{name:10}'
        for source, width in ((now, 10), (new, 12)):
            if name in source:
                cells, busiest = coverage(source[name])
                line += f'{len(source[name]["density"]):{width},}{cells:7}{busiest:9.0%}'
            else:
                line += f'{"-":>{width}}{"-":>7}{"-":>9}'
        log(line)
    total = sum(map(len, pools.values()))
    coverage_sheet(folder / 'coverage.png', now, new, f'What each family covers: {total:,} rules')
    with np.load(folder / 'database.npz') as data:
        database = {k: data[k] for k in ('tables', 'group', 'traits', 'metrics', 'source')}
    with tempfile.TemporaryDirectory() as renders:
        samples_sheet(folder / 'samples.png', database, pools, renders)
    print(f'wrote {folder / "coverage.png"} and {folder / "samples.png"}')
