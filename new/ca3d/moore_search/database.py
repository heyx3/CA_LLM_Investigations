"""Choosing which of the rules found by search.py to keep, by the families of
families.py.

A search saves far more rules than anyone wants to ship: nearly every rule it tries, with
measurements.  This picks a set number, spread over what each family can do:

  shortlist   guess each rule's family and parameters from the saved measurements (search.guess),
              and deal the budget (times `oversample`) over the cells of the guesses
  judge       run the shortlist under the real definitions (families.judge).  Slow,
              so the results are kept in the search folder and only new rules are run
  choose      deal the exact budget over the cells of the real parameters

A cell is one family's rules within one step of each of its parameters (families.cells).
Every cell gets the same number of rules, or all it has if that is fewer.  Within a cell, each
pick is the rule least like those already picked (`spread`).

The pools scenes draw from (data/rule_pools.npz) are a small database: `search_rules.py pools`.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import families, search


@dataclass(frozen=True)
class Choices:
    """The judgement calls in choosing rules, besides families.CELL_STEPS.  None of these has been tuned."""
    noise_below: float = 0.25       # a rule with a lower pattern score is noise,
    noise_weight: float = 0.1       # and cells of noise get this many times a normal cell's share
    oversample: float = 3.0         # rules judged for every rule wanted
    alike: float = 0.9              # measurements correlated above this share one vote


def _keys(packed):
    return np.ascontiguousarray(packed).view('V64').ravel()


def judged(packed, folder, jobs=None, log=print, batch=32, save_every=100):
    """families.judge of every table, on `jobs` processes, reusing and adding to the
    results kept in `folder`/judged.npz while the definitions stay the same.  Ctrl+C saves
    what has been judged, then passes on."""
    path, recipe = Path(folder) / 'judged.npz', families.recipe()
    have = None
    if path.exists():
        with np.load(path) as data:
            if data['recipe'].item() == recipe:
                have = {k: data[k] for k in data.files if k != 'recipe'}
    missing = packed if have is None else packed[~np.isin(_keys(packed), _keys(have['tables']))]
    log(f'judging {len(missing):,} rules ({len(packed) - len(missing):,} already done)')

    def add(done):
        nonlocal have
        parts = ([] if have is None else [have]) + done
        have = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        search._write(path, {'recipe': np.array(recipe), **have})
    if len(missing):
        began = time.time()
        batches = [missing[i:i + batch] for i in range(0, len(missing), batch)]
        done = []
        pool = ProcessPoolExecutor(max(1, (os.cpu_count() or 3) - 2) if jobs is None else jobs)
        try:
            with search.deaf_to_ctrl_c():
                results = pool.map(families.judge, batches)
            for i, (tables, result) in enumerate(zip(batches, results)):
                done.append({'tables': tables, **result})
                if len(done) == save_every:
                    add(done)
                    done = []
                    left = (time.time() - began) * (len(batches) / (i + 1) - 1) / 60
                    log(f'  {(i + 1) * batch:,} of {len(missing):,}, about {left:.0f} min left')
        except KeyboardInterrupt:
            log('stopping: saving, then waiting for the batches under way (up to a minute)')
            raise
        finally:
            if done:
                add(done)
            pool.shutdown(cancel_futures=True)
    order = np.argsort(_keys(have['tables']))
    at = order[np.searchsorted(_keys(have['tables']), _keys(packed), sorter=order)]
    return {k: v[at] for k, v in have.items()}


def positions(x):
    """Where each value falls among all of them, 0-1, with ties counted half; 0.5 for NaN."""
    known = np.sort(x[np.isfinite(x)])
    if not len(known):
        return np.full(x.shape, 0.5)
    low, high = np.searchsorted(known, x, 'left'), np.searchsorted(known, x, 'right')
    return np.where(np.isfinite(x), (low + high) / 2 / len(known), 0.5)


def deal(available, weights, total):
    """How many to take from each cell: weights[c] times one common level, or all that
    is there if that is fewer, adding up to `total` (or to everything there is)."""
    available, weights = np.asarray(available), np.asarray(weights, float)
    if available.sum() <= total:
        return available.copy()
    low, high = 0.0, float((available / weights).max())
    for _ in range(60):
        level = (low + high) / 2
        low, high = (level, high) if np.minimum(available, level * weights).sum() < total else (low, level)
    share = np.minimum(available, low * weights)
    out = np.floor(share).astype(np.int64)
    short = int(total - out.sum())
    room = np.where(out < available, share - out, -1)
    out[np.argsort(-room, kind='stable')[:short]] += 1
    return out


def comparable(values, alike=Choices.alike):
    """Metrics put on one scale, for distances between rules: each becomes the rule's
    rank among all of them, 0-1 (undefined: 0.5), and metrics that say nearly the same
    thing (rank correlation above `alike`) share one vote."""
    ranks = np.column_stack([positions(v) for v in np.asarray(values, np.float64).T])
    spread_out = ranks.std(axis=0) > 0
    ranks = ranks[:, spread_out]
    if ranks.shape[1] < 2 or len(ranks) < 3:
        return ranks.astype(np.float32)
    votes = (np.abs(np.corrcoef(ranks.T)) > alike).sum(axis=0)
    return (ranks / np.sqrt(votes)).astype(np.float32)


def spread(points, count):
    """Indices of `count` points that are as different as possible: the one nearest the
    middle, then again and again the one farthest from all those picked."""
    if count >= len(points):
        return np.arange(len(points))
    picked = [int(((points - points.mean(axis=0)) ** 2).sum(axis=1).argmin())]
    nearest = np.full(len(points), np.inf)
    for _ in range(count - 1):
        nearest = np.minimum(nearest, ((points - points[picked[-1]]) ** 2).sum(axis=1))
        nearest[picked[-1]] = -1
        picked.append(int(nearest.argmax()))
    return np.array(picked)


def thin(keys, most, rng):
    """Indices, in order, of at most `most` random rows for each different key."""
    order = rng.permutation(len(keys))
    order = order[np.argsort(keys[order], kind='stable')]
    starts = np.flatnonzero(np.r_[True, np.diff(keys[order]) != 0])
    sizes = np.diff(np.r_[starts, len(keys)])
    return np.sort(order[np.arange(len(keys)) - np.repeat(starts, sizes) < most])


def choose(family, parameters, values, count, choices, rng, most=4000):
    """Indices of about `count` rules (see the module docstring).  `values` are their saved
    METRICS.  A crowded cell is first cut to `most` rules (or ten times its even share)."""
    noise = search.is_noise(values, choices.noise_below)
    keys = families.cells(family, parameters) * 2 + noise
    rows = thin(keys, max(most, 10 * count // len(np.unique(keys))), rng)
    found, at = np.unique(keys[rows], return_inverse=True)
    sizes = np.bincount(at)
    quota = deal(sizes, np.where(found % 2, choices.noise_weight, 1.0), count)
    points = comparable(values[rows].astype(np.float32), choices.alike)
    order, ends = np.argsort(at, kind='stable'), np.cumsum(sizes)
    picked = [inside[spread(points[inside], q)]
              for q, inside in zip(quota, np.split(order, ends[:-1])) if q]
    return rows[np.concatenate(picked)] if picked else np.zeros(0, int)


def stopwatch(log):
    """lap(what): log the seconds since the last lap."""
    last = time.time()

    def lap(what):
        nonlocal last
        now = time.time()
        log(f'  [{now - last:7.1f} s] {what}')
        last = now
    return lap


def prune(folder, count, choices=Choices(), jobs=None, seed=0, log=print):
    """Choose about `count` of the rules a search saved in `folder`.  Returns {'tables'
    bit-packed, 'family' numbers into FAMILIES, 'from dense', 'parameters' (N, ALL_PARAMETERS),
    'metrics' (search.METRICS), 'source'}, by family and then density (unstable:
    stability).  `count` may be a function of some bit-packed tables."""
    rng, lap = np.random.default_rng(seed), stopwatch(log)
    found = search.load_found(folder)
    lap(f'loading: {len(found["tables"]):,} different rules found')
    count = count if isinstance(count, int) else count(found['tables'][:5000])
    chunks = np.array_split(found['values'], len(found['values']) // 500_000 + 1)       # guessing needs room
    guessed, rough = (np.concatenate(x) for x in zip(*map(search.guess, chunks)))
    short = np.sort(choose(guessed, rough, found['values'], int(count * choices.oversample), choices, rng))
    lap(f'shortlisting: {len(short):,} rules')
    result = judged(found['tables'][short], folder, jobs, log)
    lap('judging')
    family, parameters, values = result['family'], result['parameters'], found['values'][short]
    chosen = choose(family, parameters, values, count, choices, rng)
    density, stability = (parameters[chosen, families.ALL_PARAMETERS.index(p)] for p in ('density', 'stability'))
    chosen = chosen[np.lexsort([np.where(np.isnan(density), stability, density), family[chosen]])]
    lap(f'choosing: {len(chosen):,} rules of {count:,} wanted')
    log(f'  {"":10}{"guessed":>12}{"shortlist":>12}{"guess right":>12}{"judged so":>12}{"chosen":>10}{"cells":>8}')
    for f, name in enumerate(families.FAMILIES):
        mine, tried = chosen[family[chosen] == f], guessed[short] == f
        log(f'  {name:10}{(guessed == f).sum():12,}{tried.sum():12,}{(family[tried] == f).mean() if tried.any() else 0:12.0%}'
            f'{(family == f).sum():12,}{len(mine):10,}{len(np.unique(families.cells(family[mine], parameters[mine]))):8,}')
    return {'tables': result['tables'][chosen], 'family': family[chosen], 'from dense': result['from dense'][chosen],
            'parameters': parameters[chosen], 'metrics': values[chosen], 'source': found['source'][short][chosen]}


def save(path, database, choices=Choices()):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    search._write(Path(path), {**database, 'families': np.array(families.FAMILIES), 'parameter_names': np.array(families.ALL_PARAMETERS),
                           'family_tooltips': np.array([families.FAMILY_TOOLTIPS[f] for f in families.FAMILIES]),
                           'parameter_tooltips': np.array([[families.PARAMETERS[f].get(p, '') for p in families.ALL_PARAMETERS] for f in families.FAMILIES]),
                           'metric_names': np.array(search.METRICS),
                           'recipe': np.array(f'{choices}\n{families.CELL_STEPS}\n{families.recipe()}')})
