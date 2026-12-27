"""Choosing which of the rules found by rule_search.py to keep.

A search saves far more rules than anyone wants to ship.  This picks a set number of
them, spread evenly over what each family can do:

  shortlist   deal the budget (times `oversample`) over cells of the quick traits
  judge       run every shortlisted rule, and every rule of today's pools, again from several new random starts, and
              measure the traits of moore_families.py and a few more metrics.  Slow, so
              the results are kept in the search folder and only new rules are run
  choose      deal the exact budget over cells of the measured traits

A cell is one family's rules within one step of density, spindly and activity.  The
budget is dealt so that every cell gets the same number of rules, in proportion to its
weight, or all it has if that is fewer (`deal`).  So a family's share follows from how
many cells it can reach.  Within a cell the traits are alike, and the other metrics
decide: each pick is the rule least like those already picked (`spread`).  Only exact
duplicates are ever thrown out for being alike; similar rules simply come last.

A rule belongs to a family if it passes from every new start.  One that passes several
goes where its cell is emptiest.  One that passes none, or only from some starts, is
"unknown", where cells are split further by how the rule behaves (`behaviour`).

Everything here that is a matter of taste is a field of `Choices`.
"""
import functools
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..analysis import metrics
from ..rulesets import life
from . import moore_families as families
from . import rule_search as rs


@dataclass(frozen=True)
class Choices:
    """The judgement calls in choosing rules.  None of these values has been tuned."""
    cells: int = 10                 # steps per trait: cells are 0.1 wide
    unknown_weight: float = 2.0     # unknown cells get this many times a family cell's share
    blank_weight: float = 0.25      # rules that empty or fill the scene from every start get this share
    noise_below: float = 0.25       # unknown rules with a lower pattern score are noise,
    noise_share: float = 0.05       # which may be at most this share of the unknown rules
    solid_above: float = 0.9        # unknown rules this full, with only small holes, get
    solid_weight: float = 0.25      # this share
    oversample: float = 2.0         # rules judged for every rule wanted
    flickers: float = 0.3           # unknown rules: "flickers" if it matches 2 steps ago this much better than 1,
    moves: float = 0.3              # "moves" above this drift,
    large: float = 0.2              # "large features" above this correlation 2-8 cells apart
    alike: float = 0.9              # metrics correlated above this share one vote


JUDGE_STARTS = (101, 102, 103)      # seeds of the new random starts; a family member passes from all
JUDGE_VERSION = 2                   # bump after changing what `judge` measures
EXTRA = ('fed', 'entropy', 'entropy swing')     # metrics only judged rules have
ALL_METRICS = rs.METRICS + EXTRA


# ---------------------------------------------------------------- judging

def entropy_swing(tables, n=60, skip=22, steps=120, smooth=10, seed=JUDGE_STARTS[0]):
    """(mean, swing) of each rule's input entropy: how evenly a step looks up the 512
    entries, in bits.  The swing is the largest rise from an earlier low, after `skip`
    steps, with the series smoothed over `smooth` steps.  Ordered rules read low and
    steady, chaotic ones high and steady; rules that move between the two swing
    (Wuensche & Gomez Soto, arXiv:2008.11279, who measure 200 steps)."""
    B = len(tables)
    soup = np.random.default_rng(seed).integers(0, 2, (n, n)).astype(np.uint8)
    state = np.broadcast_to(soup, (B, n, n))
    row = np.arange(B)[:, None, None]
    series = np.empty((steps, B))
    for t in range(skip + steps):
        code = life.moore_code(state)
        if t >= skip:
            p = np.bincount((row * 512 + code).ravel(), minlength=B * 512).reshape(B, 512) / (n * n)
            series[t - skip] = -(p * np.log2(np.maximum(p, 1e-12))).sum(axis=1)
        state = tables[row, code]
    total = np.cumsum(np.concatenate([np.zeros((1, B)), series]), axis=0)
    level = (total[smooth:] - total[:-smooth]) / smooth
    return series.mean(axis=0), (level - np.minimum.accumulate(level, axis=0)).max(axis=0)


@functools.lru_cache(maxsize=1)
def _handover():
    """The handover test's start, the buildings' rule, and where the buildings are."""
    state, material = families._handover_start()
    return state, material, families.handover_layout()


def trait_table(tables):
    """(B, 3) traits of moore_families.trait_values and (B,) of its 'fed' part, for a
    batch of rules at once."""
    B, first = len(tables), families.TRAIT_FROM
    density, spindly, settled = [], [], []
    for p0 in families.TRAIT_STARTS:
        run = families.Assay(n=families.TRAIT_N, p0=p0, steps=families.TRAIT_STEPS, burn=0,
                             record_from=first - 1).run(families.MOORE, tables, record=True)
        density.append(run.final.mean(axis=(1, 2)))
        spindly.append(np.atleast_1d(metrics.spindly(run.final, dims=2)))
        settled.append((run.history[..., 1:] | run.history[..., :-1]).mean(axis=(1, 2, 3)))
    start, material, buildings = _handover()
    state, before, active = np.broadcast_to(start, (B,) + start.shape), None, 0
    for t in range(families.TRAIT_STEPS):
        if t >= first:
            active = active + ((state | before) & ~buildings).sum(axis=(1, 2))
        before = state
        code = life.moore_code(state)
        state = np.where(buildings, material[code], tables[np.arange(B)[:, None, None], code])
    fed = active / ((families.TRAIT_STEPS - first) * (~buildings).sum())
    spindly = np.array(spindly)
    seen = np.isfinite(spindly)
    with np.errstate(invalid='ignore'):
        spindly = np.where(seen, spindly, 0).sum(axis=0) / seen.sum(axis=0)
    return np.column_stack([np.mean(density, axis=0), spindly, (np.mean(settled, axis=0) + fed) / 2]), fed


def judge(packed):
    """Judge a batch of bit-packed tables: {'passes': (B, families) how many of
    JUDGE_STARTS each passes from, 'metrics': (B, ALL_METRICS), 'traits': (B, 3)}."""
    tables = np.unpackbits(packed, axis=1, count=512)
    runs = [rs.measure(tables, seed) for seed in JUDGE_STARTS]
    values = np.array([v for _, v in runs])
    seen = np.isfinite(values)
    with np.errstate(invalid='ignore'):
        values = np.where(seen, values, 0).sum(axis=0) / seen.sum(axis=0)
    traits, fed = trait_table(tables)
    return {'passes': np.sum([m for m, _ in runs], axis=0).astype(np.uint8),
            'metrics': np.column_stack([values, fed, *entropy_swing(tables)]).astype(np.float32),
            'traits': traits.astype(np.float32)}


def _judged_recipe():
    return '\n'.join([f'judge v{JUDGE_VERSION} starts {JUDGE_STARTS} metrics {ALL_METRICS}',
                      families.recipe(), families.traits_recipe()])


def _keys(packed):
    return np.ascontiguousarray(packed).view('V64').ravel()


def judged(packed, folder, jobs=None, log=print, batch=32, save_every=100):
    """`judge` of every table, on `jobs` processes, reusing and adding to the results
    kept in `folder`/judged.npz.  Ctrl+C saves what has been judged, then passes on."""
    path, recipe = Path(folder) / 'judged.npz', _judged_recipe()
    names = ('tables', 'passes', 'metrics', 'traits')
    have = None
    if path.exists():
        with np.load(path) as data:
            if data['recipe'].item() == recipe:
                have = {k: data[k] for k in names}
    missing = packed if have is None else packed[~np.isin(_keys(packed), _keys(have['tables']))]
    log(f'judging {len(missing):,} rules ({len(packed) - len(missing):,} already done)')

    def add(done):
        nonlocal have
        parts = ([] if have is None else [have]) + done
        have = {k: np.concatenate([p[k] for p in parts]) for k in names}
        rs._write(path, {'recipe': np.array(recipe), **have})
    if len(missing):
        began = time.time()
        batches = [missing[i:i + batch] for i in range(0, len(missing), batch)]
        done = []
        pool = ProcessPoolExecutor(max(1, (os.cpu_count() or 3) - 2) if jobs is None else jobs)
        try:
            with rs.deaf_to_ctrl_c():
                results = pool.map(judge, batches)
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
    return {k: have[k][at] for k in names}


# ---------------------------------------------------------------- choosing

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
    ranks = np.column_stack([families._positions(v, v) for v in np.asarray(values, np.float64).T])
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


def behaviour(values, sensitive, choices):
    """What an unknown rule is like, as a number: bit 0 it flickers, 1 it moves, 2 its
    features are large, 3 it belongs to a family from some starts only."""
    M = rs.M
    return ((values[:, M['match 2']] - values[:, M['match 1']] > choices.flickers) * 1 +
            (values[:, M['drift']] > choices.moves) * 2 +
            (values[:, M['size']] > choices.large) * 4 + np.asarray(sensitive) * 8)


def is_solid(values, choices):
    """Nearly full lattices with only small holes: patterned, but dull to look at.  The
    sparse start may also die out."""
    dense, half, sparse = values[:, :3].T
    full = np.minimum(dense, half) > choices.solid_above
    return full & ((sparse > choices.solid_above) | (sparse < 0.02)) & (values[:, rs.M['size']] < choices.large)


def thin(keys, most, rng):
    """Indices, in order, of at most `most` random rows for each different key."""
    order = rng.permutation(len(keys))
    order = order[np.argsort(keys[order], kind='stable')]
    starts = np.flatnonzero(np.r_[True, np.diff(keys[order]) != 0])
    sizes = np.diff(np.r_[starts, len(keys)])
    return np.sort(order[np.arange(len(keys)) - np.repeat(starts, sizes) < most])


def choose(group, traits, values, sensitive, count, choices, rng, most=4000):
    """Indices of about `count` rules (see the module docstring).  `group` numbers the
    families, rs.UNKNOWN the unknown.  A cell with more than `most` rules (or ten times its
    even share) is first cut to that many at random: a long search finds millions."""
    group, trait_cell = np.asarray(group), rs.trait_cells(traits, choices.cells)
    noise = (group == rs.UNKNOWN) & rs.is_noise(values, choices.noise_below)
    dull = np.where(rs.is_blank(values), 1, np.where((group == rs.UNKNOWN) & is_solid(values, choices), 2, 0))
    kind = np.where(group == rs.UNKNOWN, behaviour(values, sensitive, choices), 0)
    keys = (((trait_cell * 3 + dull) * 16 + kind) * 2 + noise) * len(rs.GROUPS) + group
    rows = thin(keys, max(most, 10 * count // len(np.unique(keys))), rng)
    group, trait_cell, noise, dull, kind = (a[rows] for a in (group, trait_cell, noise, dull, kind))
    points = comparable(np.asarray(values)[rows], choices.alike)

    def pick(members, total):
        cells, at = np.unique(np.column_stack([group, trait_cell, dull, kind])[members], axis=0, return_inverse=True)
        at = at.ravel()
        weight = np.array([1.0, choices.blank_weight, choices.solid_weight])[cells[:, 2]]
        # the kinds in one unknown cell split its weight
        _, whole, kinds = np.unique(cells[:, :3], axis=0, return_inverse=True, return_counts=True)
        weight *= np.where(cells[:, 0] == rs.UNKNOWN, choices.unknown_weight, 1) / kinds[whole.ravel()]
        quota = deal(np.bincount(at, minlength=len(cells)), weight, total)
        order = np.argsort(at, kind='stable')
        ends = np.cumsum(np.bincount(at, minlength=len(cells)))
        out = []
        for c, end in enumerate(ends):
            if quota[c]:
                inside = members[order[ends[c - 1] if c else 0:end]]
                out.append(inside[spread(points[inside], quota[c])])
        return np.concatenate(out) if out else np.zeros(0, int)

    quiet = np.flatnonzero(~noise)
    chosen = pick(quiet, count)
    unknown = int((group[chosen] == rs.UNKNOWN).sum())
    static = np.flatnonzero(noise)
    allowed = min(len(static), int(choices.noise_share * unknown / (1 - choices.noise_share)))
    if allowed:
        # noise makes room for itself unless there is room to spare
        if len(chosen) + allowed > count:
            chosen = pick(quiet, count - allowed)
        chosen = np.concatenate([chosen, pick(static, allowed)])
    return rows[chosen]


def _rarest(member):
    """(N,) group of each row of (N, families) bool: of the families it passes, the one
    with the fewest rules overall; rs.UNKNOWN if none."""
    order = np.argsort(member.sum(axis=0), kind='stable')
    return np.where(member.any(axis=1), order[member[:, order].argmax(axis=1)], rs.UNKNOWN)


def _emptiest(member, trait_cell):
    """As `_rarest`, but each rule goes where its own cell has the fewest rules so far."""
    group = np.where(member.any(axis=1), member.argmax(axis=1), rs.UNKNOWN)
    several = member.sum(axis=1) > 1
    filled = {}
    for g, c in zip(group[~several], trait_cell[~several]):
        filled[g, c] = filled.get((g, c), 0) + 1
    for i in np.flatnonzero(several):
        options = np.flatnonzero(member[i])
        group[i] = min(options, key=lambda g: filled.get((g, trait_cell[i]), 0))
        filled[group[i], trait_cell[i]] = filled.get((group[i], trait_cell[i]), 0) + 1
    return group


def stopwatch(log):
    """lap(what): log the seconds since the last lap."""
    last = time.time()

    def lap(what):
        nonlocal last
        now = time.time()
        log(f'  [{now - last:7.1f} s] {what}')
        last = now
    return lap


def reach(found, group, cells, kinds):
    """How many cells the first 1/16, 1/8 ... of the search had reached, as text: when
    these stop growing, searching longer finds more of the same."""
    order = np.lexsort([found['shard'], found['run']])
    lines = []
    for name, rows in (('families', order[group[order] != rs.UNKNOWN]), ('unknown', order[group[order] == rs.UNKNOWN])):
        keys = (cells * 16 + kinds)[rows] * len(rs.GROUPS) + group[rows]
        counts = [len(np.unique(keys[:len(keys) // part])) for part in (16, 8, 4, 2, 1)]
        lines.append(f'cells reached by 1/16, 1/8, 1/4, 1/2 and all of the search, {name}: '
                     + ', '.join(f'{c:,}' for c in counts))
    return lines


def prune(folder, count, choices=Choices(), jobs=None, seed=0, log=print, pools=None):
    """Choose about `count` of the rules a search saved in `folder` and of `pools`
    (default: the family pools, judged like the rest).  Returns a database:
    {'tables' bit-packed, 'group' numbers into rs.GROUPS, 'traits', 'metrics'
    (ALL_METRICS), 'source' numbers into rs.SOURCES}, by group and then density.
    `count` may be a function of the judged tables."""
    rng = np.random.default_rng(seed)
    lap = stopwatch(log)
    found = rs.load_found(folder)
    lap(f'loading: {len(found["tables"]):,} different rules found')
    most = count if isinstance(count, int) else count(found['tables'][:5000])
    member = np.unpackbits(found['member'], axis=1, count=len(rs.FAMILIES)).astype(bool)
    values = found['values'].astype(np.float32)
    quick = _rarest(member)
    for line in reach(found, quick, rs.trait_cells(rs.quick_traits(values), choices.cells),
                      np.where(quick == rs.UNKNOWN, behaviour(values, np.zeros(len(values), bool), choices), 0)):
        log('  ' + line)
    short = choose(quick, rs.quick_traits(values), values, np.zeros(len(values), bool),
                   int(most * choices.oversample), choices, rng)
    lap(f'shortlisting: {len(short):,} rules')
    pools = families.load_pools() if pools is None else pools
    known = np.unique(np.packbits(np.concatenate(list(pools.values())), axis=1), axis=0)
    known = known[~np.isin(_keys(known), _keys(found['tables'][short]))]
    source = np.concatenate([found['source'][short], np.zeros(len(known), np.uint8)])     # 0: pool
    result = judged(np.concatenate([found['tables'][short], known]), folder, jobs, log)

    lap(f'judging: {len(source):,} rules, with {len(known):,} from the pools')
    if not isinstance(count, int):
        count = count(result['tables'])
    sure = result['passes'] == len(JUDGE_STARTS)
    group = _emptiest(sure, rs.trait_cells(result['traits'], choices.cells))
    sensitive = (group == rs.UNKNOWN) & result['passes'].any(axis=1)
    chosen = choose(group, result['traits'], result['metrics'], sensitive, count, choices, rng)
    chosen = chosen[np.lexsort([result['traits'][chosen, 0], group[chosen]])]
    lap(f'choosing: {len(chosen):,} rules of {count:,} wanted')
    noise = rs.is_noise(result['metrics'], choices.noise_below) & (group == rs.UNKNOWN)
    log(f'  {"":10}{"found":>12}{"shortlist":>12}{"judged so":>12}{"chosen":>10}{"cells":>8}')
    cell = rs.trait_cells(result['traits'], choices.cells)
    for g, name in enumerate(rs.GROUPS):
        mine = chosen[group[chosen] == g]
        log(f'  {name:10}{(quick == g).sum():12,}{(quick[short] == g).sum():12,}{(group == g).sum():12,}'
            f'{len(mine):10,}{len(np.unique(cell[mine])):8,}')
    log(f'  unknown rules judged: {noise.sum():,} noise, {sensitive.sum():,} in a family from some starts; '
        f'chosen: {noise[chosen].sum():,} and {sensitive[chosen].sum():,}')
    return {'tables': result['tables'][chosen], 'group': group[chosen].astype(np.uint8),
            'traits': result['traits'][chosen], 'metrics': result['metrics'][chosen],
            'sensitive': sensitive[chosen], 'source': source[chosen]}


def save(path, database, choices=Choices()):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rs._write(Path(path), {**database, 'groups': np.array(rs.GROUPS), 'metric_names': np.array(ALL_METRICS),
                           'recipe': np.array(f'{choices}\n{_judged_recipe()}')})


def load(path):
    """({group: (N, 512) tables}, {group: {trait: (N,) values}}) of a saved database, in
    the form of moore_families.load_pools and load_traits."""
    with np.load(path) as data:
        tables, group, traits, names = (data[k] for k in ('tables', 'group', 'traits', 'groups'))
    tables = np.unpackbits(tables, axis=1, count=512)
    pools = {str(n): tables[group == g] for g, n in enumerate(names) if (group == g).any()}
    return pools, {str(n): dict(zip(families.TRAITS, traits[group == g].T)) for g, n in enumerate(names)
                   if (group == g).any()}
