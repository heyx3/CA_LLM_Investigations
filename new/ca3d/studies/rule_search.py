"""A long, wide search for Moore rules, run by many independent processes.

moore_families.build_pools starts from life-like rules and flips a few entries.  This
search goes much further from them.  Every process ("core") runs its own set of chains:

  start      a rule from the family pools, or one made from nothing (GENERATORS), e.g. a
             random table forced to be symmetric, or a weighted sum of the neighbours
  step       change the current rule with a random operator (OPERATORS), run the result
             from a random start nobody has used before, and move there if it still
             belongs to the chain's family (or is still unfamiliar and not mere noise)
  coverage   a move toward a part of the family this core has already visited often is
             made less often, so chains spread out instead of settling where rules are
             common (see `Core.accept`)

Every rule measured is saved, whether or not its chain moved there: a failed step in one
family is often a member of another.  Only the plainest noise is dropped (`pattern_score`),
and rules that do nothing in no family.  Choosing what to keep is a separate job (rule_database.py), which can be repeated without searching again.

Cores share nothing but the folder they write to.  Each has its own random stream and
starts its chains from different families, and each run in the same folder gets new
streams, so a search can be stopped and continued at will.

A rule in no family is "unknown".  Rules are told apart by METRICS, all measured from the
same runs that decide the families.

Everything below that is a matter of taste rather than of fact is a field of `Settings`.
"""
import contextlib
import os
import signal
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import fft

from ..analysis import metrics
from ..analysis.dynamics import Trial
from ..analysis.search import Band
from ..rulesets import life
from . import moore_families as families

FAMILIES = tuple(families.FAMILIES)
UNKNOWN = len(FAMILIES)                 # the group number of rules in no family
GROUPS = FAMILIES + ('unknown',)


@dataclass(frozen=True)
class Settings:
    """The search's judgement calls.  None of these values has been tuned."""
    from_pools: float = 0.5         # share of chains that start from a pool rule; the rest are made from nothing
    two_operators: float = 0.25     # share of steps that apply two operators instead of one
    max_moves: int = 50             # a chain restarts after moving this often, so no ancestor dominates,
    max_failures: int = 40          # or after failing this many steps in a row
    discard_below: float = 0.1      # unknown rules with a lower pattern score are not even saved,
    wander_below: float = 0.18      # and chains do not move to ones below this
    blank_below: float = 0.02       # blank: from every start, this close to empty or to full
    cells: int = 10                 # steps per trait (density, spindly, activity) when counting coverage


# ---------------------------------------------------------------- making and changing rules

INDEX = np.arange(512)
_PERMUTED = {(q, m): life.moore_permutation(q, m) for q in range(4) for m in (False, True)}


def _orbits(symmetries):
    """The 512 entries grouped into sets that the given symmetries map onto each other."""
    perms = np.array([_PERMUTED[s] for s in symmetries])
    seen, out = np.zeros(512, bool), []
    for i in range(512):
        if not seen[i]:
            orbit = np.unique(perms[:, i])
            seen[orbit] = True
            out.append(orbit)
    return out


# A rule whose entries agree within every orbit has that symmetry.  Mirrors and half
# turns still allow a preferred axis; quarter turns allow handedness only.
SYMMETRIES = {
    'full': _orbits(_PERMUTED),
    'quarter turns': _orbits([(q, False) for q in range(4)]),
    'half turn': _orbits([(0, False), (2, False)]),
    'mirror': _orbits([(0, False), (0, True)]),
    'diagonal mirror': _orbits([(0, False), (1, True)]),
}


def symmetrized(table, orbits, share, rng):
    """`table` with a `share` of the orbits each set to the value of one of its entries,
    picked at random.  (The share counts orbits, not entries: picking 25% of entries
    would already touch 90% of the eight-entry orbits.)"""
    out = table.copy()
    for orbit in orbits:
        if len(orbit) > 1 and rng.random() < share:
            out[orbit] = table[rng.choice(orbit)]
    return out


def _any_symmetry(rng):
    return SYMMETRIES[list(SYMMETRIES)[rng.integers(len(SYMMETRIES))]]


def _random_table(rng):
    return (rng.random(512) < rng.uniform(0.1, 0.9)).astype(np.uint8)


def _random_symmetric(rng):
    return symmetrized(_random_table(rng), _any_symmetry(rng), 1.0, rng)


def _random_part_symmetric(rng):
    return symmetrized(_random_table(rng), _any_symmetry(rng), rng.uniform(0.5, 1), rng)


def _random_totalistic(rng):
    return life.expand_to_moore((rng.random(18) < rng.uniform(0.2, 0.8)).astype(np.uint8))


def _weighted_band(rng):
    """Alive where a weighted sum of the block falls between two of its possible values.
    Neighbour weights are normal; the cell's own weighs three times as much."""
    weights = np.append(rng.normal(size=8), 3 * rng.normal())
    total = ((INDEX[:, None] >> np.arange(9)) & 1) @ weights
    low, high = np.sort(rng.choice(total, 2, replace=False))
    return ((total >= low) & (total <= high)).astype(np.uint8)


# Rules from nothing: rng -> table.  Each is as likely as the others.
GENERATORS = {
    'random, symmetric': _random_symmetric,
    'random, partly symmetric': _random_part_symmetric,
    'weighted band': _weighted_band,
    'totalistic': _random_totalistic,
    'random': _random_table,
}


def _flip_neighbour(table, rng, mate, share=1.0, bits=8):
    """Swap what the rule does when one neighbour is on and when it is off, for a
    `share` of the arrangements of the other cells."""
    bit = 1 << rng.integers(bits)
    chosen = (rng.random(512) < share)[INDEX | bit]
    return np.where(chosen, table[INDEX ^ bit], table)


def _ignore_neighbour(table, rng, mate):
    bit = 1 << rng.integers(8)
    return table[INDEX | bit] if rng.random() < 0.5 else table[INDEX & ~bit]


def _scramble(table, rng, share):
    return np.where(rng.random(512) < share, 1 - table, table)


def _flip_orbits(table, rng, mate):
    out = table.copy()
    for orbit in _any_symmetry(rng):
        if rng.random() < 0.02:
            out[orbit] ^= 1
    return out


def _shift_blend(table, rng, mate):
    take = rng.random(512) < rng.uniform(0.1, 0.5)
    return np.where(take, families.SHIFT_RULES[rng.integers(8)], table)


# Changes to a rule: (table, rng, mate) -> table, `mate` being another rule of the same
# family; and how often each is picked, relative to the others.
OPERATORS = {
    'scramble 2%': (1, lambda t, r, m: _scramble(t, r, 0.02)),
    'flip part of a neighbour': (1, lambda t, r, m: _flip_neighbour(t, r, m, 0.25)),
    'flip a neighbour': (1, _flip_neighbour),
    'ignore a neighbour': (1, _ignore_neighbour),
    'flip 2% of orbits': (1, _flip_orbits),
    'mix with another': (1, lambda t, r, m: np.where(r.random(512) < 0.5, t, m)),
    'births from another': (1, lambda t, r, m: np.concatenate([m[:256], t[256:]])),
    'blend with a shift': (1, _shift_blend),
    'symmetrize': (1, lambda t, r, m: symmetrized(t, _any_symmetry(r), r.uniform(0.2, 1), r)),
    'scramble 10%, symmetrize': (1, lambda t, r, m: symmetrized(_scramble(t, r, 0.1), _any_symmetry(r), 1.0, r)),
    'flip the cell itself': (0.25, lambda t, r, m: t[INDEX ^ 256]),
    'invert': (0.1, lambda t, r, m: 1 - t),
}
_OPS = [f for _, f in OPERATORS.values()]
_ODDS = np.array([w for w, _ in OPERATORS.values()], float)
_ODDS /= _ODDS.sum()

# How a saved rule came to be: a pool rule, a generator, or the last operator applied
SOURCES = ('pool',) + tuple(GENERATORS) + tuple(OPERATORS)


# ---------------------------------------------------------------- measuring rules

# The families' four starts, and one of scattered single cells.  No family is judged from
# that one; it shows rules that make rods or fronts out of a seed but boil from any soup.
STARTS = {'dense': families.DENSE, 'half': families.COIN, 'sparse': families.SPARSE, 'small': families.SMALL,
          'seeds': families.Assay(p0=0.01, burn=45)}
FRAMES = 8                              # last frames kept of each run, for motion and flicker
_TESTS = {name: [(f, families.FAMILIES[family].stages[0].criteria)
                 for f, family in enumerate(FAMILIES) if families.FAMILIES[family].stages[0].assay == assay]
          for name, assay in STARTS.items()}

METRICS = (
    'density dense', 'density half', 'density sparse', 'density seeds',     # final density from each start
    'spindly',          # as the trait, over the first three (NaN if nothing is ever alive)
    'settled',          # share of cells alive now or a step ago, mean over the first three
    'change', 'compactness', 'damage',                  # as in the families
    'drift',            # how much better the pattern matches its past when displaced
    'moves down', 'moves right',                        # that displacement, weighted by drift
    'near',             # correlation between adjacent cells
    'size',             # correlation 2, 4 and 8 cells apart: large features score high
    'upright',          # vertical minus horizontal correlation: which way stripes run
    'slanted',          # the same for the two diagonals
    'match 1', 'match 2',                               # correlation with 1 and 2 steps ago
    'pattern',          # how far from white noise, over the starts (see pattern_score)
)
M = {name: i for i, name in enumerate(METRICS)}


def _correlation(x, y, var):
    return (x * y).mean(axis=(1, 2)) / var


def _patterns(final, history):
    """Correlations of each lattice with itself displaced, and with earlier steps."""
    x = final.astype(np.float32)
    x -= x.mean(axis=(1, 2), keepdims=True)
    var = np.maximum((x * x).mean(axis=(1, 2)), 1e-3)

    def moved(dy, dx):
        return _correlation(x, np.roll(x, (dy, dx), axis=(1, 2)), var)
    down, right = {r: moved(r, 0) for r in (1, 2, 4, 8)}, {r: moved(0, r) for r in (1, 2, 4, 8)}
    one, other = moved(2, 2), moved(2, -2)
    past = []
    for lag in (1, 2, 6):
        y = history[..., -lag].astype(np.float32)
        past.append(_correlation(x, y - y.mean(axis=(1, 2), keepdims=True), var))
    return {'near': (down[1] + right[1]) / 2, 'size': np.mean([down[r] + right[r] for r in (2, 4, 8)], axis=0) / 2,
            'upright': down[2] - right[2], 'slanted': one - other,
            'match 1': past[0], 'match 2': past[1]}


PATCH, PATCHES = 32, ((0, 0), (48, 48))     # edge of the squares the score is measured on, and their corners
_FADE = np.hanning(FRAMES + 2)[1:-1].astype(np.float32)


def pattern_score(history):
    """(B,) how far each space-time record (B, n, n, FRAMES) is from white noise: its
    spectral flatness, as the log of the mean of the power spectrum minus the mean of
    its log.  0 is noise; about 0.2 to 0.4 is faintly grained; 1 and up is plainly
    patterned; a uniform record scores 0.

    White noise has the same power at every frequency, and any correlation, at any
    distance or slant through time, takes power from some and gives it to others.  Two
    small patches do as well as the whole lattice, at a tenth of the cost: they put 98%
    of rules on the same side of a cutoff, and white noise still scores within 0.05 of 0."""
    x = np.stack([history[:, y:y + PATCH, x:x + PATCH] for y, x in PATCHES], axis=1).astype(np.float32)
    x = x.reshape((-1,) + x.shape[2:])
    x -= x.mean(axis=(1, 2, 3), keepdims=True)
    varied = (x * x).mean(axis=(1, 2, 3)) > 1e-3
    spectrum = fft.rfftn(x * _FADE, axes=(1, 2, 3))         # faded in and out, as time does not wrap
    power = (spectrum.real ** 2 + spectrum.imag ** 2).reshape(len(x), -1)[:, 1:]
    mean = np.maximum(power.mean(axis=1), 1e-9)
    # the periodogram of white noise is exponentially distributed: its log averages Euler's constant lower
    score = np.log(mean) - np.log(power + 1e-6 * mean[:, None]).mean(axis=1) - np.euler_gamma
    return np.where(varied, score, 0).reshape(-1, len(PATCHES)).mean(axis=1)


def _motion(history, lag=6, reach=6):
    """Drift score and displacement in cells per step (down, right), as families.drift_score."""
    now, before = history[..., -1], history[..., -1 - lag]
    share = metrics.overlaps(now, before, reach) / np.maximum(now.sum(axis=(1, 2)), 1)[:, None]
    best = 1 + share[:, 1:].argmax(axis=1)
    score = share[np.arange(len(share)), best] - share[:, 0]
    near = np.r_[0:reach + 1, -reach:0]
    # overlaps() reports the displacement that carries `before` onto `now`
    return score, near[best // len(near)] / lag, near[best % len(near)] / lag


def measure(tables, seed):
    """Run each 512-entry table from every one of STARTS, drawn with `seed`.
    Returns (member, values): (B, families) bool and (B, len(METRICS)) float32.  With
    seed 1 the verdicts are those of moore_families.select."""
    tables = np.asarray(tables, np.uint8)
    member = np.zeros((len(tables), len(FAMILIES)), bool)
    values = np.zeros((len(tables), len(METRICS)), np.float32)
    spindly, settled, pattern = [], [], []
    for name, assay in STARTS.items():
        kept = {} if name == 'small' else {'record_from': assay.steps - FRAMES}
        trial = Trial(families.MOORE, tables, replace(assay, seed=seed, **kept))
        if name != 'small':
            history, final = trial.history, trial.trajectory.final
            values[:, M[f'density {name}']] = final.mean(axis=(1, 2))
            pattern.append(pattern_score(history))
        if name in ('dense', 'half', 'sparse'):
            spindly.append(np.atleast_1d(metrics.spindly(final, dims=2)))
            settled.append((final.astype(bool) | history[..., -1]).mean(axis=(1, 2)))
        if name == 'half':
            found = _patterns(final, history)
            score, dy, dx = _motion(history)
            still = np.clip(score, 0, 1)
            found |= {'drift': score, 'moves down': dy * still, 'moves right': dx * still,
                      'change': trial.trajectory.change, 'compactness': metrics.compactness(final, dims=2)}
            for key, v in found.items():
                values[:, M[key]] = v
        if name == 'small':
            values[:, M['damage']] = trial.damage
        for f, criteria in _TESTS[name]:
            member[:, f] = np.all([Band.of(c.band).contains(c.evaluate(trial)) for c in criteria], axis=0)
    spindly = np.array(spindly)
    seen = np.isfinite(spindly)
    with np.errstate(invalid='ignore'):
        values[:, M['spindly']] = np.where(seen, spindly, 0).sum(axis=0) / seen.sum(axis=0)
    values[:, M['settled']] = np.mean(settled, axis=0)
    values[:, M['pattern']] = np.max(pattern, axis=0)
    return member, values


def is_blank(values, settings=Settings()):
    """Rules that empty or fill the lattice from every start."""
    d = values[:, :4]
    return np.minimum(d, 1 - d).max(axis=1) < settings.blank_below


def is_noise(values, below):
    """Rules whose output looks like static from every start: a pattern score under `below`."""
    return (values[:, M['pattern']] < below) & ~is_blank(values)


def trait_cells(traits, cells):
    """(N,) numbers of the coverage cells holding each row of (density, spindly,
    activity): `cells` steps per trait, and one more for an undefined spindly."""
    step = np.where(np.isfinite(traits), np.clip(np.nan_to_num(traits) * cells, 0, cells - 1), cells).astype(np.int64)
    return (step[:, 0] * (cells + 1) + step[:, 1]) * (cells + 1) + step[:, 2]


def quick_traits(values):
    """Stand-ins for the three traits, from METRICS.  The real ones cost as much as the
    whole search step, so only rules on the shortlist get them (rule_database.py)."""
    return np.column_stack([values[:, :3].mean(axis=1), values[:, M['spindly']], values[:, M['settled']]])


# ---------------------------------------------------------------- the chains

OUTCOMES = ('tried', 'moved', 'in a family', 'noise', 'blank')     # counted per source, for the log
SAVED = ('tables', 'member', 'values', 'source', 'moved', 'chain', 'step')


class Core:
    """One process's search: `width` chains stepped together (runs are batched).

    chain i:  tables[i], its rule; group[i], the family it must stay in (UNKNOWN, or -1
    until its first rule has been measured); cell[i], where in that family it is."""

    def __init__(self, seed, index=0, width=32, settings=Settings(), pools=None):
        self.settings, self.width = settings, width
        self.rng = np.random.default_rng(seed)
        self.pools = families.load_pools() if pools is None else pools
        self.finds = {}                 # group -> this core's recent rules, to mix with
        self.visits = {}                # (group, cell) -> how many rules were found there
        self.next_family = index        # cores begin with different families
        self.chains = 0
        self.tables = np.zeros((width, 512), np.uint8)
        self.group = np.full(width, -1)
        self.cell = np.zeros(width, np.int64)
        self.moves, self.failures, self.steps, self.chain = (np.zeros(width, np.int64) for _ in range(4))
        self.fresh = np.ones(width, bool)
        self.rows = []
        self.by_source = np.zeros((len(SOURCES), len(OUTCOMES)), np.int64)
        self.by_group = np.zeros(len(GROUPS), np.int64)     # a rule in two families counts in both
        self.seconds = dict.fromkeys(('making', 'running', 'sorting', 'saving'), 0.0)

    def _begin(self, i):
        """A new chain's first rule, and where it came from."""
        self.moves[i] = self.failures[i] = self.steps[i] = 0
        self.chain[i], self.chains = self.chains, self.chains + 1
        if self.rng.random() < self.settings.from_pools:
            family = self.next_family % len(FAMILIES)
            self.next_family += 1
            self.group[i] = family
            pool = self.pools[FAMILIES[family]]
            return pool[self.rng.integers(len(pool))], 0
        self.group[i] = -1
        k = self.rng.integers(len(GENERATORS))
        return list(GENERATORS.values())[k](self.rng), 1 + k

    def _mate(self, group):
        """Another rule of the family: one of this core's own finds, or a pool rule."""
        own = self.finds.get(group, [])
        if group == UNKNOWN or (own and self.rng.random() < 0.5):
            return own[self.rng.integers(len(own))]
        pool = self.pools[FAMILIES[group]]
        return pool[self.rng.integers(len(pool))]

    def _change(self, i):
        table = self.tables[i]
        for _ in range(1 + (self.rng.random() < self.settings.two_operators)):
            op = self.rng.choice(len(_OPS), p=_ODDS)
            table = _OPS[op](table, self.rng, self._mate(self.group[i]))
        return table, 1 + len(GENERATORS) + op

    def accept(self, i, group, cell):
        """Whether chain i moves to a rule found in (group, cell).  It always may if the
        cell has been visited no more than its present one, and otherwise with
        probability (visits here) / (visits there): over time that evens out the visits
        (a flat-histogram walk), however rare a cell's rules are."""
        here = self.visits.get((group, self.cell[i]), 0) + 1
        return self.rng.random() * (self.visits.get((group, cell), 0) + 1) < here

    def step(self):
        """Advance every chain by one step; adds the rules worth saving to `rows`."""
        t0 = time.perf_counter()
        made = [self._begin(i) if self.fresh[i] else self._change(i) for i in range(self.width)]
        tables = np.array([t for t, _ in made], np.uint8)
        t1 = time.perf_counter()
        member, values = measure(tables, seed=int(self.rng.integers(2, 2 ** 31)))
        t2 = time.perf_counter()
        cells = trait_cells(quick_traits(values), self.settings.cells)
        blank = is_blank(values, self.settings)
        static = is_noise(values, self.settings.wander_below)
        known = member.any(axis=1)
        moved = np.zeros(self.width, bool)
        for i in range(self.width):
            groups = np.flatnonzero(member[i]) if known[i] else [UNKNOWN] if not (static[i] or blank[i]) else []
            if self.group[i] < 0 and len(groups):      # made from nothing: it joins a family it landed in
                self.group[i] = groups[self.rng.integers(len(groups))]
            inside = self.group[i] in groups
            if inside and (self.fresh[i] or self.accept(i, self.group[i], cells[i])):
                self.tables[i], self.cell[i] = tables[i], cells[i]
                self.moves[i] += 1
                moved[i] = True
            self.failures[i] = 0 if moved[i] else self.failures[i] + 1
            for g in groups:
                self.visits[g, cells[i]] = self.visits.get((g, cells[i]), 0) + 1
                own = self.finds.setdefault(g, [])
                if len(own) < 200:
                    own.append(tables[i])
                else:
                    own[self.rng.integers(200)] = tables[i]
        steps = self.steps.copy()
        self.steps += 1
        self.fresh = ((self.fresh & ~moved) | (self.moves > self.settings.max_moves) |
                      (self.failures >= self.settings.max_failures))
        noise = ~known & is_noise(values, self.settings.discard_below)
        blank &= ~known
        keep = ~(blank | noise)
        source = np.array([s for _, s in made], np.uint8)
        self.rows.append({'tables': np.packbits(tables, axis=1), 'member': np.packbits(member, axis=1),
                          'values': values.astype(np.float16), 'source': source,
                          'moved': moved, 'chain': self.chain.astype(np.int32), 'step': steps.astype(np.int32)})
        self.rows[-1] = {k: v[keep] for k, v in self.rows[-1].items()}

        np.add.at(self.by_source, source, np.column_stack([np.ones(self.width, bool), moved, known, noise, blank]))
        self.by_group += np.append(member.sum(axis=0), (keep & ~known).sum())
        for part, spent in (('making', t1 - t0), ('running', t2 - t1), ('sorting', time.perf_counter() - t2)):
            self.seconds[part] += spent
        return self.width

    def take(self):
        """The rules saved since the last call, as one dict of arrays."""
        rows, self.rows = self.rows, []
        return {k: np.concatenate([r[k] for r in rows]) for k in SAVED} if rows else None


# ---------------------------------------------------------------- running many cores

def _write(path, arrays):
    """Write an .npz so that a reader (or a crash) never sees half of one."""
    part = path.with_suffix('.part')
    with open(part, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(part, path)


@contextlib.contextmanager
def deaf_to_ctrl_c():
    """Processes started inside this ignore Ctrl+C for good (as does this one, until it
    ends).  A console sends Ctrl+C to every process in it, which would stop workers
    wherever they happen to be; instead only the main process hears it, and tells them."""
    if os.name == 'nt':
        import ctypes
        listen = ctypes.windll.kernel32.SetConsoleCtrlHandler       # (None, ignore?); children inherit it
        listen(None, True)
        try:
            yield
        finally:
            listen(None, False)
    else:
        before = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, before)


def run_core(folder, seed, run, index, until, save_every, settings, progress=None, stop=None):
    """One process: search until the time `until`, or until the event `stop` is set,
    saving a shard every `save_every` seconds and at the end."""
    folder = Path(folder)
    core = Core([seed, run, index], index, settings=settings)
    shard, last, tried, first = 0, time.time(), 0, time.time()

    def flush():
        nonlocal shard, last
        t0 = time.perf_counter()
        rows = core.take()
        if rows is not None and len(rows['tables']):
            save_found(folder / f'found_{run:03}_{index:02}_{shard:04}.npz', rows)
            shard += 1
        last = time.time()
        core.seconds['saving'] += time.perf_counter() - t0
        if progress is not None:
            progress.put((index, 0 if rows is None else len(rows['tables']),
                          {'tried': tried, 'first': first, 'last': last, 'chains': core.chains,
                           'source': core.by_source, 'group': core.by_group, 'seconds': dict(core.seconds)}))
    while time.time() < until and not (stop is not None and stop.is_set()):
        tried += core.step()
        if time.time() - last > save_every:
            flush()
    flush()


def save_found(path, rows):
    _write(path, {**rows, 'metrics': np.array(METRICS)})


def shards(folder):
    return sorted(Path(folder).glob('found_*.npz'))


def next_run(folder):
    """The first run number not yet used in `folder`: it seeds the run's streams."""
    return 1 + max([int(p.name.split('_')[1]) for p in shards(folder)] + [0])


def summary(cores, began):
    """Lines of text on how a run went, from the last report of each core."""
    cores = list(cores.values())
    if not cores or not sum(c['tried'] for c in cores):
        return ['nothing was tried']
    rate = np.sort([c['tried'] / max(c['last'] - c['first'], 1e-9) for c in cores])
    wait = [c['first'] - began for c in cores]
    tried = sum(c['tried'] for c in cores)
    lines = [f'cores started stepping after {min(wait):.1f} to {max(wait):.1f} s, and stopped within '
             f'{max(c["last"] for c in cores) - min(c["last"] for c in cores):.1f} s of each other',
             f'rules per second and core: slowest {rate[0]:.2f}, median {np.median(rate):.2f}, fastest {rate[-1]:.2f}',
             'per core: ' + ' '.join(f'{r:.1f}' for r in rate),
             'milliseconds of one core per rule: ' + ', '.join(
                 f'{part} {1000 * sum(c["seconds"][part] for c in cores) / tried:.1f}' for part in cores[0]['seconds']),
             f'chains started: {sum(c["chains"] for c in cores):,}',
             'found: ' + ', '.join(f'{g} {n:,}' for g, n in zip(GROUPS, sum(c['group'] for c in cores)))]
    table = sum(c['source'] for c in cores)
    lines.append(f'{"source":26}' + ''.join(f'{o:>12}' for o in OUTCOMES))
    for name, row in list(zip(SOURCES, table)) + [('all', table.sum(axis=0))]:
        lines.append(f'{name:26}{row[0]:12,}' + ''.join(f'{n / max(row[0], 1):12.1%}' for n in row[1:]))
    return lines


def search(folder, seconds, seed=0, jobs=None, save_every=120, settings=Settings(), log=print):
    """Search for `seconds` on `jobs` processes (default: all hardware threads but two),
    adding to whatever `folder` holds.  Ctrl+C ends it early, with everything found so
    far saved.  Returns (rules tried, rules saved)."""
    import multiprocessing
    import queue
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    families.load_pools()               # built once here if missing, not by every core
    jobs = max(1, (os.cpu_count() or 3) - 2) if jobs is None else jobs
    run, began = next_run(folder), time.time()
    progress, stop = multiprocessing.Queue(), multiprocessing.Event()
    cores = [multiprocessing.Process(target=run_core, args=(
        folder, seed, run, i, began + seconds, save_every, settings, progress, stop)) for i in range(jobs)]
    log(f'run {run}: {jobs} cores for {seconds / 60:.1f} min; {settings}')
    with deaf_to_ctrl_c():
        for c in cores:
            c.start()
    latest, saved, told, before = {}, 0, began, 0
    soon = save_every / 2
    every = max(soon, seconds / 24)         # after a first sign of life, keep a long run's log short
    while True:
        try:
            if progress.empty() and not any(c.is_alive() for c in cores) and progress.empty():
                break
            index, new, latest[index] = progress.get(timeout=1)
            saved += new
            if len(latest) == jobs and progress.empty() and time.time() - told > (every if before else soon):
                now, total = time.time(), sum(c['tried'] for c in latest.values())
                log(f'  {(now - began) / 60:6.1f} min: {total:,} tried, {saved:,} saved, '
                    f'{(total - before) / (now - told):.0f} tried per second')
                told, before = now, total
        except queue.Empty:
            pass
        except KeyboardInterrupt:
            if not stop.is_set():
                log('stopping: every core finishes its step and saves what it has')
            stop.set()
    for c in cores:
        c.join()
    failed = [i for i, c in enumerate(cores) if c.exitcode]
    if failed:
        raise RuntimeError(f'cores {failed} stopped with an error (shown above); what they had saved is kept')
    for line in summary(latest, began):
        log('  ' + line)
    total = sum(c['tried'] for c in latest.values())
    log(f'run {run} done: {total:,} tried ({total / (time.time() - began):.0f} per second), {saved:,} saved')
    return total, saved


def load_found(folder):
    """Every rule saved in `folder`, exact duplicates removed: a dict of SAVED arrays
    ('tables' and 'member' still bit-packed) plus 'run', 'core' and
    'shard' (how many files that core had written before in that run: a rough clock)."""
    parts = []
    for path in shards(folder):
        with np.load(path) as data:
            if 'metrics' not in data.files or tuple(data['metrics']) != METRICS:
                raise ValueError(f'{path} was saved with other metrics: search again, in a new folder')
            part = {k: data[k] for k in SAVED}
        _, run, core, shard = path.stem.split('_')
        part['run'] = np.full(len(part['tables']), int(run), np.int16)
        part['core'] = np.full(len(part['tables']), int(core), np.int16)
        part['shard'] = np.full(len(part['tables']), int(shard), np.int32)
        parts.append(part)
    if not parts:
        raise FileNotFoundError(f'no found_*.npz in {folder}: run the search first')
    found = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    whole = found['tables'].view('V64').ravel()
    first = np.sort(np.unique(whole, return_index=True)[1])
    return {k: v[first] for k, v in found.items()}
