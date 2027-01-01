"""A long, wide search for Moore rules, run by many independent processes.

Every process ("core") runs its own set of chains:

  start      a rule from the family pools, or one made from nothing (GENERATORS), e.g. a
             random table forced to be symmetric, or a weighted sum of the neighbours.  A few
             extra chains start from the project's ORIGINALS instead, each of them once
  step       change the current rule with a random operator (OPERATORS), run the result
             from a random start nobody has used before, and move there if it still
             belongs to the chain's family (families.py) and is not mere noise
  coverage   a move toward a part of the family this core has already visited often is
             made less often, so chains spread out instead of settling where rules are
             common (see `Core.accept`).  The parts are families.cells, whose uneven
             steps send more of the search to compact and to sparse rules

On top of the chains, most tries are steered toward what has rarely been found (`Archive`):

  start      a rule from one of the cells with the fewest rules, counting everything found in the
             folder before: a pool rule, or one this core has found itself.  This matters most: a
             change to a rule from a rare cell is nearly 40 times likelier than average to land in one
  change     the same operators, but mostly those that have led from that family to rare cells
  flashing   rules that switch the whole lattice on and off are saved like any other, but never
             started from or counted as a success: they reach odd cells too easily (`is_flashing`)

Every rule measured is saved, whether or not its chain moved there: a failed step in one
family is often a member of another.  Only the plainest noise is dropped (`pattern_score`).
Choosing what to keep is a separate job (database.py), which can be repeated without searching again.

Cores share nothing but the folder they write to.  Each has its own random stream and
starts its chains from different families, and each run in the same folder gets new
streams, so a search can be stopped and continued at will.

Rules are told apart by METRICS, which also give a quick guess at the family and its
parameters (`guess`).  The real tests cost several times as much, so only the rules chosen in the
end get them.

Everything below that is a matter of taste rather than of fact is a field of `Settings`.
"""
import contextlib
import os
import signal
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import fft

from ..analysis import metrics
from ..analysis.dynamics import Assay, Trial
from ..rulesets import life
from . import families


@dataclass(frozen=True)
class Settings:
    """The search's judgement calls.  None of these values has been tuned."""
    from_pools: float = 0.5         # share of chains that start from a pool rule; the rest are made from nothing
    two_operators: float = 0.25     # share of steps that apply two operators instead of one
    max_moves: int = 50             # a chain restarts after moving this often, so no ancestor dominates,
    max_failures: int = 40          # or after failing this many steps in a row
    discard_below: float = 0.1      # rules with a lower pattern score are not even saved,
    wander_below: float = 0.18      # and chains do not move to ones below this
    original_chains: int = 8        # chains per core, besides the usual ones, that work through ORIGINALS
    steered: int = 64               # tries per core and step, besides the chains, that start from rare rules (0: none)
    family_share: float = 0.3       # share of those dealt equally to the families; the rest goes by their number of cells
    usual_odds: float = 0.25        # share of those that pick operators by the usual odds, not the learned ones
    flashing_above: float = 0.3     # flashing: the density swings by at least this much between steps
    blank_below: float = 0.02       # blank: from every start, this close to empty or to full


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


# The pairs of opposite neighbours (bits of the index): a line through the cell each way
LINES = ((7, 0), (6, 1), (5, 2), (4, 3))


def _agree_along_line(table, rng, mate, groups=None, members=None):
    """Make the rule care less about one direction.  The four patterns that differ only in the two
    neighbours along a random line form a group; in a share `groups` of them, a share `members` of
    the four switch to what most of the group does (a tie goes either way)."""
    groups = rng.uniform(0.2, 1) if groups is None else groups
    members = rng.uniform(0.5, 1) if members is None else members
    a, b = (1 << bit for bit in LINES[rng.integers(len(LINES))])
    group = INDEX & ~(a | b)
    votes = sum(table[group | on].astype(int) for on in (0, a, b, a | b))
    most = np.where(votes == 2, (rng.random(512) < 0.5)[group], votes > 2).astype(np.uint8)
    return np.where((rng.random(512) < groups)[group] & (rng.random(512) < members), most, table)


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
    'agree along a line': (1, _agree_along_line),
}
_OPS = [f for _, f in OPERATORS.values()]
_ODDS = np.array([w for w, _ in OPERATORS.values()], float)
_ODDS /= _ODDS.sum()

# How a saved rule came to be: a pool rule, a generator, the last operator applied, or one of
# ORIGINALS.  Saved by number, so new ones go at the end.
SOURCES = ('pool',) + tuple(GENERATORS) + tuple(OPERATORS) + ('original',)

# Every rule the project used or drew from before its first wide search, bit-packed: first the
# cityscape's (reference, then judged draws), then the other scenes' and experiments', then the
# rest of the two sets of pools they were drawn from.
ORIGINALS = Path(__file__).resolve().parents[2] / 'data' / 'original_rules.npz'


def load_originals():
    """(N, 512) uint8 tables."""
    with np.load(ORIGINALS) as data:
        return np.unpackbits(data['tables'], axis=1, count=512)


# ---------------------------------------------------------------- measuring rules

# The last is scattered single cells: it shows rules that make rods or fronts out of a seed but
# boil from any soup.
STARTS = {'dense': Assay(p0=0.85, burn=45), 'half': Assay(init='coin'), 'sparse': Assay(p0=0.05, burn=45),
          'small': Assay(n=64), 'seeds': Assay(p0=0.01, burn=45)}
FRAMES = 8                              # last frames kept of each run, for motion and flicker

METRICS = (
    'density dense', 'density half', 'density sparse', 'density seeds',     # final density from each start
    'spindly',          # share of live cells with at most one live neighbour, mean over the first three (or NaN)
    'settled',          # share of cells alive now or a step ago, mean over the first three
    'change', 'compactness', 'damage',                  # analysis/metrics.py; damage from the small start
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


def measure(tables, seed):
    """Run each 512-entry table from every one of STARTS, drawn with `seed`.
    Returns (B, len(METRICS)) float32."""
    tables = np.asarray(tables, np.uint8)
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
            score, dy, dx = families.motion(history)
            still = np.clip(score, 0, 1)
            found |= {'drift': score, 'moves down': dy * still, 'moves right': dx * still,
                      'change': trial.trajectory.change, 'compactness': metrics.compactness(final, dims=2)}
            for key, v in found.items():
                values[:, M[key]] = v
        if name == 'small':
            values[:, M['damage']] = trial.damage
    spindly = np.array(spindly)
    seen = np.isfinite(spindly)
    with np.errstate(invalid='ignore'):
        values[:, M['spindly']] = np.where(seen, spindly, 0).sum(axis=0) / seen.sum(axis=0)
    values[:, M['settled']] = np.mean(settled, axis=0)
    values[:, M['pattern']] = np.max(pattern, axis=0)
    return values


def is_blank(values, settings=Settings()):
    """Rules that empty or fill the lattice from every start."""
    d = values[:, :4]
    return np.minimum(d, 1 - d).max(axis=1) < settings.blank_below


def is_noise(values, below):
    """Rules whose output looks like static from every start: a pattern score under `below`."""
    return (values[:, M['pattern']] < below) & ~is_blank(values)


def is_flashing(values, settings=Settings()):
    """Rules that switch much of the lattice on and off together.  At a steady density d, at most
    2d of the cells can flip in a step (as many turn on as off), and at most 2(1 - d); any flips
    beyond that change the density.  Told from the half-full start."""
    d, change = values[:, M['density half']], values[:, M['change']]
    return change - 2 * np.minimum(d, 1 - d) > settings.flashing_above


def is_goal(values, settings=Settings()):
    """Rules worth steering toward: not noise, blank or flashing."""
    return ~(is_noise(values, settings.wander_below) | is_blank(values, settings) | is_flashing(values, settings))


def guess(values):
    """(family, parameters) as families.judge gives them, guessed from the saved
    METRICS.  'friendly' is guessed from how much stays active in a soup (its square root for level: a
    fit to 22,000 judged rules, rank correlation 0.87), 'stability' from what is left of a half-full and
    a dense start, and 'vigor' from what is left of a sparse one (fits to 800 unstable rules; on
    others guessed to be unstable, the correlations are 0.4 and 0.8)."""
    v = {k: values[:, i].astype(np.float32) for k, i in M.items()}
    dense, half, sparse, change = v['density dense'], v['density half'], v['density sparse'], v['change']
    steady = (change < 0.01) | ((v['match 2'] > 0.9) & (v['match 2'] - v['match 1'] > 0.1))
    densities = np.stack([dense, half, sparse])
    family = families.first_family(steady & families._within(half, families.SETTLED), v['drift'], half, densities, dense)
    # the saved displacements are weighted by the score, and were whole sixths of a cell
    score = np.maximum(np.clip(v['drift'], 0, 1), 1e-3)
    down, right = (np.rint(v[k] / score * 6) / 6 for k in ('moves down', 'moves right'))
    found = {'blinking': np.clip(change / np.maximum(half + change / 2, 1e-6), 0, 1),
             'density': np.where(family == families.FAMILIES.index('level'), densities.mean(axis=0), half),
             'compactness': families.relative_compactness(v['compactness'], half),
             'heading': families.heading(down, right), 'speed': np.hypot(down, right), 'settling': 1 - change,
             'friendly': np.where(family == families.FAMILIES.index('level'), np.sqrt(v['settled']), v['settled']),
             'regrowth': sparse,
             'stability': 0.66 + 0.15 * np.sqrt(half) + 0.58 * np.sqrt(np.minimum(dense, families.EMPTY)),
             'vigor': 0.69 + 5.5 * np.minimum(sparse, families.SURVIVES)}
    has = np.array([[p in families.PARAMETERS[f] for p in families.ALL_PARAMETERS] for f in families.FAMILIES])[family]
    return family, np.where(has, np.column_stack([found[p] for p in families.ALL_PARAMETERS]), np.nan).astype(np.float32)


# ---------------------------------------------------------------- steering toward rare rules

KEPT = 20                       # rules remembered per cell, to start from
RARE = 100                      # for the log: a cell with fewer rules than this is rare


class Archive:
    """How many rules have been found in each cell, up to KEPT of them, and which operators have led to
    rare cells.  `known` is what `explored` returns."""

    def __init__(self, known):
        self.counts = dict(zip(known['cell'].tolist(), known['count'].tolist()))
        self.rules = [{} for _ in families.FAMILIES]          # per family: cell -> up to KEPT tables
        self.starts = {}                                # cell -> tries begun there
        for cell, family, table in zip(known['rule cell'].tolist(), known['rule family'],
                                       np.unpackbits(known['tables'], axis=1, count=512)):
            self.rules[family].setdefault(cell, []).append(table)
        # per family and operator: tries, and successes, a rule counting 1 / (rules already in its
        # cell + 1).  They begin equal, as if each had been tried 10 times
        self.tried = np.full((len(families.FAMILIES), len(OPERATORS)), 10.0)
        self.success = np.full_like(self.tried, 0.5)

    def count(self, cell):
        return self.counts.get(cell, 0)

    def add(self, cell, family, table, rng):
        self.counts[cell] = n = self.count(cell) + 1
        kept = self.rules[family].setdefault(cell, [])
        if len(kept) < KEPT:
            kept.append(table)
        elif rng.random() < KEPT / n:
            kept[rng.integers(KEPT)] = table

    def pick(self, n, equal, rng):
        """`n` (table, family) to start from.  A family is picked by how many cells it has, but for
        a share `equal` of the picks, where all are as likely.  Within it, a cell is picked in
        proportion to 1 / (rules found there + tries begun there)."""
        begun = [f for f, cells in enumerate(self.rules) if cells]
        size = np.array([len(self.rules[f]) for f in begun], float)
        chosen, out = rng.choice(begun, n, p=equal / len(begun) + (1 - equal) * size / size.sum()), []
        for f in np.unique(chosen):
            cells = list(self.rules[f])
            odds = 1 / np.array([self.count(c) + self.starts.get(c, 0) for c in cells], float)
            for k in rng.choice(len(cells), (chosen == f).sum(), p=odds / odds.sum()):
                self.starts[cells[k]] = self.starts.get(cells[k], 0) + 1
                kept = self.rules[f][cells[k]]
                out.append((kept[rng.integers(len(kept))], int(f)))
        return out

    def odds(self, family, usual):
        """How likely each operator is to be picked: a share `usual` by _ODDS, the rest by success."""
        rate = self.success[family] / self.tried[family]
        return usual * _ODDS + (1 - usual) * rate / rate.sum()


def _placed(path):
    """(cell, family, bit-packed table) of each rule in a file that is worth steering toward."""
    values_of, names_of = ('metrics', 'metric_names') if path == families.POOLS else ('values', 'metrics')
    with np.load(path) as data:
        if tuple(data[names_of]) != METRICS:
            raise ValueError(f'{path} was saved with other metrics: search again, in a new folder')
        values, tables = data[values_of].astype(np.float32), data['tables']
    family, parameters = guess(values)
    goal = is_goal(values)
    return families.cells(family, parameters)[goal], family[goal], tables[goal]


def _tally(paths):
    return np.unique(np.concatenate([_placed(path)[0] for path in paths]), return_counts=True)


def explored(folder, jobs=1):
    """What there is to steer by: {'cell', 'count'}, every cell known and how many rules the pools
    and earlier finds in `folder` have in it; and {'rule cell', 'rule family', 'tables'}, the pools'
    rules, to start from.  (Not the finds: they were run only once, and half of those that look
    rare are flukes that land elsewhere when run again.)"""
    paths = [families.POOLS] + shards(folder)
    groups = [paths[i::jobs] for i in range(min(jobs, len(paths)))]
    if len(groups) == 1:
        tallies = [_tally(paths)]
    else:
        with ProcessPoolExecutor(len(groups)) as pool:
            tallies = list(pool.map(_tally, groups))
    cell, at = np.unique(np.concatenate([c for c, _ in tallies]), return_inverse=True)
    count = np.bincount(at, np.concatenate([n for _, n in tallies])).astype(np.int64)
    rule_cell, rule_family, tables = _placed(families.POOLS)
    return {'cell': cell, 'count': count, 'rule cell': rule_cell, 'rule family': rule_family, 'tables': tables}


# ---------------------------------------------------------------- the chains

OUTCOMES = ('tried', 'moved', 'not wacky', 'noise', 'blank')     # counted per source, for the log
SAVED = ('tables', 'values', 'source', 'moved', 'chain', 'step')


class Core:
    """One process's search: `width` chains stepped together (runs are batched), and if there
    are `originals`, settings.original_chains more.  Those begin from each original in turn and
    become ordinary chains once there are none left.  Given what is `known` (see `explored`),
    each step also makes settings.steered tries from an Archive of it.

    chain i:  tables[i], its rule; group[i], the number of the family it must stay in (-1 until
    its first rule has been measured); cell[i], where in that family it is."""

    def __init__(self, seed, index=0, width=32, settings=Settings(), pools=None, originals=(), known=None):
        self.ordinary, self.originals = width, list(originals)[::-1]
        width += settings.original_chains if len(originals) else 0
        self.settings, self.width = settings, width
        self.archive = Archive(known) if known is not None and settings.steered else None
        self.rng = np.random.default_rng(seed)
        self.pools = families.load_pools() if pools is None else pools
        self.families = [families.FAMILIES.index(f) for f in self.pools]      # those chains can start from
        self.finds = {}                 # family -> this core's recent rules, to mix with
        self.visits = {}                # cell -> how many rules were found there
        self.next_family = index        # cores begin with different families
        self.chains = 0
        self.tables = np.zeros((width, 512), np.uint8)
        self.group = np.full(width, -1)
        self.cell = np.zeros(width, np.int64)
        self.moves, self.failures, self.steps, self.chain = (np.zeros(width, np.int64) for _ in range(4))
        self.fresh = np.ones(width, bool)
        self.rows = []
        self.by_source = np.zeros((len(SOURCES) + 1, len(OUTCOMES)), np.int64)      # last: all steered tries
        self.rare = np.zeros((2, 2), np.int64)      # chains, steered: tries, and rules in RARE cells
        self.by_group = np.zeros(len(families.FAMILIES), np.int64)    # saved rules
        self.seconds = dict.fromkeys(('making', 'running', 'sorting', 'saving'), 0.0)

    def _begin(self, i):
        """A new chain's first rule, and where it came from."""
        self.moves[i] = self.failures[i] = self.steps[i] = 0
        self.chain[i], self.chains = self.chains, self.chains + 1
        if i >= self.ordinary and self.originals:
            self.group[i] = -1
            return self.originals.pop(), SOURCES.index('original')
        if self.rng.random() < self.settings.from_pools:
            family = self.families[self.next_family % len(self.families)]
            self.next_family += 1
            self.group[i] = family
            pool = self.pools[families.FAMILIES[family]]
            return pool[self.rng.integers(len(pool))], 0
        self.group[i] = -1
        k = self.rng.integers(len(GENERATORS))
        return list(GENERATORS.values())[k](self.rng), 1 + k

    def _mate(self, group):
        """Another rule of the family: one of this core's own finds, or a pool rule."""
        own = self.finds.get(group, [])
        if group not in self.families or (own and self.rng.random() < 0.5):
            return own[self.rng.integers(len(own))]
        pool = self.pools[families.FAMILIES[group]]
        return pool[self.rng.integers(len(pool))]

    def _change(self, table, family, odds=_ODDS):
        """A changed rule, and the number of the last operator applied."""
        for _ in range(1 + (self.rng.random() < self.settings.two_operators)):
            op = self.rng.choice(len(_OPS), p=odds)
            table = _OPS[op](table, self.rng, self._mate(family))
        return table, 1 + len(GENERATORS) + op

    def _steered(self):
        """This step's steered tries: (rule, source) of each, and the families they began in."""
        if self.archive is None:
            return [], []
        begun = self.archive.pick(self.settings.steered, self.settings.family_share, self.rng)
        odds = [self.archive.odds(f, self.settings.usual_odds) for f in range(len(families.FAMILIES))]
        return [self._change(t, f, odds[f]) for t, f in begun], [f for _, f in begun]

    def _remember(self, tables, values, family, cells, source, begun):
        """Add a step's rules to the archive, and credit the operators of its steered tries."""
        archive, op = self.archive, source.astype(int) - 1 - len(GENERATORS)
        goal, first = is_goal(values, self.settings), self.width
        rare = np.array([g and archive.count(c) < RARE for g, c in zip(goal, cells.tolist())])
        self.rare += [[first, rare[:first].sum()], [len(begun), rare[first:].sum()]]
        for i, f in enumerate(begun, first):
            archive.tried[f, op[i]] += 1
            archive.success[f, op[i]] += goal[i] / (1 + archive.count(int(cells[i])))
        for i in np.flatnonzero(goal):
            archive.add(int(cells[i]), family[i], tables[i], self.rng)

    def accept(self, i, cell):
        """Whether chain i moves to a rule found in `cell`.  It always may if the
        cell has been visited no more than its present one, and otherwise with
        probability (visits here) / (visits there): over time that evens out the visits
        (a flat-histogram walk), however rare a cell's rules are."""
        here = self.visits.get(self.cell[i], 0) + 1
        return self.rng.random() * (self.visits.get(cell, 0) + 1) < here

    def step(self):
        """Advance every chain by one step and make the steered tries; adds the rules worth saving to
        `rows`.  Returns how many were tried."""
        t0 = time.perf_counter()
        made = [self._begin(i) if self.fresh[i] else self._change(self.tables[i], self.group[i]) for i in range(self.width)]
        steered, begun = self._steered()
        made += steered
        tried = len(made)
        tables = np.array([t for t, _ in made], np.uint8)
        t1 = time.perf_counter()
        values = measure(tables, seed=int(self.rng.integers(2, 2 ** 31)))
        t2 = time.perf_counter()
        family, parameters = guess(values)
        cells = families.cells(family, parameters)
        wacky = family == families.FAMILIES.index('wacky')
        static = is_noise(values, self.settings.wander_below)
        moved = np.zeros(tried, bool)
        for i in range(self.width):
            if self.group[i] < 0 and not static[i]:     # not from the pools: it joins the family it landed in
                self.group[i] = family[i]
            inside = self.group[i] == family[i] and not static[i]
            if inside and (self.fresh[i] or self.accept(i, cells[i])):
                self.tables[i], self.cell[i] = tables[i], cells[i]
                self.moves[i] += 1
                moved[i] = True
            self.failures[i] = 0 if moved[i] else self.failures[i] + 1
            if not static[i]:
                self.visits[cells[i]] = self.visits.get(cells[i], 0) + 1
                own = self.finds.setdefault(family[i], [])
                if len(own) < 200:
                    own.append(tables[i])
                else:
                    own[self.rng.integers(200)] = tables[i]
        chain, steps = (np.append(x, np.full(len(begun), -1)) for x in (self.chain, self.steps))    # steered: -1
        self.steps += 1
        self.fresh = ((self.fresh & ~moved[:self.width]) | (self.moves > self.settings.max_moves) |
                      (self.failures >= self.settings.max_failures))
        noise = is_noise(values, self.settings.discard_below)
        keep = ~noise
        source = np.array([s for _, s in made], np.uint8)
        if self.archive is not None:
            self._remember(tables, values, family, cells, source, begun)
        self.rows.append({'tables': np.packbits(tables, axis=1), 'values': values.astype(np.float16), 'source': source, 'moved': moved, 'chain': chain.astype(np.int32), 'step': steps.astype(np.int32)})
        self.rows[-1] = {k: v[keep] for k, v in self.rows[-1].items()}

        way = np.where(np.arange(tried) < self.width, source, len(SOURCES))
        np.add.at(self.by_source, way, np.column_stack([np.ones(tried, bool), moved, ~wacky & ~noise, noise,
                                                          is_blank(values, self.settings)]))
        self.by_group += np.bincount(family[keep], minlength=len(families.FAMILIES))
        for part, spent in (('making', t1 - t0), ('running', t2 - t1), ('sorting', time.perf_counter() - t2)):
            self.seconds[part] += spent
        return tried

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


def run_core(folder, seed, run, index, until, save_every, settings, progress=None, stop=None, jobs=1, known=None):
    """One process: search until the time `until`, or until the event `stop` is set,
    saving a shard every `save_every` seconds and at the end.  Each of `jobs` processes gets
    an equal share of the originals.  `known`: what earlier runs `explored`, to steer by."""
    folder = Path(folder)
    core = Core([seed, run, index], index, settings=settings, originals=load_originals()[index::jobs], known=known)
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
                           'source': core.by_source, 'group': core.by_group, 'rare': core.rare, 'seconds': dict(core.seconds)}))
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
             'found: ' + ', '.join(f'{g} {n:,}' for g, n in zip(families.FAMILIES, sum(c['group'] for c in cores)))]
    table = sum(c['source'] for c in cores)
    lines.append(f'{"source":26}' + ''.join(f'{o:>12}' for o in OUTCOMES))
    for name, row in list(zip(SOURCES + ('(all steered)',), table)) + [('all', table.sum(axis=0))]:
        lines.append(f'{name:26}{row[0]:12,}' + ''.join(f'{n / max(row[0], 1):12.1%}' for n in row[1:]))
    chains, steered = sum(c['rare'] for c in cores)
    if steered[0]:
        lines.append(f'landed in a rare cell (under {RARE} rules when found): {chains[1] / max(chains[0], 1):.2%} of the '
                     f"chains' tries, {steered[1] / steered[0]:.2%} of the {steered[0]:,} steered ones")
    return lines


def search(folder, seconds, seed=0, jobs=None, save_every=120, settings=Settings(), log=print):
    """Search for `seconds` on `jobs` processes (default: all hardware threads but two),
    adding to whatever `folder` holds.  Ctrl+C ends it early, with everything found so
    far saved.  Returns (rules tried, rules saved)."""
    import multiprocessing
    import queue
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    jobs = max(1, (os.cpu_count() or 3) - 2) if jobs is None else jobs
    run, known = next_run(folder), None
    if settings.steered:
        began, known = time.time(), explored(folder, jobs)
        log(f'steering by {known["count"].sum():,} rules known in {len(known["cell"]):,} cells, '
            f'{(known["count"] < RARE).sum():,} of them rare ({time.time() - began:.0f} s)')
    began = time.time()
    progress, stop = multiprocessing.Queue(), multiprocessing.Event()
    cores = [multiprocessing.Process(target=run_core, args=(
        folder, seed, run, i, began + seconds, save_every, settings, progress, stop, jobs, known)) for i in range(jobs)]
    log(f'run {run}: {jobs} cores for {seconds / 60:.1f} min, {len(load_originals()):,} original rules; {settings}')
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
    """Every rule saved in `folder`, exact duplicates removed: {'tables' (still bit-packed),
    'values', 'source'}.  Ten million rules take about 1 GB, and a little more on the way."""
    parts = []
    for path in shards(folder):
        with np.load(path) as data:
            if 'metrics' not in data.files or tuple(data['metrics']) != METRICS:
                raise ValueError(f'{path} was saved with other metrics: search again, in a new folder')
            parts.append({k: data[k] for k in ('tables', 'values', 'source')})
    if not parts:
        raise FileNotFoundError(f'no found_*.npz in {folder}: run the search first')
    # one array at a time, dropping its pieces, so that nothing is in memory twice for long
    found = {k: np.concatenate([p.pop(k) for p in parts]) for k in list(parts[0])}
    first = _first_of_each(found['tables'])
    return {k: found.pop(k)[first] for k in list(found)}


def _first_of_each(packed):
    """Indices, in order, of the first copy of each different bit-packed table.  They are told apart
    by a 64-bit hash, which sorts far faster than the tables; two of 13 million different ones
    share a hash with a chance of about 1 in 200,000."""
    words = np.ascontiguousarray(packed).view('<u8')
    odd = np.random.default_rng(0).integers(0, 2 ** 64, (2, words.shape[1]), np.uint64, endpoint=False) | np.uint64(1)
    key = np.zeros(len(words), np.uint64)
    for column, a, b in zip(words.T, *odd):
        x = (column ^ b) * a                        # wraps round, as intended
        key = (key ^ x ^ (x >> np.uint64(32))) * b
    return np.sort(np.unique(key, return_index=True)[1])
