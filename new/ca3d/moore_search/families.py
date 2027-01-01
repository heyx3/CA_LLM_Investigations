"""Five families of Moore rules, each with its own parameters, and the pools of rules sorted into them.

Every rule belongs to the first family whose test it passes, from specific to general:

  loop      the scene repeats exactly: frozen, or blinking in a short cycle
  drift     patterns translate
  level     ends at about the same density from a sparse, half-full or dense start
  unstable  dies out from a dense start
  wacky     everything else

Members of a family differ in its PARAMETERS:

  density      mean density once settled, from a half-full start (for loop, from whichever
               start it loops from; for level, the mean of the three starts)
  compactness  share of cells whose 3x3 block is uniform, beyond what chance gives at that
               density: 0 or less looks like noise or a fine weave, 0.4 and up like solid
               pieces, and few rules pass 0.8
  blinking     share of the occupied cells that blink: 0 is frozen, 1 is all flashing
  heading      the smaller part of the movement (down or across) over the larger: 0 is along an axis,
               1 along a diagonal, and 0.5 is two cells one way for each one the other
  speed        cells moved per step, as a straight-line distance: at most 1 along an axis and
               1.41 along a diagonal
  settling     share of cells that stay the same from step to step at the end of the run: 1 has
               come to rest
  regrowth     density reached from a sparse start: whether the scene comes back once cleared
  friendly     how much stays active in the handover test, where neighbouring buildings
               keep feeding material in: a lattice starts as the settled pattern of
               HANDOVER_MATERIAL, five blocks ("buildings") keep running that rule, and the
               rule under test takes over the rest ("streets").  For level it is the mean of that and
               the share of the streets swept over at any time, between buildings that never rest:
               otherwise a rule that clears its ground yet lets thin bars fly across it, which are
               large in a scene, would score like one where nothing leaves the buildings
  stability    the densest start a rule survives: from denser ones it collapses (`survival`)
  vigor        1 minus the sparsest start it survives: near 1 it grows from a few cells, and at 0.5
               it needs half the lattice filled.  A few thin pillars left standing are not survival

Which way along its heading a drift rule moves is not a parameter: any rule can be turned or
mirrored (rulesets/life.py, transform_moore_rules) to go another way.  That never changes the
heading.

Pools.  data/rule_pools.npz holds a few thousand rules of every family with their parameters, a
database chosen by database.py from the rules the wide search found (search.py).
Scenes draw from it by family and by range of parameters, in the units above:

    draw_plan(['wacky', ('level', {'density': (0, 0.05)}), ('drift', {'heading': (0, 0)})], rng)

or by where each parameter's slider should be (0-1, see `slider`) and how much that matters (0-1):

    pick_near('loop', rng, compactness=(0.9, 1), density=(0.3, 0.5))

A seeded draw gives the same rules only for one build of the pools.  Code that needs one
particular rule set keeps the tables themselves (cityscape.REFERENCE_BANKS, the saved entries).
"""
import functools
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..analysis import metrics
from ..analysis.dynamics import Assay, Moore, Trial
from ..rulesets import life
from ..rulesets.lattice import time_last

POOLS = Path(__file__).resolve().parents[2] / 'data' / 'rule_pools.npz'
MOORE = Moore()                 # the space of 512-entry tables

# Each family and its parameters, described for whoever picks rules by them.  The texts are shown on
# the report's sheets and written with every database and its C++ (plain ASCII, please).  A name
# may mean something a little different in each family.
FAMILY_TOOLTIPS = {
    'loop': 'Settles into some mix of static shapes and oscillators (in 3D, pillars and repeated shapes).',
    'drift': 'Pushes structures across the grid (in 3D, produces a slope/leaning structure).',
    'level': 'These rulesets turn most initial states into the same kind of final state, with a near-constant density. '
             'Rules of density 0 reliably kill everything; rules of density 1 reliably fill everything.',
    'unstable': 'Collapses almost at once when very dense, and seldom recovers alone, but living material beside it '
                'often grows back in. Medium densities usually last; sparse ones may die out, stay sparse or grow.',
    'wacky': 'A grab-bag of rules that fit no other family. Who knows what they do!',
}
_DENSITY = ' share of cells which stay alive once things have settled.'
_COMPACTNESS = ('Size of the objects this rule creates; low values correspond to a noisy/textural output '
                'and large ones to a structured output.')
_FRIENDLY = 'How active the rule is when fed lots of new material from its border.'
_FRIENDLY_LEVEL = 'How active the rule is, and how far that activity reaches, when fed lots of new material from its border.'
_SETTLING = 'How fully this rule comes to rest, as the share of cells that stay the same each tick in the long run: '\
            '1 is completely at rest, 0 is every cell changing on every tick.'
PARAMETERS = {
    'loop': {
        'blinking': 'Proportion of cells that are usually left oscillating: '
                    '0 is completely frozen, 1 is completely flashing.',
        'density': 'Average' + _DENSITY,
        'compactness': _COMPACTNESS,
        'regrowth': 'How dense this rule grows from a nearly empty start.'},
    'drift': {
        'heading': 'Direction of travel: 0 is along an axis, 1 along a diagonal, and between them is a mixture. '
                   'Most rules are near 0, 0.5, and 1.',
        'speed': 'Amount of movement to expect per tick.',
        'density': 'Average' + _DENSITY,
        'compactness': _COMPACTNESS},
    'level': {
        'density': 'Usual' + _DENSITY,
        'settling': _SETTLING,
        'compactness': _COMPACTNESS,
        'friendly': _FRIENDLY_LEVEL},
    'unstable': {
        'friendly': _FRIENDLY,
        'stability': 'How dense a scene can be before this rule makes it collapse.',
        'vigor': 'How little material this rule needs to get going: near 1 it grows from a few cells, '
                 'at 0.5 a scene less than half full dies out or is left with scraps.',
        'compactness': _COMPACTNESS},
    'wacky': {
        'settling': _SETTLING,
        'density': 'Average' + _DENSITY,
        'compactness': _COMPACTNESS},
}
FAMILIES = tuple(PARAMETERS)
ALL_PARAMETERS = tuple(dict.fromkeys(p for names in PARAMETERS.values() for p in names))
VERSION = 7                     # bump after changing how something is measured

STEPS, CYCLE = 100, 12          # run length; a loop repeats after CYCLE steps, so in 1, 2, 3, 4, 6 or 12
STARTS = {'dense': Assay(n=96, steps=STEPS, p0=0.85), 'half': Assay(n=96, steps=STEPS, init='coin'),
          'sparse': Assay(n=96, steps=STEPS, p0=0.05)}

REPEATS = 0.005                 # loop: at most this share of cells may differ one CYCLE apart
SETTLED = (0.15, 0.85)          # ... at a density in this range
MOVES = 0.3                     # drift: see `motion`
DRIFTING = (0.02, 0.85)
AGREES = 0.1                    # level: largest difference in final density between starts
EMPTY = 0.02                    # unstable: density left from a dense start

# unstable: the starting densities tried, and how much must be left for a start to count as survived
SURVIVAL_STARTS = (0.01, 0.02, 0.035, *(i / 20 for i in range(1, 20)))
SURVIVES = 0.05

# The handover test.  The material is one of the reference cityscape's fine banks: its frozen
# pattern has no isolated cells and is about 0.66 dense.
HANDOVER_MATERIAL = 'B24/S1234568 ^14,140,214,495'
# ... and one that never rests, about 0.6 dense, so that it sheds all the time.  Of 17 materials tried
# it was one of two that best set off the rules known to let bars fly across them.
HANDOVER_RESTLESS = '00000af00000a0f0afffffa50afff5af5aa00a00000000a0f5fffff5f5f5fffff50f5fa5a5aff0ff0faf550f55f05f5f05af055a0f555a5f5055ff5afaffaaa5'
HANDOVER_N, HANDOVER_STEPS = 96, 64
HANDOVER_FROM = 32              # activity counts from this step on
HANDOVER_BLOCK = 8              # the layout is in blocks of 8 x 8 cells

# SHIFT_RULES[b]: the rule "copy neighbour b" (life.NEIGHBOUR_OFFSETS[b]); every pattern moves
# one cell per step
SHIFT_RULES = np.array([[(code >> b) & 1 for code in range(512)] for b in range(8)], np.uint8)

# Where each parameter's steps begin, after the first: a value equal to one of these numbers is in
# the step that begins there, not the one before.  They are uneven on purpose: searching and
# choosing give every step an equal share, so a range gets more rules where its steps are narrow.
# A family can have steps of its own for a parameter.
CELL_STEPS = {
    'compactness': (0.1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),     # most steps where scenes have large pieces
    'density': (0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8),       # a gentle tilt toward sparse
    'blinking': (0.02, 0.1, 0.3, 0.5, 0.7, 0.9),
    'heading': (0.05, 0.95),                                # axis, neither, diagonal
    'speed': (0.4, 0.7, 0.95, 1.2),
    'settling': (0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.995),
    'regrowth': (0.02, 0.1, 0.2, 0.35, 0.6),
    'friendly': (0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9),
    'stability': (0.6, 0.68, 0.75, 0.8, 0.85),
    'vigor': (0.6, 0.75, 0.9, 0.96, 0.985),                 # half of the rules found are above 0.95
    ('level', 'density'): (0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98),    # it aims for one: even steps
}


def cell_bounds(family, name, values):
    """The edges of the steps that `values`, one parameter of all of a family's rules, are in: the
    smallest value, the CELL_STEPS between, and the largest.  One more than there are steps."""
    low, high = float(np.min(values)), float(np.max(values))
    return [low, *(s for s in CELL_STEPS.get((family, name), CELL_STEPS[name]) if low < s < high), high]


def recipe():
    """The definitions as text, saved with results so that stale ones are noticed."""
    names = {f: tuple(p) for f, p in PARAMETERS.items()}
    # (the wording is older than the module's name; changing it would discard every saved judgement)
    return (f'ordered families v{VERSION}: {names}; {STARTS}; cycle {CYCLE}, repeats {REPEATS}, '
            f'settled {SETTLED}, moves {MOVES}, drifting {DRIFTING}, agrees {AGREES}, empty {EMPTY}, '
            f'survives {SURVIVES} from {SURVIVAL_STARTS}')


def relative_compactness(compactness, density):
    """Compactness beyond what independent cells of that density would have."""
    chance = density ** 9 + (1 - density) ** 9
    return (compactness - chance) / np.maximum(1 - chance, 1e-6)


def heading(down, right):
    """0-1 for each displacement: 0 along an axis, 1 along a diagonal."""
    down, right = np.abs(down), np.abs(right)
    return np.minimum(down, right) / np.maximum(np.maximum(down, right), 1e-9)


def motion(history, lag=6, reach=6):
    """How much better each final lattice matches the one `lag` steps earlier when displaced (by
    up to `reach` cells) than in place, and that displacement in cells per step (down, right).
    The first is about 0 for patterns that stay put or churn, and 1 for a rigid translation."""
    now, before = history[..., -1], history[..., -1 - lag]
    share = metrics.overlaps(now, before, reach) / np.maximum(now.sum(axis=(1, 2)), 1)[:, None]
    best = 1 + share[:, 1:].argmax(axis=1)
    score = share[np.arange(len(share)), best] - share[:, 0]
    near = np.r_[0:reach + 1, -reach:0]
    # overlaps() reports the displacement that carries `before` onto `now`
    return score, near[best // len(near)] / lag, near[best % len(near)] / lag


def measure(tables, seed=1):
    """{name: (B,) values} of 512-entry tables: everything `classify` and the parameters
    need but 'friendly', 'stability' and 'vigor', which are slow and which few rules need."""
    tables = np.asarray(tables, np.uint8)
    out = {}
    for name, assay in STARTS.items():
        history = Trial(MOORE, tables, replace(assay, seed=seed, record_from=STEPS - 2 * CYCLE)).history
        cycle = history[..., -CYCLE:].astype(bool)
        occupied, always = cycle.any(axis=-1).mean(axis=(1, 2)), cycle.all(axis=-1).mean(axis=(1, 2))
        now, before = history[..., -1], history[..., -1 - CYCLE]
        out[f'density {name}'] = cycle.mean(axis=(1, 2, 3))
        out[f'unrepeated {name}'] = (now != before).mean(axis=(1, 2))
        out[f'blinking {name}'] = (occupied - always) / np.maximum(occupied, 1e-9)
        out[f'compactness {name}'] = relative_compactness(metrics.compactness(now, dims=2), now.mean(axis=(1, 2)))
        if name == 'half':
            out['change'] = (history[..., 1:] != history[..., :-1]).mean(axis=(1, 2, 3))
            score, down, right = motion(history)
            out |= {'moves': score, 'speed': np.hypot(down, right), 'heading': heading(down, right)}
    return out


def handover_layout():
    """(HANDOVER_N, HANDOVER_N) bool, True on the buildings: four 24 x 24 and a 16 x 16, which
    leave 72% of the lattice as streets."""
    blocks = np.zeros((HANDOVER_N // HANDOVER_BLOCK,) * 2, bool)
    for x in (1, 7):
        for y in (1, 7):
            blocks[x:x + 3, y:y + 3] = True
    blocks[5:7, 5:7] = True
    return np.kron(blocks, np.ones((HANDOVER_BLOCK, HANDOVER_BLOCK), bool))


@functools.lru_cache(maxsize=2)
def _handover_start(material):
    material = life.parse_bank(material)
    return Assay(n=HANDOVER_N, p0=0.85, steps=45, burn=40).run(MOORE, material[None]).final[0], material


def _handover(tables, material=HANDOVER_MATERIAL):
    """The (B, n, n) lattices of the handover test, before each of its steps."""
    state, material = _handover_start(material)
    buildings, row = handover_layout(), np.arange(len(tables))[:, None, None]
    state = np.broadcast_to(state, (len(tables),) + state.shape)
    for _ in range(HANDOVER_STEPS):
        yield state
        code = life.moore_code(state)
        state = np.where(buildings, material[code], tables[row, code])


def handover_run(table, material=HANDOVER_MATERIAL):
    """(n, n, HANDOVER_STEPS) bool record of one table's handover test, and the street mask."""
    return time_last(np.array([s[0] for s in _handover(np.asarray(table)[None], material)], bool)), ~handover_layout()


def friendly(tables):
    """(B,) share of the streets alive at a step or the step before, from HANDOVER_FROM on."""
    streets, before, active = ~handover_layout(), None, 0
    for t, state in enumerate(_handover(tables)):
        if t >= HANDOVER_FROM:
            active = active + ((state | before) & streets).sum(axis=(1, 2))
        before = state
    return active / ((HANDOVER_STEPS - HANDOVER_FROM) * streets.sum())


def swept(tables):
    """(B,) share of the streets alive at any time from HANDOVER_FROM on, between restless buildings."""
    streets, touched = ~handover_layout(), False
    for t, state in enumerate(_handover(tables, HANDOVER_RESTLESS)):
        if t >= HANDOVER_FROM:
            touched = touched | (state > 0)
    return (touched & streets).sum(axis=(1, 2)) / streets.sum()


def survival(tables, seed=1):
    """(stability, vigor), (B,) each, of unstable rules: about the densest start each survives, and 1
    minus the sparsest.

    Each of SURVIVAL_STARTS stands for the densities nearest to it.  Counting up from the best
    start, stability is where the range would end if all the densities survived were next to each
    other; vigor is the same downward.  That way one lucky or unlucky start moves an edge only a
    little, where looking for the first start that fails would let it decide.  A start survives if
    SURVIVES is left, or half of what the best start leaves if that is less.  One that leaves
    less counts for the square of its share of that, so the last scraps hardly count.  Both are means
    of two random starts."""
    starts = np.array(SURVIVAL_STARTS)
    edges = np.r_[0, (starts[1:] + starts[:-1]) / 2, 1]
    found = []
    for s in (seed, seed + 1):                      # each run is judged by itself: a rule can die in one and fill the other
        left = np.array([Trial(MOORE, tables, replace(STARTS['dense'], p0=p, seed=s, record_from=STEPS - CYCLE))
                         .history[..., -CYCLE:].mean(axis=(1, 2, 3)) for p in SURVIVAL_STARTS])
        # the dense start kills every unstable rule, so none is at its best from there or beyond
        best = left[starts < STARTS['dense'].p0].argmax(axis=0)
        enough = np.minimum(SURVIVES, np.maximum(left.max(axis=0), 1e-9) / 2)
        survived = np.minimum(left / enough, 1) ** 2 * np.diff(edges)[:, None]
        above = np.arange(len(starts))[:, None] >= best
        found.append((edges[best] + (survived * above).sum(axis=0), 1 - edges[best] + (survived * ~above).sum(axis=0)))
    return np.mean(found, axis=0)


def _within(x, band):
    return (x >= band[0]) & (x <= band[1])


def first_family(loops, moves, half, densities, dense):
    """(B,) family index from the five tests, in order."""
    return np.argmax([loops, (moves >= MOVES) & _within(half, DRIFTING), np.ptp(densities, axis=0) <= AGREES,
                      dense <= EMPTY, np.ones(len(half), bool)], axis=0)


def classify(m):
    """(family index, parameters) of each rule measured in `m`: the first family in
    FAMILIES it passes, and {name: (B,) values}, taken from the start that suits it."""
    loops = {s: (m[f'unrepeated {s}'] <= REPEATS) & _within(m[f'density {s}'], SETTLED) for s in ('half', 'dense')}
    densities = np.stack([m[f'density {s}'] for s in STARTS])
    family = first_family(loops['half'] | loops['dense'], m['moves'], m['density half'], densities, m['density dense'])
    from_dense = (family == 0) & ~loops['half']
    values = {k: np.where(from_dense, m[f'{k} dense'], m[f'{k} half']) for k in ('density', 'blinking', 'compactness')}
    values['density'] = np.where(family == FAMILIES.index('level'), densities.mean(axis=0), values['density'])
    return family, values | {'heading': m['heading'], 'speed': m['speed'], 'settling': 1 - m['change'],
                             'regrowth': m['density sparse'], 'from dense': from_dense}


def judge(packed, seed=1):
    """A batch of bit-packed tables, run and sorted: {'family', 'from dense', 'parameters':
    (B, ALL_PARAMETERS), NaN where the rule's family does not have that one}."""
    tables = np.unpackbits(packed, axis=1, count=512)
    family, values = classify(measure(tables, seed))
    for name in ('friendly', 'stability', 'vigor'):
        values[name] = np.full(len(tables), np.nan)
    has = np.array([[p in PARAMETERS[f] for p in ALL_PARAMETERS] for f in FAMILIES])[family]
    handed = has[:, ALL_PARAMETERS.index('friendly')]
    if handed.any():
        values['friendly'][handed] = friendly(tables[handed])
    level = family == FAMILIES.index('level')
    if level.any():
        values['friendly'][level] = (values['friendly'][level] + swept(tables[level])) / 2
    unstable = family == FAMILIES.index('unstable')
    if unstable.any():
        values['stability'][unstable], values['vigor'][unstable] = survival(tables[unstable], seed)
    parameters = np.where(has, np.column_stack([values[p] for p in ALL_PARAMETERS]), np.nan)
    return {'family': family.astype(np.uint8), 'from dense': values['from dense'], 'parameters': parameters.astype(np.float32)}


def cells(family, parameters):
    """(N,) numbers of the cells the rules are in: a cell is one family's rules within one step
    (CELL_STEPS) of each of its parameters.  `parameters` is (N, ALL_PARAMETERS)."""
    family = np.asarray(family, np.int64)
    out, most = family, max(map(len, CELL_STEPS.values())) + 2
    for i, name in enumerate(ALL_PARAMETERS):
        x = parameters[:, i]
        step = np.searchsorted(CELL_STEPS[name], x, side='right')
        for f, own in enumerate(FAMILIES):
            if (own, name) in CELL_STEPS:
                step = np.where(family == f, np.searchsorted(CELL_STEPS[own, name], x, side='right'), step)
        out = out * most + np.where(np.isnan(x), 0, step + 1)
    return out


# ---------------------------------------------------------------- pools

def read_database(path):
    """({family: (N, 512) tables}, {family: {parameter: (N,) values}}) of a file written by
    database.save."""
    with np.load(path) as data:
        if 'parameter_names' not in data.files:
            raise ValueError(f'{path} was made with the old rule families')
        tables = np.unpackbits(data['tables'], axis=1, count=512)
        family, parameters, names = data['family'], data['parameters'], [str(n) for n in data['parameter_names']]
        families = [str(n) for n in data['families']]
    pools = {n: tables[family == f] for f, n in enumerate(families) if (family == f).any()}
    return pools, {n: {p: parameters[family == families.index(n), names.index(p)] for p in PARAMETERS[n]} for n in pools}


@functools.lru_cache(maxsize=1)
def _own_pools():
    return read_database(POOLS)


def load_pools():
    """{family: (N, 512) uint8 tables}.  Shared by every caller: do not change them."""
    return _own_pools()[0]


def load_parameters():
    """{family: {parameter: (N,) values}}, in the order of load_pools()."""
    return _own_pools()[1]


def check_family(family):
    if family not in PARAMETERS:
        raise ValueError(f'{family!r} is not a rule family ({", ".join(FAMILIES)}); hierarchy_designs.OLD_FAMILIES '
                         'has the role that replaced each of the older ones')


def allowed(family, limits, parameters=None):
    """Indices of the family's pool rules within `limits`: {parameter: (lowest, highest)}."""
    check_family(family)
    values = (load_parameters() if parameters is None else parameters)[family]
    unknown = set(limits) - set(values)
    if unknown:
        raise ValueError(f'{family} has no parameter {", ".join(sorted(unknown))}; it has {", ".join(values)}')
    ok = np.ones(len(next(iter(values.values()))), bool)
    for name, band in limits.items():
        ok &= _within(values[name], band)
    if not ok.any():
        raise ValueError(f'no {family} rule in the pools is within {limits}')
    return np.flatnonzero(ok)


def pick(family, rng, pools=None, parameters=None, **limits):
    """One table of `family`, drawn uniformly from its pool rules within `limits`."""
    check_family(family)
    pool = (load_pools() if pools is None else pools)[family]
    rows = allowed(family, limits, parameters) if limits else np.arange(len(pool))
    return pool[rows[rng.integers(len(rows))]]


def slider(family, name, values):
    """Where `values`, one parameter of all of a family's rules, sit on a 0-1 slider from the
    smallest to the largest of them.  Every step of CELL_STEPS is an equal length of it, so a
    range that many rules share (such as blinking near 0) is not squeezed into one end."""
    bounds = cell_bounds(family, name, values)
    return np.interp(values, bounds, np.linspace(0, 1, len(bounds)))


def nearest(family, wanted, best=16, parameters=None):
    """Indices of the `best` pool rules of the family that come closest to `wanted`, closest first:
    {parameter: (target, importance)}, both 0-1, the target being a place on its `slider`.

    A rule's error is the sum of (distance from the target) ** (1 / importance), so a parameter of
    low importance forgives all but large misses, and one of importance 0, or not in `wanted`, is
    ignored.  Rules exactly as close as the last one are included too, so there can be more than `best`."""
    check_family(family)
    values = (load_parameters() if parameters is None else parameters)[family]
    unknown = set(wanted) - set(values)
    if unknown:
        raise ValueError(f'{family} has no parameter {", ".join(sorted(unknown))}; it has {", ".join(values)}')
    if best < 1:
        raise ValueError(f'best must be at least 1, not {best}')
    error = np.zeros(len(next(iter(values.values()))))
    for name, (target, importance) in wanted.items():
        if not (0 <= target <= 1 and 0 <= importance <= 1):
            raise ValueError(f'{name}: target and importance must be 0-1, not {target} and {importance}')
        if importance > 0:
            error += np.abs(slider(family, name, values[name]) - target) ** (1 / importance)
    order = np.argsort(error, kind='stable')
    return order[error[order] <= error[order[min(best, len(order)) - 1]]]


def pick_near(family, rng, pools=None, parameters=None, best=16, **wanted):
    """One table of `family`, drawn uniformly from the `best` pool rules closest to what is wanted:
    parameter=(target, importance), see `nearest`.  There is always a closest rule, however far
    off: `nearest` gives the rows to look up in the parameters when that matters."""
    check_family(family)
    pool = (load_pools() if pools is None else pools)[family]
    rows = nearest(family, wanted, best, parameters)
    return pool[rows[rng.integers(len(rows))]]


def draw_plan(plan, rng, pools=None, parameters=None):
    """One table per entry of `plan`, as a (len(plan), 512) array.  An entry is a family, or
    (family, limits) to draw from part of it (see `allowed`)."""
    entries = [(e, {}) if isinstance(e, str) else e for e in plan]
    return np.stack([pick(family, rng, pools, parameters, **limits) for family, limits in entries]).astype(np.uint8)
