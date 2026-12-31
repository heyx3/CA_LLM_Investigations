"""Hierarchical CAs described by families: designs, and the concrete CAs drawn from them.

A *design* gives every bank slot a *role*: a family of rules (moore_search/families.py), or a
named part of one.  It also has the layer scales, schedule, rotation and starting pattern.  A seed turns it into
a concrete CA: one table per slot, drawn from the family pools, and the starting
states.  An *instance* is that concrete CA written down (the design, its exact tables
and its start seed), so it rebuilds identically even after the pools change.

    d = Design((1, 2, 4), ('sky', 'loop', 'loop', 'wacky'), ('drift', 'drift'),
               roles={'sky': ('level', {'density': (0, 0.02)})})
    ca = d.build(seed=2, n=144)
    inst = Instance.draw(d, 2)                     # the same CA, tables kept
    saved.keep(saved.from_instance('my_city', inst, n=144))

ROLES are the ones scenes share.  Designs written before the families were replaced name the ten
old ones: their stored instances rebuild exactly, and new draws take the role that does the same
job now (OLD_FAMILIES).

The cityscape's design is cityscape.DESIGN; the reference cityscape is one instance of
it (cityscape.REFERENCE_BANKS, ic_seed 3).

Studies that draw rule sets from the pools keep them reproducible with a DrawLog: every
rule set a study uses is recorded under a key, and the study can be run again from that
record, taking the recorded tables instead of drawing (which the pools may no longer
give):

    log = DrawLog(recorded)                     # recorded: an earlier log.records(), or None
    banks = log.get('plan 4/2/2 seed 3', lambda: design.draw_banks(3), labels)
    log.save(out / 'rulesets.json')

Conventions.  How a seed becomes tables and starting states has been done two ways,
and both are kept, so that every seed recorded so far still gives the same CA:

  'design'     the tables: the fine layer's plan first, then each coarse layer.  The
               start seed is seed + 1000, and one generator seeded with it draws the
               coin flips of every layer, then the fine start, then the coarse
               pattern.  Used by every design scripts/search_hierarchies.py samples,
               and the default.
  'cityscape'  the tables: every layer first drawn from its coarse family (layer 0
               from layer 1's), then layer 0 replaced by the plan.  The start seed is
               the seed itself, and the coin flips, the fine start and the coarse
               pattern each get their own generator seeded with it.  This is how the
               reference cityscape was drawn (cityscape.make, cityscape.draw_banks).

Rotation is written as text: 'none', 'every<steps>' (hierarchy.RotateEvery) or
'ladder' / 'ladder<delta>' (hierarchy.RotateOnDensityLadder, delta 0.05 by default).
"""
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from ..moore_search import families
from ..rulesets import hierarchy, initial
from ..rulesets.rules import from_hex, to_hex

CONVENTIONS = ('design', 'cityscape')

# The roles hierarchical scenes give their bank slots: {role: (family, limits)}.  Each does the job
# of one of the older families (named in brackets), and its limits are where that family's rules
# measure in the new parameters, then narrowed until the same hierarchy_kinds layouts came out alike.
# What mattered there:
#   what sky's neighbours shed must not fly across it as slanted bars and sheets (low 'friendly'),
#     and texture must be nearly at rest ('settling') for the same reason
#   blocks and froth must fill the empty ground a territory spreads onto, which takes a high
#     'regrowth' or 'friendly': many rules that settle at the right density spread too slowly
#   pillars must come back where sky has cleared them ('regrowth')
#   rods must be sparse and not too fine, or they fill the volume with noise
# Studies may tune roles of their own, as cityscape.ROLES does.
ROLES = {
    # the fine layer's
    'sky': ('level', {'density': (0, 0.02), 'friendly': (0, 0.07)}),            # clears everything (dead)
    'pillars': ('loop', {'blinking': (0, 0.02), 'density': (0.15, 0.75),        # freezes what it is handed (static)
                         'compactness': (-0.1, 0.1), 'regrowth': (0.25, 1)}),
    'texture': ('level', {'density': (0.03, 0.22), 'settling': (0.975, 0.999),  # sparse, some moving (complex)
                          'friendly': (0.1, 0.85)}),
    'wisps': ('level', {'density': (0.02, 0.12), 'settling': (0.99, 1),         # wears down to a little (erode)
                        'friendly': (0.05, 0.45)}),
    'froth': ('level', {'density': (0.4, 0.78), 'settling': (0.5, 0.999),       # fine-grained, never at rest (edge)
                        'compactness': (-0.15, 0.1), 'friendly': (0.45, 1)}),
    'blocks': ('loop', {'blinking': (0, 0.05), 'density': (0.4, 0.85),          # fills empty ground, with gaps (grow)
                        'regrowth': (0.75, 1)}),
    'rock': ('level', {'density': (0.9, 0.97), 'settling': (0.99, 1)}),         # fills it nearly solid (grow)
    'rods': ('drift', {'speed': (0.95, 1.45), 'density': (0.15, 0.4),           # slanted strands (drift)
                       'compactness': (0.1, 0.4)}),
    # the coarse layers'
    'territory': ('loop', {'blinking': (0.001, 0.05), 'density': (0.12, 0.88),  # large pieces, flickering edges (slow)
                           'compactness': (0.25, 0.7)}),
    'fixed': ('loop', {'blinking': (0, 0.0005), 'density': (0.15, 0.85),        # large pieces, frozen (frozen)
                       'compactness': (0.25, 0.7)}),
    'sliding': ('drift', {'speed': (0.95, 1.45), 'density': (0.12, 0.5),        # large pieces that move (glide)
                          'compactness': (0.33, 0.75)}),
}

# The role that took over each older family's job
OLD_FAMILIES = {'dead': 'sky', 'static': 'pillars', 'complex': 'texture', 'edge': 'froth', 'erode': 'wisps',
                'grow': 'blocks', 'drift': 'rods', 'slow': 'territory', 'frozen': 'fixed', 'glide': 'sliding'}

# One letter per family or role in labels; otherwise it is the role's first, in lower case in a
# coarse layer.  The last two lines are the old families, which stored draws still name.
FAMILY_CODES = {'loop': 'L', 'drift': 'X', 'level': 'V', 'unstable': 'O', 'wacky': 'W', 'rods': 'X',
                'dead': 'D', 'static': 'S', 'complex': 'C', 'edge': 'E', 'erode': 'R',
                'grow': 'G', 'slow': 'w', 'frozen': 'f', 'glide': 'g'}


# ---------------------------------------------------------------- building blocks

def rotation_policy(spec):
    """A hierarchy.RotationPolicy from its text (see the module docstring); None for
    'none' or None.  A policy object is passed through."""
    if spec is None or spec == 'none':
        return None
    if isinstance(spec, hierarchy.RotationPolicy):
        return spec
    if spec.startswith('every'):
        return hierarchy.RotateEvery(int(spec.removeprefix('every')))
    if spec.startswith('ladder'):
        return hierarchy.RotateOnDensityLadder(float(spec.removeprefix('ladder') or 0.05))
    raise ValueError(f"rotation must be 'none', 'every<steps>' or 'ladder[<delta>]', not {spec!r}")


def downsample(field, factor):
    """Block mean over factor x factor blocks."""
    n = field.shape[0] // factor
    return field[:n * factor, :n * factor].reshape(n, factor, n, factor).mean(axis=(1, 3))


def _start_fn(start):
    return initial.STARTS[start] if isinstance(start, str) else start


def start_states(n, scales, ic_seed, start='blobs', coarse_start='coin', convention='design'):
    """Every layer's initial state: fair coin flips, except layer 0, which starts from
    `start`, and the coarse layers, which start from `coarse_start` drawn at fine
    resolution and block-averaged to each layer's scale ('coin' or None: coin flips).
    Starts are names in initial.STARTS or functions start(n, rng).  `convention`
    decides how the random numbers are drawn (see the module docstring)."""
    if convention not in CONVENTIONS:
        raise ValueError(f'convention must be one of {CONVENTIONS}, not {convention!r}')
    if convention == 'design':
        shared = np.random.default_rng(ic_seed)
        rng = lambda: shared                                    # noqa: E731
    else:
        rng = lambda: np.random.default_rng(ic_seed)            # noqa: E731
    states = hierarchy.random_states(n, scales, 2, rng())
    states[0] = _start_fn(start)(n, rng())
    if coarse_start not in (None, 'coin'):
        pattern = _start_fn(coarse_start)(n, rng()).astype(np.float64)
        for i, scale in enumerate(scales[1:], 1):
            states[i] = (downsample(pattern, scale) >= 0.5).astype(np.uint8)
    return states


def assemble(banks, scales, states, periods=None, rotation=None):
    """The HierarchicalCA: Moore rule banks (one (contexts, 512) array per layer),
    all-parents wiring, staggered phases, each layer's period its scale unless given,
    and `rotation` a policy or its text."""
    return hierarchy.HierarchicalCA(hierarchy.make_layers(banks, scales, periods), states,
                                    rotation=rotation_policy(rotation))


def slot_name(layer, context, n_banks):
    """L<layer>.<parent bits, nearest parent first>: L0.110 is layer 0's bank where
    layer 1 = 1, layer 2 = 1 and layer 3 = 0.  A layer with one bank is just L<layer>."""
    bits = format(context, f'0{n_banks.bit_length() - 1}b') if n_banks > 1 else ''
    return f'L{layer}.{bits}' if bits else f'L{layer}'


# ---------------------------------------------------------------- designs

@dataclass(frozen=True)
class Design:
    """A hierarchical CA described by roles, not tables (all-parents wiring).

    scales        layer scales, finest first
    plan          the fine layer's role for each context (2 ** (layers - 1) of them)
    coarse        each coarse layer's role, layer 1 first
    slowdown      coarse layer i updates every scale_i * slowdown steps
    rotation      'none', 'every<steps>' or 'ladder[<delta>]' (module docstring)
    coarse_start  'coin' (fair coin flips) or an initial.STARTS pattern, block-averaged
                  to each coarse layer's scale
    roles         {name: (family, limits)}: the roles in the plan and the coarse layers that are
                  not simply a family, with limits as families.draw_plan takes them
    convention    how a seed becomes tables and starts: 'design' or 'cityscape'
    """
    scales: tuple
    plan: tuple
    coarse: tuple
    slowdown: int = 1
    rotation: str = 'none'
    coarse_start: str = 'coin'
    roles: dict = field(default_factory=dict, hash=False)
    convention: str = 'design'

    def __post_init__(self):
        if len(self.plan) != hierarchy.n_contexts(0, len(self.scales)):
            raise ValueError(f'{len(self.scales)} layers need a plan of {hierarchy.n_contexts(0, len(self.scales))} '
                             f'families, not {len(self.plan)}')
        if len(self.coarse) != len(self.scales) - 1:
            raise ValueError(f'need one coarse family per coarse layer ({len(self.scales) - 1})')
        if self.convention not in CONVENTIONS:
            raise ValueError(f'convention must be one of {CONVENTIONS}, not {self.convention!r}')

    @property
    def label(self):
        """`scales | fine plan | coarse families | options`, one letter per role
        (FAMILY_CODES): the cityscape's design is '1.2.4.8 SSPPPPTT ttd'."""
        parts = ['.'.join(map(str, self.scales)),
                 ''.join(FAMILY_CODES.get(r) or r[0].upper() for r in self.plan),
                 ''.join(FAMILY_CODES.get(r) or r[0].lower() for r in self.coarse)]
        if self.slowdown > 1:
            parts.append(f'slow x{self.slowdown}')
        if self.rotation != 'none':
            parts.append(self.rotation)
        if self.coarse_start != 'coin':
            parts.append(self.coarse_start)
        return ' '.join(parts)

    def source(self, role):
        """(family, limits) the rules of a role are drawn from."""
        family, limits = self.roles.get(role, (role, {}))
        return ROLES[OLD_FAMILIES[family]] if family in OLD_FAMILIES else (family, limits)

    def role(self, layer, context):
        """The role of the bank in this slot."""
        return self.plan[context] if layer == 0 else self.coarse[layer - 1]

    def slot_roles(self):
        """Every slot's role, per layer (the nesting hierarchy.format_banks takes)."""
        return [list(self.plan)] + [[f] * hierarchy.n_contexts(i, len(self.scales))
                                    for i, f in enumerate(self.coarse, 1)]

    @property
    def periods(self):
        return [1] + [s * self.slowdown for s in self.scales[1:]]

    def ic_seed_for(self, seed):
        """The start seed rule draw `seed` is started from."""
        return seed + 1000 if self.convention == 'design' else seed

    def draw_banks(self, seed, pools=None, parameters=None):
        """Rule draw `seed`: one table per slot from the pool rules of its role, one (contexts, 512) array per layer.  `pools` and `parameters`:
        families.load_pools() and load_parameters() unless given."""
        rng = np.random.default_rng(seed)
        n_layers = len(self.scales)
        plan = [self.source(r) for r in self.plan]

        def coarse_layer(i, role):
            n_ctx = hierarchy.n_contexts(i, n_layers)
            return families.draw_plan([self.source(role)] * n_ctx, rng, pools, parameters)

        if self.convention == 'design':
            return ([families.draw_plan(plan, rng, pools, parameters)] +
                    [coarse_layer(i, f) for i, f in enumerate(self.coarse, 1)])
        banks = [coarse_layer(i, f) for i, f in enumerate(self.coarse[:1] + self.coarse)]
        banks[0] = families.draw_plan(plan, rng, pools, parameters)
        return banks

    def start_states(self, ic_seed, n):
        """Initial states: layer 0 from blobs, the coarse layers from coarse_start."""
        return start_states(n, self.scales, ic_seed, 'blobs', self.coarse_start, self.convention)

    def assemble(self, banks, states):
        """The HierarchicalCA running `banks` from `states` on this design's schedule."""
        return assemble(banks, self.scales, states, self.periods, self.rotation)

    def build(self, seed, n, pools=None, parameters=None):
        """The HierarchicalCA for rule draw `seed`, started from ic_seed_for(seed)."""
        return self.assemble(self.draw_banks(seed, pools, parameters), self.start_states(self.ic_seed_for(seed), n))

    def to_json(self):
        d = asdict(self)
        if d['convention'] == 'design':
            del d['convention']             # as written before conventions were named
        return d

    @classmethod
    def from_json(cls, d):
        return cls(tuple(d['scales']), tuple(d['plan']), tuple(d['coarse']), d.get('slowdown', 1),
                   d.get('rotation', 'none'), d.get('coarse_start', 'coin'),
                   {name: (family, {p: tuple(band) for p, band in limits.items()})
                    for name, (family, limits) in d.get('roles', {}).items()}, d.get('convention', 'design'))


# ---------------------------------------------------------------- instances

@dataclass
class Instance:
    """One concrete hierarchical CA: a design plus the exact tables and start seed it is
    built with.  It rebuilds identically whatever the pools; a subclass may add fields
    (they are written out by to_json and read back by from_json)."""
    design: Design
    banks: list             # per layer, (contexts, 512) uint8
    ic_seed: int

    @classmethod
    def draw(cls, design, seed, pools=None, parameters=None, **extra):
        """Rule draw `seed` of `design`, exactly as Design.build makes it."""
        return cls(design, design.draw_banks(seed, pools, parameters), design.ic_seed_for(seed), **extra)

    def build(self, n, ic_seed=None):
        """The HierarchicalCA on an n x n lattice, started from `ic_seed` if given."""
        states = self.design.start_states(self.ic_seed if ic_seed is None else ic_seed, n)
        return self.design.assemble([np.array(b, np.uint8) for b in self.banks], states)

    def formatted_banks(self):
        """The banks as text, hierarchy.format_banks style, with each slot's role."""
        return hierarchy.format_banks(self.banks, self.design.slot_roles())

    def to_json(self):
        extra = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ('design', 'banks', 'ic_seed')}
        return {**extra, 'design': self.design.to_json(), 'label': self.design.label,
                'banks': [[to_hex(b) for b in layer] for layer in self.banks], 'ic_seed': self.ic_seed}

    @classmethod
    def from_json(cls, d):
        banks = [np.array([from_hex(h, hierarchy.NEIGHBOURHOODS['moore'].n_patterns) for h in layer], np.uint8) for layer in d['banks']]
        extra = {f.name: d[f.name] for f in fields(cls) if f.name not in ('design', 'banks', 'ic_seed') and f.name in d}
        return cls(Design.from_json(d['design']), banks, d['ic_seed'], **extra)


# ---------------------------------------------------------------- recording draws

class DrawLog:
    """The rule sets a study uses, by key: drawn (and recorded), or, given the records
    of an earlier run, read back from them instead of drawn.

    recorded  None to draw; otherwise records as from records() or load(), a list of
              {'key', 'banks', ...}.  Replaying, a key with no record is an error: the
              study is not silently drawn again."""

    def __init__(self, recorded=None):
        self.recorded = None if recorded is None else {r['key']: r for r in recorded}
        self._made = {}

    @property
    def replaying(self):
        return self.recorded is not None

    def get(self, key, draw, labels=None, **info):
        """The rule banks (one (contexts, 512) array per layer) for `key`: draw() when
        drawing, the recorded tables when replaying.  `labels` (each bank's family, in
        the same nesting) and `info` (seeds, names: anything JSON) are recorded with
        them; replaying, info(key) gives the recorded info back."""
        if self.replaying:
            if key not in self.recorded:
                raise KeyError(f'no recorded rule set {key!r}')
            r = self.recorded[key]
            banks = hierarchy.parse_banks(r['banks'] if isinstance(r['banks'], list) else json.loads(r['banks']))
            info = {k: v for k, v in r.items() if k not in ('key', 'banks')}
        else:
            banks = [np.asarray(b, np.uint8) for b in draw()]
        self._made[key] = {'key': key, 'banks': hierarchy.format_banks(banks, labels), **info}
        return banks

    def note(self, key, **info):
        """Record more with `key` after get(), e.g. the state a draw left a generator in."""
        if not self.replaying:
            self._made[key].update(info)

    def info(self, key):
        """What was recorded with `key` besides its tables."""
        source = self.recorded if self.replaying else self._made
        return {k: v for k, v in source[key].items() if k not in ('key', 'banks')}

    def keys(self):
        """The recorded keys (replaying), in recorded order."""
        return list(self.recorded) if self.replaying else list(self._made)

    def records(self):
        """Every rule set used so far, in use order: [{'key', 'banks', ...}]."""
        return list(self._made.values())

    def save(self, path):
        Path(path).write_text(json.dumps(self.records(), indent=1), encoding='utf-8')

    @staticmethod
    def load(path):
        """Records saved by save() (or a list of them in any JSON file)."""
        return json.loads(Path(path).read_text(encoding='utf-8'))
