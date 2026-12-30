"""The cityscape: the hierarchical CA behind the best render, its context plans, and
the profile measured for it.

Four layers at scales 1, 2, 4, 8 (see hierarchy.py).  The three coarse layers give the
fine layer 2**3 = 8 contexts.  The fine layer gives each context a rule for one role
(`PLAN`: 2 sky, 4 pillars, 2 texture): where the coarse layers say
"sky" the fine layer empties, where they say "pillars" it freezes into them, where
they say "texture" it stays sparse and moving.  The coarse layers run compact rules that
barely change, so they lay out territories (and the coarsest one, districts).  Layer 0 starts
from patchy blobs.  ROLES says which part of which rule family (ordered_families.py) each
role draws from.

Two things are called "the cityscape", and they are kept apart:

* The reference cityscape: one particular set of rule tables, REFERENCE_BANKS,
  written out below.  `make()` builds it.  It is what the gallery shows, what PROFILE
  was measured on, and what the tests and the replayed experiments pin.
* The cityscape *design*: its plan of roles, DESIGN (a hierarchy_designs.Design).
  `draw_banks(plan, seed)` draws a fresh rule set in that style from the family pools.
  Draws depend on how the pools were built, so a seeded draw is reproducible only for
  one build of the pools.  (The reference is draw 3 of the original pools; legacy_scenes.py
  has more draws from the older families.)

Both follow hierarchy_designs.py's 'cityscape' convention for turning seeds into
tables and starting states, the order the reference was drawn in.

Judging other hierarchies by the cityscape's standard: every run is measured on
MEASURES and SHAPE_MEASURES (`measure_run`), and is worth looking at only inside BANDS
(`failed_bands`).  The bands were calibrated on the reference and on rule draws of its
design judged by eye, at N x N lattices run for N steps; other sizes shift some
measures.  LOOSE_BANDS are wider, for variants of hierarchies already liked.
"""
from ..analysis import metrics
from ..analysis.search import Band
from ..rulesets import hierarchy, initial
from . import hierarchy_designs

# {role: (family, limits)}, chosen to cover what the older families these roles came from (dead,
# static, complex and slow) measure in the new parameters.  Three limits decide how close a city
# comes to the reference: sky must clear what its neighbours feed it (low 'friendly'); pillars must come
# back where sky has cleared them ('regrowth'); and the coarse layers must be sparse below a dense
# coarsest one, as the reference's are, or the towers merge into one slab.
ROLES = {
    'sky': ('level', {'density': (0, 0.02), 'friendly': (0, 0.1)}),
    'pillars': ('loop', {'blinking': (0, 0.02), 'density': (0.25, 0.75), 'compactness': (-0.2, 0.1),
                         'regrowth': (0.25, 0.75)}),
    'texture': ('level', {'density': (0.03, 0.22), 'settling': (0.85, 0.999)}),
    'territory': ('loop', {'blinking': (0.001, 0.1), 'density': (0.12, 0.25), 'compactness': (0.15, 1)}),
    'district': ('loop', {'blinking': (0.001, 0.1), 'density': (0.7, 0.9), 'compactness': (0.15, 1)}),
}

def coarse_roles(n):
    """The roles of `n` coarse layers, finest first."""
    return ('territory',) * (n - 1) + ('district',)


PLAN = ['sky', 'sky', 'pillars', 'pillars', 'pillars', 'pillars', 'texture', 'texture']

# Plans named by their sky / pillars / texture counts.  Each lists the roles in
# that order (all sky contexts first, then pillars, then texture).
PLANS = {
    '2/4/2': PLAN,
    '4/2/2': ['sky'] * 4 + ['pillars'] * 2 + ['texture'] * 2,
    '3/2/3': ['sky'] * 3 + ['pillars'] * 2 + ['texture'] * 3,
}

# The reference cityscape's rule banks, layer by layer, each written as
# [family, rule] (see life.format_bank): a B/S rule, then the entries of its 512-entry
# expansion that are flipped.  Contexts count up in binary with the nearest parent as
# the most significant bit, so layer 0's banks are L0.000 ... L0.111.  Each fine bank
# is a B/S rule with 4 entries flipped; the coarse layers run plain B/S rules.
REFERENCE_BANKS = [
    [['sky', 'B678/S3468 ^109,326,353,432'],
     ['sky', 'B58/S4568 ^16,234,343,466'],
     ['pillars', 'B038/S0123458 ^259,361,382,500'],
     ['pillars', 'B24/S1234568 ^14,140,214,495'],
     ['pillars', 'B07/S01238 ^39,363,365,492'],
     ['pillars', 'B0128/S01234568 ^141,187,287,417'],
     ['texture', 'B046/S013 ^47,114,324,420'],
     ['texture', 'B04678/S015 ^30,44,74,431']],
    [['territory', 'B356/S5678'], ['territory', 'B356/S5678'], ['territory', 'B5/S234678'], ['territory', 'B5/S234678']],
    [['territory', 'B578/S1235678'], ['territory', 'B5/S234678']],
    [['district', 'B037/S245678']],
]
SCALES = (1, 2, 4, 8)

# The cityscape's design: PLAN for the fine layer, coarse_roles for the others.
DESIGN = hierarchy_designs.Design(SCALES, tuple(PLAN), coarse_roles(len(SCALES) - 1), roles=ROLES,
                                  convention='cityscape')

# Rule draws of DESIGN that were judged by eye from their renders
# (scripts/search_hierarchies.py --city-draws, pools c8f8aaaf17a8).  Kept as tables,
# written as REFERENCE_BANKS is: the names say which draw each was then, but the same
# seed draws different tables once the pools change.  Each starts from ic_seed, as it
# was judged.  `judged_banks(name)` gives the tables.
JUDGED_DRAWS = {
    'draw 5': {'judged': 'similar to the original', 'ic_seed': 5, 'banks': [
        [['sky', 'B348/S12 ^97,191,399,430'], ['sky', 'B4/S ^124,247,385,454'],
         ['pillars', 'B18/S12346 ^40,101,439,475'], ['pillars', 'B8/S01237 ^26,294,365,420'],
         ['pillars', 'B04/S012345678 ^176,262,361,378'], ['pillars', 'B8/S12357 ^79,303,404,507'],
         ['texture', 'B04578/S0148 ^45,182,397,480'], ['texture', 'B35/S1368 ^55,57,143,430']],
        [['territory', 'B0167/S2345678 ^98,205,214,393'], ['territory', 'B5/S13457'], ['territory', 'B478/S45678'],
         ['territory', 'B4/S0234 ^230,333,395,477']],
        [['territory', 'B4567/S014678 ^81,176,436,477'], ['territory', 'B568/S3456 ^113,154,414,466']],
        [['district', 'B4567/S014678']],
    ]},
    'draw 3': {'judged': 'boring pipes', 'ic_seed': 3, 'banks': [
        [['sky', 'B478/S35 ^48,179,294,411'], ['sky', 'B78/S68 ^7,202,313,318'],
         ['pillars', 'B13/S1234578 ^69,141,319,375'], ['pillars', 'B78/S1236 ^282,302,327,351'],
         ['pillars', 'B4/S013456 ^15,260,323,368'], ['pillars', 'B68/S01258 ^2,75,352,495'],
         ['texture', 'B0457/S0147 ^121,221,317,360'], ['texture', 'B0458/S01478 ^315,321,342,440']],
        [['territory', 'B567/S13456'], ['territory', 'B58/S024567'], ['territory', 'B378/S1245678'],
         ['territory', 'B567/S03456 ^85,190,439,509']],
        [['territory', 'B458/S125678 ^101,218,360,482'], ['territory', 'B56/S4567 ^114,158,321,498']],
        [['district', 'B05678/S01235678']],
    ]},
    'draw 15': {'judged': 'most different, dull', 'ic_seed': 15, 'banks': [
        [['sky', 'B7/S27 ^151,251,257,261'], ['sky', 'B35678/S68 ^130,144,276,377'],
         ['pillars', 'B78/S01258 ^15,114,190,210'], ['pillars', 'B/S23467 ^74,285,355,381'],
         ['pillars', 'B02/S012345678 ^141,454,473,503'], ['pillars', 'B07/S012457 ^261,311,335,445'],
         ['texture', 'B05678/S02468 ^58,200,231,485'], ['texture', 'B06/S035 ^100,253,322,467']],
        [['territory', 'B678/S03456 ^77,382,491,505'], ['territory', 'B4567/S014678 ^81,176,436,477'],
         ['territory', 'B12378/S1345678 ^146,163,278,291'], ['territory', 'B58/S234678']],
        [['territory', 'B0167/S2345678 ^98,205,214,393'], ['territory', 'B478/S235678 ^31,178,303,431']],
        [['district', 'B5/S23467 ^112,127,137,377']],
    ]},
}

# What the reference cityscape measures (160^3): a target profile for searches.
# Keys are metrics.MEASURES names: density (live fraction), pillars (share of live
# cells in long unchanging vertical runs), void (largest empty region as a share of
# the volume) and streaks (share of live cells in horizontal streaks).
PROFILE = {'density': 0.196, 'pillars': 0.46, 'void': 0.802, 'streaks': 0.029}


def plan_of(counts):
    """(sky, pillars, texture) counts -> a plan with the roles in that order."""
    return [role for role, count in zip(('sky', 'pillars', 'texture'), counts) for _ in range(count)]


def reference_banks():
    """REFERENCE_BANKS as tables: one (contexts, 512) uint8 array per layer."""
    return hierarchy.parse_banks(REFERENCE_BANKS)


def reference():
    """The reference cityscape as a hierarchy_designs.Instance of DESIGN (started from seed 3)."""
    return hierarchy_designs.Instance(DESIGN, reference_banks(), 3)


def judged_banks(name):
    """A judged draw's tables (JUDGED_DRAWS[name]): one (contexts, 512) array per layer."""
    return hierarchy.parse_banks(JUDGED_DRAWS[name]['banks'])


def plan_design(plan=PLAN, scales=SCALES, roles=ROLES):
    """The design with the fine layer's contexts drawn from the roles (or whole families) in
    `plan`, and coarse_roles for the others."""
    return hierarchy_designs.Design(tuple(scales), tuple(plan), coarse_roles(len(scales) - 1), roles=roles,
                                    convention='cityscape')


def draw_banks(plan=PLAN, seed=None, scales=SCALES, roles=ROLES, pools=None, parameters=None):
    """A random rule set in the cityscape's style: rule draw `seed` (an int or a numpy
    Generator) of plan_design(plan, scales, roles).  The draws are made in the order the
    reference was drawn in (hierarchy_designs.py's 'cityscape' convention), so existing seeds keep
    selecting the same rules for as long as the pools are unchanged."""
    return plan_design(plan, scales, roles).draw_banks(seed, pools, parameters)


def make(banks=None, n=160, scales=SCALES, rotation=None, ic_seed=3, start=initial.blobs,
         coarse_start=None, periods=None):
    """The cityscape as a HierarchicalCA.

    banks       one (contexts, 512) table array per layer.  None: the reference
                cityscape (REFERENCE_BANKS).  draw_banks(plan, seed) gives other rule
                sets in the same style; any tables of the right shapes will do.
    rotation    a hierarchy.RotationPolicy, or its text ('every20', 'ladder', ...)
    ic_seed     picks the initial states; the reference cityscape starts from 3.
    start       start(n, rng) makes layer 0's initial state (any generator from
                rulesets.initial, or its name).  On its own this barely matters: the
                coarse layers decide what grows where, so every start gives the same
                statistics.
    coarse_start  also starts the coarse layers from a pattern, drawn at fine
                resolution and block-averaged to each layer's scale (default: fair
                coin flips).  This is what actually shapes the city (see the
                initial_conditions experiment).
    periods     each layer's update period (default: its scale; phases staggered)
    """
    if banks is None:
        if tuple(scales) != SCALES:
            raise ValueError(f'the reference cityscape has scales {SCALES}; pass banks for {tuple(scales)}')
        banks = reference_banks()
    states = hierarchy_designs.start_states(n, tuple(scales), ic_seed, start, coarse_start, 'cityscape')
    return hierarchy_designs.assemble(banks, tuple(scales), states, periods, rotation)


# ---------------------------------------------------------------- judging cities

N = 144             # lattice edge and run length: divisible by every scale the searches use

# metrics.MEASURES of the fine layer's space-time volume
MEASURES = ('density', 'pillars', 'void', 'streaks', 'coherence', 'components', 'change',
            'corr_time', 'overhangs')
# ... and these, recorded after context_info (the coarse layers' hold on the fine layer)
SHAPE_MEASURES = ('tilt', 'macro', 'rise', 'hair')

# What a city must measure to be kept: the documented bands (metrics.MEASURES' reads)
BANDS = {
    'density': (0.05, 0.35),        # under 0.05 nothing to see, over ~0.35 opaque
    'coherence': (2.0, None),       # 1 is noise, over 2 clustered (all-complex plan: 1.8)
    'change': (0.001, 0.4),         # under 0.001 a frozen extrusion, over 0.4 churn
    'context_info': (0.05, None),   # the coarse layers make a difference
    'hair': (None, 0.15),           # one-voxel vertical threads (fine noise): reference 0.02;
                                    # of the draws judged by eye, 0.12 looked fine, 0.20 and up dull
}

# Bands for variants of cities someone already liked.  The structure is known to be
# worth seeing, so near misses are kept to show the variety around it.
LOOSE_BANDS = {
    'density': (0.03, 0.45),
    'coherence': (1.6, None),
    'change': (0.0005, 0.5),
    'context_info': (0.02, None),
    'hair': (None, 0.25),
}


def measure_record(st):
    """{measure: value} of a run's record (a hierarchy.Spacetime): MEASURES and
    SHAPE_MEASURES of the fine volume, context_info (how much the coarse contexts say
    about what is solid) and the number of rule rotations."""
    V = st.fine
    row = {k: float(v) for k, v in metrics.measure(V, MEASURES).items()}
    row['context_info'] = metrics.context_info(V, st.context)
    row.update({k: float(v) for k, v in metrics.measure(V, SHAPE_MEASURES).items()})
    row['turns'] = len(st.rotations)
    return row


def measure_run(ca, steps=N):
    """Run `ca` for `steps` steps and measure the record."""
    return measure_record(ca.run(steps))


def failed_bands(row, bands=BANDS):
    """The bands `row` falls outside of (measures a row lacks, such as hair in runs made
    before it was measured, are not checked)."""
    return [k for k, band in bands.items() if k in row and not Band.of(band).contains(row[k])]
