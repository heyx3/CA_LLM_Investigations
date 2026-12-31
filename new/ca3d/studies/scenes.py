"""Named, ready-to-render recipes for every construction in the package.

Each recipe takes (seed, size) and returns a render3D Scene: an occupancy volume plus
how to colour and view it.  `size` is the main lattice/volume edge length; None means
the recipe's default.  Parameters are the configurations that gave the best results.

    from ca3d.studies import scenes
    scene = scenes.SCENES['cityscape'](seed=3)
    image = scene.render()

Randomised recipes (hierarchy_random, hierarchy_moore, cityscape_twin) record the rule
tables they used in scene.info['banks'] and take them back with banks=..., together
with info['states_rng'] (states_rng=...) where the start states come from the same
generator, so a render can be repeated whatever the pools hold by then; octave_mix
records its plan in info['plan'] (plan=...).

`study_scene` builds the studied designs and stored blends by name ('run1:d1839',
't0378_ramp', 'mix5:02'), and `build` accepts those names too.

`hierarchy_scene` colours any hierarchy's run (by height, context, smoothed coarse
layers, or the coarse layers' bits).
"""
import colorsys
from dataclasses import replace

import numpy as np

from ..analysis import metrics
from ..moore_search import families
from ..render3D import color
from ..render3D.render import ColorMode, Scene, cut_if_dense, cut_octant
from ..rulesets import (boundary_growth, deposition, double_spacetime as dst, hierarchy, lattice_gas, life,
                        lwd, octaves, triplanar as tri, wolfram)
from . import (cityscape as city, deposition_shells as shells, double_spacetime as dst_study,
               hierarchy_designs, legacy_scenes, octave_mixes, saved, triplanar as tri_study)

SCENES = {}


def scene(fn):
    """Decorator: register a recipe fn(seed, size) -> Scene in SCENES under its name."""
    SCENES[fn.__name__] = fn
    return fn


# ---------------------------------------------------------------- simple space-time

@scene
def life_spacetime(seed=4, size=None):
    """Game of Life from a 30% soup with time as z: still lifes read as columns,
    gliders as diagonal rods."""
    n = size or 72
    s = (np.random.default_rng(seed).random((n, n)) < 0.30).astype(np.uint8)
    vol = np.empty((n, n, n), bool)
    for t in range(n):
        vol[:, :, t] = s
        s = life.step_totalistic(s, life.LIFE)
    return Scene(vol)


# ---------------------------------------------------------------- 1D -> 3D

@scene
def double_spacetime(seed=20, size=None):
    """Rule-space walk + partial cascade (see rulesets/double_spacetime.py).  Dense, so
    a corner is cut away to look inside."""
    n = size or 96
    vol = dst.double_spacetime(n=n, mutation='walk', flips=1, cascade=0.5, seed=seed)
    return Scene(cut_octant(vol), info={'uncut_density': float(vol.mean())})


@scene
def double_spacetime_biased(seed=20, size=None):
    """Independent *biased* mutations (assign 12 bits, P(1)=0.05): siblings differ and
    the volume becomes see-through."""
    n = size or 96
    return Scene(dst.double_spacetime(n=n, mutation='biased', flips=12, p_one=0.05, seed=seed))


@scene
def lambda_terrain(seed=20, size=None):
    """Lambda ramped from 0.55 (bottom) to 0.05 (top) across the slabs."""
    return Scene(dst.lambda_terrain(n=size or 96, seed=seed))


@scene
def triplanar(seed=0, size=None):
    """Three k=5 sheets on orthogonal planes, AND-combined, sheared."""
    rules = tri.DEFAULT_RULES
    if seed:
        rng = np.random.default_rng(seed)
        rules = [f'{int(rng.integers(0, 2 ** 32)):08x}' for _ in range(3)]
    return Scene(tri.triplanar(rules, n=size or 96, how=tri.AND3, shear_amount=1, init='soup'))


@scene
def triplanar_favourite(seed=0, size=None):
    """The favourite triplanar variant: t0378's sheets under the combiner tables
    16 > 12 > 02, thinning with height (studies.triplanar.FAVOURITE).  The seed is unused."""
    return Scene(cut_if_dense(tri_study.VARIANTS[tri_study.FAVOURITE].build(size or 72)))


@scene
def triplanar_t0378_ramp_majority(seed=0, size=None):
    """The favourite (t0378_ramp) with a majority vote of radius 1 on every sheet before
    the combiner: 43 parts at 72^3 (studies.triplanar.SHEET_EFFECT_PICKS).  The seed is unused."""
    return Scene(cut_if_dense(tri_study.SHEET_EFFECT_PICKS['t0378_ramp_majority'].build(size or 72)))


@scene
def triplanar_t0199_dilated_a(seed=0, size=None):
    """t0199 with its sheet A dilated by radius 1 before the combiner: density 0.57 at 72^3
    (studies.triplanar.SHEET_EFFECT_PICKS).  The seed is unused."""
    return Scene(cut_if_dense(tri_study.SHEET_EFFECT_PICKS['t0199_dilated_a'].build(size or 72)))


@scene
def triplanar_t0199_majority(seed=0, size=None):
    """t0199 with a majority vote of radius 1 on every sheet before the combiner: density
    0.20, penetration 0.44 at 72^3 (studies.triplanar.SHEET_EFFECT_PICKS).  The seed is unused."""
    return Scene(cut_if_dense(tri_study.SHEET_EFFECT_PICKS['t0199_majority'].build(size or 72)))


@scene
def octave_mix(seed=0, size=None, plan=None):
    """An octave blend on the structure preset (studies.octave_mixes.STRUCTURE): a
    triplanar variant and a double space-time pick as the two coarsest octaves, any
    sheet design above, persistence 0.25 / 0.35 / 0.45 by seed % 3.  The plan is recorded
    in info['plan'] and taken back with plan=...; size scales its levels."""
    if plan is None:
        settings = {**octave_mixes.STRUCTURE, 'persistence': (octave_mixes.STRUCTURE['persistence'][seed % 3],)}
        plan = octave_mixes.mixed_batch(1, np.random.default_rng(seed), favourite_every=None, **settings)[0]
    else:
        plan = octave_mixes.Plan.from_json(plan)
    vol = plan.build(size)
    return Scene(cut_if_dense(vol), info={'plan': plan.to_json(), 'uncut_density': float(vol.mean())})


@scene
def octave_blend(seed=20, size=None):
    """Five octaves of the walk+cascade double space-time, persistence 0.35, density 0.30
    (the best general-purpose generator of the first phase)."""
    n = size or 96
    levels = tuple(n // 2 ** k for k in range(4, -1, -1))           # (6, 12, 24, 48, 96)

    def build(level_size, level_seed):
        return dst.double_spacetime(n=level_size, mutation='walk', flips=1, cascade=0.5,
                                    seed=level_seed)

    vol = octaves.octave_blend(build, levels, persistence=0.35, density=0.30, seed=seed)
    return Scene(cut_octant(vol), info={'uncut_density': float(vol.mean())})


# ---------------------------------------------------------------- Life without Death

@scene
def lwd_heightfield(seed=0, size=None):
    """LWD from a sparse soup to fixation; height = T - birth, so early arrivals stand
    tall.  LWD's space-time set *is* this heightfield."""
    n = size or 128
    birth, steps, _ = lwd.birth_times(lwd.soup(2 * n, 0.02, np.random.default_rng(seed)))
    heights = lwd.birth_heightfield(birth, size=n, crop=False)
    return Scene(lwd.heightfield_volume(heights, n), info={'fixation_step': steps})


@scene
def lwd_ladders(seed=0, size=None):
    """LWD grown from a small random seed on a dead boundary; only the ladders (long
    *and* thin runs) are lifted into a heightfield."""
    n = size or 128
    rng = np.random.default_rng(seed)
    for _ in range(50):         # small seeds often fizzle; try until one keeps growing
        birth, steps, growing = lwd.birth_times(lwd.small_seed(2 * n, 6, rng), 'dead',
                                                max_steps=4 * n, stop_at_edge=True)
        if (birth >= 0).sum() > 2000:
            break
    ladders = metrics.thin_linear(birth >= 0, length=8, square=4)
    heights = lwd.birth_heightfield(birth, size=n, mask=ladders)
    return Scene(lwd.heightfield_volume(heights, n), info={'steps': steps})


@scene
def lwd_hybrid(seed=0, size=None):
    """Five LWD/GoL fronts ignited at staggered times; coloured by burst age, which shows
    growth-ring stratification.  First construction with true overhangs."""
    n = size or 128
    rng = np.random.default_rng(seed)
    seeds = [(int(r), int(c), 15 * k) for k, (r, c) in
             enumerate(rng.integers(n // 5, 4 * n // 5, size=(5, 2)))]
    vol, age = lwd.hybrid_spacetime(n, lwd.alternating_schedule(n, 40, 30, 1), seeds)
    return Scene(vol, ColorMode.field(age))


# ---------------------------------------------------------------- 3D CAs

@scene
def lattice_gas_dla(seed=1, size=None):
    """Lattice-gas DLA from a point seed: one connected dendritic aggregate."""
    solid, steps, why = lattice_gas.lattice_gas_dla(n=size or 64, steps=1500, fill=0.02,
                                                    stick=0.15, target=0.03, seed=seed)
    return Scene(solid, info={'steps': steps, 'stop': why})


@scene
def frozen_deposition(seed=1, size=None):
    """Multistate CA where frozen material blocks new ignition: concentric wave fossils.
    The reference run (density 0.101, coherence 4.17, 3,434 parts at 96^3)."""
    st, steps, why = deposition.frozen_deposition(n=size or 96, seed=seed)
    return Scene(st == deposition.FROZEN, info={'steps': steps, 'stop': why})


def _shells_scene(pick, seed=None, size=None):
    """A deposition_shells.Pick coloured by freeze time; `seed` and `size` replace its own."""
    solid, shade, info = pick.build(seed, size)
    return Scene(solid, ColorMode.field(shade, color.TIME_RAMP), info=info)


def _deposition_by_time(seed, size, **select):
    """The reference run's solid chosen by freeze time (deposition.by_freeze_time),
    coloured by freeze time scaled linearly over what is kept."""
    return _shells_scene(shells.Pick(select=select, colour='time'), seed, size or 96)


@scene
def frozen_deposition_age(seed=1, size=None):
    """The reference run coloured by when each voxel froze (purple first, yellow last):
    the starting points and the order in which the waves laid their shells down."""
    return _deposition_by_time(seed, size)


@scene
def frozen_deposition_shells(seed=1, size=None):
    """Every other shell of the reference run (freeze steps 0-1 of every 4), coloured by
    freeze time: the rings open up into hollow nested cages."""
    return _deposition_by_time(seed, size, period=4, keep=2)


@scene
def deposition_b10_22_third_shells(seed=None, size=None):
    """Birth window 10-22, denser seeding; every third shell, coloured by freeze order:
    solid 0.035, 884 parts at 96^3 (studies.deposition_shells.PICKS)."""
    return _shells_scene(shells.PICKS['b10_22_third_shells'], seed, size)


def _started_scene(name):
    """Register deposition_<name>: a structured-start pick (deposition_shells.STARTED),
    built at any size; the seed draws the start's sparse lighting."""
    def build(seed=None, size=None):
        return _shells_scene(shells.PICKS[name], seed, size)
    build.__name__ = f'deposition_{name}'
    build.__doc__ = f'{shells.PICKS[name].label} (studies.deposition_shells.STARTED).'
    return scene(build)


for _name in shells.STARTED:
    _started_scene(_name)


@scene
def hangar(seed=3, size=None):
    """Majority-smoothed chambers (macro) dressed with lambda-terrain detail (micro)."""
    n = size or 96
    vol = deposition.hangar(deposition.macro_chambers(n, seed), dst.lambda_terrain(n=n, seed=seed))
    return Scene(cut_octant(vol), info={'uncut_density': float(vol.mean())})


# ---------------------------------------------------------------- hierarchical CA

# The 'layers' colouring of a four-layer hierarchy: hue from layers 3 and 2 (cool where
# layer 3 is off, warm where on), saturation from layer 1.  Linear RGB, as every colour
# given to the renderer.
LAYER_HUES = {(0, 0): 0.58, (0, 1): 0.36, (1, 0): 0.97, (1, 1): 0.12}     # by (layer 3, layer 2)
LAYER_SATURATION = {0: 0.25, 1: 1.0}                                        # by layer 1


def layers_palette():
    """(8, 3) colour of every packed coarse context of a four-layer hierarchy (layer 1
    the most significant bit): see LAYER_HUES and LAYER_SATURATION."""
    def bit(ctx, layer):
        return (ctx >> (3 - layer)) & 1
    return np.array([colorsys.hsv_to_rgb(LAYER_HUES[bit(c, 3), bit(c, 2)], LAYER_SATURATION[bit(c, 1)], 1.0)
                     for c in range(8)])


def hierarchy_scene(record, n_layers, colour='context', smooth_size=5, cut=False):
    """A Scene of a hierarchy's run (a hierarchy.Spacetime of an n_layers hierarchy).

    colour  'height'   the renderer's height ramp
            'context'  one colour per packed context of the coarse layers
            'hsv'      hue / value / saturation from the smoothed coarse layers (needs
                       the run recorded with record_layers=True)
            'layers'   hue from layers 3 and 2, saturation from layer 1 (layers_palette;
                       four-layer hierarchies)
    cut     remove the corner facing the camera, for dense volumes"""
    fine = cut_octant(record.fine) if cut else record.fine
    info = {'rotations': record.rotations, 'uncut_density': float(record.fine.mean())}
    if colour == 'height':
        return Scene(fine, info=info)
    if colour == 'hsv':        # hue <- coarsest, value <- next, saturation <- layer 1
        fields = [color.smooth(layer, smooth_size) for layer in record.layers]
        index, palette = color.hsv_palette(fields[-1], fields[-2], fields[1])
        return Scene(fine, ColorMode.indexed(index, palette), info=info)
    if colour == 'layers':
        if n_layers != 4:
            raise ValueError("the 'layers' colouring is for four-layer hierarchies")
        return Scene(fine, ColorMode.indexed(record.context, layers_palette()), info=info)
    n_ctx = 2 ** (n_layers - 1)
    palette = color.ramp(np.linspace(0, 1, n_ctx), [(0, (0.30, 0.42, 0.72)),
                                                    (0.5, (0.55, 0.75, 0.55)),
                                                    (1, (0.95, 0.62, 0.26))])
    return Scene(fine, ColorMode.indexed(record.context, palette), info=info)


def _run_scene(ca, steps, colour='context', cut=False, info=None):
    scene = hierarchy_scene(ca.run(steps, record_layers=colour == 'hsv'), ca.n_layers, colour, cut=cut)
    scene.info.update(info or {})
    return scene


def _tables(info, banks, draw, rng=None, states_rng=None):
    """The rule tables a randomised scene runs: drawn, or `banks` when given; recorded
    in info['banks'].  `rng` is the generator the scene draws its start states from
    after the tables: its state after the draw is recorded (info['states_rng']), and
    with given banks it is set from `states_rng` instead, so the states match too."""
    if banks is None:
        banks = draw()
    elif rng is not None:
        if states_rng is None:
            raise ValueError('given banks need the states_rng recorded with them')
        rng.bit_generator.state = states_rng
    info['banks'] = [np.asarray(b, np.uint8) for b in banks]
    if rng is not None:
        info['states_rng'] = rng.bit_generator.state
    return info['banks']


@scene
def hierarchy_random(seed=1, size=None, banks=None, states_rng=None):
    """4-layer outer-totalistic hierarchy with uniformly random rule tables (18-entry tables):
    the baseline that shows why rule choice matters."""
    n = size or 128
    rng = np.random.default_rng(seed)
    scales = hierarchy.pow2_scales(4)
    info = {}
    banks = _tables(info, banks, lambda: [hierarchy.random_banks(hierarchy.n_contexts(i, 4), 18, rng)
                                          for i in range(4)], rng, states_rng)
    layers = hierarchy.make_layers(banks, scales, stagger=False)
    ca = hierarchy.HierarchicalCA(layers, hierarchy.random_states(n, scales, 2, rng), 'totalistic')
    return _run_scene(ca, n, cut=True, info=info)


@scene
def hierarchy_sg0(seed=0, size=None):
    """An early, purely totalistic configuration (the `sg_0` render): slow/compact
    coarse rules, eight edge-of-chaos rules on the fine layer."""
    n = size or 128
    rng = np.random.default_rng(seed)
    bs = lambda rules: np.array([life.parse_bs(r) for r in rules])
    banks = [bs(['B012458/S134568', 'B15/S012378', 'B05/S0268', 'B3/S245678',     # edge of chaos
                 'B058/S12458', 'B3456/S2567', 'B458/S24567', 'B06/S15']),
             bs(['B356/S5678', 'B578/S1235678', 'B5/S234678', 'B578/S1235678']),
             bs(['B5/S234678', 'B5/S234678']),
             bs(['B578/S1235678'])]
    scales = hierarchy.pow2_scales(4)
    ca = hierarchy.HierarchicalCA(hierarchy.make_layers(banks, scales),
                                  hierarchy.random_states(n, scales, 2, rng), 'totalistic')
    return _run_scene(ca, n, cut=True)


@scene
def hierarchy_moore(seed=0, size=None, banks=None, states_rng=None):
    """Non-totalistic (512-bit) hierarchy: territories on the coarse layers, froth on the
    fine one (hierarchy_designs.ROLES), uniform random start.  `legacy:hierarchy_moore` is the
    draw from the older families this was designed with."""
    n = size or 160
    rng = np.random.default_rng(seed)
    scales = hierarchy.pow2_scales(4)

    def draw():
        return [families.draw_plan([hierarchy_designs.ROLES['territory' if i else 'froth']] *
                                           hierarchy.n_contexts(i, 4), rng) for i in range(4)]
    info = {}
    banks = _tables(info, banks, draw, rng, states_rng)
    ca = hierarchy.HierarchicalCA(hierarchy.make_layers(banks, scales),
                                  hierarchy.random_states(n, scales, 2, rng))
    return _run_scene(ca, n, cut=True, info=info)


@scene
def cityscape(seed=3, size=None):
    """The reference cityscape (cityscape.REFERENCE_BANKS: 2 sky / 4 pillars / 2
    texture contexts on the fine layer).  `seed` picks the starting state; 3 is the
    reference render."""
    n = size or 160
    return _run_scene(city.make(n=n, ic_seed=seed), n, colour='height')


@scene
def cityscape_rotating(seed=3, size=None):
    """Cityscape whose rules all turn 90 degrees every 20 steps: the diagonal struts
    change direction as the structure builds upward (periods 8 / 20 / 40 were tried)."""
    n = size or 160
    ca = city.make(n=n, ic_seed=seed, rotation=hierarchy.RotateEvery(20))
    return _run_scene(ca, n, colour='height')


@scene
def cityscape_ladder(seed=3, size=None):
    """Rotation each time the coarsest layer's density climbs another 0.05: turns come
    at seed-dependent heights, clustered low where the coarse layer fills fastest.
    `seed` varies only the initial condition; the rules are the reference cityscape's."""
    n = size or 160
    ca = city.make(n=n, ic_seed=seed, rotation=hierarchy.RotateOnDensityLadder(0.05))
    return _run_scene(ca, round(n * 2 / 3), colour='height')   # 107 steps at n = 160


@scene
def cityscape_hsv(seed=3, size=None):
    """The cityscape coloured by its coarse layers: hue from layer 3, value from layer 2,
    saturation from layer 1, each box-smoothed."""
    n = size or 160
    return _run_scene(city.make(n=n, ic_seed=seed), n, colour='hsv')


@scene
def cityscape_twin(seed=3, size=None, banks=None):
    """Five layers with an extra full-resolution context layer (scales 1, 1, 2, 4, 8): an
    exploratory, randomised study.  Its plan was not recorded: the cityscape's plan
    twice, rules drawn at random for each role."""
    n = size or 160
    scales = (1, 1, 2, 4, 8)
    info = {}
    banks = _tables(info, banks, lambda: city.draw_banks(city.PLAN * 2, seed, scales))
    return _run_scene(city.make(banks, n, scales, ic_seed=seed), n, colour='height', info=info)


# ---------------------------------------------------------------- boundary growth

FED_COLOUR, STARVED_COLOUR = (0.21, 0.22, 0.26), (0.09, 0.095, 0.115)     # greys, duller than the growth


def boundary_scene(run):
    """A Scene of a boundary_growth.Growth: what grew, coloured by height, on its solids
    in grey, darker where a pulse left them starved.  Of live walls only the two behind
    are drawn (the near two would hide everything)."""
    n, _, steps = run.solid.shape
    fed = boundary_growth.wall_cells(run.boundary, n, steps)[:-1, :-1]      # the camera looks from high x, y to low
    solid = fed.copy()
    solid[1:, 1:], fed[1:, 1:] = run.solid, run.fed
    volume = solid.copy()
    volume[1:, 1:] |= run.volume

    def colours(voxels, shape):
        at = tuple(voxels.T)
        rgb = color.ramp(voxels[:, 2] / max(shape[2] - 1, 1))
        rgb[solid[at]] = STARVED_COLOUR
        rgb[fed[at]] = FED_COLOUR
        return rgb
    return Scene(volume, ColorMode.custom(colours), info={'grown_density': float(run.volume.mean())})


def _boundary(rule, seed, size, **settings):
    return boundary_scene(boundary_growth.grow(life.parse_bank(rule), size or 128, seed=seed, **settings))


@scene
def boundary_crowns(seed=0, size=None):
    """Boundary Growth on boxes with a pulsed feed: a dead rule that ignores the walls and
    builds only on roofs, where a box ends while feeding."""
    return _boundary('B5/S2456 ^34,289,304,466', seed, size or 112, solid_scale=16, pulse_period=16)


@scene
def boundary_storeys(seed=0, size=None):
    """Boundary Growth on boxes fed 10 steps in 16: a dead rule whose ribbed cladding is
    cut into storeys, under heaped roofs and thin spires."""
    return _boundary('B36/S3478 ^23,73,80,393', seed, size or 112, solid_scale=16, pulse_period=16, pulse_duty=0.6)


@scene
def boundary_cladding(seed=0, size=None):
    """Boundary Growth on boxes fed all the time: a dead rule that clads every wall in
    upright ribs and a flared base, and leaves the roofs bare."""
    return _boundary('B36/S35 ^203,249,312,366', seed, size or 112, solid_scale=16)


@scene
def boundary_scaffold(seed=0, size=None):
    """Boundary Growth on mixed shapes: a dead rule that hangs an open lattice on one side
    of each, ragged on slopes and in straight ribs on flat faces."""
    return _boundary('B4/S36 ^20,28,266,346', seed, size or 112, solid_kind='mixed', solid_density=0.1,
                     solid_scale=20)


@scene
def boundary_district(seed=0, size=None):
    """Boundary Growth on mixed shapes: a dead rule that clads all of them, each in its own
    way, from upright ribs on boxes to rough heaps on ledges and slopes."""
    return _boundary('B38/S34 ^109,189,316,373', seed, size or 112, solid_kind='mixed', solid_density=0.1,
                     solid_scale=20)


@scene
def boundary_hives(seed=0, size=None):
    """Boundary Growth on funnels fed 10 steps in 16: a dead rule that wraps them in thick
    bands, one per pulse, and heaps up on those that end while feeding."""
    return _boundary('B346/S8 ^80,320,350,375', seed, size or 112, solid_kind='funnels', solid_scale=20,
                     pulse_period=16, pulse_duty=0.6)


# ---------------------------------------------------------------- saved finds

def from_saved(name, seed=None, size=None):
    """A scene from a saved entry (studies.saved).  2D rules show their space-time
    volume from the soup they were found with, 3D rules their final state; deposition
    and hierarchy entries are rebuilt from their settings.  `seed` replaces the soup
    (or, for a hierarchy, the starting-state) seed and `size` the lattice edge."""
    entry = saved.get(name)
    settings = dict(entry.settings)
    if entry.kind == 'deposition':
        settings.update({k: v for k, v in (('n', size), ('seed', seed)) if v is not None})
        st, steps, why = deposition.frozen_deposition(**settings)
        return Scene(st == deposition.FROZEN, info={'steps': steps, 'stop': why})
    if entry.kind == 'hierarchy':
        n = size or settings.get('n', 160)
        ca = entry.build(n, seed)
        return _run_scene(ca, n, colour='height')
    if entry.kind == 'double_spacetime':
        design, draw = entry.design()
        return _cube_scene(design.build(draw if seed is None else seed, size or settings.get('n', 72)))
    if entry.kind == 'triplanar':
        return _cube_scene(entry.design().build(size or settings.get('n', 72)))
    if entry.kind == 'octave_blend':
        return _cube_scene(entry.plan().build(size))
    if entry.kind == 'wolfram':
        raise ValueError('1D rules make images, not volumes: use scripts/find_rules.py --render')
    assay = entry.assay()
    assay = replace(assay, **{k: v for k, v in (('n', size), ('seed', seed)) if v is not None})
    space = entry.space()
    traj = assay.run(space, entry.table()[None], record=space.ndim == 2)
    vol = traj.history[0] if space.ndim == 2 else traj.final[0].astype(bool)
    return Scene(cut_if_dense(vol), info={'uncut_density': float(vol.mean())})


def _cube_scene(vol):
    return Scene(cut_if_dense(vol), info={'uncut_density': float(vol.mean())})


# ---------------------------------------------------------------- studied designs by name

def study_designs():
    """{name: label} of the studied designs buildable by name: the double space-time
    designs on the sheets ('run1:d1839'), the triplanar designs and variants
    ('t0378_ramp'), the deposition picks ('search1_1534').  Stored octave blends are
    named 'tag:index' (octave_mixes.stored)."""
    out = {name: design.label for name, (design, _) in dst_study.SHEET_DESIGNS.items()}
    out.update({name: design.label for name, design in octave_mixes.TRIPLANAR.items()})
    out.update({name: pick.label for name, pick in shells.PICKS.items()})
    return out


def study_scene(name, seed=None, size=None):
    """A studied design or stored blend by name: a double space-time design at the draw
    its sheet showed (or `seed`), slab axis up; a triplanar design; a deposition pick
    coloured by freeze time; a stored octave plan ('mix5:02'; size scales its levels).
    Dense volumes get a corner cut away."""
    if name in shells.PICKS:
        return _shells_scene(shells.PICKS[name], seed, size)
    if name in dst_study.SHEET_DESIGNS:
        design, draw = dst_study.SHEET_DESIGNS[name]
        return _cube_scene(design.build(draw if seed is None else seed, size or 72))
    if name in octave_mixes.TRIPLANAR:
        return _cube_scene(octave_mixes.TRIPLANAR[name].build(size or 72))
    tag, _, index = name.partition(':')
    batches = octave_mixes.stored()
    if tag in batches and index.isdigit() and int(index) < len(batches[tag].plans):
        return _cube_scene(batches[tag].plans[int(index)].build(size))
    raise KeyError(f'no scene, saved entry, studied design or stored blend named {name!r}')


def build(name, seed=None, size=None):
    """A named scene, a saved entry, or a studied design or stored blend, by name."""
    if name in SCENES:
        kw = {'size': size} if seed is None else {'size': size, 'seed': seed}
        return SCENES[name](**kw)
    if name in saved.names():
        return from_saved(name, seed, size)
    if name.startswith('legacy:'):                  # always as recorded: seed and size are ignored
        return legacy_scenes.scene(name.removeprefix('legacy:'))
    return study_scene(name, seed, size)


# ---------------------------------------------------------------- 2D images

def hierarchy_1d_image(seed=3, n=512, steps=512, wiring='all', top_rule=1):
    """1D 4-layer hierarchy as a 2D space-time image:
    time runs down, coarse layers shade the background, fine layer draws dark marks."""
    rng = np.random.default_rng(seed)
    scales = hierarchy.pow2_scales(4)
    banks = [hierarchy.random_banks(hierarchy.n_contexts(i, 4, wiring), 8, rng) for i in range(3)]
    banks.append(wolfram.rule_table(top_rule)[None, :])     # coarsest layer: a plain ECA
    ca = hierarchy.HierarchicalCA(hierarchy.make_layers(banks, scales, stagger=False),
                                  hierarchy.random_states(n, scales, 1, rng), 'line', wiring)
    st = ca.run(steps, record_layers=True)
    return color.layered_luminance([layer.T for layer in st.layers])
