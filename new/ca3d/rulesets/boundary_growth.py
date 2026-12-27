"""Boundary Growth: one Moore rule in a nearly empty box, fed by what it cannot change.

A 2D CA runs with time as the vertical axis, starting sparse or empty.  Permanent solids
stand in its way: cells the rule reads but never writes.  Whatever grows comes from
material they feed in, which suits the 'dead' family: rules that clear everything when
left alone, but dress a surface, or build outwards from it, while fed (docs/CONCEPTS.md
§5).  The lattice does not wrap; beyond its edges lies nothing, unless a boundary is
given to feed the rule from there too.

Solids:
  solid_density    the share of the box they fill
  solid_scale      their size: the mean width of a shape, or of a patch of noise
  solid_kind       one of SHAPES, upright and some of them floating ('boxes', 'stepped',
                   'cones', 'funnels', 'arches', 'slabs', 'twists'), all of them
                   'mixed', or 'noise', blobs

Pulsed feed.  The solids never move, but the rule only sees them part of the time.
While they are starved it reads them as empty, so what grew has to survive on its own:
  pulse_period     whole steps from one feeding to the next; 0 feeds all the time
  pulse_duty       the share of each period that is fed (the first part of it)
  pulse_stagger    how far out of step the separate solids are: 0 all together, which
                   gives strata at the same heights everywhere, 1 anywhere in the period

Borders, the box's four space-time walls.  `boundary` takes any boundary condition
(boundaries.py; 'dead', nothing, by default), or these make one of 3D noise, whose
patches carry on around the corners:
  border_density   the share of wall cells alive; 0 leaves the walls to `boundary`
  border_scale     the size of the noise's patches, in cells and in steps alike
  border_dropoff   how the walls run dry with height: their density falls as
                   (1 - height) ** dropoff, so 0 never falls, 1 falls evenly to nothing
                   at the top, and more spends most of the material near the bottom

  initial_density  the share of cells alive at step 0

Each part draws from its own random stream, and a denser setting adds to a sparser one
(more boxes, larger patches) rather than drawing afresh, so parameters can be varied one
at a time.

    from ca3d.rulesets import boundary_growth, life
    run = boundary_growth.grow(life.parse_bank('B36/S3478'), n=128, pulse_period=16)
    run.volume                 # what grew
    run.solid, run.fed         # what it grew on, and when that was feeding

Related: extensions.py holds a frozen core still in the same way while a shell grows
around it (with MooreTable, Empty and Sweep it is this CA on solids fed all the time),
and studies/boundary_driven.py runs every ruleset from its boundary alone.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, special

from . import initial, life
from .boundaries import Edges, Frames, Pattern, pad
from .lattice import time_last


@dataclass
class Growth:
    """One run (see `grow`).  Frame t of `volume` is the state before step t, which read
    frame t of `fed`, and `boundary` at step t.  The arrays are (n, n, steps) bool
    [y, x, t]."""
    volume: np.ndarray      # what grew, without the solids
    solid: np.ndarray       # the solids
    fed: np.ndarray         # the cells of the solids that the rule could see
    boundary: object        # what lay beyond the edges (boundaries.py)


def noise(shape, scale, rng):
    """Smooth noise in [0, 1], every value equally likely, so that `noise < p` is true for
    a share p of the cells.  `scale` is the mean width of the patches, and of the gaps
    between them, along any axis when p = 0.5; at 1 or less neighbouring cells are
    independent.

    It is Gaussian-filtered white noise.  Along a line, a Gaussian field filtered with
    width sigma crosses its median every pi * sqrt(2) * sigma cells on average, which
    gives sigma; its normal distribution then maps the values to [0, 1]."""
    if scale <= 1:
        return rng.random(shape, np.float32)
    sigma = scale / (np.pi * np.sqrt(2))
    pad = int(np.ceil(4 * sigma))           # the filter's reach: opposite walls stay unrelated
    white = rng.standard_normal([s + 2 * pad for s in shape], np.float32)
    field = ndimage.gaussian_filter(white, sigma, mode='constant', radius=pad)
    field = field[tuple(slice(pad, pad + s) for s in shape)]

    impulse = np.zeros(2 * pad + 1)
    impulse[pad] = 1
    kernel = ndimage.gaussian_filter1d(impulse, sigma, mode='constant', radius=pad)
    return special.ndtr(field / (kernel ** 2).sum() ** (len(shape) / 2))


# ---------------------------------------------------------------- what feeds the rule

def wall_density(steps, density, dropoff=0.0):
    """(steps,) share of wall cells alive at each step (see the module docstring)."""
    height = np.arange(steps) / max(steps - 1, 1)
    return density * (1 - height) ** dropoff


def noise_walls(n, steps, density, scale, dropoff, rng):
    """The boundary whose four walls are cut from one 3D noise field around the box."""
    alive = noise((n + 2, n + 2, steps), scale, rng) < wall_density(steps, density, dropoff)
    faces = [Pattern(Frames(lambda shape, face=face: face.T))
             for face in (alive[0, 1:-1], alive[-1, 1:-1], alive[1:-1, 0], alive[1:-1, -1])]
    return Edges(tuple(faces[:2]), tuple(faces[2:]))


def wall_cells(boundary, n, steps):
    """(n + 2, n + 2, steps) bool: the live cells of `boundary` around an empty n x n
    lattice at each step, for drawing or measuring from."""
    empty = np.zeros((n, n), np.uint8)
    return np.stack([pad(empty, boundary, 1, t=t) for t in range(steps)], axis=-1).astype(bool)


def _grid(size):
    """Cell centres of a block of `size` cells: y and x from -1 to 1 across its sides,
    and z from 0 at its foot to 1 at its top (three arrays that broadcast together)."""
    y, x, z = np.ogrid[:size[0], :size[1], :size[2]]
    return (2 * y + 1) / size[0] - 1, (2 * x + 1) / size[1] - 1, (z + 0.5) / size[2]


def box(size, rng):
    """The whole block."""
    return np.ones(size, bool)


def stepped(size, rng):
    """A tower of 3 to 6 tiers, each narrower than the one below: a ledge per tier."""
    y, x, z = _grid(size)
    tiers = rng.integers(3, 7)
    return np.maximum(abs(y), abs(x)) <= 1 - 0.85 * np.floor(z * tiers) / tiers


def cone(size, rng):
    """A round cone, point up: a slope that keeps retreating."""
    y, x, z = _grid(size)
    return y ** 2 + x ** 2 <= (1 - z) ** 2


def funnel(size, rng):
    """A cone standing on its point: a slope that keeps advancing over what grew."""
    return cone(size, rng)[:, :, ::-1]


def arch(size, rng):
    """A block with a round-topped passage through it, along either axis."""
    y, x, z = np.ogrid[:size[0], :size[1], :size[2]]
    axis = rng.integers(2)
    across = (y, x)[axis] + 0.5 - size[axis] / 2
    radius = 0.3 * size[axis]
    spring = max(0.65 * size[2] - radius, 0)            # the height at which the curve begins
    rise = np.maximum(z + 0.5 - spring, 0)
    return np.broadcast_to(across ** 2 + rise ** 2 > radius ** 2, size).copy()


def slab(size, rng):
    """A wall a quarter as thick as the block, leaning from one side of it to the other."""
    y, x, z = _grid(size)
    across = (y, x)[rng.integers(2)] * rng.choice([-1, 1])
    return np.broadcast_to(abs(across - 0.75 * (2 * z - 1)) <= 0.25, size).copy()


def twist(size, rng):
    """A square tower that turns by 45 to 135 degrees on its way up."""
    y, x, z = _grid(size)
    angle = z * rng.uniform(np.pi / 4, 3 * np.pi / 4) * rng.choice([-1, 1])
    turned = np.cos(angle) * y - np.sin(angle) * x, np.sin(angle) * y + np.cos(angle) * x
    return np.maximum(abs(turned[0]), abs(turned[1])) <= 0.75


# fn(size, rng) -> bool array of `size` [y, x, t]: the shape that fills a block of that size
SHAPES = {'boxes': box, 'stepped': stepped, 'cones': cone, 'funnels': funnel, 'arches': arch,
          'slabs': slab, 'twists': twist}
SOLID_KINDS = (*SHAPES, 'mixed', 'noise')


def place(n, steps, density, scale, kind, rng):
    """(n, n, steps) bool: solids of one of SHAPES, or of all of them ('mixed'), added one
    by one until they fill a share `density` of the volume.  Each fills a block with sides
    0.5 to 1.5 times `scale` and a height of 1 to 5 times; half of the blocks stand on the
    floor and the rest float.  They may overlap."""
    solid = np.zeros((n, n, steps), bool)
    shape_rng = rng.spawn(1)[0]             # so that every shape is given the same blocks
    while solid.mean() < min(density, 0.8):
        r = rng.random(7)
        size = np.maximum(1, np.round(scale * np.array([0.5 + r[0], 0.5 + r[1], 1 + 4 * r[2]]))).astype(int)
        size = np.minimum(size, solid.shape)
        corner = (r[3:6] * (solid.shape - size + 1)).astype(int)
        if r[6] < 0.5:
            corner[2] = 0
        shape = SHAPES[shape_rng.choice(list(SHAPES)) if kind == 'mixed' else kind]
        solid[tuple(slice(c, c + s) for c, s in zip(corner, size))] |= shape(tuple(size), shape_rng)
    return solid


def make_solids(n, steps, density, scale, kind, rng):
    """(n, n, steps) bool solids of one of SOLID_KINDS (see the module docstring)."""
    if kind not in SOLID_KINDS:
        raise ValueError(f'solid_kind must be one of {SOLID_KINDS}, not {kind!r}')
    if density <= 0:
        return np.zeros((n, n, steps), bool)
    if kind == 'noise':
        return noise((n, n, steps), scale, rng) < density
    return place(n, steps, density, scale, kind, rng)


def pulsed(solid, period, duty, stagger, rng):
    """The cells of `solid` [y, x, t] that feed at each step (see the module docstring).
    Solids that touch pulse together."""
    if period <= 0:
        return solid
    # in whole steps, so that every feeding lasts equally long
    parts, count = ndimage.label(solid)
    offset = (stagger * period * np.concatenate([[0], rng.random(count)])).astype(int)      # part 0: empty space
    return solid & ((np.arange(solid.shape[-1]) + offset[parts]) % period < round(duty * period))


# ---------------------------------------------------------------- running

def spacetime(table, init, fed, solid=None, boundary='dead'):
    """Run a 512-entry `table` from `init` (n, n).  `solid` (n, n, steps) holds the cells
    the rule may not write, `fed` those of them it reads as live (by default `solid` is
    `fed`: always feeding), and `boundary` what lies beyond the edges.  Returns the
    (n, n, steps) bool volume of what grew, empty inside the solids.

    Several rules can share one box: tables (B, 512) give a (B, n, n, steps) volume."""
    table = np.asarray(table)
    fed = time_first(fed)
    solid = fed if solid is None else time_first(solid)
    state = np.broadcast_to(np.asarray(init, np.uint8), table.shape[:-1] + fed.shape[1:])
    frames = np.empty((len(fed),) + state.shape, bool)
    for t in range(len(fed)):
        frames[t] = state & ~solid[t]
        state = life.step_moore(frames[t] | fed[t], table, boundary, t)
    return time_last(frames)


def time_first(volume):
    """A [y, x, t] bool volume as contiguous (t, y, x) frames."""
    return np.ascontiguousarray(np.moveaxis(np.asarray(volume, bool), -1, 0))


def surroundings(n, steps, solid_density=0.08, solid_scale=16.0, solid_kind='boxes',
                 pulse_period=0, pulse_duty=0.5, pulse_stagger=0.0,
                 border_density=0.0, border_scale=16.0, border_dropoff=0.0, boundary='dead',
                 initial_density=0.0, seed=0):
    """Everything a run is given besides its rule: (init, fed, solid, boundary), as
    `spacetime` takes them."""
    if border_density > 0 and boundary != 'dead':
        raise ValueError('give either a boundary or a border_density, not both')
    wall_rng, start_rng, solid_rng, pulse_rng = np.random.default_rng(seed).spawn(4)
    if border_density > 0:
        boundary = noise_walls(n, steps, border_density, border_scale, border_dropoff, wall_rng)
    solid = make_solids(n, steps, solid_density, solid_scale, solid_kind, solid_rng)
    fed = pulsed(solid, pulse_period, pulse_duty, pulse_stagger, pulse_rng)
    return initial.uniform(n, start_rng, initial_density), fed, solid, boundary


def grow(table, n=128, steps=None, **parameters):
    """Run one 512-entry `table`; `parameters` are those of `surroundings`, explained in
    the module docstring.  `steps` defaults to n, a cube.  Returns a Growth."""
    init, fed, solid, boundary = surroundings(n, n if steps is None else steps, **parameters)
    return Growth(spacetime(table, init, fed, solid, boundary), solid, fed, boundary)
