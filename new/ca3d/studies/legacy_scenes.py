"""The hierarchical scenes as they were drawn from the ten old rule families (dead, static,
complex, edge, slow, erode, grow, drift, frozen, glide), kept to compare with now that they draw
from the families of families.py (by role: hierarchy_designs.ROLES).

data/legacy_scenes.json holds the exact rules, start and schedule of every one, with a hash of
the volume it made, so they can be rebuilt and compared without the old families:

    from ca3d.studies import legacy_scenes
    legacy_scenes.names()
    legacy_scenes.volume('kind_woven_0')
    legacy_scenes.scene('kind_woven_0').save('woven.png')

or `python scripts/render_scene.py legacy:kind_woven_0`.  The labels beside the rules name the
old families.  The names:

  cityscape...       the reference and its variants, the draws judged by eye, and each plan of
                     cityscape.PLANS at rule draws 3 to 7
  saved_...          the hierarchy entries of data/saved_rules.json
  exemplar_...       hierarchy_kinds.EXEMPLARS
  kind_KIND_0 to 2   three fresh draws of each hierarchy_kinds recipe

data/legacy_rulesets/ holds the older rule
sets of the experiments that draw their own (scripts/run_experiment.py --rulesets
data/legacy_rulesets).
"""
import functools
import hashlib
import json
from pathlib import Path

import numpy as np

from ..render3D.render import Scene, cut_if_dense, cut_octant
from ..rulesets import hierarchy

DATA = Path(__file__).resolve().parents[2] / 'data'
PATH = DATA / 'legacy_scenes.json'


@functools.lru_cache(maxsize=1)
def load():
    """{name: record}, in order."""
    return json.loads(PATH.read_text(encoding='utf-8'))


def names():
    return list(load())


def get(name):
    scenes = load()
    if name not in scenes:
        raise KeyError(f'no legacy scene {name!r}; see legacy_scenes.names()')
    return scenes[name]


def banks(name):
    """One (contexts, 512) uint8 array per layer."""
    return hierarchy.parse_banks(get(name)['build']['banks'])


def run(record):
    """The (n, n, steps) volume a record describes."""
    from . import hierarchy_kinds, saved        # they import much of the package
    build = record['build']
    if record['how'] == 'kind':
        return hierarchy_kinds.build(build).run(hierarchy_kinds.N).fine
    return saved.Saved('legacy', 'hierarchy', settings=build).build().run(build['steps']).fine


def volume(name):
    return run(get(name))


def digest(volume):
    return hashlib.sha1(np.packbits(volume).tobytes()).hexdigest()


def view(record, volume):
    """A Scene of the volume, cut open where the inside is the point or it is dense."""
    from . import hierarchy_kinds
    build = record['build']
    open_ = record['how'] == 'kind' and (hierarchy_kinds.is_rock(build) or build.get('cut'))
    return Scene(cut_octant(volume) if open_ else cut_if_dense(volume))


def scene(name):
    return view(get(name), volume(name))
