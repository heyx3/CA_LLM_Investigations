# ca3d

Cellular-automaton experiments in Python: volume generators for each CA construction
that was tried, the hierarchical ("multi-octave") CA behind the cityscape, tools for
measuring a CA's output and searching for rules worth keeping, and a voxel renderer.

New to the vocabulary (lambda, B/S notation, soup, damage spreading, context...)?
Read [docs/CONCEPTS.md](docs/CONCEPTS.md) first. How to write a Moore rule by hand for a known
effect is in [docs/HAND_CODED_RULES.md](docs/HAND_CODED_RULES.md). How the package relates to the earlier
exploratory scripts it was rebuilt from is in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

## Quick start

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # numpy, scipy, pillow, pytest
.venv/Scripts/python -m pytest                              # known-answer tests
.venv/Scripts/python scripts/render_gallery.py              # every scene -> out/gallery/
.venv/Scripts/python scripts/render_scene.py --list
.venv/Scripts/python scripts/render_scene.py cityscape --seed 3 --res 1200
.venv/Scripts/python scripts/find_rules.py --list-measures            # search heuristics
.venv/Scripts/python scripts/run_experiment.py --list                 # the experiments
.venv/Scripts/python scripts/render_gallery.py --saved                # saved rules -> out/gallery/saved/
```

The rule pools come ready in `data/rule_pools.npz`. After changing a family in
`moore_search/families.py`, rebuild them from the results of a wide search (see "A bigger
rule database") with `python scripts/search_rules.py pools`.

Hierarchical scenes give each bank slot a *role* (`sky`, `pillars`, `blocks`...), a part of one of the
families (`ROLES` in `studies/hierarchy_designs.py`). They were designed with ten older families
(`dead`, `static`, `complex`...); `studies/legacy_scenes.py` rebuilds those versions exactly, e.g.
`python scripts/render_scene.py legacy:kind_woven_0`.

## Layout

`ca3d` has four sub-packages; import modules from them, e.g.
`from ca3d.studies import cityscape` or `from ca3d.analysis import search`.
Suggested reading order: `rules`, `wolfram`, `life`, `hierarchy`, then `studies/cityscape`.

Each package only imports the ones before it: `rulesets` (the CAs themselves) ←
`analysis` (general measures and search tools) ← `moore_search` (the wide search for 2D
Moore rules, and their families) ← `studies` (particular CAs analysed in depth, and the finds). `render3D` (volumes to pictures) imports nothing else from
`ca3d`, so any of them may use it.

**`ca3d/rulesets/`**: the cellular automata: engines and rule tables, with no
knowledge of any analysis.

| module | what it is |
| --- | --- |
| `rules.py` | rule-table operators: lambda, flip, biased assign, set/clamp lambda |
| `wolfram.py` | 1D binary CA of any radius; `lsb`/`msb` rule numbering; compact table formats (totalistic, outer totalistic, mirror-symmetric) |
| `life.py` | 2D B/S and 512-entry Moore rules, expansion, rule rotation |
| `hierarchy.py` | **the** hierarchical CA engine: 1D/2D lattices, all-parents or chain wiring, per-context rule banks, staggered schedules, rule rotation policies |
| `initial.py` | initial conditions: blobs, uniform, sparse points, rings, gradient, quadrants, half plane |
| `lattice.py` | operations on lattices of any dimension: box sums |
| `boundaries.py` | boundary conditions every engine accepts (default: wrap): per axis Wrap or Mirror, per face Constant or Pattern (stripes, checker, dots, noise, gradient, picture, another CA's run as frames), changing with the step if wanted |
| `extensions.py` | concentric shells: a core cube grown by one CA, then each shell around it by another with the inside frozen; layers built from independent pieces (rule, start, boundary, run) |
| `chunks.py` | chunked growth: a grid filled one box at a time, each run by an extension layer against its finished, frozen neighbours, in a chosen order |
| `double_spacetime.py` | 1D CA extruded to 3D with per-slab rules; the row/column siblings; lambda terrain; slab axis up by default (`up=` stands another axis up) |
| `triplanar.py` | three 1D sheets combined on orthogonal planes by an 8-bit truth table, which may change with height |
| `octaves.py` | octave blending of any volume builders, one per level if wanted: linear, nearest or soft upsampling, explicit weights, a tie-breaking threshold, and hooks on each octave's enlarged field and on the weighted sum |
| `lwd.py` | Life without Death birth fields, heightfields, ladders, LWD/GoL hybrid |
| `lattice_gas.py` | 6-channel lattice-gas diffusion-limited aggregation |
| `larger_than_life.py` | Larger than Life: 2D outer-totalistic rules on large windows (Moore, von Neumann, circle, hexagon, cross, saltire, checkerboard, Gaussian, frame, ring, custom; off centre if wanted) counted by FFT, Generations states, Golly/HROT rule text, and several rules taking turns on a schedule, stacked into a space-time volume |
| `deposition.py` | box sums, frozen-deposition CA (+ bleed, + separate freezing and blocking boxes, + structured starts on a schedule, containers, obstacles and a non-wrapping cube, + each cell's freeze time, with selection of the solid by freeze time), macro/micro hangar |
| `boundary_growth.py` | Boundary Growth: one Moore rule in a nearly empty box, fed by permanent solids of several shapes (with an optional pulse), by 3D noise on its walls, or by any boundary of `boundaries.py` |
| `post_effects.py` | edits to a finished volume, whatever made it: a field thresholded at a density (ties broken by the neighbourhood if asked), despeckling (small solids removed, small voids filled), and box majority, dilate, erode and shell (one radius per axis if wanted); field effects for blends (fade, tilt, blur); all written as text (`'erode radius=1'`) so plans can record them |

**`ca3d/analysis/`**: measuring output and searching for rules.

| module | what it is |
| --- | --- |
| `metrics.py` | every measure, for 2D grids and 3D volumes (batched), with a registry of what values read as |
| `dynamics.py` | rule spaces (1D Wolfram in any table format, 2D/3D outer-totalistic, 2D Moore), assays (how a rule is tested), lazily measured trials |
| `search.py` | bands, criteria, staged pipelines, candidate samplers, target profiles, parameter sweeps, result tables, clustering into kinds (one typical member each) |
| `banks.py` | rule banks measured on their own: a census of any rule set (every life-like rule, say) from fixed starts, kept as a table and queried by family |
| `influence.py` | hierarchy coupling tests: pinning, one-cell perturbation, pattern traffic, uniform vs effective parent sensitivity, XOR coupling |

**`ca3d/moore_search/`**: the wide search for 512-entry Moore rules, and the rules scenes draw from
(see "A bigger rule database").

| module | what it is |
| --- | --- |
| `families.py` | the five families of 512-entry Moore rules (loop, drift, level, unstable, wacky), tested in that order so that each rule has exactly one; each family's own parameters; and the pools scenes draw from, by family and range of parameters |
| `search.py` | a long, wide search for Moore rules by many independent processes: rules made from nothing, chained operators, tries steered toward rare rules, the metrics rules are told apart by, and `Settings`, its judgement calls |
| `database.py` | choosing which of those rules to keep: an even spread over the cells of each family's parameters, to a given size, with narrow steps where more rules are wanted (`families.CELL_STEPS`); `Choices` holds its other judgement calls |
| `report.py` | renders of a database: a sheet per family, sweeping its parameters; some families are rendered in special scenarios that exemplify them better |
| `cpp_export.py` | a database and its parameters as C++ source, with functions to look rules up |

**`ca3d/studies/`**: particular CAs analysed in depth, and what was found. A module
specific to one kind of CA is named after it.

| module | what it is |
| --- | --- |
| `hierarchy_designs.py` | hierarchical CAs described by roles: a `Design` (the role of each bank slot, i.e. the family or part of one it draws from, scales, schedule, rotation, coarse start) and an `Instance` (one rule draw of it: exact tables and start seed), and the two conventions for turning seeds into tables and starts |
| `cityscape.py` | the reference cityscape (its rule tables and `make`), its `DESIGN`, `draw_banks` for new rule sets in its style, context plans, measured profile, and the bands other hierarchies are judged by |
| `legacy_scenes.py` | the scenes drawn from the ten older families, kept as exact rules, starts and schedules (`data/legacy_scenes.json`), to compare with |
| `hierarchy_kinds.py` | new kinds of hierarchical scene (ziggurats, blooms, caves, helices, pagodas...): a hand-designed role for every layer, hand-built rule tables (`built_table`), a screen for boring draws, and the liked draws (`EXEMPLARS`) |
| `line_volumes.py` | what the volumes grown from 1D CAs share: the 1D rule and its start (`Sheet`), the random-rule sampler and its screen, and the measures, bands and clustering features cubes are judged by |
| `double_spacetime.py` | double space-time `Design`s (base rule, rows/columns, mutation, cascade), the survey of random designs, variants, and the designs on the result sheets with the ones picked, by exact settings |
| `triplanar.py` | triplanar `Design`s (three sheets, combiner tables, shear, post effects on the sheets), the survey, relief over combiner tables and thinning with height, and the designs picked with their variants, by exact settings |
| `deposition_shells.py` | frozen deposition chosen and coloured by when each cell froze: a `Pick` (the run, the selection of its solid by freeze time, the colouring; also an octave builder), `match` (retries over seeds and seedings, keeping the run closest to target solid / parts / largest share, so picks keep their look at other sizes) and the configurations picked from the freeze-time renders and the shell searches, by exact settings; built by name like the other studied designs; shapes and layouts for structured starts (balls, planes, rods, tubes, spheres, tori, cube faces and edges, lattices, rings, helices, sparse lighting, staggered schedules), a size-independent `Start` a pick can carry, and the structured-start picks (`STARTED`, scenes `deposition_start*`) |
| `octave_mixes.py` | octave blends of the double space-time and triplanar designs: a `Plan` (the design at each level, the blend's settings, and post effects on single octaves or the whole blend), the pools blends draw from, batch makers, the structure and texture presets, and the blends made so far (`data/octave_plans.json`) |
| `boundary_driven.py` | the rulesets from an empty start, with only their boundary to grow from: named boundary designs, an adapter per ruleset, and measures of how deep the growth reaches |
| `extension_mixes.py` | extensions with a liked texture as the core and rules that grow from a boundary in the shells, thinned or with damped births so the core shows |
| `chunk_growth.py` | chunked growth sampled broadly: which rules, starts, orders and chunk sizes do what |
| `ltl_mixes.py` | Larger than Life space-time volumes with 2-3 rules taking turns: random windows, rules and schedules, the liveliness screen, and the liked mixes (`EXEMPLARS`, by exact settings) |
| `saved.py` | the catalogue of rules and configurations worth keeping (`data/saved_rules.json`) |
| `experiments.py` | named experiments, each asking one question, printed beside the numbers recorded earlier |
| `scenes.py` | named, ready-to-render recipes for every construction, scenes for saved rules, and `hierarchy_scene` for colouring any hierarchy's run |

**`ca3d/render3D/`**: turning volumes into pictures. Every colour given to it is linear
RGB; `PostFX`'s gamma makes display values at the end.

| module | what it is |
| --- | --- |
| `render.py` | orthographic isometric voxel renderer (ray marching) with shadows, and its settings: `Camera`, `ColorMode` (by height, field, palette index, or any function), `Lighting`, `PostFX` (background, gamma), and `Scene` (a volume with all of them) |
| `color.py` | ramps, HSV layer palette, 2D colourisers |
| `sheets.py` | contact sheets: many renders with captions on one image |

Scripts: `render_scene.py` and `render_gallery.py` (images; both take saved-rule names),
`find_rules.py` (rule search from the command line), `run_experiment.py` (the
experiments; output to `out/experiments/`),
`search_rules.py` (search for more rules on every core, choose which to keep, write them as C++
and report on them; output to `out/rule_search/`),
`export_rules_cpp.py` (a database made by `search_rules.py` and its parameters
as C++ source files, compiled in; output to `cpp/` beside it),
`render_boundary_growth.py` (contact sheets of Boundary Growth: varied rules of a family,
chosen rules, or a parameter sweep; output to `out/boundary_growth/`).
`search_double_spacetime.py`, `search_triplanar.py` and `blend_octaves.py` run the studies
of the 1D-grown volumes (surveys, variants of liked designs, relief, octave blends) and draw
contact sheets, into `out/double_spacetime/`, `out/triplanar/` and `out/octaves/`.
`search_deposition_shells.py` runs the deposition shell searches (separate nested
cages, or shells filling the cube), draws their sheets into `out/deposition_shells/`,
and prints the samples you name as entries for `deposition_shells.PICKS`.
`extend_shells.py` draws random extensions (core plus shells) into `out/extensions/`,
`extension_mixes.py` extensions around liked textures into `out/extension_mixes/`,
`grow_chunks.py` chunked growth into `out/chunks/`, and `hierarchy_kinds.py` the new kinds of
hierarchical scene into `out/hier_kinds/`;
`survey_boundaries.py` runs the rulesets from an empty start under each boundary
design (`boundary_driven`) into `out/boundary_driven/`.
`search_ltl.py` screens random Larger than Life rules and mixes of them taking turns
(`ltl_mixes`) and draws the passes and some rejects into `out/ltl/`.

### The hierarchical CA in one paragraph

Layers are binary lattices at scales 1, 2, 4, 8 (finest first). A layer with P parent
layers owns `2**P` rule banks, `rules[context, pattern]`, where `pattern` is the cell's
3x3 Moore block (512 values) and `context` packs one bit from each parent, sampled at
the cell (nearest parent = most significant bit). Layer *i* updates when
`t % period == phase`, with `period = scale` and staggered `phase = log2(period)` so
no step updates every layer. The cityscape gives the fine layer's 8 contexts rules
for the roles `sky, sky, pillars, pillars, pillars, pillars, texture, texture`, the
coarse layers rules for `territory, territory, district`, and starts layer 0 from patchy blobs. The
reference cityscape is one such draw, stored as its rule tables
(`cityscape.REFERENCE_BANKS`); `cityscape.make()` builds it, and
`cityscape.make(cityscape.draw_banks(plan, seed))` a new city in the same style. Each role is a
family and a range of its parameters (`cityscape.ROLES`).
`studies/hierarchy_designs.py` describes any such hierarchy by its roles (a `Design`), and
writes down one rule draw of it as an `Instance`, which can be saved.

Rotation turns every rule bank 90 degrees mid-run, changing the direction structures
grow in. `RotateEvery(period)` turns at fixed intervals; `RotateOnDensityLadder` turns
each time the coarsest layer's density has climbed another `delta`, so the turns come
at irregular, seed-dependent heights. See [docs/CONCEPTS.md](docs/CONCEPTS.md) §5.

## A bigger rule database

`scripts/search_rules.py` searches far beyond the pools, on every core, and writes a
database of any size:

```bash
python scripts/search_rules.py search --hours 8      # Ctrl+C stops it early; run again to continue
python scripts/search_rules.py prune --mb 10.5       # -> out/rule_search/database.npz and cpp/
python scripts/search_rules.py report                # a sheet of renders per family
python scripts/search_rules.py pools --count 6000    # the rules scenes draw from -> data/rule_pools.npz
```

Chains start from pool rules and from rules made from nothing. A few more on every core start from
the rules the project used before its first wide search (`data/original_rules.npz`, the
cityscape's first), each once per run.

Most tries are **steered**, on top of those chains: each changes a rule from one of the kinds
found least often so far, with the operators that have worked best for its family. A search
begins by counting what is already in its folder, so keep earlier results there (or copy them in)
for it to fill the gaps they left, and its starting rules are the pools, so `pools` after a long
search gives the next one better places to start. Rules that flash the whole lattice on and off are saved, but not steered
toward. `--set steered=0` searches with the chains alone.

The search saves everything that is not noise (told by an FFT: how far a rule's space-time
spectrum is from flat). `prune` then shortlists rules from the saved measurements, runs those
under the definitions in `moore_search/families.py`, and deals a budget (the size of the C++ `.inl`)
over the parameters of each family. It favours large pieces (compactness) and, gently, sparse
scenes, as the search does; it can be repeated at other sizes without searching again. How much is dealt where and
every other judgement call is a named setting: see `Settings` in `moore_search/search.py` and
`Choices` in `moore_search/database.py`, and `--set NAME=VALUE`. Only `pools` changes the pools that
scenes draw from (`data/rule_pools.npz`). Every command adds its timings and counts to
`timing.txt` in the search folder.

## Searching for interesting rules

The search code is built on a few lessons: interesting output lives in a *band* of a
measure, never at an extreme; pair one band with an independent second measure (compact
*and* slow, partial damage *and* mid density); order filters by cost; target the
profile of an output you like rather than maximising anything; run several seeds.

**Measures** (`metrics`) work on a 2D grid (one state, or a 1D CA's space-time image) or
a 3D volume (a 2D CA's space-time, or one state of a native 3D CA). A leading batch axis
is allowed (`dims=` the sample's dimensions). `metrics.describe_measures()` lists them
with what their values read as; docs/CONCEPTS.md §7 defines each one.

**Rule search** (`dynamics` + `search`). A *rule space* steps thousands of candidate
rules at once. An *assay* fixes what every rule is tested under: lattice, soup (one
soup shared by all rules), run length, burn-in. A *pipeline* of *stages* applies
*criteria* (a measure and a band) in order; each criterion only sees what passed the
previous one, and every run is cached, so nothing is computed twice. Measures apply to
a rule's final state, or with `on='history'` to its space-time record (recorded only
for the rules that get that far). `'lambda'`, `'change'` and `'damage'` are rule-level.

```python
import numpy as np
from ca3d.analysis import dynamics, search
from ca3d.analysis.search import Criterion, Stage

space = dynamics.Totalistic()            # or Moore(), Wolfram(radius=2), Totalistic(ndim=3)
rules = search.random_rules(space, 6000, np.random.default_rng(0))
result = search.Pipeline([
    Stage([Criterion('density', (0.15, 0.85)), Criterion('damage', (0.02, 0.25))],
          dynamics.Assay(n=64)),                          # cheap first: small lattice
    Stage([Criterion('change', (0.001, 0.05)), Criterion('compactness', (0.4, 0.7)),
           Criterion('pillars', None, on='history')]),     # None: record, don't filter
]).run(space, rules)
print(result.report())                                    # funnel and survivors
```

Samplers: uniform random tables, fixed-lambda tables, interval rules (`Bb0-b1/Ss0-s1`,
for big totalistic spaces such as 3D), expand-and-perturb, rule-space walks. The same
from the shell: `scripts/find_rules.py --band NAME LO HI ...`, with `--render K` to
render the first K survivors (1D: space-time image; 2D: space-time volume; 3D: state).

**Configuration search.** `search.sweep(build, grid, seeds, measures)` builds and
measures every combination (any builder returning a grid or volume, e.g. a cityscape
with a given context plan); `Table.aggregate('plan')` gives the mean and spread over
seeds, and `Table.rank(search.Target({...}))` sorts by distance to a reference profile.
`plan_search` does this over all 45 sky/pillars/texture splits against the cityscape.

**Coupling** (`influence`): pin a layer, flip one of its cells, count pattern traffic,
compare uniform and traffic-weighted parent sensitivity, build XOR-coupled banks.

Measurement traps the code handles explicitly:
* a harsh soup can absorb a damage test's perturbation before the rule's own regime
  is reached; `Assay(damage_burn=...)` flips the cell after a burn-in;
* additive rules die on power-of-two rings and tori (ECA 90 on 256 cells, parity rules
  on 32^2), so censuses use other lattice sizes;
* sparse soups may not ignite at all, so the LWD census runs several soups per density.

## Saved rules

Finds worth keeping go into `data/saved_rules.json` (`ca3d.studies.saved`): the rule
(B/S notation, a hex rule number, a 512-entry Moore table as hex, or every rule bank of
a hierarchical CA), the settings it
was found and looked good under, what it measured, how it was found, and a note. A
search is cheap to rerun but hard to rerun identically; the catalogue keeps the result.

```bash
.venv/Scripts/python scripts/render_scene.py --list                   # scenes, then saved rules
.venv/Scripts/python scripts/render_scene.py tower_field --size 96
.venv/Scripts/python scripts/find_rules.py ... --keep my_rule         # save the first survivor
```

From Python: `saved.get(name).table()`, `.assay()`, `.build()` (hierarchical entries),
`saved.keep(entry)`, `saved.drop(name)`, and `saved.from_instance(name, instance, n)` for
a hierarchy found by `scripts/search_hierarchies.py` (which does it with `--keep SPEC NAME`).
Saved so far:

| name | what it is |
| --- | --- |
| `fossil_waves` | the frozen-deposition run (concentric wave fossils) |
| `tower_field` | B5/S234678 with 12 Moore entries flipped: an anisotropic tower field |
| `b46_s0135678`, `b47_s04567` | life-like rules that are compact, slow and in the complex band: plateaus with towers |
| `b4_s2347`, `b578_s0134578` | the same family: thin tower fields |
| `b11_14_s3_11` | the one survivor of the native 3D census |
| `cityscape_2_4_2`, `cityscape_2_5_1` | the reference cityscape, and a variant with one texture context made pillars (the plan nearest its profile) |

A profile match is necessary, not sufficient: the all-texture plan also matched the
cityscape's density, pillars, void and streaks, but renders as a uniform block of
strands (coherence 1.8 vs 3.4), so it was not kept.

## Experiments

`ca3d/studies/experiments.py` holds named experiments. `python scripts/run_experiment.py
NAME` runs one, and `--all --quick` smoke-tests them all. Each prints its tables with
the numbers recorded earlier underneath, and writes them to `out/experiments/`. How the
results compare with the recorded ones is in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

Rule sets drawn from the family pools change whenever the pools are rebuilt, so every
study that draws them also records them. The pool-drawing experiments write
`NAME.rulesets.json` and rerun on it with `--rulesets DIR`; `swap_banks.py`
writes `banks.json` and takes it back with `--banks FILE`; and design runs of
`search_hierarchies.py` keep each rule draw's tables in `designs.json`. A specific case
worth keeping is written into the code as tables (`cityscape.REFERENCE_BANKS`,
`cityscape.JUDGED_DRAWS`) or saved (`data/saved_rules.json`), never as a seed.
