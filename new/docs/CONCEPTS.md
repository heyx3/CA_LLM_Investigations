# Concepts and vocabulary

The terms and maths used throughout `ca3d`, in one place. Each section says where the
idea lives in the code. If you know roughly what a cellular automaton is, you can read
this top to bottom in ten minutes.

**Suggested code reading order:** `rulesets/rules.py` → `wolfram.py` → `life.py` →
`hierarchy.py` → `cityscape.py`. Then `analysis/metrics.py` and `analysis/search.py` if
you want to measure or search, or `render3D/` if you want pictures.

## 1. Cellular automata

A **cellular automaton (CA)** is a grid of **cells**, each holding a **state**; here
always 0 (empty, "dead") or 1 (filled, "alive"). All cells update **at once** (a
**synchronous** update) by the same **rule**, which computes a cell's next state from
its **neighbourhood**: the cell itself and the cells around it. The grid's edges wrap
around (a ring in 1D, a torus in 2D) unless another **boundary condition** is given
(`rulesets/boundaries.py`): mirrored edges, or **faces** of cells beyond the edge that hold
a constant or a pattern, which may change from step to step.

| dimension | neighbourhood used | code |
| --- | --- | --- |
| 1D | a **window** of 2r+1 cells (radius r) | `rulesets/wolfram.py` |
| 2D | the **Moore neighbourhood**: the 3×3 block around the cell | `rulesets/life.py` |
| 3D | the 3×3×3 box (26 neighbours), or larger boxes | `analysis/dynamics.py`, `rulesets/deposition.py` |

## 2. Rules as lookup tables

A **rule table** is a 1D array whose entry *i* is the new state for neighbourhood
pattern *i*. The pattern is read as a binary number, so a table has 2^(cells in the
neighbourhood) entries. Everything else (rule numbers, B/S strings) is a way of writing
a table down.

**1D ("Wolfram") rules.** With radius 1 the window (left, centre, right) = (1, 1, 0) is
the number 0b110 = 6, so the table has 8 entries. "Rule 30" is the table whose bits,
read from entry 0 upwards, are the binary digits of 30 (`'lsb'` order). Some sources
write the table the other way round (`'msb'`), so a rule number is only meaningful with
its bit order. See `wolfram.rule_table`.

**Compact 1D formats.** A large radius makes the table huge (2^17 entries at radius 8).
Constraining the rule shrinks it: **totalistic** (only the number of live cells in the
window matters), **outer totalistic** (the centre cell and the number of live cells
around it: the 1D version of the B/S rules below) or **mirror-symmetric** (a window and
its mirror image behave alike). Such a rule is written as its short table, mutated in
that form so it stays in its format, and expanded to the full table to run. See
`wolfram.window_map`.

**Life-like ("B/S") rules, outer-totalistic.** The new state depends only on the
cell's own state and on *how many* of its 8 neighbours are alive (not which ones).
`B3/S23` (Conway's Game of Life) reads: a dead cell is **B**orn if it has 3 live
neighbours; a live cell **S**urvives if it has 2 or 3; otherwise the cell is dead next
step. The table has 18 entries, index = own × 9 + count. These rules treat all
directions alike (they are **isotropic**). See `life.parse_bs`.

**Non-totalistic ("Moore") rules.** The new state depends on the exact arrangement of
the 3×3 block. The table has 512 entries, index = own × 256 + neighbour_byte, where each
bit of the byte is one neighbour (the bit layout is drawn in `life.py`). These rules can
be **anisotropic**: they may prefer some directions. Any life-like rule **expands**
losslessly into a 512-entry table (`life.expand_to_moore`); **flipping** a few entries of
the expansion ("expand and perturb") breaks the symmetry while keeping the rule's
character. This is how the cityscape's rules were made.

**Rotating a rule.** Permuting the neighbour bits gives the rule that behaves like the
original on a turned lattice (`life.moore_permutation`). Rotating all rules by 90°
mid-run changes the direction in which structures grow (see §5).

## 3. Langton's lambda and mutations

**Lambda** (λ, `rules.langton_lambda`) is the fraction of table entries that output 1.
Table all zeros kills everything; all ones fills everything; interesting behaviour sits
between. It is a rough dial, not a classifier.

Mutation operators in `rulesets/rules.py`:

* `flip_bits`: invert k entries. Symmetric, so it leaves λ (and density) unchanged on
  average.
* `assign_bits`: overwrite k entries with fresh bits that are 1 with probability p.
  With small p this lowers λ.
* `set_lambda`, `clamp_lambda`: nudge a table to a chosen λ with the fewest changes.

## 4. Space-time volumes

Stack the successive states of a 2D CA along a third axis (time) and the history is a
3D **space-time volume**; stack the rows of a 1D CA and you get a 2D **space-time
diagram**. Structures that stay put become vertical **pillars**; a pattern that never
changes extrudes into a **prism**. Several constructions in `rulesets/` build volumes
from 1D CAs (`double_spacetime`, `triplanar`), from Life without Death (`lwd`), or
directly from 3D rules (`deposition`, `lattice_gas`). Volumes are boolean arrays;
`render3D/` draws them. Axis conventions are in the `ca3d/__init__.py` docstring.

A **triplanar** volume lays three 1D space-time diagrams on the three planes of a cube;
each voxel reads one cell from each, and an 8-bit **truth table** (the **combiner**)
gives its state for each of the 8 patterns those three cells can make
(`triplanar.combine`). Tables can change with height, so the volume can thin out upward.

## 5. The hierarchical CA (`rulesets/hierarchy.py`)

A **hierarchical** (or "multi-octave") CA is a stack of binary lattices at resolutions
1, 2, 4, 8 (the **scale**; finest first). The finest lattice (layer 0) is the one drawn.
**Coarser layers supply context to finer ones.**

* A cell reads its own neighbourhood pattern (say 512 possibilities) *and* one bit from
  each **parent** layer, taken from the parent cell that covers it.
* The parent bits, packed into an integer, are the **context**. The nearest parent is
  the most significant bit.
* A layer with P parents owns 2^P **rule banks** (`rules[context, pattern]`), and a cell
  uses the bank its context selects. Example: layer 0 with 3 parents has 8 contexts, so
  8 rule tables; a fine cell whose parents read (1, 0, 1) uses bank 0b101 = 5.
* **Wiring**: with `'all'` wiring every layer reads all coarser layers; with `'chain'`
  only the next one.
* **Schedule**: layer *i* updates on steps where `t % period == phase`. Coarse layers
  have larger periods, so they change slowly. Staggered phases (phase = log₂ period)
  stop all the layers updating on the same step, which avoids horizontal banding.
* **Rotation**: a rotation policy (`RotateEvery`, `RotateOnDensityLadder`) turns every
  rule bank by 90° partway through. `RotateOnDensityLadder` turns each time the
  coarsest layer's density has climbed another `delta`, like rungs of a ladder.

**Rule families** (`moore_search/families.py`) classify rules by behaviour rather than by
table. They are tested in this order, and a rule belongs to the first it passes:

| family | behaviour | parameters |
| --- | --- | --- |
| loop | the scene repeats exactly, frozen or blinking | blinking, density, compactness, regrowth |
| drift | patterns translate, making slanted shapes | heading, speed, density, compactness |
| level | ends at about the same density from any start: 0 is reliably empty, 1 full | density, settling, compactness, friendly |
| unstable | dies out from a dense start, usually at once, unless living material beside it grows back in; usually survives from a medium one, and may die out, stay sparse or grow from a sparse one | friendly, stability, vigor, compactness |
| wacky | everything else | settling, density, compactness |

| parameter | meaning |
| --- | --- |
| density | share of cells alive once settled |
| compactness | size of the pieces, corrected for density: 0 or less looks like noise or a fine weave, 0.4 and up like solid pieces |
| blinking | share of the occupied cells that blink: 0 is frozen, 1 is all flashing |
| heading | the way patterns move: 0 is along an axis, 1 along a diagonal, and 0.5 is two cells one way for each one the other |
| speed | cells moved per step |
| settling | share of cells that stay the same from step to step in the long run: 1 has come to rest |
| regrowth | density reached from a sparse start: whether the scene comes back once cleared |
| friendly | share of cells still active in the **handover test**, where the rule takes over the streets between standing blocks of another rule, as a bank does in a city; for level, averaged with the share of the streets **swept** over at any time between blocks that never rest, so that thin bars flying across count for their whole path |
| stability | the densest start the rule survives: from denser ones it collapses |
| vigor | 1 minus the sparsest start it survives: near 1 it grows from a few cells, at 0.5 it needs half the lattice filled; a few thin pillars left standing are not survival |

The **pools** (`data/rule_pools.npz`) hold a few thousand rules of every family with their
parameters, chosen from the wide search of section 8, for drawing "some rule of this family"
at random. A plan entry can limit its draw, in the units above: `('level', {'density': (0,
0.05)})`, `('drift', {'heading': (0, 0)})`.

A **census** (`analysis/banks.py`) runs every rule of a set once from a few fixed starts
and keeps the measured values as a table, so questions about them are answered from the
table instead of by running the rules again.

A **role** is what a slot of a hierarchy is for, given as a family and a range of its
parameters. The cityscape gives each of the fine layer's 8 contexts one of three (the
**context plan**: 2 sky, 4 pillars, 2 texture) and its coarse layers two others
(`cityscape.ROLES`):

| role | drawn from | what it does in the volume | older family |
| --- | --- | --- | --- |
| sky | `level`, density near 0, low friendly | empty sky, carves voids | dead |
| pillars | `loop`, frozen, compactness near 0, some regrowth | pillars | static |
| texture | `level`, sparse, with some change | ragged texture, horizontal streaks | complex |
| territory | `loop`, almost frozen, sparse, larger pieces | coarse layers: where each role applies | slow |
| district | the same, but dense | the coarsest layer | slow |

The other hierarchical scenes share a wider set of roles (`hierarchy_designs.ROLES`). They were
designed with ten older families, and each role does the job of one:

| role | drawn from | what it does in the volume | older family |
| --- | --- | --- | --- |
| sky | `level`, density near 0, very low friendly | empty sky, carves voids | dead |
| pillars | `loop`, frozen, fine-grained, some regrowth | pillars | static |
| texture | `level`, sparse, with some change | ragged texture, horizontal streaks | complex |
| froth | `level`, mid density, fine-grained, never at rest, friendly | churning masses | edge |
| wisps | `level`, very sparse, at rest | tapering material | erode |
| blocks | `loop`, almost frozen, dense, high regrowth | blocks filling a territory | grow |
| rock | `level`, nearly full, at rest | nearly solid ground | grow (its densest) |
| rods | `drift`, small pieces | slanted struts | drift |
| territory | `loop`, almost frozen, larger pieces | coarse layers: where each role applies | slow |
| fixed | the same, but frozen | coarse layers: a fixed layout | frozen |
| sliding | `drift`, larger pieces | coarse layers: leaning structure | glide |

`studies/legacy_scenes.py` rebuilds the scenes exactly as drawn from the older families.

The **reference cityscape** is one draw from the old pools, kept as its 15 rule tables
(`cityscape.REFERENCE_BANKS`, each written as a B/S rule plus the few table entries
flipped away from it), so it never changes when the families do. Drawing again
(`cityscape.draw_banks(plan, seed)`) gives a different city in the same style.

**Boundary Growth** (`rulesets/boundary_growth.py`) studies such rules on their own: one
rule in a nearly empty box that does not wrap, around permanent **solids** (boxes,
stepped towers, cones, funnels, arches, leaning slabs, twisting towers, or blobs of
noise) that it reads but never changes. All that grows is made from what they feed in.
The box's own four space-time walls can feed too, as patches of 3D noise or as any other
boundary condition. It differs from three neighbours: `extensions.py` freezes a finished
core and grows a shell around it (with the same rule, an empty start and a sweep through
time, it gives the same volume as solids that always feed); `chunks.py` does so box by
box; and `studies/boundary_driven.py` starts every ruleset empty with only a boundary.
Boundaries can change over time as well, but only Boundary Growth can starve a solid that
stays in place.

* **What can start.** Beside a flat upright surface a cell sees three live cells in a
  row and nothing else: table entry 224, 7, 148 or 41, for a surface on its low y, high
  y, low x or high x side ([HAND_CODED_RULES.md](HAND_CODED_RULES.md) uses the same fact
  to round its fronts). A rule with the entry set grows a crust there; without it,
  a rule can only start from edges, corners and roofs. Of the 509 rules of the old dead pool 163 have
  all four entries, 329 have none, and the other 17 have one or three. So the shape of
  the solids matters: in a test where each shape filled 8% of a small box, 361 of the
  rules built something on boxes, 435 on arches, 479 to 500 on shapes with ledges or
  slopes, and 507 on blobs. A surface that retreats with height (a ledge, a cone) leaves
  fed material behind it to grow from; one that advances (a funnel) covers the growth.
* **Pulsed feed.** The solids stay, but the rule reads them as empty for part of every
  `pulse_period`. This almost only takes material away; what it shows is which growth
  outlives being fed. Cladding breaks into storeys, one per pulse, and a roof grows only
  if its solid was feeding when it ended.
* **Unsuitable rules.** The box must stay empty unless fed, so rules with births from
  nothing (table entry 0 set: not **quiescent**) do not suit it. None that ends empty has
  them (`unstable`, and `level` near density 0), but many of the others do.

## 6. Running and testing rules (`analysis/dynamics.py`)

* A **soup** is a random initial state: each cell alive with probability p0. A **dense
  start** is p0 = 0.85; rules that erode or freeze material only show themselves from a
  dense start.
* **Burn-in** is the initial stretch of steps ignored when averaging the **change
  rate**, so that start-up transients do not count.
* An **assay** fixes how every rule in a search is tested: lattice size, soup, run
  length, burn-in. All rules see the same soup.
* **Damage spreading**: run two copies of a lattice that differ in one cell and measure
  the fraction of cells that end up different. About 0 means ordered (the difference
  dies out); about 0.5 means chaotic (the copies become unrelated); in between
  (here 0.02 to 0.25) is the **complex** band, where rules are neither frozen nor
  noise. In 1D the difference can only spread inside the light cone, so give 1D rules
  enough steps.
* A **rule space** (`Wolfram`, `Totalistic`, `Moore`) knows how to step a whole batch of
  lattices, each under its own rule, in one numpy call.

## 7. Measures (`analysis/metrics.py`)

Every measure takes a binary array (a 2D grid, a 3D volume, or a batch of them) and
returns a number. `metrics.describe_measures()` lists them with what values read as.

| measure | definition | reads |
| --- | --- | --- |
| density | fraction of live cells | 3D: under 0.05 nothing to see; over ~0.35 opaque |
| entropy | Shannon entropy of the state distribution, bits | 0 uniform, 1 half full |
| block entropy | entropy of overlapping blocks (2×2 or 2×2×2), per cell | sees arrangement: a checkerboard has entropy 1 but block entropy 0.25 |
| gzip ratio | compressed size / raw size, relative to the same cells shuffled | ~0 ordered, 1 noise |
| png / jpeg ratio | slices compressed as images, PNG (lossless) or JPEG (lossy), relative to the same pixels shuffled; per axis for volumes | ~0 ordered, ~1 noise; png sees regularity, jpeg fineness (coarse blocks compress) |
| compactness | fraction of cells whose whole 3^d neighbourhood equals their own state | 2D: <0.2 speckle, 0.4–0.7 regions with detail, >0.9 blobs |
| coherence | mean live face-neighbours of a live cell ÷ (2d × density) | 1 = random noise; >2 clustered |
| components | connected blobs of live cells (face-connected): count, median size, largest share | largest share >0.9: percolating |
| void | largest connected empty region ÷ array size | high = mostly open space |
| penetration | how far axis rays get before the first solid voxel ÷ edge | ~0 opaque, 1 empty: how see-through a volume looks, which density does not tell |
| macro contrast | spread of 12-block densities ÷ a voxel's | 0 even, 1 all-or-nothing blocks; its noise level depends on the volume's size |
| correlation length | smallest lag where autocorrelation falls below 1/e | 1 = decorrelates after one cell; per axis, so differences show anisotropy |
| anisotropy | spread of the autocorrelation at lag 3 across axes | zero on average for isotropic rules (a single state shows a little noise) |
| fractal dimension | slope of log(occupied boxes) vs log(1/box size) | 3D: 3 filling, ~2.5 aggregate, lower wispier |
| change rate | fraction of cells flipping per step | <0.001 frozen; 0.001–0.05 slow; >0.4 churn |
| pillar fraction | share of live cells in runs of ≥16 unchanged steps | ~0 nothing persists; ~0.7 prisms |
| overhang fraction | live cells with an empty cell below, along time | exactly 0 for a heightfield |
| streaks | live cells in horizontal runs that are short in time | texture from fast-changing rules |
| thinness | share of live cells that are long **and** thin | ladders ~0.7, blobs ~0.1 |

*Autocorrelation* at lag k is how strongly an array resembles itself shifted by k cells
(1 identical, 0 unrelated). *Enrichment* of a motif in a label (say a context) is the
share of motif cells with that label divided by the share of all cells with it; above 1
the motif concentrates there.

**The principle behind them:** interesting output lives in a **band** of a measure,
never at an extreme, and should be judged on two independent measures (compact *and*
slow; partial damage *and* mid density).

## 8. Searching (`analysis/search.py`)

* A **band** is an interval of a measure's values; a **criterion** is a measure plus a
  band; a **stage** applies criteria, in order, under one assay; a **pipeline** chains
  stages, so cheap measures cut the candidate list before expensive ones run.
* A **target** is a profile of measured values (say the cityscape's density, pillars,
  void, streaks); `Table.rank` sorts results by distance to it. Targeting a profile
  works better than maximising anything.
* `search.sweep` builds and measures every combination of parameters and seeds. Run
  several seeds: the spread between rule draws can be as large as the effect studied.
* A **chain** (`moore_search/search.py`) is a walk through rule space: change the current
  rule with a random **operator**, and move there if the result still behaves. Because
  each step is tested, a chain gets much further from where it started than one big
  random change could.
* An **orbit** is a set of table entries that rotations and mirrors turn into each other;
  a rule that gives one answer per orbit has that symmetry.
* The **pattern score** (`search.pattern_score`) tells noise from structure: the
  spectral flatness of a rule's space-time, from an FFT. White noise has equal power at
  every frequency and scores 0; any repeated or slanted arrangement scores higher.
* A **cell** (`families.cells`) is one family's rules within one step of each of
  its parameters. The search spreads its chains over them, and rules are kept so that every cell gets a similar number, not in proportion
  to how common they are; uneven steps give some ranges more.
* **Steered** tries (`search.Archive`) start from a known rule in one of the cells with the
  fewest rules, instead of from wherever a chain has got to, and learn which operators lead
  from each family to such cells. Where a change starts matters far more than which operator
  makes it: rare rules are mostly found next to other rare rules.
* A **flashing** rule (`search.is_flashing`) switches much of the lattice on and off
  together. Its density looks moderate only on average, and its pieces large only because
  almost everything is one piece, so searches that aim at a parameter drift toward such rules.
  They are kept when found, but nothing starts from them.

## 9. Glossary

| term | meaning |
| --- | --- |
| absorbing state | a state the dynamics never leave (an all-0 or all-1 row in a 1D CA) |
| ablation | removing one ingredient to see what it contributed |
| assay | the fixed test conditions for a batch of rules |
| bank (rule bank) | one rule table, selected by a cell's context |
| boundary condition | what a CA reads beyond the edges of its lattice: wrapped or mirrored cells, or faces that hold a constant or a pattern |
| burn-in | initial steps ignored before measuring |
| context | the packed parent bits that select a rule bank |
| DDA | digital differential analyser: the voxel-by-voxel ray walk in `render3D/render.py` |
| despeckle | remove small loose solid bits from a volume and fill small holes (`post_effects.despeckle`) |
| fed / starved | (Boundary Growth) a solid while the rule sees it as live / while a pulse makes the rule read it as empty |
| heightfield | a surface with one height per (x, y), so no overhangs |
| input entropy | how evenly one step looks up the entries of the rule table, in bits |
| lambda | fraction of table entries that output 1 |
| LWD | Life without Death: Life's B3 birth rule with every live cell surviving |
| ladder | (LWD) a long thin growth finger; (hierarchy) a rung of the density trigger for rotations |
| octave | one resolution level of a blend |
| outer-totalistic | depends on own state and the number of live neighbours |
| persistence | weight ratio between successive octaves of a blend: below 1 the coarse octaves dominate |
| post effect | an edit to a finished volume, whatever made it: despeckle, majority, dilate, erode, shell (`post_effects`); a field effect (fade, tilt, blur) edits a blend's float field before its threshold instead; written as text, such as `erode radius=1`, when a plan records it |
| quiescent | of a rule: an empty lattice stays empty (table entry 0 is 0) |
| soup | random initial state |
| space-time | a CA's history, with time as an extra axis |
| upsampling | enlarging a coarse octave to full size: linear (smooth), nearest (blocks) or soft (blurred blocks) |
| voxel | a cell of the 3D grid |
