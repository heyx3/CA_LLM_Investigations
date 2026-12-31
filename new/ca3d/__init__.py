"""ca3d: cellular-automaton volume generators and a voxel renderer.

A cellular automaton (CA) is a grid of cells, each in one of a few states, updated in
lock step by a rule that looks only at a cell's neighbourhood.  Stacking a 2D CA's
successive states, or a 1D CA's rows, gives a 3D "space-time" volume, which this
package measures, searches for and renders as voxel scenes.  New to the vocabulary
(lambda, B/S notation, soup, damage spreading, context...)?  Start with
docs/CONCEPTS.md.

Five sub-packages.  rulesets, analysis, moore_search and studies each import only the ones
above them; render3D imports none of them, so any may use it:

  rulesets      the cellular automata: rule tables, CA engines and the volume constructions
  analysis      measuring output (metrics) and searching for rules (dynamics, search,
                banks, influence): general tools for any CA
  moore_search  the wide search for 2D Moore rules: the families they are sorted into, the
                pools scenes draw from, and the database exported to C++
  studies       particular CAs analysed in depth: hierarchy designs, the cityscape, a
                catalogue of saved finds, re-runnable experiments and named scenes ready
                to render
  render3D      the voxel renderer and its settings, colouring, contact sheets

    from ca3d.studies import cityscape
    from ca3d.render3D import render
    fine = cityscape.make().run(160).fine          # the reference cityscape
    image = render.render(fine)

Conventions shared by every module:

* Cell states are binary uint8 (or bool) arrays unless stated otherwise.
* A rule table is a 1D uint8 array; entry i is the output for neighbourhood pattern i.
* A volume is a boolean occupancy array, normally indexed [x, y, z] with z pointing
  up on screen.  For space-time constructions the last axis is a time axis and the
  others are lattice axes, so such a volume may be labelled [y, x, t], or [x, t, slab]
  for the double space-time stood slab-up (the slab index is the base run's time):
  each generator's docstring says which.  Generators that make several
  states (frozen_deposition) return an integer array instead; compare with
  `== FROZEN` to get the occupancy.
* Randomness always comes from an explicit numpy Generator or integer seed.
* Docstrings state array shapes and dtypes; "batch" means a leading axis holding many
  independent samples (lattices, or rules each with its own lattice).
"""
