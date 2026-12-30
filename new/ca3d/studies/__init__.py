"""Particular CAs analysed in depth, and what was found: the conclusions of measuring
and searching, as opposed to the CAs themselves (ca3d.rulesets) and the general tools
(ca3d.analysis), both of which this package builds on.  A module specific to one kind
of CA is named after it.

  ordered_families   the five families of 512-entry Moore rules, their parameters, and the
                     pools scenes draw from
  rule_search        a long, wide search for Moore rules, on every core
  rule_database      choosing an even spread of the rules it finds, to a given size
  hierarchy_designs  hierarchical CAs described by the roles of their rules (Design) and one rule
                     draw of them (Instance)
  cityscape          the reference cityscape, its design and profile, and the bands
                     other hierarchies are judged by
  legacy_scenes      the scenes drawn from the ten older families, kept as exact rules until
                     they are translated
  hierarchy_kinds    new kinds of hierarchical scene: hand-designed roles for every layer
                     and hand-built rule tables
  line_volumes       what the 1D-grown volumes share: the 1D rule and start (Sheet), the
                     random-rule screen, and the measures and bands cubes are judged by
  double_spacetime   double space-time designs, their survey, and the designs picked
  triplanar          triplanar designs, their survey, relief over combiner tables, and
                     the designs picked
  octave_mixes       octave blends of those designs: plans, pools, the structure and
                     texture presets, and the blends made so far
  deposition_shells  frozen deposition chosen and coloured by freeze time (Pick), the
                     shell searches and the configurations picked, and shapes for
                     structured starts
  boundary_driven    the rulesets from an empty start, with only a boundary to grow
                     from: boundary designs, adapters per ruleset, depth measures
  extension_mixes    extensions around liked textures, with shells that grow from a
                     boundary
  chunk_growth       chunked growth sampled over rules, starts, orders and chunk sizes
  ltl_mixes          Larger than Life with rules taking turns: draws, the screen, and
                     the liked mixes
  saved              a catalogue of rules and configurations worth keeping
  experiments        named, re-runnable experiments, each asking one question
  scenes             named, ready-to-render recipes for every construction (and saved
                     finds), and hierarchy_scene for colouring any hierarchy's run
"""
