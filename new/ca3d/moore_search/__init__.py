"""The search for 512-entry Moore rules, and the database of rules it leads to: from making
random rules to the pools that scenes draw from.  Built on ca3d.rulesets and ca3d.analysis;
ca3d.studies uses it, not the other way round.

  families     the five families rules are sorted into, their parameters, and the pools: loading
               them and picking rules by family and parameters
  search       a long, wide search, on every core
  database     choosing an even spread of the rules it finds, to a given size
  report       renders of a database, a sheet per family
  cpp_export   a database as C++ source

Run it with scripts/search_rules.py, and export a database again with scripts/export_rules_cpp.py.
"""
