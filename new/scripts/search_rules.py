"""Search for Moore rules on every core, choose an even spread of them, and write the
result as a database and as C++ source.

    python scripts/search_rules.py search --hours 8      # stop early with Ctrl+C; run again to continue
    python scripts/search_rules.py prune --mb 10         # -> database.npz and cpp/, in the same folder
    python scripts/search_rules.py report                # coverage maps and sample renders

Everything goes in out/rule_search/ (--folder).  `search` only ever adds to it.  `prune`
starts over from everything found so far, at any size, but rules it has judged before are
not run again; --mb is the size of the C++ .inl file, in millions of bytes.  What is
searched for and what is kept are explained in ca3d/studies/rule_search.py and
rule_database.py; every judgement call is a field of rule_search.Settings or
rule_database.Choices, and can be changed here: --set unknown_weight=3 noise_share=0.
"""
import argparse
import os
import sys
from dataclasses import fields, replace
from pathlib import Path

# One thread per process: the search already runs a process per core
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np                                          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import export_rules_cpp                                     # noqa: E402
from ca3d.studies import rule_database, rule_search         # noqa: E402


def changed(defaults, pairs):
    """`defaults` (a settings dataclass) with 'name=value' texts applied."""
    kinds = {f.name: f.type for f in fields(defaults)}
    out = {}
    for pair in pairs or []:
        name, _, value = pair.partition('=')
        if name not in kinds:
            sys.exit(f'no setting {name!r}; there are {", ".join(kinds)}')
        out[name] = kinds[name](value)
    return replace(defaults, **out)


def rules_for(megabytes):
    """A function: bit-packed sample tables -> how many rules like them fit in an .inl
    of this size."""
    def count(packed):
        some = np.unpackbits(packed[::max(1, len(packed) // 5000)], axis=1, count=512)
        lines, _ = export_rules_cpp.data_lines(some, np.full((len(some), 3), 0.5))
        per_rule = np.mean([len(line) + 1 for line in lines]) + len('0xffffff,') + 1 / 16
        return int((megabytes * 1e6 - 500) / per_rule)
    return count


def prune(args):
    choices = changed(rule_database.Choices(), args.set)
    database = rule_database.prune(args.folder, rules_for(args.mb), choices, args.jobs, args.seed)
    path = args.folder / 'database.npz'
    rule_database.save(path, database, choices)
    size = export_rules_cpp.write(args.folder / 'cpp', *rule_database.load(path))
    print(f'wrote {path} and {args.folder / "cpp"} (.inl {size / 1e6:.2f} MB)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=('search', 'prune', 'report'))
    p.add_argument('--folder', type=Path, default=ROOT / 'out' / 'rule_search')
    p.add_argument('--hours', type=float, default=8, help='how long to search (default 8)')
    p.add_argument('--mb', type=float, default=10, help='size of the .inl to aim for (default 10)')
    p.add_argument('--jobs', type=int, help='processes (default: hardware threads minus two)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--set', nargs='+', metavar='NAME=VALUE', help='change a judgement call')
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)         # so a log file shows progress too
    if args.what == 'search':
        rule_search.search(args.folder, args.hours * 3600, args.seed, args.jobs,
                           settings=changed(rule_search.Settings(), args.set))
    elif args.what == 'prune':
        try:
            prune(args)
        except KeyboardInterrupt:
            sys.exit('stopped; the rules judged so far are kept, and prune will continue from there')
    else:
        import rule_search_report
        rule_search_report.write(args.folder)


if __name__ == '__main__':
    main()
