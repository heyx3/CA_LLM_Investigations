"""Write a rule database (search_rules.py prune) as C++ source files, to be compiled into a
C++ project.  What they hold is explained in ca3d/moore_search/cpp_export.py.

    python scripts/export_rules_cpp.py                          # out/rule_search/database.npz -> its cpp/
    python scripts/export_rules_cpp.py --out ../MyGame/Source
    python scripts/export_rules_cpp.py --families loop level
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ca3d.moore_search import cpp_export, families      # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--database', type=Path, metavar='FILE', default=ROOT / 'out' / 'rule_search' / 'database.npz')
    parser.add_argument('--out', type=Path, metavar='FOLDER', help="where to write (default: cpp/ beside the database)")
    parser.add_argument('--families', nargs='+', metavar='FAMILY', choices=families.FAMILIES,
                        help='only these families, in this order (default: all of them)')
    args = parser.parse_args()

    pools, parameters = families.read_database(args.database)
    out = args.out or args.database.parent / 'cpp'
    if args.families:
        absent = [f for f in args.families if f not in pools]
        if absent:
            parser.error(f'no family {", ".join(absent)}; there are {", ".join(pools)}')
        pools = {k: pools[k] for k in dict.fromkeys(args.families)}
    size = cpp_export.write(out, pools, parameters)
    print(f'{sum(map(len, pools.values()))} rules in {len(pools)} families, .inl {size / 1e6:.2f} MB -> {out}')


if __name__ == '__main__':
    main()
