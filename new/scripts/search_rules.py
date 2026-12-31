"""Search for Moore rules on every core, choose an even spread of them, and write the
result as a database and as C++ source.

    python scripts/search_rules.py search --hours 8      # stop early with Ctrl+C; run again to continue
    python scripts/search_rules.py prune --mb 10.5       # -> database.npz and cpp/, in the same folder
    python scripts/search_rules.py report                # renders sweeping each family's parameters
    python scripts/search_rules.py pools --count 6000    # the rules scenes draw from -> data/rule_pools.npz

Everything goes in out/rule_search/ (--folder).  `search` only ever adds to it.  `prune`
and `pools` start over from everything found so far, at any size, but rules judged before are
not run again; --mb is the size of the C++ .inl file, in millions of bytes.  What is
searched for and what is kept are explained in ca3d/moore_search/search.py and
database.py; every judgement call is a field of search.Settings or
database.Choices, and can be changed here: --set oversample=2 noise_weight=0.

Each command also adds its timings and counts to timing.txt in the folder.
"""
import argparse
import os
import platform
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

# One thread per process: the search already runs a process per core
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np                                          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ca3d.moore_search import cpp_export, database, families, search        # noqa: E402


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


def cpu_name():
    if os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    return platform.processor() or platform.machine()


def logger(folder, title):
    """A print that also appends to `folder`/timing.txt, under a heading that says what
    was run on what (no paths or names, so the file can be shared)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'timing.txt'

    def log(text=''):
        print(text)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(f'{text}\n')
    log(f'=== {title}, {time.strftime("%Y-%m-%d %H:%M")}: {cpu_name()}, {os.cpu_count()} threads, '
        f'Python {platform.python_version()}, numpy {np.__version__}')
    return log


def prune(args, log):
    choices = changed(database.Choices(), args.set)
    log(f'aiming for {args.mb:g} MB; {choices}')
    chosen = database.prune(args.folder, cpp_export.rules_for(args.mb), choices, args.jobs, args.seed, log)
    began = time.time()
    path = args.folder / 'database.npz'
    database.save(path, chosen, choices)
    size = cpp_export.write(args.folder / 'cpp', *families.read_database(path))
    log(f'  [{time.time() - began:7.1f} s] writing: .inl {size / 1e6:.2f} MB')
    print(f'wrote {path} and {args.folder / "cpp"}')


def pools(args, log):
    choices = changed(database.Choices(), args.set)
    chosen = database.prune(args.folder, args.count, choices, args.jobs, args.seed, log)
    database.save(families.POOLS, chosen, choices)
    print(f'wrote {families.POOLS}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=('search', 'prune', 'report', 'pools'))
    p.add_argument('--folder', type=Path, default=ROOT / 'out' / 'rule_search')
    p.add_argument('--hours', type=float, default=8, help='how long to search (default 8)')
    p.add_argument('--mb', type=float, default=10.5, help='size of the .inl to aim for (default 10.5)')
    p.add_argument('--count', type=int, default=6000, help='pools: how many rules (default 6000)')
    p.add_argument('--jobs', type=int, help='processes (default: hardware threads minus two)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--set', nargs='+', metavar='NAME=VALUE', help='change a judgement call')
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)         # so a log file shows progress too
    log, began = logger(args.folder, args.what), time.time()
    if args.what == 'search':
        search.search(args.folder, args.hours * 3600, args.seed, args.jobs,
                           settings=changed(search.Settings(), args.set), log=log)
    elif args.what in ('prune', 'pools'):
        try:
            (prune if args.what == 'prune' else pools)(args, log)
        except KeyboardInterrupt:
            log(f'stopped after {(time.time() - began) / 60:.1f} min')
            sys.exit('stopped; the rules judged so far are kept, and running it again continues from there')
    else:
        from ca3d.moore_search import report
        report.write(args.folder, args.jobs)
    log(f'{args.what} took {(time.time() - began) / 60:.1f} min\n')
    print(f'timings and counts: {args.folder / "timing.txt"}')


if __name__ == '__main__':
    main()
