"""Tests of the ordered families (ca3d.studies.ordered_families) and their pools, the choice of rules by them
(rule_database) and the C++ files written from it (scripts/export_rules_cpp.py)."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from ca3d.analysis.dynamics import Assay
from ca3d.rulesets import life
from ca3d.studies import ordered_families, rule_database, rule_search

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import export_rules_cpp                                     # noqa: E402

# fine banks of the reference cityscape that freeze
FROZEN = ['B038/S0123458 ^259,361,382,500', 'B07/S01238 ^39,363,365,492', 'B0128/S01234568 ^141,187,287,417']
INDEX = {n: i for i, n in enumerate(ordered_families.ALL_PARAMETERS)}


def judged(tables):
    result = ordered_families.judge(np.packbits(np.asarray(tables, np.uint8), axis=1))
    return [ordered_families.FAMILIES[f] for f in result['family']], result['parameters']


def test_known_rules():
    own = (np.arange(512) >> 8).astype(np.uint8)
    names, p = judged([own, 1 - own, np.zeros(512), np.ones(512), life.parse_bank(ordered_families.HANDOVER_MATERIAL)])
    assert names == ['loop', 'loop', 'level', 'level', 'loop']
    assert p[:2, INDEX['blinking']].tolist() == [0, 1]              # frozen, and all flashing
    assert p[2:4, INDEX['density']].tolist() == [0, 1]
    assert np.isnan(p[2:4, INDEX['blinking']]).all()                # level has no such parameter


def test_shifts_drift_along_their_heading():
    names, p = judged(ordered_families.SHIFT_RULES)
    assert set(names) == {'drift'}
    diagonal = np.all(np.array(life.NEIGHBOUR_OFFSETS) != 0, axis=1)
    assert np.array_equal(p[:, INDEX['heading']], diagonal)
    assert np.allclose(p[:, INDEX['speed']], np.where(diagonal, np.sqrt(2), 1))


def test_heading_runs_from_axis_to_diagonal():
    down, right = np.array([[0, 2], [-3, 0], [1, 2], [-2, 1], [1, 3], [1, -1]]).T / 6
    assert np.allclose(ordered_families.heading(down, right), [0, 0, 0.5, 0.5, 1 / 3, 1])


def test_guess_agrees_on_clear_cases():
    tables = np.concatenate([ordered_families.SHIFT_RULES, [life.parse_bank(b) for b in FROZEN]])
    family, parameters = rule_search.guess(rule_search.measure(tables, seed=1).astype(np.float16))
    real = ordered_families.judge(np.packbits(tables, axis=1))
    assert np.array_equal(family, real['family'])
    for name in ('heading', 'speed'):
        assert np.allclose(parameters[:8, INDEX[name]], real['parameters'][:8, INDEX[name]], atol=1e-3)


def test_cells_are_uneven_and_kept_apart():
    drift, level = (ordered_families.FAMILIES.index(f) for f in ('drift', 'level'))
    p = np.full((6, len(INDEX)), np.nan)
    p[:, INDEX['density']], p[:, INDEX['compactness']] = 0.25, [-0.1, 0.05, 0.45, 0.55, 0.05, 0.05]
    p[5, INDEX['density']] = 0.35
    c = ordered_families.cells([drift] * 4 + [level] * 2, p)
    assert c[0] == c[1] and len(set(c)) == 5        # one step for all that looks like noise


def test_choose_shares_evenly_between_cells():
    rng = np.random.default_rng(0)
    n = 1000
    p = np.full((n, len(INDEX)), np.nan)
    p[:, INDEX['density']], p[:, INDEX['compactness']] = 0.25, np.where(np.arange(n) < 950, 0.0, 0.65)
    values = rng.random((n, len(rule_search.METRICS))).astype(np.float16)
    values[:, :4], values[:, rule_search.M['pattern']] = 0.5, 0.9
    pick = rule_database.choose(np.ones(n, int), p, values, 60, rule_database.Choices(), rng)
    assert len(set(pick)) == 60 and (pick >= 950).sum() == 30


def test_prune_and_load(tmp_path):
    core = rule_search.Core(5, width=16)
    for _ in range(2):
        core.step()
    rule_search.save_found(tmp_path / 'found_001_00_0000.npz', core.take())
    database = rule_database.prune(tmp_path, 8, jobs=1, log=lambda *a: None)
    rule_database.save(tmp_path / 'database.npz', database)
    pools, parameters = ordered_families.read_database(tmp_path / 'database.npz')
    assert sum(map(len, pools.values())) == len(database['tables']) == 8
    for name, tables in pools.items():
        assert set(judged(tables)[0]) == {name}
        assert tuple(parameters[name]) == tuple(ordered_families.PARAMETERS[name])
    lines = []
    rule_database.prune(tmp_path, 8, jobs=1, log=lines.append)
    assert any(line.startswith('judging 0 rules') for line in lines)


def test_friendly_orders_the_ways_rules_handle_material():
    # rules that die from a dense start, taking over a static city: one clears everything, one
    # leaves spikes, one gliders (the cityscape's fences), one sustains a churning mass
    rules = ['B4/S ^124,247,385,454', 'B678/S3468 ^109,326,353,432', 'B58/S4568 ^16,234,343,466',
             'B348/S12 ^17,134,346,486']
    tables = np.array([life.parse_bank(r) for r in rules])
    friendly = ordered_families.friendly(tables)
    assert list(friendly) == sorted(friendly) and friendly[0] < 0.02 and friendly[-1] > 0.3
    record, streets = ordered_families.handover_run(tables[2])
    active = (record[..., 32:] | record[..., 31:-1])[streets].mean()
    assert np.isclose(active, friendly[2])


def test_pools_hold_members_and_draws_keep_to_limits():
    pools, parameters = ordered_families.load_pools(), ordered_families.load_parameters()
    assert tuple(pools) == ordered_families.FAMILIES
    for name, tables in pools.items():
        assert all(len(v) == len(tables) for v in parameters[name].values()), name
        assert set(judged(tables[::max(1, len(tables) // 8)])[0]) == {name}
    rng = np.random.default_rng(0)
    plan = [('level', {'density': (0, 0.02)}), 'loop', ('drift', {'heading': (0, 0), 'compactness': (0.3, 1)})] * 2
    names, p = judged(ordered_families.draw_plan(plan, rng))
    assert names == ['level', 'loop', 'drift'] * 2
    assert (p[::3, INDEX['density']] <= 0.02).all() and (p[2::3, INDEX['heading']] == 0).all()
    assert (p[2::3, INDEX['compactness']] >= 0.3 - 1e-6).all()
    for bad in ('static', ('loop', {'speed': (0, 1)}), ('loop', {'density': (2, 3)})):
        with pytest.raises(ValueError):
            ordered_families.draw_plan([bad], rng)


def test_slider_gives_every_step_the_same_length():
    values = np.array([0, 0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 1])        # blinking's steps, and both ends
    assert np.allclose(ordered_families.slider('loop', 'blinking', values), np.arange(8) / 7)
    assert np.allclose(ordered_families.slider('loop', 'blinking', values[1:5]), np.arange(4) / 3)


def test_nearest_weighs_misses_by_importance():
    # heading's slider: 0, 0.5 and 1 stay where they are
    parameters = {'drift': {'heading': np.array([0, 0.5, 1, 0]), 'density': np.array([0, 0, 0, 1.0])}}

    def near(best=1, **wanted):
        return ordered_families.nearest('drift', wanted, best, parameters).tolist()
    assert near(heading=(1, 1), density=(0.9, 0.1)) == [2]          # 0.9 ** 10 is a smaller miss than 1
    assert near(heading=(0.5, 0.1), density=(1, 1)) == [3]
    assert near(heading=(0.5, 1), density=(1, 0)) == near(heading=(0.5, 1)) == [1]
    assert near(3, heading=(1, 1)) == [2, 1, 0, 3]                  # the last two are equally close
    assert near() == near(heading=(1, 0)) == [0, 1, 2, 3]           # nothing matters: every rule


def test_pick_near_draws_from_the_closest():
    pools, parameters = ordered_families.load_pools(), ordered_families.load_parameters()
    wanted = {'compactness': (0.9, 1), 'density': (0.3, 0.5)}
    rows = ordered_families.nearest('loop', wanted)
    assert len(rows) == 16
    error = sum(np.abs(ordered_families.slider('loop', n, parameters['loop'][n]) - t) ** (1 / w)
                for n, (t, w) in wanted.items())
    assert error[rows].max() <= np.delete(error, rows).min()
    rng = np.random.default_rng(0)
    drawn = {ordered_families.pick_near('loop', rng, **wanted).tobytes() for _ in range(300)}
    assert drawn == {t.tobytes() for t in pools['loop'][rows]}
    for family, bad in (('static', {}), ('loop', {'speed': (0, 1)}), ('loop', {'density': (2, 1)}),
                        ('loop', {'density': (0, -1)}), ('loop', {'best': 0})):
        with pytest.raises(ValueError):
            ordered_families.pick_near(family, rng, **bad)


def test_unstable_density_is_the_start_it_survives_from():
    """More is left from that start than from a sparse or a dense one, and seeds agree on it."""
    tables = ordered_families.load_pools()['unstable'][::12]
    density = ordered_families.load_parameters()['unstable']['density'][::12]
    assert np.allclose(ordered_families.ideal_density(tables), density, atol=1e-6)
    assert np.abs(ordered_families.ideal_density(tables, seed=2) - density).mean() < 0.04
    sparse, middle, dense = (Assay(n=96, steps=100, p0=p, seed=3).run(ordered_families.MOORE, tables).final.mean()
                             for p in (0.05, float(np.median(density)), 0.85))
    assert middle > 3 * max(sparse, dense)


def test_everything_has_a_tooltip():
    assert tuple(ordered_families.FAMILY_TOOLTIPS) == ordered_families.FAMILIES
    pools, parameters = ordered_families.load_pools(), ordered_families.load_parameters()
    header = export_rules_cpp.to_cpp(pools, parameters)[export_rules_cpp.NAME + '.h']
    for tip in [*ordered_families.FAMILY_TOOLTIPS.values(), *(t for p in ordered_families.PARAMETERS.values() for t in p.values())]:
        assert tip.isascii() and f'"{tip}"' in header


def test_cpp_export_round_trip():
    rng = np.random.default_rng(1)
    pools = {'drift': rng.integers(0, 2, (40, 512)).astype(np.uint8), 'level': rng.integers(0, 2, (30, 512)).astype(np.uint8)}
    parameters = {'drift': {'heading': np.arange(40) % 3 / 2, 'speed': rng.uniform(0.2, 1.41, 40)},
                  'level': {'density': rng.random(30), 'settling': np.zeros(30), 'compactness': rng.uniform(-0.2, 0.9, 30)}}
    files = export_rules_cpp.to_cpp(pools, parameters)
    header, data = (files[export_rules_cpp.NAME + s] for s in ('.h', '.inl'))
    assert '@' not in ''.join(files.values()) and 'NRuleBanks = 70' in header and re.search(r'"level", ".*",\n +40, 30,', header)

    bits, numbers = (re.search(rf'#ifdef CAHRD_{part}\n(.*?)\n#endif', data, re.S).group(1) for part in ('BITS', 'PARAMETERS'))
    words = np.array([int(w, 16) for w in bits.replace('\n', '').strip(',').split(',')], '<u8').reshape(-1, 8)
    assert np.array_equal(np.unpackbits(words.view(np.uint8), axis=1, bitorder='little'), np.concatenate(list(pools.values())))

    arrays = {n: tuple(float(x.rstrip('f')) for x in s.split(', ')) for n, s in re.findall(r'float (\w+)\[\] = \{ (.*) \};', header)}
    assert list(arrays) == [f'{f.capitalize()}_{n.capitalize()}' for f in parameters for n in parameters[f]]
    assert arrays['Drift_Heading'] == (0, 0.05, 0.95, 1) and arrays['Level_Settling'] == (0, 0)
    for f in parameters:
        for n, v in parameters[f].items():
            assert np.allclose(arrays[f'{f.capitalize()}_{n.capitalize()}'], ordered_families.cell_bounds(f, n, v), atol=1e-6)

    packed = np.array([int(w, 16) for w in numbers.replace('\n', '').strip(',').split(',')], np.uint32)
    ranges = iter([(n, arrays[a][0], arrays[a][-1]) for n, a in re.findall(r'\{ "(\w+)", ".*",\s+CellBounds::(\w+) \}', header)])
    for family, rows in (('drift', packed[:40]), ('level', packed[40:])):
        for i, (name, want) in enumerate(parameters[family].items()):
            shown, low, high = next(ranges)
            assert shown == name
            got = low + ((rows >> (8 * i)) & 0xff) / 254 * (high - low)
            assert np.allclose(got, want, atol=0.51 / 254 * (high - low) + 1e-6), name
            assert name != 'heading' or np.array_equal(got, want)
