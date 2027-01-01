"""Tests of the rule families (ca3d.moore_search.families) and their pools, the choice of rules by them
(database) and the C++ files written from it (cpp_export)."""
import re

import numpy as np
import pytest

from ca3d.analysis.dynamics import Assay
from ca3d.moore_search import cpp_export, database, families, report, search
from ca3d.rulesets import life

# fine banks of the reference cityscape that freeze
FROZEN = ['B038/S0123458 ^259,361,382,500', 'B07/S01238 ^39,363,365,492', 'B0128/S01234568 ^141,187,287,417']
INDEX = {n: i for i, n in enumerate(families.ALL_PARAMETERS)}


def judged(tables):
    result = families.judge(np.packbits(np.asarray(tables, np.uint8), axis=1))
    return [families.FAMILIES[f] for f in result['family']], result['parameters']


def test_known_rules():
    own = (np.arange(512) >> 8).astype(np.uint8)
    names, p = judged([own, 1 - own, np.zeros(512), np.ones(512), life.parse_bank(families.HANDOVER_MATERIAL)])
    assert names == ['loop', 'loop', 'level', 'level', 'loop']
    assert p[:2, INDEX['blinking']].tolist() == [0, 1]              # frozen, and all flashing
    assert p[2:4, INDEX['density']].tolist() == [0, 1]
    assert np.isnan(p[2:4, INDEX['blinking']]).all()                # level has no such parameter


def test_shifts_drift_along_their_heading():
    names, p = judged(families.SHIFT_RULES)
    assert set(names) == {'drift'}
    diagonal = np.all(np.array(life.NEIGHBOUR_OFFSETS) != 0, axis=1)
    assert np.array_equal(p[:, INDEX['heading']], diagonal)
    assert np.allclose(p[:, INDEX['speed']], np.where(diagonal, np.sqrt(2), 1))


def test_heading_runs_from_axis_to_diagonal():
    down, right = np.array([[0, 2], [-3, 0], [1, 2], [-2, 1], [1, 3], [1, -1]]).T / 6
    assert np.allclose(families.heading(down, right), [0, 0, 0.5, 0.5, 1 / 3, 1])


def test_guess_agrees_on_clear_cases():
    tables = np.concatenate([families.SHIFT_RULES, [life.parse_bank(b) for b in FROZEN]])
    family, parameters = search.guess(search.measure(tables, seed=1).astype(np.float16))
    real = families.judge(np.packbits(tables, axis=1))
    assert np.array_equal(family, real['family'])
    for name in ('heading', 'speed'):
        assert np.allclose(parameters[:8, INDEX[name]], real['parameters'][:8, INDEX[name]], atol=1e-3)


def test_cells_are_uneven_and_kept_apart():
    drift, level = (families.FAMILIES.index(f) for f in ('drift', 'level'))
    p = np.full((6, len(INDEX)), np.nan)
    p[:, INDEX['density']], p[:, INDEX['compactness']] = 0.25, [-0.1, 0.05, 0.45, 0.55, 0.05, 0.05]
    p[5, INDEX['density']] = 0.35
    c = families.cells([drift] * 4 + [level] * 2, p)
    assert c[0] == c[1] and len(set(c)) == 5        # one step for all that looks like noise


def test_choose_shares_evenly_between_cells():
    rng = np.random.default_rng(0)
    n = 1000
    p = np.full((n, len(INDEX)), np.nan)
    p[:, INDEX['density']], p[:, INDEX['compactness']] = 0.25, np.where(np.arange(n) < 950, 0.0, 0.65)
    values = rng.random((n, len(search.METRICS))).astype(np.float16)
    values[:, :4], values[:, search.M['pattern']] = 0.5, 0.9
    pick = database.choose(np.ones(n, int), p, values, 60, database.Choices(), rng)
    assert len(set(pick)) == 60 and (pick >= 950).sum() == 30


def test_prune_and_load(tmp_path):
    core = search.Core(5, width=16)
    for _ in range(2):
        core.step()
    search.save_found(tmp_path / 'found_001_00_0000.npz', core.take())
    chosen = database.prune(tmp_path, 8, jobs=1, log=lambda *a: None)
    database.save(tmp_path / 'database.npz', chosen)
    pools, parameters = families.read_database(tmp_path / 'database.npz')
    assert sum(map(len, pools.values())) == len(chosen['tables']) == 8
    for name, tables in pools.items():
        assert set(judged(tables)[0]) == {name}
        assert tuple(parameters[name]) == tuple(families.PARAMETERS[name])
    lines = []
    database.prune(tmp_path, 8, jobs=1, log=lines.append)
    assert any(line.startswith('judging 0 rules') for line in lines)


def test_friendly_orders_the_ways_rules_handle_material():
    # rules that die from a dense start, taking over a static city: one clears everything, one
    # leaves spikes, one gliders (the cityscape's fences), one sustains a churning mass
    rules = ['B4/S ^124,247,385,454', 'B678/S3468 ^109,326,353,432', 'B58/S4568 ^16,234,343,466',
             'B348/S12 ^17,134,346,486']
    tables = np.array([life.parse_bank(r) for r in rules])
    friendly = families.friendly(tables)
    assert list(friendly) == sorted(friendly) and friendly[0] < 0.02 and friendly[-1] > 0.3
    record, streets = families.handover_run(tables[2])
    active = (record[..., 32:] | record[..., 31:-1])[streets].mean()
    assert np.isclose(active, friendly[2])


def test_level_rules_that_let_bars_fly_across_are_friendlier():
    # a rule that copies one neighbour carries everything it is fed right across the streets
    carries, clears = families.SHIFT_RULES[4], np.zeros(512, np.uint8)
    assert families.swept(np.array([clears]))[0] == 0 and families.swept(carries[None])[0] > 0.9
    # level's 'friendly' is the mean of the two measures, unstable's only the first
    pools, parameters = families.load_pools(), families.load_parameters()
    tables = pools['level'][::200]
    assert np.allclose((families.friendly(tables) + families.swept(tables)) / 2,
                       parameters['level']['friendly'][::200], atol=1e-5)
    assert np.allclose(families.friendly(pools['unstable'][::30]), parameters['unstable']['friendly'][::30], atol=1e-5)


def test_pools_hold_members_and_draws_keep_to_limits():
    pools, parameters = families.load_pools(), families.load_parameters()
    assert tuple(pools) == families.FAMILIES
    for name, tables in pools.items():
        assert all(len(v) == len(tables) for v in parameters[name].values()), name
        assert set(judged(tables[::max(1, len(tables) // 8)])[0]) == {name}
    rng = np.random.default_rng(0)
    plan = [('level', {'density': (0, 0.02)}), 'loop', ('drift', {'heading': (0, 0), 'compactness': (0.3, 1)})] * 2
    names, p = judged(families.draw_plan(plan, rng))
    assert names == ['level', 'loop', 'drift'] * 2
    assert (p[::3, INDEX['density']] <= 0.02).all() and (p[2::3, INDEX['heading']] == 0).all()
    assert (p[2::3, INDEX['compactness']] >= 0.3 - 1e-6).all()
    for bad in ('static', ('loop', {'speed': (0, 1)}), ('loop', {'density': (2, 3)})):
        with pytest.raises(ValueError):
            families.draw_plan([bad], rng)


def test_slider_gives_every_step_the_same_length():
    values = np.array([0, 0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 1])        # blinking's steps, and both ends
    assert np.allclose(families.slider('loop', 'blinking', values), np.arange(8) / 7)
    assert np.allclose(families.slider('loop', 'blinking', values[1:5]), np.arange(4) / 3)


def test_nearest_weighs_misses_by_importance():
    # heading's slider: 0, 0.5 and 1 stay where they are
    parameters = {'drift': {'heading': np.array([0, 0.5, 1, 0]), 'density': np.array([0, 0, 0, 1.0])}}

    def near(best=1, **wanted):
        return families.nearest('drift', wanted, best, parameters).tolist()
    assert near(heading=(1, 1), density=(0.9, 0.1)) == [2]          # 0.9 ** 10 is a smaller miss than 1
    assert near(heading=(0.5, 0.1), density=(1, 1)) == [3]
    assert near(heading=(0.5, 1), density=(1, 0)) == near(heading=(0.5, 1)) == [1]
    assert near(3, heading=(1, 1)) == [2, 1, 0, 3]                  # the last two are equally close
    assert near() == near(heading=(1, 0)) == [0, 1, 2, 3]           # nothing matters: every rule


def test_pick_near_draws_from_the_closest():
    pools, parameters = families.load_pools(), families.load_parameters()
    wanted = {'compactness': (0.9, 1), 'density': (0.3, 0.5)}
    rows = families.nearest('loop', wanted)
    assert len(rows) == 16
    error = sum(np.abs(families.slider('loop', n, parameters['loop'][n]) - t) ** (1 / w)
                for n, (t, w) in wanted.items())
    assert error[rows].max() <= np.delete(error, rows).min()
    rng = np.random.default_rng(0)
    drawn = {families.pick_near('loop', rng, **wanted).tobytes() for _ in range(300)}
    assert drawn == {t.tobytes() for t in pools['loop'][rows]}
    for family, bad in (('static', {}), ('loop', {'speed': (0, 1)}), ('loop', {'density': (2, 1)}),
                        ('loop', {'density': (0, -1)}), ('loop', {'best': 0})):
        with pytest.raises(ValueError):
            families.pick_near(family, rng, **bad)


def test_stability_and_vigor_are_the_ends_of_what_a_rule_survives():
    """The pools' values are measured again exactly, another seed agrees, and starts that only stable
    or only vigorous rules should survive tell them from the others."""
    tables, stored = families.load_pools()['unstable'], families.load_parameters()['unstable']
    some = slice(None, None, max(1, len(tables) // 24))
    for seed, close in ((1, 1e-6), (11, 0.06)):
        for name, values in zip(('stability', 'vigor'), families.survival(tables[some], seed)):
            assert np.abs(values - stored[name][some]).mean() < close, name
    for name, p0 in (('stability', 0.75), ('vigor', 0.1)):
        order = np.argsort(stored[name])
        low, high = ((Assay(n=96, steps=100, p0=p0, seed=3).run(families.MOORE, tables[rows]).final
                      .mean(axis=(1, 2)) > families.SURVIVES).mean() for rows in (order[:24], order[-24:]))
        assert low < 0.35 and high > 0.65, name


def test_report_floods_the_near_half():
    keeps = (np.arange(512) >> 8).astype(np.uint8)          # every cell stays as it is
    record, half, at = report.grow(keeps, 0.3, flood=True), report.EDGE // 2, report.FLOOD_STEP
    before, after = record[..., at - 1], record[..., at]
    assert np.array_equal(before[:half], after[:half]) and (after[half:] >= before[half:]).all()
    assert before.mean() == pytest.approx(0.3, abs=0.03) and after[half:].mean() == pytest.approx(0.85, abs=0.03)


def test_everything_has_a_tooltip():
    assert tuple(families.FAMILY_TOOLTIPS) == families.FAMILIES
    pools, parameters = families.load_pools(), families.load_parameters()
    header = cpp_export.to_cpp(pools, parameters)[cpp_export.NAME + '.h']
    for tip in [*families.FAMILY_TOOLTIPS.values(), *(t for p in families.PARAMETERS.values() for t in p.values())]:
        assert tip.isascii() and f'"{tip}"' in header


def test_cpp_export_round_trip():
    rng = np.random.default_rng(1)
    pools = {'drift': rng.integers(0, 2, (40, 512)).astype(np.uint8), 'level': rng.integers(0, 2, (30, 512)).astype(np.uint8)}
    parameters = {'drift': {'heading': np.arange(40) % 3 / 2, 'speed': rng.uniform(0.2, 1.41, 40)},
                  'level': {'density': rng.random(30), 'settling': np.zeros(30), 'compactness': rng.uniform(-0.2, 0.9, 30)}}
    files = cpp_export.to_cpp(pools, parameters)
    header, data = (files[cpp_export.NAME + s] for s in ('.h', '.inl'))
    assert '@' not in ''.join(files.values()) and 'NRuleBanks = 70' in header and re.search(r'"level", ".*",\n +40, 30,', header)

    bits, numbers = (re.search(rf'#ifdef CAHRD_{part}\n(.*?)\n#endif', data, re.S).group(1) for part in ('BITS', 'PARAMETERS'))
    words = np.array([int(w, 16) for w in bits.replace('\n', '').strip(',').split(',')], '<u8').reshape(-1, 8)
    assert np.array_equal(np.unpackbits(words.view(np.uint8), axis=1, bitorder='little'), np.concatenate(list(pools.values())))

    arrays = {n: tuple(float(x.rstrip('f')) for x in s.split(', ')) for n, s in re.findall(r'float (\w+)\[\] = \{ (.*) \};', header)}
    assert list(arrays) == [f'{f.capitalize()}_{n.capitalize()}' for f in parameters for n in parameters[f]]
    assert arrays['Drift_Heading'] == (0, 0.05, 0.95, 1) and arrays['Level_Settling'] == (0, 0)
    for f in parameters:
        for n, v in parameters[f].items():
            assert np.allclose(arrays[f'{f.capitalize()}_{n.capitalize()}'], families.cell_bounds(f, n, v), atol=1e-6)

    packed = np.array([int(w, 16) for w in numbers.replace('\n', '').strip(',').split(',')], np.uint64)
    ranges = iter([(n, arrays[a][0], arrays[a][-1]) for n, a in re.findall(r'\{ "(\w+)", ".*",\s+CellBounds::(\w+) \}', header)])
    for family, rows in (('drift', packed[:40]), ('level', packed[40:])):
        for i, (name, want) in enumerate(parameters[family].items()):
            shown, low, high = next(ranges)
            assert shown == name
            got = low + ((rows >> np.uint64(16 * i)) & np.uint64(0xffff)) / cpp_export.STEPS * (high - low)
            assert np.allclose(got, want, atol=0.51 / cpp_export.STEPS * (high - low) + 1e-6), name
            assert name != 'heading' or np.array_equal(got, want)
