"""Tests of the wide rule search (ca3d.studies.rule_search), the choice of what to keep
(rule_database) and the C++ files written from it (scripts/export_rules_cpp.py)."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from ca3d.rulesets import life
from ca3d.studies import moore_families as families
from ca3d.studies import rule_database, rule_search

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import export_rules_cpp                                     # noqa: E402


def pool_sample(per_family, start=0):
    pools = families.load_pools()
    return np.concatenate([pools[f][start:start + per_family] for f in rule_search.FAMILIES])


def test_measure_agrees_with_the_families():
    tables = pool_sample(3)
    member, values = rule_search.measure(tables, seed=1)
    for f, family in enumerate(rule_search.FAMILIES):
        assert np.array_equal(member[:, f], families.select(family, tables)), family
    assert values.shape == (len(tables), len(rule_search.METRICS))


def test_motion_points_the_way_patterns_move():
    # "copy the neighbour at (dy, dx)" carries every pattern the opposite way
    _, values = rule_search.measure(families.SHIFT_RULES, seed=1)
    moves = values[:, [rule_search.M['moves down'], rule_search.M['moves right']]]
    assert np.array_equal(np.sign(moves), -np.sign(np.array(life.NEIGHBOUR_OFFSETS)))


def test_pattern_score_tells_noise_from_patterns():
    rng = np.random.default_rng(0)
    frames = rule_search.FRAMES
    for p in (0.1, 0.5, 0.9):
        assert np.abs(rule_search.pattern_score(rng.random((50, 96, 96, frames)) < p)).max() < 0.1
    still = np.repeat(rng.random((1, 96, 96, 1)) < 0.5, frames, axis=-1)
    # noise that only moves: no frame resembles the last one in place, but it makes slanted rods
    moving = np.stack([np.roll(still[..., 0], (t, t), axis=(1, 2)) for t in range(frames)], axis=-1)
    checker = (np.indices((96, 96, frames)).sum(axis=0) % 2 == 0)[None]
    for pattern in (still, moving, checker):
        assert rule_search.pattern_score(pattern)[0] > 1
    assert rule_search.pattern_score(np.zeros((1, 96, 96, frames)))[0] == 0


def test_moving_rules_are_not_noise():
    _, values = rule_search.measure(families.SHIFT_RULES, seed=1)
    assert not rule_search.is_noise(values, rule_database.Choices().noise_below).any()


def test_found_rules_with_other_metrics_are_refused(tmp_path):
    core = rule_search.Core(0, width=2)
    core.step()
    rule_search._write(tmp_path / 'found_001_00_0000.npz', {**core.take(), 'metrics': np.array(['older'])})
    with pytest.raises(ValueError, match='other metrics'):
        rule_search.load_found(tmp_path)


def test_symmetrized_rules_have_the_symmetry():
    rng = np.random.default_rng(0)
    table = rng.integers(0, 2, 512).astype(np.uint8)
    full = rule_search.symmetrized(table, rule_search.SYMMETRIES['full'], 1.0, rng)
    for quarter in range(4):
        for mirror in (False, True):
            assert np.array_equal(life.transform_moore_rules(full, quarter, mirror), full)
    half = rule_search.symmetrized(table, rule_search.SYMMETRIES['half turn'], 1.0, rng)
    assert np.array_equal(life.transform_moore_rules(half, 2), half)
    assert not np.array_equal(life.transform_moore_rules(half, 1), half)
    # a totalistic rule is as symmetric as can be already
    totalistic = life.expand_to_moore(life.LIFE)
    assert np.array_equal(rule_search.symmetrized(totalistic, rule_search.SYMMETRIES['full'], 1.0, rng), totalistic)


def test_neighbour_operators():
    rng = np.random.default_rng(1)
    table = rng.integers(0, 2, 512).astype(np.uint8)
    entries = np.arange(512)
    flipped = rule_search._flip_neighbour(table, rng, None)
    assert any(np.array_equal(flipped, table[entries ^ (1 << b)]) for b in range(8))
    deaf = rule_search._ignore_neighbour(table, rng, None)
    assert any(np.array_equal(deaf, deaf[entries ^ (1 << b)]) for b in range(8))


def test_every_generator_and_operator_makes_a_rule():
    rng = np.random.default_rng(2)
    for make in rule_search.GENERATORS.values():
        table = make(rng)
        assert table.shape == (512,) and set(np.unique(table)) <= {0, 1}
    before = table.copy()
    for _, change in rule_search.OPERATORS.values():
        out = change(table, rng, 1 - table)
        assert out.shape == (512,) and set(np.unique(out)) <= {0, 1}
        assert np.array_equal(table, before)        # operators never edit the rule they are given


def test_cores_differ_and_repeat():
    def run(index):
        core = rule_search.Core([0, 1, index], index, width=4)
        for _ in range(2):
            core.step()
        return core.take()
    first, again, other = run(0), run(0), run(1)
    assert all(np.array_equal(first[k], again[k], equal_nan=k == 'values') for k in rule_search.SAVED)
    assert not set(map(bytes, first['tables'])) & set(map(bytes, other['tables']))


def test_accept_prefers_places_less_visited():
    core = rule_search.Core(0, width=1)
    core.cell[0] = 5
    core.visits = {(2, 5): 9, (2, 6): 99}
    assert all(core.accept(0, 2, 7) for _ in range(100))
    assert 0.05 < np.mean([core.accept(0, 2, 6) for _ in range(2000)]) < 0.15      # 10 visits to 100


def test_batched_traits_match_the_families():
    tables = pool_sample(1, start=3)
    traits, _ = rule_database.trait_table(tables)
    assert np.array_equal(traits, [families.trait_values(t) for t in tables], equal_nan=True)


def test_deal():
    assert rule_database.deal([5, 100, 3, 1000], [1, 1, 2, 2], 60).tolist() == [5, 17, 3, 35]
    assert rule_database.deal([1, 2], [1, 1], 10).tolist() == [1, 2]
    rng = np.random.default_rng(3)
    for _ in range(20):
        available, weights = rng.integers(1, 50, 30), rng.uniform(0.1, 2, 30)
        total = int(rng.integers(1, available.sum()))
        taken = rule_database.deal(available, weights, total)
        assert taken.sum() == total and (taken >= 0).all() and (taken <= available).all()


def test_spread_picks_far_apart_and_keeps_duplicates_for_last():
    points = np.array([[0, 0], [0, 0], [10, 0], [0, 10], [5, 5]], np.float32)
    assert set(rule_database.spread(points, 4)) in ({0, 2, 3, 4}, {1, 2, 3, 4})
    assert sorted(rule_database.spread(points, 5)) == [0, 1, 2, 3, 4]


def test_thin():
    rng = np.random.default_rng(6)
    keys = rng.permutation(np.repeat([7, 3, 5], [100, 4, 20]))
    kept = rule_database.thin(keys, 10, rng)
    assert (np.diff(kept) > 0).all()
    assert [int((keys[kept] == k).sum()) for k in (7, 3, 5)] == [10, 4, 10]


def test_choose_covers_cells_evenly_and_limits_noise_and_blanks():
    rng = np.random.default_rng(4)
    n = 3000
    traits = np.column_stack([np.full(n, 0.35), np.full(n, 0.1), np.where(np.arange(n) < 2900, 0.15, 0.75)])
    values = rng.random((n, len(rule_database.ALL_METRICS))).astype(np.float32)
    values[:, :4], values[:, rule_search.M['pattern']] = 0.5, 0.9
    choices = rule_database.Choices()
    few = np.zeros(n, bool)
    # two cells of one family, 2900 rules and 100: the same number from each
    chosen = rule_database.choose(np.zeros(n, int), traits, values, few, 100, choices, rng)
    assert len(set(chosen)) == 100 and (chosen >= 2900).sum() == 50
    # the crowded cell empties the lattice: a quarter of the other's share
    values[:2900, :4] = 0
    chosen = rule_database.choose(np.zeros(n, int), traits, values, few, 100, choices, rng)
    assert (chosen < 2900).sum() == 20
    # unknown noise stays within its share
    values[:, :4] = 0.5
    values[:2900, rule_search.M['pattern']] = 0.01
    chosen = rule_database.choose(np.full(n, rule_search.UNKNOWN), traits, values, few, 100, choices, rng)
    assert (chosen >= 2900).sum() == 95 and (chosen < 2900).sum() == 5


def test_counts_add_up():
    core = rule_search.Core(3, width=16)
    for _ in range(3):
        core.step()
    tried, moved, known, noise, blank = core.by_source.sum(axis=0)
    rows = core.take()
    assert tried == 48 and moved == rows['moved'].sum() and tried - noise - blank == len(rows['tables'])
    member = np.unpackbits(rows['member'], axis=1, count=len(rule_search.FAMILIES))
    assert known == member.any(axis=1).sum()
    assert core.by_group.tolist() == member.sum(axis=0).tolist() + [len(member) - known]
    report = {'tried': tried, 'first': 1.0, 'last': 5.0, 'chains': core.chains, 'source': core.by_source,
              'group': core.by_group, 'seconds': core.seconds}
    text = '\n'.join(rule_search.summary({0: report, 1: report}, began=0.0))
    assert 'median 12.00' in text and 'after 1.0 to 1.0 s' in text


def test_nearly_solid_rules():
    values = np.zeros((6, len(rule_database.ALL_METRICS)), np.float32)
    #                 full,          but not if sparse, sometimes empty,  half full,      nothing,      large holes
    values[:, :3] = [[.95, .95, .95], [.95, .95, .01], [.95, .01, .01], [.95, .5, .95], [.01, .01, 0], [.95, .95, .95]]
    values[5, rule_search.M['size']] = 0.5
    solid = rule_database.is_solid(values, rule_database.Choices())
    assert solid.tolist() == [True, True, False, False, False, False]


def test_search_prune_and_load(tmp_path):
    # the whole path in this process: search a little, judge, choose, save, load
    rule_search.run_core(tmp_path, 0, rule_search.next_run(tmp_path), 0, until=0, save_every=0,
                         settings=rule_search.Settings())            # no time: nothing saved
    assert rule_search.shards(tmp_path) == []
    core = rule_search.Core(5, width=16)
    for _ in range(2):
        core.step()
    rule_search.save_found(tmp_path / 'found_001_00_0000.npz', core.take())
    assert rule_search.next_run(tmp_path) == 2
    found = rule_search.load_found(tmp_path)
    assert len(np.unique(found['tables'], axis=0)) == len(found['tables'])

    pools = {'static': families.load_pools()['static'][:3]}
    database = rule_database.prune(tmp_path, 8, jobs=1, log=lambda *a: None, pools=pools)
    rule_database.save(tmp_path / 'database.npz', database)
    pools, traits = rule_database.load(tmp_path / 'database.npz')
    assert sum(map(len, pools.values())) == len(database['tables']) <= 8
    for name, tables in pools.items():
        assert np.array_equal(traits[name]['density'], np.sort(traits[name]['density']))
        if name != 'unknown':
            for seed in rule_database.JUDGE_STARTS:
                member, _ = rule_search.measure(tables, seed)
                assert member[:, rule_search.FAMILIES.index(name)].all()
    # judging again runs nothing new
    lines = []
    rule_database.prune(tmp_path, 8, jobs=1, log=lines.append, pools=pools)
    assert any(line.startswith('judging 0 rules') for line in lines)


def test_stopping_early_keeps_what_was_done(tmp_path):
    class Stop:                         # an event that is set once the core has made one step
        asked = 0

        def is_set(self):
            self.asked += 1
            return self.asked > 1
    rule_search.run_core(tmp_path, 0, 1, 0, until=float('inf'), save_every=1e9,
                         settings=rule_search.Settings(), stop=Stop())
    assert len(rule_search.load_found(tmp_path)['tables']) > 0

    def interrupt(line):                # Ctrl+C right after the first batch was saved
        if ' min left' in line:
            raise KeyboardInterrupt
    packed = np.packbits(pool_sample(1)[:3], axis=1)
    with pytest.raises(KeyboardInterrupt):
        rule_database.judged(packed, tmp_path, jobs=1, log=interrupt, batch=1, save_every=1)
    lines = []
    result = rule_database.judged(packed, tmp_path, jobs=1, log=lines.append, batch=1)
    assert lines[0] == 'judging 2 rules (1 already done)'
    assert np.array_equal(result['tables'], packed)


def test_cpp_export_round_trip():
    pools = families.load_pools()
    traits = families.load_traits(pools)
    pools = {k: pools[k][:40] for k in ('dead', 'glide')}
    traits = {k: {t: v[:40] for t, v in traits[k].items()} for k in pools}
    files = export_rules_cpp.to_cpp(pools, traits)
    header, data = (files[export_rules_cpp.NAME + s] for s in ('.h', '.inl'))
    assert '@' not in header and 'NRuleBanks = 80' in header and '{ "glide", 40, 40 }' in header

    bits, numbers = (re.search(rf'#ifdef CAHRD_{part}\n(.*?)\n#endif', data, re.S).group(1) for part in ('BITS', 'TRAITS'))
    words = np.array([int(w, 16) for w in bits.replace('\n', '').strip(',').split(',')], '<u8').reshape(-1, 8)
    tables = np.unpackbits(words.view(np.uint8), axis=1, bitorder='little')
    assert np.array_equal(tables, np.concatenate(list(pools.values())))

    packed = np.array([int(w, 16) for w in numbers.replace('\n', '').strip(',').split(',')], np.uint32)
    for i, trait in enumerate(families.TRAITS):
        want = np.concatenate([traits[k][trait] for k in pools])
        got = (packed >> (8 * i)) & 0xff
        assert np.array_equal(got == export_rules_cpp.TRAIT_NONE, np.isnan(want))
        assert np.nanmax(np.abs(np.where(got == 255, np.nan, got / 254) - want)) == pytest.approx(0, abs=0.5 / 254 + 1e-6)
