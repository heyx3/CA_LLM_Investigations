"""Tests of the wide rule search (ca3d.studies.rule_search) and the general parts of choosing
what to keep (rule_database).  Sorting and choosing by family is in test_ordered_families.py."""
import numpy as np
import pytest

from ca3d.rulesets import life
from ca3d.studies import cityscape, ordered_families, rule_database, rule_search


def pool_sample(per_family, start=0):
    return np.concatenate([pool[start:start + per_family] for pool in ordered_families.load_pools().values()])


def test_motion_points_the_way_patterns_move():
    # "copy the neighbour at (dy, dx)" carries every pattern the opposite way
    values = rule_search.measure(ordered_families.SHIFT_RULES, seed=1)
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
    values = rule_search.measure(ordered_families.SHIFT_RULES, seed=1)
    assert not rule_search.is_noise(values, rule_database.Choices().noise_below).any()


def test_found_rules_with_other_metrics_are_refused(tmp_path):
    core = rule_search.Core(0, width=2)
    core.step()
    rule_search._write(tmp_path / 'found_001_00_0000.npz', {**core.take(), 'metrics': np.array(['older'])})
    with pytest.raises(ValueError, match='other metrics'):
        rule_search.load_found(tmp_path)


def test_agreeing_along_a_line_ignores_it():
    rng = np.random.default_rng(0)
    table = rng.integers(0, 2, 512).astype(np.uint8)
    assert np.array_equal(rule_search._agree_along_line(table, rng, None, 0, 1), table)
    for _ in range(8):
        out = rule_search._agree_along_line(table, rng, None, 1, 1)
        grid = out.reshape((2,) * 9)                                # axis 8 - b is bit b
        same = [bool((grid == np.flip(grid, 8 - a)).all() and (grid == np.flip(grid, 8 - b)).all())
                for a, b in rule_search.LINES]
        assert sum(same) == 1
        old = np.moveaxis(table.reshape((2,) * 9), [8 - b for b in rule_search.LINES[same.index(True)]], (0, 1))
        new = np.moveaxis(grid, [8 - b for b in rule_search.LINES[same.index(True)]], (0, 1))[0, 0]
        votes = old.sum(axis=(0, 1))
        assert np.array_equal(new[votes != 2], (votes > 2)[votes != 2])


def test_originals_get_extra_chains():
    """Each original starts one chain, unless it is noise, and the ordinary chains stay as they were."""
    rng = np.random.default_rng(0)
    good, noise = pool_sample(1)[:3], rng.integers(0, 2, (2, 512)).astype(np.uint8)
    originals = np.concatenate([noise, good])
    settings = rule_search.Settings(original_chains=2, max_moves=0)     # every chain restarts at once
    core = rule_search.Core(0, width=4, settings=settings, originals=originals)
    assert core.width == 6
    for _ in range(3):
        core.step()
    rows, number = core.take(), rule_search.SOURCES.index('original')
    assert core.by_source[number, 0] == 5 and core.by_source[:6, 0].sum() == 13
    mine = rows['source'] == number
    assert (np.isin(rows['chain'][~mine], rows['chain'][mine])).sum() == 0
    saved = np.unpackbits(rows['tables'][mine], axis=1, count=512)
    assert all((saved == t).all(axis=1).any() for t in good) and rows['moved'][mine].sum() >= 3


def test_originals_begin_with_the_cityscape():
    originals = rule_search.load_originals()
    assert len(np.unique(originals, axis=0)) == len(originals)
    reference = {t.tobytes() for bank in cityscape.reference_banks() for t in bank}
    assert reference == {t.tobytes() for t in originals[:len(reference)]}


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
    core.visits = {5: 9, 6: 99}
    assert all(core.accept(0, 7) for _ in range(100))
    assert 0.05 < np.mean([core.accept(0, 6) for _ in range(2000)]) < 0.15      # 10 visits to 100


def test_flashing_is_told_from_blinking():
    flash = np.full(512, 0, np.uint8)
    flash[0] = 1                                            # only an empty block gives a live cell
    swap = (1 - (np.arange(512) >> 8)).astype(np.uint8)     # every cell flips every step: half stay alive
    values = rule_search.measure(np.stack([flash, swap, life.expand_to_moore(life.LIFE)]), seed=1)
    assert rule_search.is_flashing(values).tolist() == [True, False, False]


def test_archive_starts_from_rare_cells_of_every_family():
    rng = np.random.default_rng(0)
    tables = rng.integers(0, 2, (3, 512)).astype(np.uint8)
    archive = rule_search.Archive({'cell': np.array([10, 11, 20]), 'count': np.array([10 ** 6, 1, 10 ** 6]),
                                   'rule cell': np.array([10, 11, 20]), 'rule family': np.array([0, 0, 2]),
                                   'tables': np.packbits(tables, axis=1)})
    begun = archive.pick(300, 1, rng)
    families = [f for _, f in begun]
    assert set(families) == {0, 2} and 100 < families.count(0) < 200
    assert all(np.array_equal(t, tables[1 if f == 0 else 2]) for t, f in begun)     # cell 10 is crowded
    assert archive.starts[11] == families.count(0)
    assert 160 < [f for _, f in archive.pick(300, 0, rng)].count(0) < 240          # it has two of the three cells
    for _ in range(3 * rule_search.KEPT):
        archive.add(11, 0, tables[0], rng)
    assert archive.count(11) == 1 + 3 * rule_search.KEPT and len(archive.rules[0][11]) == rule_search.KEPT


def test_archive_learns_operators():
    archive = rule_search.Archive(rule_search.explored('no such folder'))
    assert archive.odds(1, 0.25).sum() == pytest.approx(1)
    archive.success[1, 3] += 50
    odds = archive.odds(1, 0.25)
    assert odds.sum() == pytest.approx(1) and odds.argmax() == 3 and (odds >= 0.25 * rule_search._ODDS).all()
    assert np.array_equal(archive.odds(1, 1), rule_search._ODDS)


def test_steered_tries_come_on_top_of_the_chains(tmp_path):
    settings = rule_search.Settings(steered=12)
    core = rule_search.Core(4, width=8, settings=settings, known=rule_search.explored(tmp_path))
    before = sum(core.archive.counts.values())
    assert [core.step() for _ in range(3)] == [20] * 3
    assert core.by_source[:, 0].sum() == 60 and core.by_source[-1, 0] == 36 and core.rare[:, 0].tolist() == [24, 36]
    rows = core.take()
    steered = rows['chain'] < 0
    assert steered.any() and not rows['moved'][steered].any() and (rows['chain'] >= 0).any()
    # only rules worth steering toward are remembered, and the next run knows of them
    goal = rule_search.is_goal(rows['values'].astype(np.float32))
    assert sum(core.archive.counts.values()) - before == pytest.approx(goal.sum(), abs=1)   # (saved at half precision)
    rule_search.save_found(tmp_path / 'found_001_00_0000.npz', rows)
    assert rule_search.explored(tmp_path)['count'].sum() == before + goal.sum()
    # and without any, the search is chains alone
    assert rule_search.Core(4, width=8, known=None).step() == 8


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


def test_counts_add_up():
    core = rule_search.Core(3, width=16)
    for _ in range(3):
        core.step()
    tried, moved, sorted_, noise, _ = core.by_source.sum(axis=0)
    rows = core.take()
    assert tried == 48 and moved == rows['moved'].sum() and tried - noise == len(rows['tables'])
    family, _ = rule_search.guess(rows['values'])
    assert core.by_group.tolist() == np.bincount(family, minlength=5).tolist() and sorted_ == core.by_group[:4].sum()
    report = {'tried': tried, 'first': 1.0, 'last': 5.0, 'chains': core.chains, 'source': core.by_source,
              'group': core.by_group, 'rare': core.rare, 'seconds': core.seconds}
    text = '\n'.join(rule_search.summary({0: report, 1: report}, began=0.0))
    assert 'median 12.00' in text and 'after 1.0 to 1.0 s' in text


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


def test_run_numbers_and_duplicates(tmp_path):
    rule_search.run_core(tmp_path, 0, rule_search.next_run(tmp_path), 0, until=0, save_every=0,
                         settings=rule_search.Settings())            # no time: nothing saved
    assert rule_search.shards(tmp_path) == []
    core = rule_search.Core(5, width=16)
    core.step()
    rows = core.take()
    for shard in range(2):
        rule_search.save_found(tmp_path / f'found_001_00_{shard:04}.npz', rows)
    assert rule_search.next_run(tmp_path) == 2
    found = rule_search.load_found(tmp_path)
    assert len(np.unique(found['tables'], axis=0)) == len(found['tables']) == len(np.unique(rows['tables'], axis=0))
