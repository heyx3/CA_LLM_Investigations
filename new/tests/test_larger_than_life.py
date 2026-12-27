"""Larger than Life (rulesets/larger_than_life.py): windows, FFT counts, rules, schedules."""
import numpy as np
import pytest

from ca3d.rulesets import larger_than_life as ltl
from ca3d.rulesets.boundaries import Constant
from ca3d.rulesets.lattice import box_sum


def _soup(shape, seed=0, p=0.4):
    return np.random.default_rng(seed).random(shape) < p


def test_box_counts_match_box_sum():
    alive = _soup((3, 20, 24))
    for r in (1, 3, 5):
        want = box_sum(alive, (0, r, r))
        assert np.array_equal(ltl.counts(alive, ltl.Window('moore', r)), want)
        assert np.array_equal(ltl.counts(alive, ltl.Window('moore', r, middle=False)), want - alive)
    rect = ltl.Window('moore', (2, 4))
    assert np.array_equal(ltl.counts(alive, rect), box_sum(alive, (0, 2, 4)))


def test_single_precision_counts_are_exact_and_large_ones_use_double():
    window = ltl.Window('gaussian', 8, offset=(3, -5))                  # weights up to 81
    alive = _soup((256, 256), seed=2, p=0.6)
    want = np.zeros(alive.shape, np.int64)
    for (dy, dx), w in window.weights().items():
        want += w * np.roll(alive, (-dy, -dx), axis=(0, 1))
    assert ltl._window_fft(window, alive.shape)[0] == np.float32
    assert np.array_equal(ltl.counts(alive, window), want)
    assert ltl._window_fft(window, (1024, 1024))[0] == np.float64


def test_counts_under_a_dead_boundary_match_unwrapped_box_sum():
    alive = _soup((17, 19), seed=1)
    for boundary in ('dead', Constant(0)):
        got = ltl.counts(alive, ltl.Window('moore', 3), boundary)
        assert np.array_equal(got, box_sum(alive, 3, wrap=False))


def test_window_reads_the_cells_at_its_offsets():
    alive = np.zeros((9, 9), bool)
    alive[5, 5] = True
    right = ltl.Window('custom', middle=False, cells=((0, 1, 1),))      # the cell to the right
    got = ltl.counts(alive, right)
    assert got[5, 4] == 1 and got.sum() == 1
    moved = ltl.Window('moore', 1, offset=(0, 3))                       # a box three cells right
    got = ltl.counts(alive, moved)
    assert got[5, 1:4].tolist() == [1, 1, 1] and got[4:7, 2].tolist() == [1, 1, 1] and got.sum() == 9


def test_window_sizes():
    r = 4
    assert ltl.Window('moore', r).size == (2 * r + 1) ** 2
    assert ltl.Window('von_neumann', r).size == 2 * r * r + 2 * r + 1
    assert ltl.Window('cross', r).size == 4 * r + 1
    assert ltl.Window('saltire', r).size == 4 * r + 1
    assert ltl.Window('star', r).size == 8 * r + 1
    assert ltl.Window('frame', r, inner=2).size == 81 - 25 + 1                # the middle counted
    assert ltl.Window('checker', r, middle=False).size == 40
    assert ltl.Window('gaussian', 1, middle=False).size == 4 * 2 + 4 * 1     # sides 2, corners 1
    assert ltl.Window('gaussian', 1).size == 4 * 2 + 4 * 1 + 1                # the cell itself counts 1
    for kind in ltl.KINDS[:-1]:
        w = ltl.Window(kind, 3)
        assert w.size > 0 and w.reach == (3, 3)


def test_parse_and_text_round_trip():
    bosco = ltl.parse('R5,C0,M1,S34..58,B34..45,NM')
    assert bosco.window == ltl.Window('moore', 5, True)
    assert bosco.birth == ((34, 45),) and bosco.survive == ((34, 58),) and bosco.states == 2
    assert bosco.text == 'R5,C0,M1,S34..58,B34..45,NM'
    assert ltl.parse(bosco.text) == bosco
    hrot = ltl.parse('R2,C3,M0,S2-3,5,B4-6,N+')
    assert hrot.window == ltl.Window('cross', 2, False) and hrot.survive == ((2, 3), (5, 5)) and hrot.states == 3


def test_schedules():
    turns = ltl.Schedule('cycle', (2, 1))
    assert [turns.rule_at(t, 9) for t in range(6)] == [0, 0, 1, 0, 0, 1]
    assert [ltl.Schedule.alternate(3).rule_at(t, 9) for t in range(4)] == [0, 1, 2, 0]
    bands = ltl.Schedule.strata(3)
    assert [bands.rule_at(t, 9) for t in range(9)] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    with pytest.raises(ValueError):
        ltl.Schedule('spiral', (1,)).rule_at(0, 1)


def test_generations_and_switching_states():
    rule = ltl.Rule(ltl.Window('moore', 1), '9', '9', states=4)          # nothing is born; a lone cell dies
    st = np.zeros((5, 5), np.uint8)
    st[2, 2] = 1
    seen = []
    for _ in range(4):
        st = ltl.step(st, rule)
        seen.append(int(st[2, 2]))
    assert seen == [2, 3, 0, 0]
    two = ltl.Rule(ltl.Window('moore', 1), '1', '0')                     # born beside one live cell
    st = np.zeros((5, 5), np.uint8)
    st[2, 2], st[2, 3] = 1, 2
    assert ltl.step(st, two)[2, 3] == 1        # a two-state rule treats refractory cells as empty


def test_spacetime_is_live_cells_stacked_after_the_hidden_steps():
    bosco = ltl.parse('R5,C0,M1,S34..58,B34..45,NM')
    start = _soup((32, 32), seed=3, p=0.5).astype(np.uint8)
    vol = ltl.spacetime([bosco], ltl.Schedule(), start, 6, skip=2)
    st = start
    for _ in range(2):
        st = ltl.step(st, bosco)
    assert vol.shape == (32, 32, 6) and np.array_equal(vol[..., 0], st == 1)
