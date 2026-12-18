import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from vqx import supplement


def test_per_class_rate_separates_classes():
    r = supplement.per_class_rate([1, 1, 0, 0, 0, 1], [1, 1, 1, 0, 0, 0])
    assert r["1"]["value"] == 2 / 3 and r["1"]["n"] == 3
    assert r["0"]["value"] == 1 / 3 and r["0"]["n"] == 3


@settings(max_examples=30, deadline=None)
@given(st.lists(st.tuples(st.booleans(), st.integers(0, 1)), min_size=1, max_size=40))
def test_per_class_rate_n_sums_to_total(rows):
    flag, y = zip(*rows)
    r = supplement.per_class_rate(flag, y)
    assert r["0"]["n"] + r["1"]["n"] == len(rows)


def test_staircase_stats_on_known_path():
    a, b, c = torch.zeros(1, 2, 2), torch.ones(1, 2, 2), torch.full((1, 2, 2), 2.0)
    xs = torch.stack([a, a, a, b, b, c, a])[None]  # 7 images, 6 pairs; changes at 3, 5, 6
    s = supplement.staircase_stats(xs)
    assert np.isclose(s["identical_fraction"][0], 3 / 6)
    assert s["first_change"][0] == 3
    assert s["distinct"][0] == 3


def test_staircase_stats_constant_path():
    xs = torch.ones(2, 5, 1, 3, 3)
    s = supplement.staircase_stats(xs)
    assert np.all(s["identical_fraction"] == 1) and np.all(s["first_change"] == 5) and np.all(s["distinct"] == 1)


@settings(max_examples=30, deadline=None)
@given(st.lists(st.integers(0, 3), min_size=2, max_size=30))
def test_staircase_stats_property(seq):
    xs = torch.tensor(seq, dtype=torch.float32).view(1, -1, 1, 1, 1)
    s = supplement.staircase_stats(xs)
    pairs = [seq[i] == seq[i - 1] for i in range(1, len(seq))]
    assert np.isclose(s["identical_fraction"][0], np.mean(pairs))
    assert s["distinct"][0] == len(set(seq))
    first = next((i for i in range(1, len(seq)) if seq[i] != seq[i - 1]), len(seq))
    assert s["first_change"][0] == first


def test_split_median_uses_only_its_group_and_drops_nan():
    rho = [1.0, 1.0, 1.0, 0.1, 0.2, np.nan]
    same = [True, True, True, False, False, False]
    r = supplement.split_median(rho, same)
    assert r["same_sign"]["value"] == 1.0 and r["same_sign"]["n"] == 3
    assert np.isclose(r["different_sign"]["value"], 0.15) and r["different_sign"]["n"] == 2
    assert r["n_undefined"] == 1
