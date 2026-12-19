"""Property tests for metrics, attribution and verdict rules."""
import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from vqx import attribution, metrics, models
from vqx.data import PLANTED_MASK

SMALL = settings(max_examples=15, deadline=None)


@SMALL
@given(seed=st.integers(0, 10_000))
def test_mass_fraction_in_unit_interval(seed):
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(3, 1, 64, 64, generator=g)
    m[1] = 0  # empty map must not give NaN
    mf = metrics.mass_fraction(m, PLANTED_MASK)
    assert np.isfinite(mf).all() and (mf >= 0).all() and (mf <= 1).all()
    assert mf[1] == 0


@SMALL
@given(seed=st.integers(0, 10_000))
def test_mass_fraction_is_one_inside_mask(seed):
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(2, 1, 64, 64, generator=g) * PLANTED_MASK
    assert np.allclose(metrics.mass_fraction(m, PLANTED_MASK), 1.0)


@SMALL
@given(seed=st.integers(0, 10_000), n=st.integers(1, 40))
def test_bootstrap_ci_contains_statistic_and_is_deterministic(seed, n):
    v = np.random.default_rng(seed).normal(size=n)
    s = metrics.summary(v)
    assert s["ci"][0] <= s["value"] + 1e-12 and s["value"] - 1e-12 <= s["ci"][1]
    assert metrics.summary(v) == s


def test_summary_of_empty_is_none():
    assert metrics.summary(np.array([])) == {"value": None, "ci": None, "n": 0}


@SMALL
@given(seed=st.integers(0, 10_000))
def test_rowwise_spearman_matches_scipy_and_handles_constants(seed):
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(3, 50)), rng.normal(size=(3, 50))
    a[2] = 1.0
    r = metrics.rowwise_spearman(a, b)
    for i in range(2):
        assert np.isclose(r[i], spearmanr(a[i], b[i]).statistic)
    assert np.isnan(r[2])


def test_monotone_paths():
    p = np.array([[0.1, 0.2, 0.2, 0.9], [0.9, 0.5, 0.6, 0.1], [0.3, 0.3, 0.3, 0.3]])
    assert metrics.monotone(p).tolist() == [True, False, True]


def test_judge_rules():
    assert metrics.judge(0.6, [0.55, 0.65], 0.5, "ge") == "SUPPORTED"
    assert metrics.judge(0.4, [0.35, 0.45], 0.5, "ge") == "NOT SUPPORTED"
    assert metrics.judge(0.52, [0.45, 0.6], 0.5, "ge") == "INCONCLUSIVE"
    assert metrics.judge(None, None, 0.5, "ge") == "INCONCLUSIVE"
    assert metrics.judge(0.2, [0.1, 0.25], 0.3, "lt") == "SUPPORTED"
    assert metrics.combine(["SUPPORTED", "INCONCLUSIVE"]) == "INCONCLUSIVE"
    assert metrics.combine(["NOT SUPPORTED", "INCONCLUSIVE"]) == "NOT SUPPORTED"
    assert metrics.combine(["SUPPORTED", "SUPPORTED"]) == "SUPPORTED"


@settings(max_examples=5, deadline=None)
@given(seed=st.integers(0, 1000))
def test_attribution_shapes_completeness_and_f_unchanged(seed):
    torch.manual_seed(seed)
    f = models.Classifier().eval().requires_grad_(False)
    before = {k: v.clone() for k, v in f.state_dict().items()}
    x = torch.rand(2, 1, 64, 64)
    vg = attribution.vanilla_gradient(f, x)
    ig, err = attribution.integrated_gradients(f, x, steps=32)
    assert vg.shape == x.shape and ig.shape == x.shape and (vg >= 0).all() and (ig >= 0).all()
    assert err.shape == (2,) and torch.isfinite(err).all()
    assert all(torch.equal(before[k], v) for k, v in f.state_dict().items())


@SMALL
@given(seed=st.integers(0, 10_000))
def test_mass_fraction_accepts_mps_maps(seed):
    """buglog: mass_fraction cast to float64 before moving to CPU, which MPS refuses."""
    import pytest
    if not torch.backends.mps.is_available():
        pytest.skip("no MPS")
    m = torch.rand(3, 1, 64, 64, generator=torch.Generator().manual_seed(seed))
    assert np.array_equal(metrics.mass_fraction(m.to("mps"), PLANTED_MASK), metrics.mass_fraction(m, PLANTED_MASK))
