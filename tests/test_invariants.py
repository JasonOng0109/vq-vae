"""Guide section 6 D4: implicit invariants. Each test proves one on random inputs, or (xfail strict) shows a counterexample.

Rows of docs/invariants.md refer to these test names. CPU only, small random models.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from vqx import attribution, metrics, models, nudge
from vqx.data import PATCH_DELTA, PATCH_POS, PATCH_SIZE, PLANTED_MASK, add_patch, artifacts, image_hashes, load_split

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA = (artifacts() / "data" / "pneumoniamnist_64.npz").exists()
HAS_CKPT = (artifacts() / "ckpt" / "vqvae_seed0.pt").exists()


def _rx():
    spec = importlib.util.spec_from_file_location("rx", ROOT / "scripts/run_experiments.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _model(name, seed):
    torch.manual_seed(seed)
    m = models.AE() if name == "AE" else models.VQVAE()
    return m.eval().requires_grad_(False)


def _clf(seed):
    torch.manual_seed(seed)
    return models.Classifier().eval().requires_grad_(False)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), name=st.sampled_from(nudge.VARIANTS))
def test_lambda_zero_returns_x0_exactly(seed, name):
    v = nudge.Variant(name, _model(name, seed % 7))
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(3, 1, 64, 64, generator=g)
    z0 = v.latent(x)
    u = nudge.unit(torch.randn(z0.shape, generator=g))
    xl = nudge.render_at(v.render, z0, u, torch.zeros(3, 1))[:, 0]
    assert torch.equal(xl, nudge.batched(v.render, z0))


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 10_000), scale=st.floats(0.01, 100.0))
def test_quantizer_output_is_codebook_row_and_index_in_range(seed, scale):
    q = models.VectorQuantizerEMA()
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(2, models.LATENT_DIM, 4, 4, generator=g) * scale
    zq, idx = q(z)
    assert idx.min() >= 0 and idx.max() < q.k
    rows = zq.permute(0, 2, 3, 1).reshape(-1, q.d)
    assert torch.equal(rows, q.embedding[idx.reshape(-1)])


@pytest.mark.xfail(strict=True, reason="BROKEN: expanded distance |z|^2-2z.e+|e|^2 loses precision in float32; "
                                       "near-duplicate large-norm codebook rows make Q(Q(z)) != Q(z)")
def test_quantizer_idempotent_on_adversarial_codebooks():
    torch.manual_seed(0)
    for _ in range(300):
        q = models.VectorQuantizerEMA(k=3, d=64)
        base = torch.randn(64) * float(10 ** torch.empty(1).uniform_(0, 3))
        q.embedding.copy_(base + torch.randn(3, 64) * float(10 ** torch.empty(1).uniform_(-5, -2)))
        z = base.view(1, 64, 1, 1) + torch.randn(1, 64, 1, 1) * 1e-3
        a, _ = q(z)
        b, _ = q(a)
        assert torch.equal(a, b)


@pytest.mark.skipif(not (HAS_CKPT and HAS_DATA), reason="needs $VQX_ARTIFACTS checkpoints and data")
@pytest.mark.parametrize("name", ["vqvae", "vqvae_syn"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_quantizer_idempotent_on_trained_codebooks(name, seed):
    m = models.load(name, seed)
    _, idx = m.quantize(m.codebook.T.reshape(1, models.LATENT_DIM, -1, 1))
    assert torch.equal(idx.flatten(), torch.arange(m.vq.k))  # each row maps to itself
    x, _ = load_split("pneumonia" if name == "vqvae" else "planted", "test")
    with torch.no_grad():
        q1 = m.quantize(m.encode(x[:64]))[0]
        assert torch.equal(m.quantize(q1)[0], q1)


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 10_000), scale=st.floats(1e-6, 1e3))
def test_d_rand_has_norm_of_d_grad(seed, scale):
    g = torch.randn(4, 8, 3, 3, generator=torch.Generator().manual_seed(seed)) * scale
    r = nudge.rand_direction(g, list(range(seed, seed + 4)))
    assert torch.allclose(r.flatten(1).norm(dim=1), g.flatten(1).norm(dim=1), rtol=1e-5)


@pytest.mark.xfail(strict=True, reason="BROKEN: when f saturates, d f/d z underflows to 0 (float32 sigmoid); "
                                       "d_rand is then the zero tensor, not a random direction (real seed 1: 1 image)")
def test_d_rand_is_nonzero_when_f_saturates():
    f = _clf(0)
    with torch.no_grad():
        f.net[-1].bias.fill_(200.0)  # logit >> 0: sigmoid'(logit) == 0 in float32
    v = nudge.Variant("AE", _model("AE", 0))
    z0 = v.latent(torch.rand(2, 1, 64, 64))
    g = nudge.grad_direction(f, v, z0)
    r = nudge.rand_direction(g, [0, 1])
    assert (r.flatten(1).norm(dim=1) > 0).all()


KINK = pytest.mark.xfail(strict=True, reason="BROKEN at a kink: f and D are piecewise linear (ReLU, max-pool). "
                         "V3-post, seed 2, random weights: dp(+eps) 1.72e-12, dp(-eps) -1.32e-12 at eps 1e-7")


@pytest.mark.parametrize("seed,name", [(0, "V2-bypass"), (2, "V2-bypass"), (3, "V2-bypass"), (0, "V3-post"),
                                       pytest.param(2, "V3-post", marks=KINK), (3, "V3-post"), (0, "AE"), (2, "AE"),
                                       (3, "AE")])
def test_opposite_nudges_give_opposite_first_order_change(seed, name):
    v = nudge.Variant(name, _model(name, seed % 5).double())
    f = _clf(seed % 3).double()
    g = torch.Generator().manual_seed(seed)
    z0 = v.latent(torch.rand(2, 1, 64, 64, generator=g).double())
    u = nudge.unit(nudge.grad_direction(f, v, z0))
    eps = 1e-7  # float64; ReLU/max-pool kinks make the change only first-order symmetric
    with torch.no_grad():
        p0 = f.prob(v.render(z0))
        dp_plus = f.prob(v.render(z0 + eps * u)) - p0
        dp_minus = f.prob(v.render(z0 - eps * u)) - p0
    assert (dp_plus > 0).all() and (dp_minus < 0).all()  # opposite signs; d_grad points up the gradient
    assert ((dp_plus + dp_minus).abs() <= 0.1 * (dp_plus - dp_minus).abs()).all()  # equal size to first order


@pytest.mark.skipif(not HAS_DATA, reason="needs $VQX_ARTIFACTS data")
@pytest.mark.parametrize("dataset", ["pneumonia", "planted"])
def test_no_test_image_in_train_or_val(dataset):
    h = {s: set(image_hashes(load_split(dataset, s)[0])) for s in ("train", "val", "test")}
    assert not (h["test"] & h["train"]) and not (h["test"] & h["val"])


def test_training_code_reads_only_train_and_val():
    from vqx.train import TRAIN_SPLITS

    assert set(TRAIN_SPLITS) == {"train", "val"}
    with pytest.raises(AssertionError):
        nudge.centroid_direction(nudge.Variant("AE", _model("AE", 0)), torch.rand(2, 1, 64, 64), torch.tensor([0, 1]),
                                 split="test")


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), scale=st.floats(0.0, 1e4), name=st.sampled_from(nudge.VARIANTS))
def test_rendered_images_stay_in_unit_interval(seed, scale, name):
    v = nudge.Variant(name, _model(name, seed % 5))
    g = torch.Generator().manual_seed(seed)
    z0 = v.latent(torch.rand(2, 1, 64, 64, generator=g))
    xl = v.render(z0 + scale * torch.randn(z0.shape, generator=g))
    assert xl.min() >= 0 and xl.max() <= 1


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 10_000))
def test_planted_patch_is_inside_mask(seed):
    x = torch.rand(3, 1, 64, 64, generator=torch.Generator().manual_seed(seed)) * 0.5  # < 0.5: no clamp
    d = add_patch(x) - x
    r, c = PATCH_POS
    assert int(PLANTED_MASK.sum()) == PATCH_SIZE ** 2
    assert torch.all(d[:, :, ~PLANTED_MASK] == 0)
    assert torch.allclose(d[:, :, r:r + PATCH_SIZE, c:c + PATCH_SIZE], torch.full((3, 1, 6, 6), PATCH_DELTA))


@pytest.mark.skipif(not HAS_DATA, reason="needs $VQX_ARTIFACTS data")
def test_planted_positives_differ_from_source_only_inside_mask():
    for split in ("val", "test"):
        xn, yn = load_split("pneumonia", split)
        xp, yp = load_split("planted", split)
        d = (xp - xn[yn == 0]).abs()
        assert torch.all(d[:, :, ~PLANTED_MASK] == 0)
        assert torch.all(d[yp == 0] == 0)
        assert torch.all(d[yp == 1][:, :, PLANTED_MASK].amax(-1) > 0)


def _tiny_run(monkeypatch, name="AE", dataset="planted"):
    """run_variant on 2 random images; records each diff_map reference and returns the output."""
    rx = _rx()
    f, f_rand, m = _clf(1), _clf(777), _model(name, 2)
    v = nudge.Variant(name, m)
    g = torch.Generator().manual_seed(5)
    x = torch.rand(2, 1, 64, 64, generator=g)
    with torch.no_grad():
        x0 = v.render(v.latent(x))
        y = (f.prob(x0) >= 0.5).long()  # every image is kept
    xtr, ytr = torch.rand(4, 1, 64, 64, generator=g), torch.tensor([0, 1, 0, 1])
    refs, orig = [], nudge.diff_map
    monkeypatch.setattr(nudge, "diff_map", lambda a, b: refs.append(b.clone()) or orig(a, b))
    before = [{k: t.clone() for k, t in mm.state_dict().items()} for mm in (f, f_rand, m)]
    out, _, _ = rx.run_variant(name, f, f_rand, m, x, y, xtr, ytr, 0, dataset, torch.device("cpu"))
    after = [mm.state_dict() for mm in (f, f_rand, m)]
    return out, refs, x, x0, before, after


def test_difference_maps_use_x0_and_models_stay_frozen(monkeypatch):
    out, refs, x, x0, before, after = _tiny_run(monkeypatch)
    assert len(refs) >= 2 * 3  # H3 (two per direction) and H2
    for r in refs:
        assert torch.equal(r, x0) and not torch.equal(r, x)
    for b, a in zip(before, after):  # f, f_rand and the autoencoder: weights and BN buffers unchanged
        assert all(torch.equal(b[k], a[k]) for k in b)


def test_results_identical_for_fixed_seed(monkeypatch):
    a = _tiny_run(monkeypatch)[0]
    b = _tiny_run(monkeypatch)[0]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_attribution_does_not_change_f():
    f = _clf(3)
    before = {k: t.clone() for k, t in f.state_dict().items()}
    x = torch.rand(2, 1, 64, 64)
    attribution.vanilla_gradient(f, x)
    attribution.integrated_gradients(f, x, steps=4)
    assert all(torch.equal(before[k], t) for k, t in f.state_dict().items())


def test_h3_d_rand_direction_does_not_depend_on_f():
    # Not a bug, a property of the design: d_rand (and d_centroid up to sign) do not use f,
    # so the H3 Spearman of d_rand is 1 by construction. It is not a measurement.
    rx = _rx()
    v = nudge.Variant("AE", _model("AE", 0))
    z0 = v.latent(torch.rand(3, 1, 64, 64))
    cent = torch.randn(z0.shape[1:])
    u1, _ = rx.directions(_clf(1), v, z0, cent, torch.arange(3), 0)
    u2, _ = rx.directions(_clf(777), v, z0, cent, torch.arange(3), 0)
    assert torch.allclose(u1["d_rand"], u2["d_rand"], atol=1e-6)
    assert torch.allclose(u1["d_centroid"].abs(), u2["d_centroid"].abs())


@settings(max_examples=20, deadline=None)
@given(st.integers(300, 600), st.integers(0, 10_000))
def test_wilcoxon_p_is_not_rounded_to_zero(n, seed):
    # Bug (docs/buglog.md 03:10): float32 delta-p made scipy return a float32 p that underflowed to 0.0.
    rng = np.random.default_rng(seed)
    a = rng.normal(0.25, 0.1, n).astype(np.float32)  # same dtype as dp[d] in run_experiments.py
    b = (a - np.abs(rng.normal(0.15, 0.05, n))).astype(np.float32)
    rx = _rx()
    assert rx.metrics.wilcoxon64 is metrics.wilcoxon64
    p = metrics.wilcoxon64(a, b).pvalue
    assert p > 0 and np.asarray(p).dtype == np.float64
    assert "metrics.wilcoxon64(dp[d]" in (ROOT / "scripts/run_experiments.py").read_text()


def test_monotone_rejects_u_shaped_path_and_accepts_flat_steps():
    # H4 'monotone' is exact and non-strict. A flat staircase passes; a path that turns back fails.
    assert metrics.monotone(np.array([[0.1, 0.1, 0.4, 0.4, 0.9]]))[0]
    assert not metrics.monotone(np.array([[0.99, 0.5, 0.0001, 0.6, 0.99]]))[0]
