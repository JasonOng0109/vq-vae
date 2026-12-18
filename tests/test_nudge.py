"""Property tests for the nudge core (prereg section 7). Tiny random models, CPU only."""
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from vqx import models, nudge

SMALL = settings(max_examples=8, deadline=None)


def _models(seed):
    torch.manual_seed(seed)
    f = models.Classifier().eval().requires_grad_(False)
    vq = models.VQVAE().eval().requires_grad_(False)
    ae = models.AE().eval().requires_grad_(False)
    return f, vq, ae


def _variant(name, vq, ae):
    return nudge.Variant(name, ae if name == "AE" else vq)


@SMALL
@given(seed=st.integers(0, 1000), name=st.sampled_from(nudge.VARIANTS))
def test_lambda_zero_returns_x0_exactly(seed, name):
    f, vq, ae = _models(seed)
    v = _variant(name, vq, ae)
    x = torch.rand(2, 1, 64, 64)
    z0 = v.latent(x)
    x0 = v.render(z0)
    u = nudge.unit(torch.randn_like(z0))
    assert torch.equal(v.render(z0 + 0.0 * u), x0)
    assert x0.min() >= 0 and x0.max() <= 1
    xl = nudge.render_at(v.render, z0, u, torch.tensor([[1.0, 100.0, 1e4]] * 2))
    assert xl.min() >= 0 and xl.max() <= 1 and torch.isfinite(xl).all()


@SMALL
@given(seed=st.integers(0, 1000), scale=st.floats(0.0, 50.0))
def test_v1_decoder_input_is_codebook_rows(seed, scale):
    _, vq, ae = _models(seed)
    v = nudge.Variant("V1-requant", vq)
    z = v.latent(torch.rand(1, 1, 64, 64))
    zq = v.decoder_input(z + scale * nudge.unit(torch.randn_like(z)))
    rows = zq.permute(0, 2, 3, 1).reshape(-1, models.LATENT_DIM)
    assert (rows[:, None, :] == vq.codebook[None]).all(-1).any(-1).all()


@SMALL
@given(seed=st.integers(0, 1000), name=st.sampled_from(nudge.VARIANTS))
def test_d_rand_norm_equals_d_grad_norm(seed, name):
    f, vq, ae = _models(seed)
    v = _variant(name, vq, ae)
    z0 = v.latent(torch.rand(3, 1, 64, 64))
    g = nudge.grad_direction(f, v, z0)
    r = nudge.rand_direction(g, [seed, seed + 1, seed + 2])
    torch.testing.assert_close(r.flatten(1).norm(dim=1), g.flatten(1).norm(dim=1), rtol=1e-5, atol=1e-12)
    r2 = nudge.rand_direction(g, [seed, seed + 1, seed + 2])
    assert torch.equal(r, r2)  # fixed seed


class SmoothDecoder(nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(64 * 64, 8, generator=g) * 0.5

    def forward(self, z):
        return torch.sigmoid(z.flatten(1) @ self.w.t()).view(-1, 1, 64, 64)


@settings(max_examples=10, deadline=None)
@given(seed=st.integers(0, 1000))
def test_bisection_hits_target_l2_on_smooth_decoder(seed):
    dec = SmoothDecoder(seed)
    g = torch.Generator().manual_seed(seed + 1)
    z0 = torch.randn(4, 8, 1, 1, generator=g)
    u = nudge.unit(torch.randn(4, 8, 1, 1, generator=g))
    t = nudge.find_steps(dec, z0, u)
    x0 = dec(z0)
    l2 = torch.stack([(dec(z0 + t[:, j, None, None, None] * u) - x0).flatten(1).norm(dim=1)
                      for j in range(len(nudge.LEVELS))], 1)
    lv = torch.tensor(nudge.LEVELS)
    reached = (l2 - lv).abs() <= nudge.TOL * lv
    # A sigmoid decoder can saturate before a level; then t is the grid maximum and the pair is unreached.
    sat = t >= nudge.GRID[-1]
    assert (reached | sat).all()
    assert reached[:, 0].all()


def test_difference_map_uses_x0_not_x():
    x = torch.zeros(1, 1, 4, 4)
    x0 = torch.full((1, 1, 4, 4), 0.25)
    xl = torch.full((1, 1, 4, 4), 0.5)
    assert torch.equal(nudge.diff_map(xl, x0), torch.full((1, 1, 4, 4), 0.25))
    assert not torch.equal(nudge.diff_map(xl, x0), (xl - x).abs())


def test_target_sign_moves_away_from_decision():
    p0 = torch.tensor([0.9, 0.1, 0.5])
    assert nudge.target_sign(p0).tolist() == [-1.0, 1.0, -1.0]


@SMALL
@given(seed=st.integers(0, 1000), name=st.sampled_from(nudge.VARIANTS))
def test_explanation_call_leaves_f_unchanged(seed, name):
    f, vq, ae = _models(seed)
    before = {k: v.clone() for k, v in f.state_dict().items()}
    v = _variant(name, vq, ae)
    z0 = v.latent(torch.rand(2, 1, 64, 64))
    g = nudge.grad_direction(f, v, z0)
    nudge.find_steps(v.search_render, z0[:1], nudge.unit(g[:1]), levels=(0.4,))
    after = f.state_dict()
    assert not f.training
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert all(p.grad is None for p in f.parameters())


def test_centroid_refuses_test_split():
    _, vq, _ = _models(0)
    v = nudge.Variant("V2-bypass", vq)
    with pytest.raises(AssertionError):
        nudge.centroid_direction(v, torch.rand(4, 1, 64, 64), torch.tensor([0, 1, 0, 1]), split="test")
    d = nudge.centroid_direction(v, torch.rand(4, 1, 64, 64), torch.tensor([0, 1, 0, 1]), split="train")
    assert d.shape == (models.LATENT_DIM, 16, 16)


@SMALL
@given(seed=st.integers(0, 1000))
def test_unit_has_norm_one_or_zero(seed):
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(3, 2, 2, 2, generator=g)
    d[1] = 0
    n = nudge.unit(d).flatten(1).norm(dim=1)
    assert torch.allclose(n, torch.tensor([1.0, 0.0, 1.0]), atol=1e-6)
    assert torch.isfinite(nudge.unit(d)).all()


def _run_experiments_module():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts/run_experiments.py"
    spec = importlib.util.spec_from_file_location("run_experiments", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate_status_skips_failed_g2_and_unknown_seed():
    mod = _run_experiments_module()
    g = mod.gate_status("pneumonia", 0)
    assert g["AE"] is None
    assert all(g[v] == "gate G2 failed" for v in ("V1-requant", "V2-bypass", "V3-post"))
    assert all(r is None for r in mod.gate_status("planted", 0).values())
    assert all(r == "no gate record for this seed" for r in mod.gate_status("planted", 99).values())


def test_find_steps_is_chunk_invariant(monkeypatch):
    dec = SmoothDecoder(3)
    g = torch.Generator().manual_seed(4)
    z0 = torch.randn(5, 8, 1, 1, generator=g)
    u = nudge.unit(torch.randn(5, 8, 1, 1, generator=g))
    full = nudge.find_steps(dec, z0, u)
    monkeypatch.setattr(nudge, "CHUNK", 2)
    torch.testing.assert_close(nudge.find_steps(dec, z0, u), full, rtol=1e-6, atol=1e-6)
