import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from vqx import models


def test_classifier_shapes():
    f = models.Classifier().eval()
    x = torch.rand(3, 1, 64, 64)
    assert f(x).shape == (3,)
    p = f.prob(x)
    assert p.shape == (3,) and (p >= 0).all() and (p <= 1).all()


def test_vqvae_shapes_range_and_codebook_rows():
    m = models.VQVAE().eval()
    x = torch.rand(2, 1, 64, 64)
    z_e = m.encode(x)
    assert z_e.shape == (2, 64, 16, 16)
    z_q, idx = m.quantize(z_e)
    assert idx.shape == (2, 16, 16) and idx.dtype == torch.long
    assert idx.min() >= 0 and idx.max() < 256
    rows = z_q.permute(0, 2, 3, 1).reshape(-1, 64)
    assert torch.equal(rows, m.codebook[idx.reshape(-1)])
    x_hat = m.decode(z_q)
    assert x_hat.shape == x.shape and x_hat.min() >= 0 and x_hat.max() <= 1


def test_quantize_is_idempotent():
    m = models.VQVAE().eval()
    z_q, idx = m.quantize(m.encode(torch.rand(2, 1, 64, 64)))
    z_q2, idx2 = m.quantize(z_q)
    assert torch.equal(idx, idx2) and torch.equal(z_q, z_q2)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 2**16), scale=st.floats(0.01, 100.0))
def test_quantizer_picks_nearest_code(seed, scale):
    torch.manual_seed(seed)
    m = models.VQVAE().eval()
    z_e = scale * torch.randn(1, 64, 16, 16)
    z_q, idx = m.quantize(z_e)
    flat = z_e.permute(0, 2, 3, 1).reshape(-1, 64)
    d = torch.cdist(flat.double(), m.codebook.double())
    best = d.min(1).values
    chosen = d.gather(1, idx.reshape(-1, 1)).squeeze(1)
    assert torch.allclose(chosen, best, rtol=1e-4, atol=1e-4)  # nearest up to float32 rounding


def test_vqvae_training_step_updates_codebook_and_gives_finite_loss():
    torch.manual_seed(0)
    m = models.VQVAE().train()
    before = m.codebook.clone()
    x = torch.rand(4, 1, 64, 64)
    x_hat, loss, idx = m(x)
    assert x_hat.shape == x.shape and torch.isfinite(loss)
    loss.backward()
    assert m.encoder.net[0].weight.grad is not None
    assert not torch.equal(before, m.codebook)


def test_eval_forward_does_not_change_codebook():
    m = models.VQVAE().eval()
    before = m.codebook.clone()
    m(torch.rand(2, 1, 64, 64))
    assert torch.equal(before, m.codebook)


def test_ae_shapes():
    m = models.AE().eval()
    x = torch.rand(2, 1, 64, 64)
    z = m.encode(x)
    assert z.shape == (2, 64, 16, 16)
    x_hat = m.decode(z)
    assert x_hat.shape == x.shape and x_hat.min() >= 0 and x_hat.max() <= 1


def test_build_is_deterministic_for_fixed_seed():
    a = models.build("vqvae", seed=3)
    b = models.build("vqvae", seed=3)
    for (k, v), (_, w) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(v, w), k


def test_save_and_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("VQX_ARTIFACTS", str(tmp_path))
    for name in ("f", "vqvae", "ae", "f_syn", "vqvae_syn", "ae_syn"):
        m = models.build(name, seed=0)
        models.save(m, name, seed=0, meta={"splits": ["train", "val"]})
        g = models.load(name, seed=0)
        assert not g.training
        assert all(not p.requires_grad for p in g.parameters())
        for (k, v), (_, w) in zip(m.state_dict().items(), g.state_dict().items()):
            assert torch.equal(v, w), (name, k)
    assert models.load_meta("f", 0)["splits"] == ["train", "val"]


def _gates():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "check_gates.py"
    spec = importlib.util.spec_from_file_location("check_gates", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_perplexity_bounds():
    g = _gates()
    assert abs(g.perplexity(torch.arange(256)) - 256) < 1e-9
    assert abs(g.perplexity(torch.zeros(100, dtype=torch.long)) - 1) < 1e-9


def test_training_code_has_no_test_split_literal():
    assert _gates().static_split_check()["pass"]


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(st.sampled_from([0.9, 0.99, 1.0]), st.floats(0.0, 5.0)), min_size=1, max_size=30))
def test_classifier_selection_breaks_auc_ties_by_val_loss(history):
    # buglog 1: ties in val AUC used to keep the first epoch, whatever its val loss
    from vqx.train import better

    best = None
    for i, (auc, loss) in enumerate(history):
        if better((auc, loss), best):
            best, chosen = (auc, loss), i
    key = [(a, -l) for a, l in history]
    assert key[chosen] == max(key)
