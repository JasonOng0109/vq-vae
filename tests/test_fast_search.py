"""The fast search (nudge.search) must give the same numbers as the reference
find_steps + render_at path, bit for bit, on CPU. Tiny random models."""
import pytest
import torch

from vqx import models, nudge


def _setup(name, seed):
    torch.manual_seed(seed)
    m = models.AE() if name == "AE" else models.VQVAE()
    m.eval().requires_grad_(False)
    v = nudge.Variant(name, m)
    x = torch.rand(5, 1, 64, 64)
    z0 = v.latent(x)
    u = nudge.unit(torch.randn_like(z0))
    return v, z0, u


@pytest.mark.parametrize("name", nudge.VARIANTS)
@pytest.mark.parametrize("seed", [0, 1])
def test_search_equals_reference(name, seed):
    v, z0, u = _setup(name, seed)
    t_ref = nudge.find_steps(v.search_render, z0, u)
    x_ref = nudge.render_at(v.search_render, z0, u, t_ref)
    x0 = nudge.batched(v.search_render, z0)
    l2_ref = (x_ref - x0[:, None]).flatten(2).norm(dim=2)
    t, l2, xs = nudge.search(v.search_render, z0, u)
    assert torch.equal(t, t_ref)
    assert torch.equal(l2, l2_ref)
    assert torch.equal(xs, x_ref)


def test_search_unreached_levels_equal_reference():
    """Levels far above what the decoder can reach: t = grid max, as in the reference."""
    v, z0, u = _setup("V2-bypass", 3)
    levels = (0.4, 3.2, 500.0, 1e4)
    t_ref = nudge.find_steps(v.search_render, z0, u, levels=levels)
    t, l2, xs = nudge.search(v.search_render, z0, u, levels=levels)
    assert torch.equal(t, t_ref)
    assert (t[:, 3] == nudge.GRID[-1]).all()
    assert torch.equal(xs, nudge.render_at(v.search_render, z0, u, t_ref))


def test_search_single_level_equals_multi_level_column():
    v, z0, u = _setup("V3-post", 4)
    t_all, _, x_all = nudge.search(v.search_render, z0, u)
    i = nudge.LEVELS.index(3.2)
    t_one, _, x_one = nudge.search(v.search_render, z0, u, levels=(3.2,))
    assert torch.equal(t_one[:, 0], t_all[:, i])
    assert torch.equal(x_one[:, 0], x_all[:, i])


def test_search_renders_fewer_points_than_reference():
    v, z0, u = _setup("AE", 5)
    calls = {"ref": 0, "fast": 0}

    def counting(key):
        def r(z):
            calls[key] += len(z)
            return v.search_render(z)
        return r

    nudge.find_steps(counting("ref"), z0, u)
    nudge.search(counting("fast"), z0, u)
    assert calls["fast"] < calls["ref"]
