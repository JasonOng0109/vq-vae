"""Latent nudges: variants, directions and the matched-L2 search (docs/prereg.md section 7)."""
import torch

VARIANTS = ("V1-requant", "V2-bypass", "V3-post", "AE")
DIRECTIONS = ("d_grad", "d_centroid", "d_rand")
LEVELS = tuple(round(0.4 * (i + 1), 1) for i in range(16))  # 0.4 ... 6.4
TOL = 0.01  # relative tolerance on the achieved L2
GRID = 2.0 ** torch.arange(-8.0, 10.5, 0.5)  # latent step lengths that bracket each level
ITERS = 10
BS = 1024
SEARCH_BS = 128  # renders per call in `search`; faster on CPU, same bits (batch-invariant)
CHUNK = 32  # images per search chunk (memory bound)


class Variant:
    """Where the nudge acts (`latent`) and how a nudged latent becomes an image (`render`)."""

    def __init__(self, name: str, model):
        assert name in VARIANTS
        self.name, self.m = name, model

    def latent(self, x):
        z = self.m.encode(x)
        return self.m.quantize(z)[0] if self.name == "V3-post" else z

    def decoder_input(self, z):
        return self.m.quantize(z)[0] if self.name == "V1-requant" else z

    def render(self, z):
        return self.m.decode(self.decoder_input(z))

    def render_grad(self, z):
        """Differentiable render. V1 uses the straight-through estimate (gradient at Q(z))."""
        if self.name == "V1-requant":
            z = z + (self.m.quantize(z)[0] - z).detach()
        return self.m.decode(z)

    def search_render(self, z):
        """Render used by the L2 search. V1 cannot reach a level, so it uses the V2 render."""
        return self.m.decode(z) if self.name == "V1-requant" else self.render(z)

    def reencode(self, x):
        """D(Q(E(x))) for VQ variants, D(E(x)) for the AE (H5)."""
        z = self.m.encode(x)
        if self.name != "AE":
            z = self.m.quantize(z)[0]
        return self.m.decode(z)


@torch.no_grad()
def batched(fn, z, bs=BS):
    return torch.cat([fn(z[i:i + bs]) for i in range(0, len(z), bs)])


def l2(a, b):
    return (a - b).flatten(1).norm(dim=1)


def diff_map(x_lam, x0):
    """Difference map |x_lambda - x_0|. The reference is x_0, never the input x."""
    return (x_lam - x0).abs()


def target_sign(p0):
    """-1 for a positive decision (f >= 0.5), +1 for a negative one."""
    return torch.where(p0 >= 0.5, -1.0, 1.0)


def unit(d):
    n = d.flatten(1).norm(dim=1).view(-1, *[1] * (d.dim() - 1))
    return torch.where(n > 0, d / n.clamp_min(1e-30), torch.zeros_like(d))


def grad_direction(f, variant: Variant, z0, bs=256):
    """d f(D(z)) / d z for the probability output, per image. f is not changed."""
    assert not f.training
    out = []
    for i in range(0, len(z0), bs):
        z = z0[i:i + bs].detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad(f.prob(variant.render_grad(z)).sum(), z)
        out.append(g.detach())
    return torch.cat(out)


def rand_direction(d_grad, seeds):
    """Gaussian tensor per image (fixed seed per image), scaled to the L2 norm of that image's d_grad."""
    out = torch.empty_like(d_grad)
    for i, s in enumerate(seeds):
        r = torch.randn(d_grad[i].shape, generator=torch.Generator().manual_seed(int(s))).to(d_grad.device)
        out[i] = r * (d_grad[i].norm() / r.norm())
    return out


@torch.no_grad()
def centroid_direction(variant: Variant, x, y, split: str):
    """Mean latent of positives minus mean latent of negatives. Only the train split is allowed (G4)."""
    assert split == "train", "d_centroid must come from the train split"
    z = batched(variant.latent, x, 256)
    y = y.to(z.device)
    return z[y == 1].mean(0) - z[y == 0].mean(0)


@torch.no_grad()
def find_steps(render, z0, u, levels=LEVELS, grid=GRID, iters=ITERS):
    """Step t >= 0 per image and level so that L2(render(z0 + t u) - render(z0)) ~= level.

    The grid brackets the first crossing; bisection keeps the upper end (L2 >= level).
    A level that no grid step reaches gets t = grid max; the caller marks it unreached.
    Images are processed in chunks of CHUNK; each image is independent of the others.
    """
    if len(z0) > CHUNK:
        return torch.cat([find_steps(render, z0[i:i + CHUNK], u[i:i + CHUNK], levels, grid, iters)
                          for i in range(0, len(z0), CHUNK)])
    dev = z0.device
    n, lv, g = len(z0), torch.tensor(levels, device=dev), grid.to(dev)
    x0 = batched(render, z0)

    def l2_at(t):  # t (n, k) -> (n, k)
        k = t.shape[1]
        z = (z0[:, None] + t[:, :, None, None, None] * u[:, None]).flatten(0, 1)
        x = batched(render, z).view(n, k, *x0.shape[1:])
        return (x - x0[:, None]).flatten(2).norm(dim=2)

    above = l2_at(g.expand(n, -1))[:, :, None] >= lv  # (n, K, L)
    has = above.any(1)
    first = above.float().argmax(1)
    hi = torch.where(has, g[first], g[-1])
    lo = torch.where(has & (first > 0), g[(first - 1).clamp(min=0)], torch.zeros_like(hi))
    lo = torch.where(has, lo, g[-1])
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok = l2_at(mid) >= lv
        hi, lo = torch.where(ok, mid, hi), torch.where(ok, lo, mid)
    return hi


@torch.no_grad()
def search(render, z0, u, levels=LEVELS, grid=GRID, iters=ITERS, block=4):
    """Fast form of find_steps with the same result. Returns (t, l2, x) at the found steps:
    t (n, L), l2 (n, L), images (n, L, C, H, W).

    The result is bit-identical to find_steps + render_at when `render` gives the same bits
    for an image whatever the batch around it (true for these models on CPU; see
    tests/test_fast_search.py). Savings, all exact:
    - the grid stops for an image once one grid step reaches the highest level;
    - per bisection step, levels of one image that share a midpoint share one render;
    - a level that no grid step reaches (lo = hi = grid max) is not rendered again;
    - the images at the found steps are kept, so the caller need not render them again.
    """
    dev = z0.device
    n, lv, g = len(z0), torch.tensor(levels, device=dev), grid.to(dev)
    nl, ng = len(lv), len(g)
    x0 = batched(render, z0)

    def render_pts(idx, t):  # one point per entry: image idx at step t -> images, l2
        xs = []
        for i in range(0, len(idx), SEARCH_BS):
            j, tj = idx[i:i + SEARCH_BS], t[i:i + SEARCH_BS]
            xs.append(render(z0[j] + tj[:, None, None, None] * u[j]))
        x = torch.cat(xs)
        return x, (x - x0[idx]).flatten(1).norm(dim=1)

    first = torch.full((n, nl), -1, dtype=torch.long, device=dev)
    hi_x = torch.empty(n, nl, *x0.shape[1:], device=dev, dtype=x0.dtype)
    hi_l2 = torch.empty(n, nl, device=dev, dtype=x0.dtype)
    active = torch.arange(n, device=dev)
    for j0 in range(0, ng, block):
        if not len(active):
            break
        js = torch.arange(j0, min(j0 + block, ng), device=dev)
        x, l2 = render_pts(active.repeat_interleave(len(js)), g[js].repeat(len(active)))
        x, l2 = x.view(len(active), len(js), *x.shape[1:]), l2.view(len(active), len(js))
        for c, j in enumerate(js.tolist()):
            new = (l2[:, c, None] >= lv) & (first[active] < 0)
            if j == ng - 1:  # unreached levels keep t = grid max and its image
                new = first[active] < 0
            a, lvl = new.nonzero(as_tuple=True)
            first[active[a], lvl] = j
            hi_x[active[a], lvl] = x[a, c]
            hi_l2[active[a], lvl] = l2[a, c]
        active = active[(first[active] < 0).any(1)]
    # `first` is ng - 1 also for unreached levels; tell them apart by l2 < level at grid max
    has = hi_l2 >= lv
    hi = g[first]
    lo = torch.where(first > 0, g[(first - 1).clamp(min=0)], torch.zeros_like(hi))
    lo = torch.where(has, lo, g[-1])
    for _ in range(iters):
        mid = (lo + hi) / 2
        ii, ll = has.nonzero(as_tuple=True)
        m = mid[ii, ll]
        key = (ii.long() << 32) | m.contiguous().view(torch.int32).long()
        uk, inv = torch.unique(key, return_inverse=True)
        ut = (uk & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
        x, l2 = render_pts(uk >> 32, ut)
        l2e = l2[inv]
        ok = l2e >= lv[ll]
        hi[ii[ok], ll[ok]] = m[ok]
        hi_x[ii[ok], ll[ok]] = x[inv[ok]]
        hi_l2[ii[ok], ll[ok]] = l2e[ok]
        lo[ii[~ok], ll[~ok]] = m[~ok]
    return hi, hi_l2, hi_x


@torch.no_grad()
def render_at(render, z0, u, t):
    """Images at steps t (n, k) along u: (n, k, 1, H, W)."""
    if len(z0) > CHUNK:
        return torch.cat([render_at(render, z0[i:i + CHUNK], u[i:i + CHUNK], t[i:i + CHUNK])
                          for i in range(0, len(z0), CHUNK)])
    n, k = t.shape
    z = (z0[:, None] + t[:, :, None, None, None] * u[:, None]).flatten(0, 1)
    x = batched(render, z)
    return x.view(n, k, *x.shape[1:])
