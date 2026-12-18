"""Pixel attributions for H2: vanilla gradient and Integrated Gradients (by hand, no captum)."""
import torch


def vanilla_gradient(f, x):
    """|d f(x) / d x| for the probability output."""
    x = x.detach().clone().requires_grad_(True)
    (g,) = torch.autograd.grad(f.prob(x).sum(), x)
    return g.abs()


def integrated_gradients(f, x, steps=32):
    """|IG| with a black (zero) baseline, right Riemann sum. Also returns the completeness error
    |sum(IG) - (f(x) - f(0))| per image."""
    base = torch.zeros_like(x)
    total = torch.zeros_like(x)
    for k in range(1, steps + 1):
        xi = (base + k / steps * (x - base)).detach().requires_grad_(True)
        (g,) = torch.autograd.grad(f.prob(xi).sum(), xi)
        total += g
    ig = (x - base) * total / steps
    with torch.no_grad():
        err = (ig.flatten(1).sum(1) - (f.prob(x) - f.prob(base))).abs()
    return ig.abs().detach(), err
