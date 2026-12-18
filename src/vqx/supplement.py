"""Supplementary analysis helpers. NOT pre-registered; descriptive only; no verdict, no threshold."""
import numpy as np
import torch

from vqx import metrics


def per_class_rate(flag, y) -> dict:
    """Mean of a 0/1 flag per true class, with bootstrap 95% interval and n (metrics.summary)."""
    flag, y = np.asarray(flag, dtype=float), np.asarray(y)
    return {str(c): metrics.summary(flag[y == c]) for c in (0, 1)}


def staircase_stats(xs: torch.Tensor) -> dict:
    """Per-path statistics of a sequence of decoded images xs (n, k, ...).

    identical_fraction: share of the k-1 consecutive pairs that are bit-identical.
    first_change: index s (1..k-1) of the first image that differs from image s-1; k when none differs.
    distinct: number of distinct images in the path.
    """
    n, k = xs.shape[:2]
    flat = xs.reshape(n, k, -1)
    same = (flat[:, 1:] == flat[:, :-1]).all(2)  # (n, k-1)
    change = ~same
    first = torch.where(change.any(1), change.float().argmax(1) + 1, torch.full((n,), k, device=xs.device))
    distinct = torch.tensor([len(torch.unique(flat[i], dim=0)) for i in range(n)])
    return {"identical_fraction": same.float().mean(1).cpu().numpy(), "first_change": first.cpu().numpy(),
            "distinct": distinct.numpy()}


def split_median(rho, same) -> dict:
    """Median of rho (finite values) separately for same == True and same == False, with interval and n."""
    rho, same = np.asarray(rho, dtype=float), np.asarray(same, dtype=bool)
    ok = np.isfinite(rho)
    return {"same_sign": metrics.summary(rho[ok & same], stat=np.median),
            "different_sign": metrics.summary(rho[ok & ~same], stat=np.median),
            "n_undefined": int((~ok).sum())}
