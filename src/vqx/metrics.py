"""Statistics and verdict rules (docs/prereg.md sections 5 and 7)."""
import numpy as np
import torch
from scipy.stats import rankdata, wilcoxon

N_BOOT = 2000
BOOT_SEED = 0


def _boot_idx(n, n_boot=N_BOOT, seed=BOOT_SEED):
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def summary(v, stat=np.mean) -> dict:
    """Statistic with a percentile bootstrap 95% interval over images."""
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return {"value": None, "ci": None, "n": 0}
    boots = stat(v[_boot_idx(len(v))], axis=1)
    return {"value": float(stat(v)), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n": int(len(v))}


def wilcoxon64(a, b):
    """Paired two-sided Wilcoxon test in float64. float32 input made scipy return a float32 p that underflows to 0."""
    return wilcoxon(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), alternative="two-sided")


def ratio_of_medians(num, den) -> dict:
    """median(num) / median(den), each resampled on its own (H5)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0:
        return {"value": None, "ci": None, "n": 0}
    b = np.median(num[_boot_idx(len(num))], 1) / np.median(den[_boot_idx(len(den), seed=BOOT_SEED + 1)], 1)
    return {"value": float(np.median(num) / np.median(den)),
            "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "n": int(len(num))}


def mass_fraction(maps: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Share of the map mass inside the mask, per image. An empty map gives 0."""
    m = maps.reshape(len(maps), -1).cpu().double()  # MPS has no float64
    inside = (m * mask.reshape(1, -1).double()).sum(1)
    tot = m.sum(1)
    return torch.where(tot > 0, inside / tot.clamp_min(1e-300), torch.zeros_like(tot)).numpy()


def rowwise_spearman(a, b) -> np.ndarray:
    """Spearman correlation of each row pair (average ranks). NaN when a row is constant."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra, rb = ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(1) / np.where(den > 0, den, 1), np.nan)


def monotone(p) -> np.ndarray:
    """True when a path never goes up and down (non-strict)."""
    d = np.diff(np.asarray(p), axis=1)
    return (d >= 0).all(1) | (d <= 0).all(1)


def judge(value, ci, threshold, rule) -> str:
    """INCONCLUSIVE when there is no value or the 95% interval contains the threshold."""
    if value is None:
        return "INCONCLUSIVE"
    if ci is not None and ci[0] <= threshold <= ci[1]:
        return "INCONCLUSIVE"
    ok = {"ge": value >= threshold, "le": value <= threshold, "lt": value < threshold, "gt": value > threshold}[rule]
    return "SUPPORTED" if ok else "NOT SUPPORTED"


def combine(parts) -> str:
    """All conditions must hold. A clear failure of one condition decides."""
    if "NOT SUPPORTED" in parts:
        return "NOT SUPPORTED"
    if "INCONCLUSIVE" in parts:
        return "INCONCLUSIVE"
    return "SUPPORTED"
