"""PneumoniaMNIST (64x64) and the planted-feature variant (prereg section 4)."""
import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

SPLITS = ("train", "val", "test")
PATCH_POS = (24, 40)  # (row, col) of the top-left pixel of the planted patch
PATCH_SIZE = 6
PATCH_DELTA = 0.5
PLANTED_SEED = 1234

PLANTED_MASK = torch.zeros(64, 64, dtype=torch.bool)
PLANTED_MASK[PATCH_POS[0]:PATCH_POS[0] + PATCH_SIZE, PATCH_POS[1]:PATCH_POS[1] + PATCH_SIZE] = True


def artifacts() -> Path:
    return Path(os.environ.get("VQX_ARTIFACTS", "~/projects/vq-vae-artifacts")).expanduser()


@lru_cache(maxsize=1)
def _npz() -> dict:
    root = artifacts() / "data"
    path = root / "pneumoniamnist_64.npz"
    if not path.exists():
        from medmnist import PneumoniaMNIST

        root.mkdir(parents=True, exist_ok=True)
        PneumoniaMNIST(split="train", download=True, size=64, root=str(root))
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def add_patch(x: torch.Tensor) -> torch.Tensor:
    """Add +PATCH_DELTA inside PLANTED_MASK, clamp to [0, 1]. x: (N,1,64,64)."""
    return (x + PATCH_DELTA * PLANTED_MASK.to(x.dtype)).clamp(0, 1)


def _pneumonia(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    d = _npz()
    x = torch.from_numpy(d[f"{split}_images"]).float().div(255.0).unsqueeze(1)
    y = torch.from_numpy(d[f"{split}_labels"].reshape(-1)).long()
    return x, y


def _planted(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = _pneumonia(split)
    x = x[y == 0]
    rng = np.random.default_rng(PLANTED_SEED + SPLITS.index(split))
    pos = torch.from_numpy(rng.permutation(len(x))[: len(x) // 2])
    labels = torch.zeros(len(x), dtype=torch.long)
    labels[pos] = 1
    x = x.clone()
    x[pos] = add_patch(x[pos])
    return x, labels


def load_split(name: str, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Images float32 in [0,1], shape (N,1,64,64); labels int64 (N,)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if name == "pneumonia":
        return _pneumonia(split)
    if name == "planted":
        return _planted(split)
    raise ValueError(f"unknown dataset {name!r}")


def image_hashes(x: torch.Tensor) -> list[str]:
    """SHA-1 of each image, after rounding to 8-bit levels."""
    a = (x.detach().cpu().numpy() * 255).round().astype(np.uint8)
    return [hashlib.sha1(img.tobytes()).hexdigest() for img in a]
