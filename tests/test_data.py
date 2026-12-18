import os
from pathlib import Path

import pytest
import torch

from vqx import data

HAVE_DATA = (Path(os.environ.get("VQX_ARTIFACTS", "~/projects/vq-vae-artifacts")).expanduser()
             / "data" / "pneumoniamnist_64.npz").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="PneumoniaMNIST 64 not downloaded")


def test_planted_mask_matches_patch_position():
    r, c = data.PATCH_POS
    s = data.PATCH_SIZE
    assert data.PLANTED_MASK.shape == (64, 64)
    assert data.PLANTED_MASK.dtype == torch.bool
    assert data.PLANTED_MASK.sum().item() == s * s
    assert data.PLANTED_MASK[r:r + s, c:c + s].all()


def test_add_patch_only_changes_mask_and_stays_in_range():
    x = torch.rand(5, 1, 64, 64)
    y = data.add_patch(x)
    assert y.min() >= 0 and y.max() <= 1
    outside = ~data.PLANTED_MASK
    assert torch.equal(y[:, 0][:, outside], x[:, 0][:, outside])
    expected = (x[:, 0][:, data.PLANTED_MASK] + data.PATCH_DELTA).clamp(0, 1)
    assert torch.allclose(y[:, 0][:, data.PLANTED_MASK], expected)


@needs_data
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_pneumonia_shapes_and_range(split):
    x, y = data.load_split("pneumonia", split)
    assert x.dtype == torch.float32 and x.shape[1:] == (1, 64, 64)
    assert x.min() >= 0 and x.max() <= 1
    assert y.shape == (x.shape[0],) and set(y.unique().tolist()) <= {0, 1}


@needs_data
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_planted_is_deterministic_and_balanced(split):
    x1, y1 = data.load_split("planted", split)
    x2, y2 = data.load_split("planted", split)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert abs(y1.float().mean().item() - 0.5) < 0.01
    # positives carry the patch: mean intensity inside the mask is higher
    m = data.PLANTED_MASK
    assert x1[y1 == 1][:, 0][:, m].mean() > x1[y1 == 0][:, 0][:, m].mean() + 0.2


@needs_data
@pytest.mark.parametrize("name", ["pneumonia", "planted"])
def test_test_split_disjoint_from_train_and_val(name):
    test_h = set(data.image_hashes(data.load_split(name, "test")[0]))
    for split in ("train", "val"):
        other = set(data.image_hashes(data.load_split(name, split)[0]))
        assert len(test_h & other) == 0


def test_load_split_rejects_unknown():
    with pytest.raises(ValueError):
        data.load_split("pneumonia", "all")
    with pytest.raises(ValueError):
        data.load_split("other", "train")


def test_image_hashes_distinguish_images():
    x = torch.zeros(2, 1, 64, 64)
    x[1, 0, 0, 0] = 1.0
    h = data.image_hashes(x)
    assert len(h) == 2 and h[0] != h[1]
    assert data.image_hashes(x.clone()) == h
