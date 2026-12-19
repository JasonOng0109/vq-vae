import torch

import vqx  # noqa: F401


def test_torch_imports():
    assert torch.zeros(1).item() == 0.0
