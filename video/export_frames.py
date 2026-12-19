"""Export real frames for the video from the saved checkpoints (CPU, seed 0). Writes video/build/frames/*.png
and video/build/inputs.json. Every f value comes from the model at export time.

  uv run python video/export_frames.py

Images: the first test images of the strips in figures/ (same Setup, same order, d_grad, target side).
  frames : AE on real chest X-rays, test image k=0, x_0 then L2 0.4 ... 6.4.
  planted: VQ-VAE (V3-post) on planted data: a negative image, a positive image, the mask, and the
           d_grad difference map at L2 6.4 of the positive image (as in figures/planted_maps_seed0.png).
  sanity : AE on real chest X-rays, d_grad maps at L2 3.2 from trained f and never-trained f (as in h3 figures).
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_figures as mf  # noqa: E402
import run_experiments as rx  # noqa: E402

from vqx import metrics, models, nudge  # noqa: E402
from vqx.data import PLANTED_MASK  # noqa: E402

OUT = ROOT / "video" / "build" / "frames"
SEED, DEV = 0, torch.device("cpu")
MAGMA = matplotlib.colormaps["magma"]


def gray_png(a: torch.Tensor, path: Path) -> str:
    Image.fromarray((a.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)).save(path)
    return str(path)


def map_png(a: torch.Tensor, path: Path, vmax: float) -> str:
    rgb = MAGMA(np.clip(a.detach().cpu().numpy() / max(vmax, 1e-12), 0, 1))[..., :3]
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)
    return str(path)


def real_frames() -> dict:
    S = mf.Setup("pneumonia", SEED, "AE", DEV)
    k = torch.tensor([0])
    xl, p = S.frames(k, "d_grad", nudge.LEVELS)
    x0, p0 = S.x0[0, 0], float(S.p0[0])
    maps = [nudge.diff_map(xl[0, j, 0], x0) for j in range(len(nudge.LEVELS))]
    vmax = float(maps[-1].max())
    frames = [gray_png(x0, OUT / "real_00.png")]
    diffs = [map_png(torch.zeros_like(x0), OUT / "real_diff_00.png", vmax)]
    for j in range(len(nudge.LEVELS)):
        frames.append(gray_png(xl[0, j, 0], OUT / f"real_{j + 1:02d}.png"))
        diffs.append(map_png(maps[j], OUT / f"real_diff_{j + 1:02d}.png", vmax))
    return {"model": "AE", "data": "real", "frames": frames, "diffs": diffs,
            "scores": [p0] + [float(x) for x in p[0]], "levels": [0.0] + list(nudge.LEVELS)}


def planted_frames() -> dict:
    S = mf.Setup("planted", SEED, "V3-post", DEV)
    pos = torch.nonzero(S.p0 >= 0.5).squeeze(1)[:1]
    neg = torch.nonzero(S.p0 < 0.5).squeeze(1)[:1]
    xl, _ = S.frames(pos, "d_grad", (6.4,))
    dm = nudge.diff_map(xl[0, 0, 0], S.x0[pos[0], 0])
    mass = float(metrics.mass_fraction(dm[None, None], PLANTED_MASK)[0])
    return {"model": "VQ-VAE", "data": "planted",
            "normal": gray_png(S.x[S.keep[neg[0]], 0], OUT / "planted_normal.png"),
            "planted": gray_png(S.x[S.keep[pos[0]], 0], OUT / "planted_patch.png"),
            "mask": gray_png(PLANTED_MASK.float().reshape(64, 64), OUT / "planted_mask.png"),
            "diff": map_png(dm, OUT / "planted_diff.png", float(dm.max())), "diff_mass_this_image": mass}


def sanity_maps() -> dict:
    S = mf.Setup("pneumonia", SEED, "AE", DEV)
    torch.manual_seed(rx.RAND_F_SEED)
    f_rand = models.Classifier().eval().requires_grad_(False).to(DEV)
    k = torch.tensor([0])
    U_r, _ = rx.directions(f_rand, S.v, S.z0[k], torch.zeros_like(S.z0[0]), S.keep[k].cpu(), SEED)
    maps = []
    for u in (S.U["d_grad"][k], U_r["d_grad"]):
        t = nudge.find_steps(S.v.search_render, S.z0[k], u, levels=(3.2,))
        with torch.no_grad():
            maps.append(nudge.diff_map(nudge.render_at(S.v.render, S.z0[k], u, t)[:, 0], S.x0[k])[0, 0])
    rho = float(metrics.rowwise_spearman(maps[0].flatten()[None].numpy(), maps[1].flatten()[None].numpy())[0])
    return {"map_trained": map_png(maps[0], OUT / "sanity_trained.png", float(maps[0].max())),
            "map_random": map_png(maps[1], OUT / "sanity_random.png", float(maps[1].max())),
            "rho_this_image": rho}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {"frames": real_frames(), "planted": planted_frames(), "sanity": sanity_maps(),
              "meta": {"seed": SEED, "script": "video/export_frames.py"}}
    (OUT.parent / "inputs.json").write_text(json.dumps(inputs, indent=1))
    print("wrote", OUT.parent / "inputs.json", "scores", [round(s, 3) for s in inputs["frames"]["scores"]])


if __name__ == "__main__":
    main()
