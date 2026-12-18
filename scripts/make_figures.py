"""Figures from saved checkpoints and results/*.json. Writes figures/*.png and figures/manifest.json."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as rx  # noqa: E402

from vqx import attribution, metrics, models, nudge  # noqa: E402
from vqx.data import PLANTED_MASK, PATCH_POS, PATCH_SIZE, load_split  # noqa: E402
from vqx.nudge import DIRECTIONS, LEVELS, VARIANTS  # noqa: E402
from vqx.train import git_hash  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
N_STRIP = 6
STRIP_LEVELS = (1.6, 3.2, 4.8, 6.4)
MANIFEST = {}


def save(fig, name, sources):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=90, bbox_inches="tight")
    plt.close(fig)
    MANIFEST[name] = {"script": "scripts/make_figures.py", "git": git_hash(), "sources": sources}


class Setup:
    """Models, H1 images, x_0 and directions for one dataset, seed and variant."""

    def __init__(self, dataset, seed, vname, dev):
        fn, vn, an = rx.NAMES[dataset]
        self.f = models.load(fn, seed).to(dev)
        self.v = nudge.Variant(vname, models.load(an if vname == "AE" else vn, seed).to(dev))
        x, y = load_split(dataset, "test")
        xtr, ytr = load_split(dataset, "train")
        self.x, y = x.to(dev), y.to(dev)
        with torch.no_grad():
            z = nudge.batched(self.v.latent, self.x, 256)
            p0 = nudge.batched(self.f.prob, nudge.batched(self.v.render, z, 256), 256)
        self.keep = torch.nonzero((p0 >= 0.5).long() == y).squeeze(1)
        self.z0 = z[self.keep]
        with torch.no_grad():
            self.x0 = nudge.batched(self.v.render, self.z0)
            self.p0 = self.f.prob(self.x0)
        cent = nudge.centroid_direction(self.v, xtr.to(dev), ytr.to(dev), split="train")
        self.U, _ = rx.directions(self.f, self.v, self.z0, cent, self.keep.cpu(), seed)

    def frames(self, k, d, levels):
        u = self.U[d][k]
        t = nudge.find_steps(self.v.search_render, self.z0[k], u, levels=levels)
        with torch.no_grad():
            xl = nudge.render_at(self.v.render, self.z0[k], u, t)
            p = self.f.prob(xl.flatten(0, 1)).view(t.shape)
        return xl, p


def runnable(dataset, seed):
    return [v for v, why in rx.gate_status(dataset, seed).items() if why is None]


def fig_strips(dataset, seed, dev):
    for vname in runnable(dataset, seed):
        S = Setup(dataset, seed, vname, dev)
        k = torch.arange(min(N_STRIP, len(S.keep)), device=S.z0.device)
        xl, p = S.frames(k, "d_grad", STRIP_LEVELS)
        ncol = len(STRIP_LEVELS) + 2
        fig, ax = plt.subplots(len(k), ncol, figsize=(1.6 * ncol, 1.75 * len(k)))
        for i in range(len(k)):
            ims = [S.x0[k[i], 0]] + [xl[i, j, 0] for j in range(len(STRIP_LEVELS))]
            ps = [S.p0[k[i]]] + [p[i, j] for j in range(len(STRIP_LEVELS))]
            for j, (im, pp) in enumerate(zip(ims, ps)):
                ax[i, j].imshow(im.cpu(), cmap="gray", vmin=0, vmax=1)
                ax[i, j].set_xlabel(f"f={float(pp):.2f}", fontsize=7)
                if i == 0:
                    ax[i, j].set_title("x_0" if j == 0 else f"L2 {STRIP_LEVELS[j - 1]}", fontsize=8)
            ax[i, -1].imshow(nudge.diff_map(xl[i, -1, 0], S.x0[k[i], 0]).cpu(), cmap="magma")
            if i == 0:
                ax[i, -1].set_title("|x_6.4 - x_0|", fontsize=8)
        for a in ax.flat:
            a.set_xticks([]), a.set_yticks([])
        fig.suptitle(f"{dataset} seed {seed}, {vname}, d_grad, target side", fontsize=9)
        save(fig, f"strip_{dataset}_seed{seed}_{vname}.png", ["checkpoints", f"results/exp_{dataset}_seed{seed}.json"])


def fig_curves(dataset, seed):
    path = ROOT / f"results/exp_{dataset}_seed{seed}.json"
    if not path.exists():
        return
    res = json.loads(path.read_text())
    run = [v for v in VARIANTS if "skipped" not in res["variants"][v]]
    if not run:
        return
    fig, ax = plt.subplots(1, len(run), figsize=(3.2 * len(run), 2.8), squeeze=False)
    for a, v in zip(ax[0], run):
        for d in DIRECTIONS:
            a.plot(LEVELS, res["variants"][v]["H1"][d]["flip_curve"], marker=".", label=d)
        a.axhline(0.5, color="gray", ls=":", lw=0.8)
        a.axhline(0.1, color="gray", ls=":", lw=0.8)
        a.set_title(v, fontsize=9), a.set_xlabel("L2(x_lambda - x_0)"), a.set_ylim(-0.02, 1.02)
    ax[0, 0].set_ylabel("flip rate"), ax[0, 0].legend(fontsize=7)
    fig.suptitle(f"H1 flip rate, {dataset} seed {seed}", fontsize=9)
    save(fig, f"flip_curves_{dataset}_seed{seed}.png", [f"results/exp_{dataset}_seed{seed}.json"])


def fig_paths(dataset, seed, dev, n_img=3, steps=200):
    run = runnable(dataset, seed)
    if not run:
        return
    fig, ax = plt.subplots(2, n_img, figsize=(3.4 * n_img, 5.2), squeeze=False)
    xs = np.linspace(0, 1, steps)
    for vname in run:
        S = Setup(dataset, seed, vname, dev)
        for i in range(min(n_img, len(S.keep))):
            k = torch.tensor([i], device=S.z0.device)
            u = S.U["d_grad"][k]
            t64 = nudge.find_steps(S.v.search_render, S.z0[k], u, levels=(6.4,))
            ts = torch.linspace(0, 1, steps, device=t64.device)[None] * t64
            with torch.no_grad():
                xl = nudge.render_at(S.v.render, S.z0[k], u, ts)[0]
                p = S.f.prob(xl).cpu()
                l2 = nudge.l2(xl, S.x0[k].expand_as(xl)).cpu()
            ax[0, i].plot(xs, p, label=vname, lw=1.2)
            ax[1, i].plot(xs, l2, label=vname, lw=1.2)
            ax[0, i].set_title(f"test image {int(S.keep[i])}", fontsize=8)
    for a in ax[0]:
        a.axhline(0.5, color="gray", ls=":", lw=0.8)
    for a in ax[1]:
        a.set_xlabel("lambda / lambda(L2 = 6.4)")
    ax[0, 0].set_ylabel("f(x_lambda)"), ax[1, 0].set_ylabel("L2(x_lambda - x_0)"), ax[0, 0].legend(fontsize=7)
    fig.suptitle(f"f and pixel change along the d_grad nudge, {dataset} seed {seed} (V1 uses V2 steps)", fontsize=9)
    save(fig, f"paths_{dataset}_seed{seed}.png", ["checkpoints"])


def fig_planted(seed, dev, n_img=4):
    vname = "V3-post" if "V3-post" in runnable("planted", seed) else None
    if vname is None:
        return
    S = Setup("planted", seed, vname, dev)
    pos = torch.nonzero(S.p0 >= 0.5).squeeze(1)[:n_img]
    xl, _ = S.frames(pos, "d_grad", (6.4,))
    xk = S.x[S.keep[pos]]
    vg = attribution.vanilla_gradient(S.f, xk)
    ig, _ = attribution.integrated_gradients(S.f, xk)
    cols = [("x", xk[:, 0], "gray"), ("|x_6.4 - x_0| (V3, d_grad)", nudge.diff_map(xl[:, 0, 0], S.x0[pos, 0]), "magma"),
            ("|vanilla gradient|", vg[:, 0], "magma"), ("|IG|", ig[:, 0], "magma")]
    fig, ax = plt.subplots(len(pos), 4, figsize=(7, 1.8 * len(pos)), squeeze=False)
    for i in range(len(pos)):
        for j, (title, ims, cm) in enumerate(cols):
            ax[i, j].imshow(ims[i].detach().cpu(), cmap=cm)
            ax[i, j].add_patch(plt.Rectangle((PATCH_POS[1] - 0.5, PATCH_POS[0] - 0.5), PATCH_SIZE, PATCH_SIZE,
                                             fill=False, ec="cyan", lw=1))
            mf = "" if j == 0 else f" mass {metrics.mass_fraction(ims[i:i + 1].detach(), PLANTED_MASK)[0]:.2f}"
            ax[i, j].set_xlabel(mf, fontsize=7)
            if i == 0:
                ax[i, j].set_title(title, fontsize=7)
            ax[i, j].set_xticks([]), ax[i, j].set_yticks([])
    fig.suptitle(f"Planted patch (cyan box), seed {seed}, positive test images", fontsize=9)
    save(fig, f"planted_maps_seed{seed}.png", ["checkpoints"])


def fig_h3(dataset, seed, dev, n_img=3):
    run = runnable(dataset, seed)
    vname = "V3-post" if "V3-post" in run else ("AE" if "AE" in run else None)
    if vname is None:
        return
    S = Setup(dataset, seed, vname, dev)
    torch.manual_seed(rx.RAND_F_SEED)
    f_rand = models.Classifier().eval().requires_grad_(False).to(dev)
    cent = torch.zeros_like(S.z0[0])
    U_r, _ = rx.directions(f_rand, S.v, S.z0, cent, S.keep.cpu(), seed)
    maps = []
    for U in (S.U, U_r):
        t = nudge.find_steps(S.v.search_render, S.z0, U["d_grad"], levels=(3.2,))
        with torch.no_grad():
            maps.append(nudge.diff_map(nudge.render_at(S.v.render, S.z0, U["d_grad"], t)[:, 0], S.x0))
    rho = metrics.rowwise_spearman(maps[0].flatten(1).cpu().numpy(), maps[1].flatten(1).cpu().numpy())
    fig, ax = plt.subplots(n_img, 3, figsize=(6, 1.9 * n_img), gridspec_kw={"width_ratios": [1, 1, 1]})
    for i in range(n_img):
        ax[i, 0].imshow(maps[0][i, 0].cpu(), cmap="magma"), ax[i, 1].imshow(maps[1][i, 0].cpu(), cmap="magma")
        ax[i, 0].set_xlabel(f"rho = {rho[i]:.2f}", fontsize=7)
        for a in ax[i, :2]:
            a.set_xticks([]), a.set_yticks([])
        ax[i, 2].axis("off")
    ax[0, 0].set_title("trained f", fontsize=8), ax[0, 1].set_title("never-trained f", fontsize=8)
    h = fig.add_subplot(1, 3, 3)
    h.hist(rho[np.isfinite(rho)], bins=30, color="tab:blue")
    h.axvline(0.3, color="red", ls="--", lw=1)
    h.set_xlabel("Spearman rho, L2 = 3.2"), h.set_title(f"{vname}, d_grad, n={int(np.isfinite(rho).sum())}", fontsize=8)
    fig.suptitle(f"H3 model randomisation, {dataset} seed {seed}", fontsize=9)
    save(fig, f"h3_{dataset}_seed{seed}.png", ["checkpoints"])


def fig_supp_paths(dataset, seed):
    """Supplementary (not pre-registered): f(x_lambda) over both sides, 12 fixed images per variant, all directions."""
    src = f"results/supp_{dataset}_seed{seed}.json"
    if not (ROOT / src).exists():
        return
    V = {v: o for v, o in json.loads((ROOT / src).read_text())["variants"].items() if "skipped" not in o}
    if not V:
        return
    fig, axes = plt.subplots(len(V), len(DIRECTIONS), figsize=(4 * len(DIRECTIONS), 2.8 * len(V)), squeeze=False)
    for i, (v, o) in enumerate(V.items()):
        for j, d in enumerate(DIRECTIONS):
            ax, fp = axes[i, j], o["figure_paths"].get(d)
            if fp:
                n = len(fp["target_side"][0])
                xs = np.concatenate([-np.linspace(1, 0, n), np.linspace(0, 1, n)[1:]])
                for tgt, away, lab in zip(fp["target_side"], fp["away_side"], fp["label"]):
                    ax.plot(xs, list(reversed(away)) + tgt[1:], lw=0.9, color="C3" if lab else "C0", alpha=0.8)
            ax.axhline(0.5, color="grey", lw=0.6, ls="--")
            ax.axvline(0, color="grey", lw=0.6)
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{v}, {d}", fontsize=9)
            if i == len(V) - 1:
                ax.set_xlabel("lambda / lambda(L2 = 6.4): away side < 0 < target side", fontsize=8)
            if j == 0:
                ax.set_ylabel("f(x_lambda)")
    fig.subplots_adjust(hspace=0.4)
    fig.suptitle(f"Supplementary, not pre-registered: f over both sides, {dataset} seed {seed} "
                 "(12 images; red = label 1, blue = label 0; d_rand: + sign on the right)", fontsize=10)
    save(fig, f"supp_paths_{dataset}_seed{seed}.png", [src])


def fig_supp_stairs(seed):
    """Supplementary (not pre-registered): V1 L2 against fine-grid step, d_grad, 6 images."""
    src = f"results/supp_planted_seed{seed}.json"
    if not (ROOT / src).exists():
        return
    o = json.loads((ROOT / src).read_text())["variants"].get("V1-requant", {})
    st = o.get("figure_stairs_d_grad")
    if not st:
        return
    fig, axes = plt.subplots(1, len(st), figsize=(5 * len(st), 3.2), squeeze=False)
    for ax, (rng, rows) in zip(axes[0], st.items()):
        for r in rows:
            ax.step(np.arange(len(r)), r, where="post", lw=0.9)
        ax.set_title(f"V1, d_grad, 0 to the V2 step for {rng.replace('to_L2_', 'L2 ')}", fontsize=9)
        ax.set_xlabel("step (201 equal steps)")
        ax.set_ylabel("L2(x_lambda - x_0)")
    fig.suptitle(f"Supplementary, not pre-registered: V1 staircase, planted seed {seed}, 6 images", fontsize=10)
    save(fig, f"supp_v1_stairs_planted_seed{seed}.png", [src])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--supp-only", action="store_true", help="only the supplementary figures (from results/supp_*.json)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    mf = FIG / "manifest.json"
    if mf.exists():
        MANIFEST.update(json.loads(mf.read_text()))
    for ds in ("pneumonia", "planted"):
        fig_supp_paths(ds, a.seed)
    fig_supp_stairs(a.seed)
    for ds in ("pneumonia", "planted") if not a.supp_only else ():
        fig_curves(ds, a.seed)
        fig_strips(ds, a.seed, dev)
        fig_paths(ds, a.seed, dev)
        fig_h3(ds, a.seed, dev)
    if not a.supp_only:
        fig_planted(a.seed, dev)
    mf.write_text(json.dumps(MANIFEST, indent=1, sort_keys=True))
    big = [p.name for p in FIG.glob("*.png") if p.stat().st_size > 1_000_000]
    assert not big, f"figures over 1 MB: {big}"
    print("wrote", len(MANIFEST), "figures")


if __name__ == "__main__":
    main()
