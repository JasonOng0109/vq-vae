"""Supplementary analysis for one dataset and one seed. NOT pre-registered, descriptive, no verdict, no threshold.

Writes results/supp_<dataset>_seed<k>.json. Uses run_experiments.run_variant unchanged (same images, directions,
steps and gate check), then adds:
  1. H1 flip rate per true class;  2. V1 snap-back on a fine grid (planted, V1 only);
  3. H3 split by sign agreement of trained and never-trained f;  4. H4 on the target side only.
The run_variant output (with the float64 Wilcoxon p) goes to --rerun-out for scripts/patch_wilcoxon_p.py.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as rx  # noqa: E402

from vqx import metrics, models, nudge, supplement  # noqa: E402
from vqx.data import load_split  # noqa: E402
from vqx.nudge import DIRECTIONS, LEVELS, VARIANTS  # noqa: E402
from vqx.train import git_hash  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FINE_STEPS = 201
H4_STEPS = 21
N_FIG_PATHS, N_FIG_STAIRS = 12, 6
FINE_LEVELS = (0.4, 6.4)


def med(v):
    v = np.asarray(v, dtype=float)
    return float(np.median(v)) if len(v) else None


def fine_grid(v, z0, R, d, li):
    """V1 decodes on FINE_STEPS equal steps from 0 to the V2 step for LEVELS[li], target (+) side."""
    ok = R[d]["+"]["reached"][:, li]
    k = torch.nonzero(ok).squeeze(1)
    frac = torch.linspace(0, 1, FINE_STEPS, device=z0.device)
    acc = {"identical_fraction": [], "first_change": [], "distinct": []}
    stairs = []
    for i in range(0, len(k), nudge.CHUNK):
        kk = k[i:i + nudge.CHUNK]
        ts = frac[None] * R[d]["+"]["t"][kk, li][:, None]
        xs = nudge.render_at(v.render, z0[kk], R[d]["+"]["u"][kk], ts)
        st = supplement.staircase_stats(xs)
        for key in acc:
            acc[key].append(st[key])
        if len(stairs) < N_FIG_STAIRS:
            l2 = (xs - xs[:, :1]).flatten(2).norm(dim=2)
            stairs += l2[:N_FIG_STAIRS - len(stairs)].cpu().tolist()
        del xs
    a = {key: np.concatenate(val) if val else np.array([]) for key, val in acc.items()}
    return {"n_images": int(len(k)), "n_excluded_unreached": int((~ok).sum()),
            "fraction_consecutive_identical": metrics.summary(a["identical_fraction"]),
            "first_change_step_median": med(a["first_change"]),
            "n_no_change": int((a["first_change"] == FINE_STEPS).sum()),
            "distinct_images_median": med(a["distinct"]),
            "steps": FINE_STEPS}, stairs


def supp_variant(vname, f, f_rand, model, x, y, xtr, ytr, seed, dataset, dev):
    out, R, keep = rx.run_variant(vname, f, f_rand, model, x, y, xtr, ytr, seed, dataset, dev)
    v = nudge.Variant(vname, model)
    with torch.no_grad():  # same calls as run_variant, so the same z0, x0, p0
        z_all = nudge.batched(v.latent, x, 256)
        x0_all = nudge.batched(v.render, z_all, 256)
        p0_all = nudge.batched(f.prob, x0_all, 256)
        pr_all = nudge.batched(f_rand.prob, x0_all, 256)
    z0, x0, p0, pr = z_all[keep], x0_all[keep], p0_all[keep], pr_all[keep]
    yk = y[keep].cpu().numpy()
    s = {"n_images": int(len(keep)), "class_n": {str(c): int((yk == c).sum()) for c in (0, 1)},
         "flip_rate_by_class": {}, "H3_split": {}, "H4_target_side": {}}

    # 1. H1 flip rate per true class (same flip rule as H1: d_rand counts either sign)
    for d in DIRECTIONS:
        sides = "+-" if d == "d_rand" else "+"
        flip_any = torch.stack([R[d][sd]["flips"].any(1) for sd in sides]).any(0).cpu().numpy()
        s["flip_rate_by_class"][d] = supplement.per_class_rate(flip_any, yk)
        s["flip_rate_by_class"][d]["all_check"] = float(flip_any.mean())

    # 3. H3 split by sign agreement (target side of trained f against that of never-trained f)
    cent = nudge.centroid_direction(v, xtr, ytr, split="train")
    U_r, _ = rx.directions(f_rand, v, z0, cent, keep.cpu(), seed)
    same = (nudge.target_sign(p0) == nudge.target_sign(pr)).cpu().numpy()
    for d in DIRECTIONS:
        t_tr = R[d]["+"]["t"][:, rx.I32:rx.I32 + 1]
        m_tr = nudge.diff_map(nudge.render_at(v.render, z0, R[d]["+"]["u"], t_tr)[:, 0], x0)
        t_r = nudge.find_steps(v.search_render, z0, U_r[d], levels=(3.2,))
        m_r = nudge.diff_map(nudge.render_at(v.render, z0, U_r[d], t_r)[:, 0], x0)
        rho = metrics.rowwise_spearman(m_tr.flatten(1).cpu().numpy(), m_r.flatten(1).cpu().numpy())
        s["H3_split"][d] = supplement.split_median(rho, same)
        s["H3_split"][d]["all_check"] = med(rho[np.isfinite(rho)])
    s["never_trained_f"] = {"prob_min_images": float(pr.min()), "prob_max_images": float(pr.max()),
                            "prob_min_all_test": float(pr_all.min()), "prob_max_all_test": float(pr_all.max()),
                            "n_same_sign": int(same.sum()), "n_different_sign": int((~same).sum())}

    # 4. H4 on the target side only; f at L2 = 6.4 for images that flipped (target side)
    frac = torch.linspace(0, 1, H4_STEPS, device=dev)
    fig_paths = {}
    for d in DIRECTIONS:
        r = R[d]["+"]
        k = torch.nonzero(r["reached"][:, rx.I64]).squeeze(1)
        rec = {"n_paths": int(len(k)), "n_excluded_unreached": int(len(keep) - len(k))}
        if len(k):
            _, _, pp = rx.measure(f, v, z0[k], x0[k], r["u"][k], frac[None] * r["t"][k, rx.I64][:, None])
            pp = pp.cpu().numpy()
            rho = metrics.rowwise_spearman(pp, np.tile(np.arange(H4_STEPS), (len(k), 1)))
            fin = np.isfinite(rho)
            rec.update({"fraction_monotone": float(metrics.monotone(pp).mean()),
                        "mean_abs_spearman": float(np.abs(rho[fin]).mean()) if fin.any() else None,
                        "n_constant_path": int((~fin).sum())})
        fl = r["flips"].any(1).cpu().numpy()
        f64 = r["p"][:, rx.I64].cpu().numpy()
        okf = fl & r["reached"][:, rx.I64].cpu().numpy()
        rec["f_at_6.4_flipped_median"] = med(f64[okf])
        rec["f_at_6.4_flipped_median_by_class"] = {str(c): med(f64[okf & (yk == c)]) for c in (0, 1)}
        rec["n_flipped_by_class"] = {str(c): int((okf & (yk == c)).sum()) for c in (0, 1)}
        s["H4_target_side"][d] = rec
        # figure data: f over both sides (away side = '-' of d_grad/d_centroid), first N images reached on both
        both = torch.nonzero(r["reached"][:, rx.I64] & R[d]["-"]["reached"][:, rx.I64]).squeeze(1)[:N_FIG_PATHS]
        if len(both):
            side = {}
            for sd in "+-":
                rr = R[d][sd]
                _, _, pq = rx.measure(f, v, z0[both], x0[both], rr["u"][both], frac[None] * rr["t"][both, rx.I64][:, None])
                side[sd] = pq.cpu().tolist()
            fig_paths[d] = {"image_index": keep[both].cpu().tolist(), "label": yk[both.cpu().numpy()].tolist(),
                            "target_side": side["+"], "away_side": side["-"]}
    s["figure_paths"] = fig_paths

    # 2. V1 snap-back on a fine grid (planted data only)
    if vname == "V1-requant" and dataset == "planted":
        s["V1_fine_grid"], stairs = {}, {}
        for d in DIRECTIONS:
            s["V1_fine_grid"][d] = {}
            for lvl in FINE_LEVELS:
                rec, st = fine_grid(v, z0, R, d, LEVELS.index(lvl))
                s["V1_fine_grid"][d][f"to_L2_{lvl}"] = rec
                if d == "d_grad":
                    stairs[f"to_L2_{lvl}"] = st
        s["figure_stairs_d_grad"] = stairs
    return out, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(rx.NAMES), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--n-images", type=int, default=0, help="dev only: first N test images (0 = all)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), help="subset of variants (one process each)")
    ap.add_argument("--rerun-out", default=None, help="where to write the run_variant output (outside git)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    t_start = time.time()
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    fn, vn, an = rx.NAMES[a.dataset]
    gates = rx.gate_status(a.dataset, a.seed)
    x, y = load_split(a.dataset, "test")
    if a.n_images:
        x, y = x[:a.n_images], y[:a.n_images]
    xtr, ytr = load_split(a.dataset, "train")
    x, y, xtr, ytr = x.to(dev), y.to(dev), xtr.to(dev), ytr.to(dev)
    meta = {"git": git_hash(), "dataset": a.dataset, "seed": a.seed, "device": a.device, "n_test": int(len(x)),
            "n_images_arg": a.n_images, "status": "supplementary: NOT pre-registered, descriptive, no verdict",
            "fine_steps": FINE_STEPS, "h4_steps": H4_STEPS, "n_boot": metrics.N_BOOT}
    res, rerun = {"meta": meta, "gates": gates, "variants": {}}, {"variants": {}}
    f = None if all(gates.values()) else models.load(fn, a.seed).to(dev)
    torch.manual_seed(rx.RAND_F_SEED)
    f_rand = models.Classifier().eval().requires_grad_(False).to(dev)  # never trained, as in run_experiments
    for vname in VARIANTS:
        if gates[vname]:
            res["variants"][vname] = {"skipped": gates[vname]}
            continue
        if vname not in a.variants:
            continue
        model = models.load(an if vname == "AE" else vn, a.seed).to(dev)
        t0 = time.time()
        out, s = supp_variant(vname, f, f_rand, model, x, y, xtr, ytr, a.seed, a.dataset, dev)
        s["seconds"] = round(time.time() - t0, 1)
        res["variants"][vname], rerun["variants"][vname] = s, out
        print(vname, s["seconds"], "s", flush=True)
    meta["seconds_total"] = round(time.time() - t_start, 1)
    path = Path(a.out) if a.out else ROOT / f"results/supp_{a.dataset}_seed{a.seed}.json"
    path.write_text(json.dumps(res, indent=1))
    if a.rerun_out:
        Path(a.rerun_out).write_text(json.dumps(rerun, indent=1))
    print("wrote", path, meta["seconds_total"], "s")


if __name__ == "__main__":
    main()
