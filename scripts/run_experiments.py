"""H1-H5 for one dataset and one seed (docs/prereg.md section 7).

Writes results/exp_<dataset>_seed<k>.json and results/data.json.
Reads results/gates.json: a model that fails a gate gets {"skipped": reason} and no numbers.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from scipy.stats import wilcoxon

from vqx import attribution, metrics, models, nudge
from vqx.data import PLANTED_MASK, SPLITS, load_split
from vqx.nudge import DIRECTIONS, LEVELS, VARIANTS
from vqx.train import git_hash

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"pneumonia": ("f", "vqvae", "ae"), "planted": ("f_syn", "vqvae_syn", "ae_syn")}
RAND_F_SEED = 777  # seed of the never-trained classifier for H3
I64, I32 = LEVELS.index(6.4), LEVELS.index(3.2)
H4_STEPS = 21


def gate_status(dataset: str, seed: int) -> dict:
    """Reason to skip each variant, or None when its gates pass."""
    rec = json.loads((ROOT / "results/gates.json").read_text())["seeds"].get(str(seed), {}).get(dataset)
    if rec is None:
        return {v: "no gate record for this seed" for v in VARIANTS}
    _, vn, an = NAMES[dataset]
    out = {}
    for v in VARIANTS:
        why = []
        if not rec["G1"]["pass"]:
            why.append("gate G1 failed")
        if not rec["G2"][an if v == "AE" else vn]["pass"]:
            why.append("gate G2 failed")
        if v != "AE" and not rec["G3"]["pass"]:
            why.append("gate G3 failed")
        if not rec.get("G4", {"pass": True})["pass"]:
            why.append("gate G4 failed")
        out[v] = "; ".join(why) or None
    return out


def data_balance() -> dict:
    out = {}
    for ds in NAMES:
        out[ds] = {}
        for s in SPLITS:
            _, y = load_split(ds, s)
            out[ds][s] = {"n": int(len(y)), "negative": int((y == 0).sum()), "positive": int((y == 1).sum())}
    return out


def directions(f, v, z0, cent, idx, seed):
    """Unit directions; d_grad and d_centroid point to the target side of f's decision on x_0."""
    with torch.no_grad():
        p0 = f.prob(nudge.batched(v.render, z0))
    s = nudge.target_sign(p0).view(-1, 1, 1, 1)
    g = nudge.grad_direction(f, v, z0)
    r = nudge.rand_direction(g, [100_000 * seed + int(i) for i in idx])
    u = {"d_grad": s * nudge.unit(g), "d_centroid": s * nudge.unit(cent.expand_as(z0)), "d_rand": nudge.unit(r)}
    return u, g.flatten(1).norm(dim=1)


@torch.no_grad()
def measure(f, v, z0, x0, u, t):
    xl = nudge.render_at(v.render, z0, u, t)
    l2 = (xl - x0[:, None]).flatten(2).norm(dim=2)
    p = nudge.batched(f.prob, xl.flatten(0, 1)).view(t.shape)
    return xl, l2, p


@torch.no_grad()
def image_at_level(v, z0, Rd, u, level):
    """v.render(z0 + t u) at the step t where L2 = level (search on v.search_render).
    An image whose u equals the u of an earlier search (either side) takes that image; the
    others are searched. Both give the same bits (the search for one level equals the same
    column of the search for all levels)."""
    i = LEVELS.index(level)
    out = torch.empty(len(z0), *Rd["+"]["x"].shape[2:], device=z0.device, dtype=Rd["+"]["x"].dtype)
    todo = torch.ones(len(z0), dtype=torch.bool, device=z0.device)
    for sd in "+-":
        same = todo & (u == Rd[sd]["u"]).flatten(1).all(1)
        out[same] = Rd[sd]["x"][same, i]
        todo &= ~same
    k = torch.nonzero(todo).squeeze(1)
    if len(k):
        t, _, xs = nudge.search(v.search_render, z0[k], u[k], levels=(level,))
        out[k] = xs[:, 0] if v.name != "V1-requant" else nudge.render_at(v.render, z0[k], u[k], t)[:, 0]
    return out


def first_flip(flips):
    """Index of the first flipped level, or -1."""
    any_ = flips.any(1)
    return torch.where(any_, flips.float().argmax(1), torch.full_like(any_, -1, dtype=torch.long))


def run_variant(vname, f, f_rand, model, x, y, xtr, ytr, seed, dataset, dev):
    v = nudge.Variant(vname, model)
    lv = torch.tensor(LEVELS, device=dev)
    with torch.no_grad():
        z_all = nudge.batched(v.latent, x, 256)
        x0_all = nudge.batched(v.render, z_all, 256)
        p0_all = nudge.batched(f.prob, x0_all, 256)
        px = nudge.batched(f.prob, x, 256)
        real_re = nudge.l2(nudge.batched(v.reencode, x, 256), x).cpu().numpy()
    dec0 = p0_all >= 0.5
    keep = torch.nonzero(dec0.long() == y).squeeze(1)
    z0, x0, p0 = z_all[keep], x0_all[keep], p0_all[keep]
    s0 = nudge.target_sign(p0)
    cent = nudge.centroid_direction(v, xtr, ytr, split="train")
    U, gnorm = directions(f, v, z0, cent, keep.cpu(), seed)
    out = {"n_test": int(len(x)), "n_images": int(len(keep)),
           "agreement_decision_x_vs_x0": float((dec0 == (px >= 0.5)).float().mean()),
           "d_grad_norm_zero": int((gnorm == 0).sum()), "search": {}, "H1": {}, "H3": {}, "H4": {}, "H5": {}}
    R = {}  # per direction and side: t, l2, p, reached, flips
    for d in DIRECTIONS:
        R[d] = {}
        for side, sg in (("+", 1.0), ("-", -1.0)):
            u = sg * U[d]
            t, l2s, xs = nudge.search(v.search_render, z0, u)
            if vname == "V1-requant":  # the search render has no quantizer: render the images again
                xl, l2, p = measure(f, v, z0, x0, u, t)
            else:  # search render == render: the search images are the images at t
                xl, l2 = xs, l2s
                # same batches of BS as measure(): f is not batch-invariant (see tests/test_fast_search.py)
                p = nudge.batched(f.prob, xl.flatten(0, 1)).view(t.shape)
            del xs
            reached = (l2s - lv).abs() <= nudge.TOL * lv
            flips = ((p >= 0.5) != dec0[keep][:, None]) & reached
            R[d][side] = {"u": u, "t": t, "l2": l2, "p": p, "reached": reached, "flips": flips, "ff": first_flip(flips),
                          "x": xl}
        both = R[d]["+"]["reached"].numel() * 2
        out["search"][d] = {
            "unreached_pairs": int(sum((~R[d][sd]["reached"]).sum() for sd in "+-")), "total_pairs": int(both),
            "achieved_l2_mean_by_level_target_side": R[d]["+"]["l2"].mean(0).tolist()}
    if vname == "V1-requant":
        out["search"]["note"] = ("d_grad for V1 is the straight-through estimate (gradient at Q(z_e)). "
                                 "V1 steps come from the V2 (no quantizer) render along V1's own direction; "
                                 "achieved_l2 is the real L2 after quantization.")

    # H1
    dp = {}
    for d in DIRECTIONS:
        sides = "+-" if d == "d_rand" else "+"
        flip_any = torch.stack([R[d][sd]["flips"].any(1) for sd in sides]).any(0)
        cum = torch.stack([torch.stack([R[d][sd]["flips"][:, :j + 1].any(1) for sd in sides]).any(0).float().mean()
                           for j in range(len(LEVELS))])
        dps = torch.stack([s0 * (R[d][sd]["p"][:, I64] - p0) for sd in sides]).max(0).values
        dp[d] = dps.cpu().numpy()
        out["H1"][d] = {"flip_rate": metrics.summary(flip_any.float().cpu().numpy()),
                        "flip_curve": cum.cpu().tolist(), "delta_p_at_6.4": metrics.summary(dp[d])}
    for d in ("d_grad", "d_centroid"):
        diff = dp[d] - dp["d_rand"]
        if np.all(diff == 0):
            w = {"statistic": None, "p": 1.0, "note": "all paired differences are 0"}
        else:
            res = metrics.wilcoxon64(dp[d], dp["d_rand"])
            w = {"statistic": float(res.statistic), "p": float(res.pvalue)}
        out["H1"][d]["wilcoxon_vs_d_rand"] = w
    out["H1"]["d_rand"]["note"] = "d_rand: both signs; a flip with either sign counts; delta-p is the larger of the two signs."

    # H3: maps at L2 = 3.2, trained f against a never-trained f
    U_r, _ = directions(f_rand, v, z0, cent, keep.cpu(), seed)
    for d in DIRECTIONS:
        m_tr = nudge.diff_map(R[d]["+"]["x"][:, I32], x0)
        m_r = nudge.diff_map(image_at_level(v, z0, R[d], U_r[d], 3.2), x0)
        rho = metrics.rowwise_spearman(m_tr.flatten(1).cpu().numpy(), m_r.flatten(1).cpu().numpy())
        ok = np.isfinite(rho)
        out["H3"][d] = {"median_spearman": metrics.summary(rho[ok], stat=np.median),
                        "n_undefined_constant_map": int((~ok).sum())}
    out["H3"]["note"] = "d_rand uses the + sign for both models (same seed per image)."

    # H4: 21 equal steps between the two steps that give L2 = 6.4 on each side
    for d in DIRECTIONS:
        ok = R[d]["+"]["reached"][:, I64] & R[d]["-"]["reached"][:, I64]
        k = torch.nonzero(ok).squeeze(1)
        rec = {"n_paths": int(len(k)), "n_excluded_unreached": int((~ok).sum())}
        if len(k):
            frac = torch.linspace(0, 1, H4_STEPS, device=dev)
            tp, tm = R[d]["+"]["t"][k, I64], R[d]["-"]["t"][k, I64]
            ts = -tm[:, None] + frac[None] * (tp + tm)[:, None]
            xp, _, pp = measure(f, v, z0[k], x0[k], U[d][k], ts)
            pp = pp.cpu().numpy()
            rho = metrics.rowwise_spearman(pp, np.tile(np.arange(H4_STEPS), (len(k), 1)))
            distinct = np.array([len(torch.unique(xp[i].flatten(1), dim=0)) for i in range(len(k))])
            same_step = (xp[:, 1:] == xp[:, :-1]).flatten(2).all(2).float().mean(1).cpu().numpy()
            fin = np.isfinite(rho)
            rec.update({"mean_abs_spearman": float(np.abs(rho[fin]).mean()) if fin.any() else None,
                        "n_constant_path": int((~fin).sum()),
                        "fraction_monotone": float(metrics.monotone(pp).mean()),
                        "distinct_images_median": float(np.median(distinct)),
                        "distinct_images_mean": float(distinct.mean()),
                        "fraction_consecutive_identical": float(same_step.mean())})
            del xp
        out["H4"][d] = rec

    # H5: re-encode at the flip point; flipped images only
    med_real = float(np.median(real_re))
    for d in DIRECTIONS:
        sides = "+-" if d == "d_rand" else "+"
        ff = torch.stack([R[d][sd]["ff"] for sd in sides])  # (S, n)
        ffm = torch.where(ff >= 0, ff, 10_000)
        side_i = ffm.argmin(0)  # earliest flip; tie -> +
        lvl = ffm.min(0).values
        k = torch.nonzero(lvl < 10_000).squeeze(1)
        vals = np.array([])
        if len(k):
            xl = torch.stack([R[d][sides[int(si)]]["x"][i, lvl[i]] for si, i in zip(side_i[k], k)])
            with torch.no_grad():
                vals = nudge.l2(nudge.batched(v.reencode, xl, 256), xl).cpu().numpy()
        out["H5"][d] = {"ratio": metrics.ratio_of_medians(vals, real_re),
                        "median_flip": float(np.median(vals)) if len(vals) else None, "median_real": med_real}

    if dataset == "planted":
        out["H2"] = {}
        mass = {}
        for d in DIRECTIONS:
            sides = "+-" if d == "d_rand" else "+"
            per = []
            for sd in sides:
                r = R[d][sd]
                lvl = torch.where(r["ff"] >= 0, r["ff"], I64)
                xl = r["x"][torch.arange(len(lvl), device=lvl.device), lvl]
                per.append(metrics.mass_fraction(nudge.diff_map(xl, x0), PLANTED_MASK))
            mass[d] = np.max(per, axis=0)
            out["H2"][d] = {"mass_fraction": metrics.summary(mass[d])}
        for d in ("d_grad", "d_centroid"):
            out["H2"][d]["diff_vs_d_rand"] = metrics.summary(mass[d] - mass["d_rand"])
        out["H2"]["note"] = "Map at the flip point, or at L2 = 6.4 with no flip. d_rand: the larger mass of the two signs."
    return out, R, keep


def run_attribution(f, x, y):
    with torch.no_grad():
        keep = torch.nonzero((f.prob(x) >= 0.5).long() == y).squeeze(1)
    xk = x[keep]
    vg = attribution.vanilla_gradient(f, xk)
    ig, err = attribution.integrated_gradients(f, xk, steps=32)
    with torch.no_grad():
        gap = (f.prob(xk) - f.prob(torch.zeros_like(xk))).abs()
    return {"n_images": int(len(keep)),
            "vanilla_gradient": {"mass_fraction": metrics.summary(metrics.mass_fraction(vg, PLANTED_MASK))},
            "integrated_gradients": {"mass_fraction": metrics.summary(metrics.mass_fraction(ig, PLANTED_MASK)),
                                     "completeness_abs_error_mean": float(err.mean()),
                                     "completeness_abs_error_max": float(err.max()),
                                     "completeness_rel_error_median": float((err / gap.clamp_min(1e-12)).median()),
                                     "steps": 32, "baseline": "black (zeros)"}}


def inputs(dataset, seed, n_images, dev, need_f=True):
    """Test and train data, f and the never-trained f. Same RNG order in every process."""
    torch.manual_seed(seed)
    x, y = load_split(dataset, "test")
    if n_images:
        x, y = x[:n_images], y[:n_images]
    xtr, ytr = load_split(dataset, "train")
    x, y, xtr, ytr = x.to(dev), y.to(dev), xtr.to(dev), ytr.to(dev)
    f = models.load(NAMES[dataset][0], seed).to(dev) if need_f else None
    torch.manual_seed(RAND_F_SEED)
    f_rand = models.Classifier().eval().requires_grad_(False).to(dev)  # never trained
    return x, y, xtr, ytr, f, f_rand


def one_variant(vname, dataset, seed, n_images, device, threads=0):
    """One variant from saved checkpoints. Runs alone in a worker process with --jobs > 1;
    CPU results do not depend on the thread count (tests/test_fast_search.py)."""
    if threads:
        torch.set_num_threads(threads)
    dev = torch.device(device)
    x, y, xtr, ytr, f, f_rand = inputs(dataset, seed, n_images, dev)
    _, vn, an = NAMES[dataset]
    model = models.load(an if vname == "AE" else vn, seed).to(dev)
    t0 = time.time()
    out, _, _ = run_variant(vname, f, f_rand, model, x, y, xtr, ytr, seed, dataset, dev)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(NAMES), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-images", type=int, default=0, help="dev only: first N test images (0 = all)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=1, help="CPU only: variants in parallel processes (same results)")
    ap.add_argument("--threads", type=int, default=2, help="torch threads per process when --jobs > 1")
    a = ap.parse_args()
    t_start = time.time()
    dev = torch.device(a.device)
    fn, vn, an = NAMES[a.dataset]
    gates = gate_status(a.dataset, a.seed)
    has_f = not (gates["V1-requant"] == "no gate record for this seed" and gates["AE"] == "no gate record for this seed")
    x, y, _, _, f, _ = inputs(a.dataset, a.seed, a.n_images, dev, need_f=has_f)
    res = {"meta": {"git": git_hash(), "dataset": a.dataset, "seed": a.seed, "device": a.device,
                    "n_test": int(len(x)), "n_images_arg": a.n_images, "levels": list(LEVELS), "tol": nudge.TOL,
                    "grid": [float(nudge.GRID[0]), float(nudge.GRID[-1]), len(nudge.GRID)], "bisection_iters": nudge.ITERS,
                    "n_boot": metrics.N_BOOT, "rand_f_seed": RAND_F_SEED, "models": [fn, vn, an]},
           "gates": gates, "variants": {}}
    todo = [v for v in VARIANTS if not gates[v]]
    jobs = min(a.jobs, len(todo)) if a.device == "cpu" else 1  # one MPS job at a time
    if jobs > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as ex:
            futs = {v: ex.submit(one_variant, v, a.dataset, a.seed, a.n_images, a.device, a.threads) for v in todo}
            done = {v: fu.result() for v, fu in futs.items()}
    for vname in VARIANTS:
        if gates[vname]:
            res["variants"][vname] = {"skipped": gates[vname]}
            continue
        out = done[vname] if jobs > 1 else one_variant(vname, a.dataset, a.seed, a.n_images, a.device)
        res["variants"][vname] = out
        print(vname, out["seconds"], "s", flush=True)
    if a.dataset == "planted" and f is not None:
        res["attribution"] = run_attribution(f, x, y)
    res["meta"]["seconds_total"] = round(time.time() - t_start, 1)
    path = Path(a.out) if a.out else ROOT / f"results/exp_{a.dataset}_seed{a.seed}.json"
    path.write_text(json.dumps(res, indent=1))
    if not a.n_images:  # full run only
        (ROOT / "results/data.json").write_text(json.dumps({"git": git_hash(), "class_balance": data_balance()}, indent=1))
    print("wrote", path, res["meta"]["seconds_total"], "s")


if __name__ == "__main__":
    main()
