"""Verdicts from results/exp_*.json and results/gates.json, by the prereg thresholds. Writes results/verdicts.json."""
import json
import re
from pathlib import Path

from vqx.metrics import combine, judge
from vqx.nudge import DIRECTIONS, VARIANTS
from vqx.train import git_hash

ROOT = Path(__file__).resolve().parents[1]
FLIP_MIN, RAND_MAX, P_MAX, MASS_MIN, RHO_MAX, H5_MAX = 0.5, 0.1, 0.01, 0.5, 0.3, 2.0
SEEDS = (0, 1, 2)


def ci(c):
    return "-" if c is None else f"[{c[0]:.3f}, {c[1]:.3f}]"


def h1(o, d):
    if d == "d_rand":
        return "CONTROL", "d_rand is the control of H1"
    a, r = o["H1"][d]["flip_rate"], o["H1"]["d_rand"]["flip_rate"]
    p = o["H1"][d]["wilcoxon_vs_d_rand"]["p"]
    parts = [judge(a["value"], a["ci"], FLIP_MIN, "ge"), judge(r["value"], r["ci"], RAND_MAX, "le"),
             "SUPPORTED" if p < P_MAX else "NOT SUPPORTED"]
    return combine(parts), f"flip {a['value']:.3f} {ci(a['ci'])}, d_rand flip {r['value']:.3f} {ci(r['ci'])}, p {p:.3g}"


def h2(o, d):
    if d == "d_rand":
        return "CONTROL", "d_rand is the reference of H2"
    m, diff = o["H2"][d]["mass_fraction"], o["H2"][d]["diff_vs_d_rand"]
    parts = [judge(m["value"], m["ci"], MASS_MIN, "ge"), judge(diff["value"], diff["ci"], 0.0, "gt")]
    return combine(parts), f"mass {m['value']:.3f} {ci(m['ci'])}, diff vs d_rand {diff['value']:.3f} {ci(diff['ci'])}"


def h3(o, d):
    s = o["H3"][d]["median_spearman"]
    if s["value"] is None:
        return "INCONCLUSIVE", "no defined Spearman value"
    return judge(s["value"], s["ci"], RHO_MAX, "lt"), f"median rho {s['value']:.3f} {ci(s['ci'])}"


def h5(o, d):
    s = o["H5"][d]["ratio"]
    if s["value"] is None:
        return "INCONCLUSIVE", "no flipped images"
    return judge(s["value"], s["ci"], H5_MAX, "le"), f"ratio {s['value']:.3f} {ci(s['ci'])} (n={s['n']})"


METRICS = {  # name -> path in a variant record (value of a summary, or a plain number)
    "H1 flip rate": ("H1", "flip_rate"), "H1 delta-p at 6.4": ("H1", "delta_p_at_6.4"),
    "H2 mass fraction": ("H2", "mass_fraction"), "H3 median Spearman": ("H3", "median_spearman"),
    "H4 mean abs Spearman": ("H4", "mean_abs_spearman"), "H4 fraction monotone": ("H4", "fraction_monotone"),
    "H5 ratio": ("H5", "ratio")}


def across_seeds():
    """Per-seed value and the mean over the seeds that have a value. Verdicts stay per seed."""
    vals = {}
    for path in sorted((ROOT / "results").glob("exp_*_seed*.json")):
        res = json.loads(path.read_text())
        if res["meta"]["n_images_arg"]:
            continue
        for v, o in res["variants"].items():
            if "skipped" in o:
                continue
            for d in DIRECTIONS:
                for name, (h, key) in METRICS.items():
                    if h not in o:
                        continue
                    x = o[h][d].get(key)
                    x = x.get("value") if isinstance(x, dict) else x
                    vals.setdefault((res["meta"]["dataset"], v, d, name), {})[res["meta"]["seed"]] = x
    out = []
    for (ds, v, d, name), per in vals.items():
        got = [x for x in per.values() if x is not None]
        out.append({"dataset": ds, "variant": v, "direction": d, "metric": name,
                    "per_seed": {str(k): per[k] for k in sorted(per)},
                    "mean": sum(got) / len(got) if got else None, "n_seeds": len(got)})
    return out


def g2_passes(gates, seed):
    rec = gates["seeds"].get(str(seed), {}).get("pneumonia")
    return bool(rec and rec["G2"]["vqvae"]["pass"])


def main():
    gates = json.loads((ROOT / "results/gates.json").read_text())
    rows = []
    for path in sorted((ROOT / "results").glob("exp_*_seed*.json")):
        ds, seed = re.match(r"exp_(\w+)_seed(\d+)\.json", path.name).groups()
        res = json.loads(path.read_text())
        if res["meta"]["n_images_arg"]:
            continue  # a dev subset is never judged
        for v in VARIANTS:
            o = res["variants"][v]
            hyps = {"H1": h1, "H3": h3, "H5": h5} | ({"H2": h2} if ds == "planted" else {})
            for h, fn in hyps.items():
                for d in DIRECTIONS:
                    if "skipped" in o:
                        verdict, why = "INCONCLUSIVE", o["skipped"]
                    else:
                        verdict, why = fn(o, d)
                    rows.append({"hypothesis": h, "dataset": ds, "variant": v, "direction": d, "seed": int(seed),
                                 "verdict": verdict, "basis": why})
    n_g2 = sum(g2_passes(gates, s) for s in SEEDS)
    headline = {}
    for h in ("H1", "H3", "H5"):
        if n_g2 < 2:
            headline[h] = {"verdict": "INCONCLUSIVE",
                           "basis": f"{n_g2} of 3 seeds pass G2 for the real-data VQ-VAE (rule in docs/decisions.md)"}
            continue
        vs = [r["verdict"] for r in rows if r["hypothesis"] == h and r["dataset"] == "pneumonia"
              and r["variant"] == "V3-post" and r["direction"] == "d_grad" and g2_passes(gates, r["seed"])]
        same = len(set(vs)) == 1
        headline[h] = {"verdict": vs[0] if same and vs else "INCONCLUSIVE",
                       "basis": f"{n_g2} of 3 seeds pass G2; verdicts on those seeds: {vs}"}
    cent = [r for r in rows if r["hypothesis"] == "H3" and r["direction"] == "d_centroid" and r["verdict"] != "INCONCLUSIVE"]
    all_cent = [r for r in rows if r["hypothesis"] == "H3" and r["direction"] == "d_centroid"]
    counts = {k: sum(r["verdict"] == k for r in all_cent) for k in ("NOT SUPPORTED", "SUPPORTED", "INCONCLUSIVE")}
    p1 = ("held" if cent and all(r["verdict"] == "NOT SUPPORTED" for r in cent)
          else "wrong" if cent and all(r["verdict"] == "SUPPORTED" for r in cent) else "mixed or untested")
    p1 += f" (H3 verdicts for d_centroid: {counts}; INCONCLUSIVE rows do not count)"
    v1 = []
    for path in sorted((ROOT / "results").glob("exp_*_seed*.json")):
        res = json.loads(path.read_text())
        o = res["variants"]["V1-requant"]
        if res["meta"]["n_images_arg"] or "skipped" in o:
            continue
        for d in DIRECTIONS:
            h4 = o["H4"][d]
            v1.append({"dataset": res["meta"]["dataset"], "seed": res["meta"]["seed"], "direction": d,
                       "distinct_images_median": h4.get("distinct_images_median"),
                       "fraction_consecutive_identical": h4.get("fraction_consecutive_identical")})
    flat = [r for r in v1 if r["distinct_images_median"] is not None]
    p2 = ("untested" if not flat else "held" if all(r["distinct_images_median"] < 21 for r in flat)
          else "wrong" if all(r["distinct_images_median"] == 21 for r in flat) else "mixed")
    out = {"git": git_hash(), "thresholds": {"H1_flip_min": FLIP_MIN, "H1_rand_max": RAND_MAX, "H1_p_max": P_MAX,
                                              "H2_mass_min": MASS_MIN, "H3_rho_max": RHO_MAX, "H5_ratio_max": H5_MAX},
           "headline_V3-post_d_grad_pneumonia": headline,
           "predictions": {
               "d_centroid_fails_H3": {"result": p1, "verdicts": [{k: r[k] for k in ("dataset", "variant", "seed", "verdict")} for r in cent]},
               "V1_piecewise_constant": {"result": p2, "rule": "held if the median number of distinct images on a 21-step H4 path is < 21",
                                         "paths": v1}},
           "verdicts": rows, "across_seeds": across_seeds()}
    (ROOT / "results/verdicts.json").write_text(json.dumps(out, indent=1))
    print("wrote results/verdicts.json", len(rows), "rows; headline", {h: x["verdict"] for h, x in headline.items()},
          "predictions", p1, p2)


if __name__ == "__main__":
    main()
