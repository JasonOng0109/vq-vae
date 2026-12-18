"""Write docs/tables.md only from results/*.json. No number is typed here."""
import json
import re
from pathlib import Path

from vqx.nudge import DIRECTIONS, LEVELS, VARIANTS

ROOT = Path(__file__).resolve().parents[1]


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def s(summ):
    if not summ or summ.get("value") is None:
        return "-"
    return f"{summ['value']:.3f} [{summ['ci'][0]:.3f}, {summ['ci'][1]:.3f}]"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def pivot(rows):
    seeds = sorted({r["seed"] for r in rows})
    keys, cell = [], {}
    for r in rows:
        k = (r["hypothesis"], r["dataset"], r["variant"], r["direction"])
        if k not in cell:
            keys.append(k)
            cell[k] = {}
        cell[k][r["seed"]] = r["verdict"] + (f" ({r['basis']})" if r["basis"].startswith("gate") else "")
    keys.sort(key=lambda k: (k[0], k[1], VARIANTS.index(k[2]), DIRECTIONS.index(k[3])))
    return table(["hypothesis", "data", "variant", "direction"] + [f"seed {s}" for s in seeds],
                 [list(k) + [cell[k].get(s, "-") for s in seeds] for k in keys])


def gates_md(g):
    rows = []
    for seed, rec in sorted(g["seeds"].items()):
        for ds, r in rec.items():
            if not isinstance(r, dict) or "G1" not in r:
                continue
            g2 = "; ".join(f"{m}: agree {f3(v['agreement'])}, AUC gap {f3(v['auc_gap'])}, {'pass' if v['pass'] else 'FAIL'}"
                           for m, v in r["G2"].items())
            rows.append([seed, ds, f"{f3(r['G1']['test_auc'])} {'pass' if r['G1']['pass'] else 'FAIL'}", g2,
                         f"{f3(r['G3']['fraction'])} {'pass' if r['G3']['pass'] else 'FAIL'}",
                         "pass" if r.get("G4", {}).get("pass") else "FAIL"])
    return table(["seed", "data", "G1 AUC", "G2", "G3 perplexity / 256", "G4"], rows)


def exp_md(res):
    m = res["meta"]
    out = [f"### {m['dataset']}, seed {m['seed']} (git {m['git'][:8]}, device {m['device']}, "
           f"{m['n_test']} test images, {m['seconds_total']} s)\n"]
    V = res["variants"]
    skipped = [f"- {v}: skipped, {o['skipped']}" for v, o in V.items() if "skipped" in o]
    if skipped:
        out.append("\n".join(skipped) + "\n")
    run = [v for v in VARIANTS if "skipped" not in V[v]]
    if not run:
        return "\n".join(out)
    out.append("**Images and search.** Images = test images with a correct decision of f on x_0.\n")
    out.append(table(["variant", "n images", "agreement f(x) vs f(x_0)"] + [f"unreached pairs {d}" for d in DIRECTIONS],
                     [[v, V[v]["n_images"], f3(V[v]["agreement_decision_x_vs_x0"])]
                      + [f"{V[v]['search'][d]['unreached_pairs']} / {V[v]['search'][d]['total_pairs']}" for d in DIRECTIONS]
                      for v in run]))
    out.append("**H1.** Flip rate (95% CI), delta-p at L2 = 6.4, paired two-sided Wilcoxon against d_rand.\n")
    out.append(table(["variant", "direction", "flip rate", "delta-p at 6.4", "Wilcoxon p"],
                     [[v, d, s(V[v]["H1"][d]["flip_rate"]), s(V[v]["H1"][d]["delta_p_at_6.4"]),
                       ("-" if d == "d_rand" else f"{V[v]['H1'][d]['wilcoxon_vs_d_rand']['p']:.3g}")]
                      for v in run for d in DIRECTIONS]))
    out.append("**H1 flip-rate curve** (cumulative flip rate at each L2 level).\n")
    idx = [0, 3, 7, 11, 15]
    out.append(table(["variant", "direction"] + [f"L2 {LEVELS[i]}" for i in idx],
                     [[v, d] + [f3(V[v]["H1"][d]["flip_curve"][i]) for i in idx] for v in run for d in DIRECTIONS]))
    out.append("**V1 real L2** (mean achieved L2 on the target side at each level; V1 uses V2 steps).\n")
    if "V1-requant" in run:
        out.append(table(["direction"] + [f"L2 {LEVELS[i]}" for i in idx],
                         [[d] + [f3(V["V1-requant"]["search"][d]["achieved_l2_mean_by_level_target_side"][i]) for i in idx]
                          for d in DIRECTIONS]))
    if "H2" in V[run[0]]:
        out.append("**H2.** Mass fraction of the difference map inside the planted mask; paired difference against d_rand.\n")
        out.append(table(["variant", "direction", "mass fraction", "difference vs d_rand"],
                         [[v, d, s(V[v]["H2"][d]["mass_fraction"]), s(V[v]["H2"][d].get("diff_vs_d_rand"))]
                          for v in run for d in DIRECTIONS]))
        a = res.get("attribution")
        if a:
            out.append(f"Pixel attributions of f on x ({a['n_images']} images). IG completeness: mean absolute error "
                       f"{a['integrated_gradients']['completeness_abs_error_mean']:.2e}, median relative error "
                       f"{a['integrated_gradients']['completeness_rel_error_median']:.2e}.\n")
            out.append(table(["method", "mass fraction"],
                             [["vanilla gradient", s(a["vanilla_gradient"]["mass_fraction"])],
                              ["Integrated Gradients (black, 32 steps)", s(a["integrated_gradients"]["mass_fraction"])]]))
    out.append("**H3.** Median Spearman correlation of difference maps at L2 = 3.2, trained f against never-trained f.\n")
    out.append(table(["variant", "direction", "median Spearman", "n undefined"],
                     [[v, d, s(V[v]["H3"][d]["median_spearman"]), V[v]["H3"][d]["n_undefined_constant_map"]]
                      for v in run for d in DIRECTIONS]))
    out.append("**H4.** Path of f(x_lambda) over 21 equal steps between L2 = 6.4 on each side.\n")
    out.append(table(["variant", "direction", "paths", "excluded", "mean abs Spearman", "fraction monotone",
                      "distinct images (median)", "consecutive identical"],
                     [[v, d, h["n_paths"], h["n_excluded_unreached"], f3(h.get("mean_abs_spearman")),
                       f3(h.get("fraction_monotone")), f3(h.get("distinct_images_median")),
                       f3(h.get("fraction_consecutive_identical"))]
                      for v in run for d in DIRECTIONS for h in [V[v]["H4"][d]]]))
    out.append("**H5.** Ratio of median re-encode L2 at the flip point to the median for real test images.\n")
    out.append(table(["variant", "direction", "ratio", "n flipped", "median flip", "median real"],
                     [[v, d, s(h["ratio"]), h["ratio"]["n"], f3(h["median_flip"]), f3(h["median_real"])]
                      for v in run for d in DIRECTIONS for h in [V[v]["H5"][d]]]))
    return "\n".join(out)


def main():
    R = ROOT / "results"
    md = ["# Tables\n", "Generated by `scripts/make_tables.py` from `results/*.json`. Do not edit by hand.\n"]
    md += ["## Gates (`results/gates.json`)\n", gates_md(json.loads((R / "gates.json").read_text()))]
    if (R / "data.json").exists():
        cb = json.loads((R / "data.json").read_text())["class_balance"]
        md += ["## Class balance (`results/data.json`)\n",
               table(["data", "split", "n", "negative", "positive"],
                     [[ds, sp, c["n"], c["negative"], c["positive"]] for ds, x in cb.items() for sp, c in x.items()])]
    if (R / "verdicts.json").exists():
        vj = json.loads((R / "verdicts.json").read_text())
        md += ["## Verdicts (`results/verdicts.json`)\n", "Headline (real data, V3-post, d_grad):\n",
               table(["hypothesis", "verdict", "basis"],
                     [[h, x["verdict"], x["basis"]] for h, x in vj["headline_V3-post_d_grad_pneumonia"].items()]),
               "Predictions made before the run:\n",
               table(["prediction", "result"], [[k, x["result"]] for k, x in vj["predictions"].items()]),
               "Main metrics per seed and the mean over seeds (the mean is descriptive; verdicts are per seed):\n",
               table(["data", "variant", "direction", "metric", "seed 0", "seed 1", "seed 2", "mean"],
                     [[r["dataset"], r["variant"], r["direction"], r["metric"]]
                      + [f3(r["per_seed"].get(str(k))) for k in (0, 1, 2)] + [f3(r["mean"])]
                      for r in sorted(vj.get("across_seeds", []), key=lambda r: (r["metric"], r["dataset"],
                                      VARIANTS.index(r["variant"]), DIRECTIONS.index(r["direction"])))]),
               "All verdicts, one column per seed (the basis of each verdict is in `results/verdicts.json`):\n",
               pivot(vj["verdicts"])]
    md.append("## Experiments (`results/exp_<data>_seed<k>.json`)\n")
    for p in sorted(R.glob("exp_*_seed*.json"), key=lambda p: re.sub(r"\d+", lambda m: m.group().zfill(3), p.name)):
        res = json.loads(p.read_text())
        if not res["meta"]["n_images_arg"]:
            md.append(exp_md(res))
    (ROOT / "docs/tables.md").write_text("\n".join(md))
    print("wrote docs/tables.md")


if __name__ == "__main__":
    main()
