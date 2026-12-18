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


def fp(p):
    """p value; a small p in scientific notation, never printed as 0."""
    if p is None:
        return "-"
    if p == 0:
        return "< 1e-300"
    return f"{p:.2e}" if p < 1e-3 else f"{p:.3g}"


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
                       ("-" if d == "d_rand" else fp(V[v]['H1'][d]['wilcoxon_vs_d_rand']['p']))]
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


def sn(summ):
    return "-" if not summ or summ.get("value") is None else f"{s(summ)} (n {summ['n']})"


def supp_md(res):
    m = res["meta"]
    cls = ("label 0 (patch absent)", "label 1 (patch present)") if m["dataset"] == "planted" else ("label 0", "label 1")
    out = [f"### {m['dataset']}, seed {m['seed']} (git {m['git'][:8]}, device {m['device']}, {m['seconds_total']} s)\n"]
    V = res["variants"]
    skipped = [f"- {v}: skipped, {o['skipped']}" for v, o in V.items() if "skipped" in o]
    skipped += [f"- {v}: MISSING, the run did not finish in the time box" for v in VARIANTS if v not in V]
    if skipped:
        out.append("\n".join(skipped) + "\n")
    run = [v for v in VARIANTS if v in V and "skipped" not in V[v]]
    if not run:
        return "\n".join(out)
    out.append("**S1. H1 flip rate per true class** (same flip rule as H1; 95% bootstrap interval; n images).\n")
    out.append(table(["variant", "direction", cls[0], cls[1], "all (check)"],
                     [[v, d, sn(r["0"]), sn(r["1"]), f3(r["all_check"])]
                      for v in run for d in DIRECTIONS for r in [V[v]["flip_rate_by_class"][d]]]))
    if any("V1_fine_grid" in V[v] for v in run):
        g = V["V1-requant"]["V1_fine_grid"]
        out.append(f"**S2. V1 on a fine grid** ({g['d_grad']['to_L2_0.4']['steps']} equal steps from 0 to the step that "
                   "gives L2 = 0.4 or 6.4 for the V2 render, target side; consecutive V1 decodes).\n")
        out.append(table(["direction", "range", "images", "consecutive identical (mean)", "first change step (median)",
                          "no change", "distinct images (median)"],
                         [[d, rng.replace("to_L2_", "0 to L2 "), r["n_images"], s(r["fraction_consecutive_identical"]),
                           f3(r["first_change_step_median"]), r["n_no_change"], f3(r["distinct_images_median"])]
                          for d in DIRECTIONS for rng, r in g[d].items()]))
    out.append("**S3. H3 split by sign agreement** (median Spearman at L2 = 3.2; same sign = the target side under the "
               "trained f equals the target side under the never-trained f).\n")
    out.append(table(["variant", "direction", "same sign", "different sign", "all (check)"],
                     [[v, d, sn(r["same_sign"]), sn(r["different_sign"]), f3(r["all_check"])]
                      for v in run for d in DIRECTIONS for r in [V[v]["H3_split"][d]]]))
    out.append("Never-trained f, probability range over the test images (x_0): "
               + "; ".join(f"{v} [{V[v]['never_trained_f']['prob_min_all_test']:.4f}, "
                           f"{V[v]['never_trained_f']['prob_max_all_test']:.4f}]" for v in run) + ".\n")
    out.append("**S4. H4 on the target side only** (21 equal steps from 0 to the step for L2 = 6.4) and the median f at "
               "L2 = 6.4 for images that flipped on the target side.\n")
    out.append(table(["variant", "direction", "paths", "fraction monotone", "mean abs Spearman",
                      "f at 6.4, flipped (median)", f"same, {cls[0]}", f"same, {cls[1]}"],
                     [[v, d, h["n_paths"], f3(h.get("fraction_monotone")), f3(h.get("mean_abs_spearman")),
                       f3(h["f_at_6.4_flipped_median"])]
                      + [f"{f3(h['f_at_6.4_flipped_median_by_class'][c])} (n {h['n_flipped_by_class'][c]})" for c in "01"]
                      for v in run for d in DIRECTIONS for h in [V[v]["H4_target_side"][d]]]))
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
    supp = sorted(R.glob("supp_*_seed*.json"), key=lambda p: re.sub(r"\d+", lambda m: m.group().zfill(3), p.name))
    supp = [json.loads(p.read_text()) for p in supp]
    supp = [r for r in supp if not r["meta"]["n_images_arg"]]
    if supp:
        md += ["## Supplementary analysis (not pre-registered, descriptive, no verdict)\n",
               "Source: `results/supp_<data>_seed<k>.json` from `scripts/run_supplement.py`. This section was added after "
               "the Phase 4 review (`docs/review.md`). It has no threshold and no verdict. It does not change any "
               "pre-registered result above.\n"]
        md += [supp_md(r) for r in supp]
    have = {(r["meta"]["dataset"], r["meta"]["seed"]) for r in supp}
    miss = [f"- {ds}, seed {k}: MISSING, the run did not finish in the time box" for ds in ("pneumonia", "planted")
            for k in (0, 1, 2) if (ds, k) not in have]
    if supp and miss:
        md += ["### Missing supplementary runs\n", "\n".join(miss) + "\n"]
    (ROOT / "docs/tables.md").write_text("\n".join(md))
    print("wrote docs/tables.md")


if __name__ == "__main__":
    main()
