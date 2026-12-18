"""Fill every video placeholder from results/*.json. Writes video/build/values.json.

  uv run python video/fill.py [--results results] [--out video/build/values.json]

Sources (keys confirmed against scripts/run_experiments.py and scripts/make_verdicts.py
on origin/exp/hypotheses at d2adcff):
  results/gates.json                 thresholds, seeds.<k>.{pneumonia,planted}.G1..G4
  results/verdicts.json              headline_V3-post_d_grad_pneumonia, predictions, verdicts[]
  results/exp_<data>_seed<k>.json    variants.<V>.H1..H5, attribution (dev subsets are refused)
  results/supp_planted_seed<k>.json  variants.V1-requant.V1_fine_grid.d_grad.to_L2_0.4 (not pre-registered;
                                     keys from scripts/run_supplement.py on origin/fix/audit at f7c9386)

A missing file, key or placeholder stops the script with an error. No value is typed by hand.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import narration as nr  # noqa: E402

SEEDS = ("0", "1", "2")
NA = "n/a"


def span(values: list, fmt, unit: str = "") -> str:
    """One value if all seeds give the same text, else 'low to high'."""
    if any(v is None for v in values):
        return "not defined" if all(v is None for v in values) else "MIXED: not defined in some seeds"
    lo, hi = fmt(min(values)), fmt(max(values))
    return (lo if lo == hi else f"{lo} to {hi}") + unit


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


PCT = " percent"


def num(x: float) -> str:
    return f"{x:.3f}"


def passes(flags: list[bool]) -> str:
    k, n = sum(flags), len(flags)
    head = "PASS" if k == n else "FAIL" if k == 0 else "MIXED"
    return f"{head}, {k} of {n} seeds"


def agree(verdicts: list[str], short: bool = False) -> str:
    """One verdict if all seeds agree. Else each verdict with its seeds (short: majority and its count)."""
    if not verdicts:
        raise KeyError("no verdict rows")
    if len(set(verdicts)) == 1:
        return verdicts[0]
    seeds = {}
    for s, x in enumerate(verdicts):
        seeds.setdefault(x, []).append(str(s))
    if short:
        top = max(seeds, key=lambda x: len(seeds[x]))
        return f"{top}, {len(seeds[top])} of {len(verdicts)}"
    return "; ".join(f"{x} in seed{'s' if len(ss) > 1 else ''} {' and '.join(ss)}" for x, ss in seeds.items())


def gate_values(gates: dict) -> dict:
    seeds = [gates["seeds"][s] for s in SEEDS]
    real, syn = [s["pneumonia"] for s in seeds], [s["planted"] for s in seeds]
    v = {"G1.auc": span([r["G1"]["test_auc"] for r in real], num),
         "G2.threshold": f"{100 * gates['thresholds']['G2_agreement']:.0f} percent"}
    for m, _ in nr.GATE_MODELS:
        recs = [r["G2"][m] for r in (syn if m.endswith("_syn") else real)]
        v[f"G2.{m}_agreement"] = span([x["agreement"] for x in recs], pct, PCT)
        v[f"G2.{m}_result"] = passes([x["pass"] for x in recs])
    v |= {"G1.real": passes([r["G1"]["pass"] for r in real]), "G1.ae_real": NA,
          "G1.vq_planted": passes([r["G1"]["pass"] for r in syn]),
          "G2.real": v["G2.vqvae_result"], "G2.ae_real": v["G2.ae_result"], "G2.vq_planted": v["G2.vqvae_syn_result"],
          "G3.real": passes([r["G3"]["pass"] for r in real]), "G3.ae_real": NA,
          "G3.vq_planted": passes([r["G3"]["pass"] for r in syn]),
          "G4.real": passes([r["G4"]["pass"] for r in real]), "G4.ae_real": passes([r["G4"]["pass"] for r in real]),
          "G4.vq_planted": passes([r["G4"]["pass"] for r in syn])}
    return v


def verdict_values(ver: dict) -> dict:
    rows = sorted(ver["verdicts"], key=lambda r: r["seed"])

    def pick(h, data, variant, short=False):
        return agree([r["verdict"] for r in rows if r["hypothesis"] == h and r["dataset"] == data
                      and r["variant"] == variant and r["direction"] == "d_grad"], short)

    head = ver["headline_V3-post_d_grad_pneumonia"]
    hv = [head[h]["verdict"] for h in ("H1", "H3", "H5")]
    h2 = [r["verdict"] for r in rows if r["hypothesis"] == "H2" and r["direction"] == "d_grad"]
    v = {"H.headlines": f"all three {hv[0]}" if len(set(hv)) == 1
         else ", ".join(f"{h} {x}" for h, x in zip(("H1", "H3", "H5"), hv)),
         "H1.rand_max": f"{100 * ver['thresholds']['H1_rand_max']:.0f} percent",
         "H1.ae_verdict": pick("H1", "pneumonia", "AE"), "H5.ae_verdict": pick("H5", "pneumonia", "AE"),
         "H2.verdict": pick("H2", "planted", "V3-post"),
         "H2.verdict_all": f"{h2[0]}, for every variant and seed" if len(set(h2)) == 1 else agree(h2)}
    for h in ("H1", "H3", "H5"):
        v |= {f"{h}.real": head[h]["verdict"], f"{h}.ae_real": pick(h, "pneumonia", "AE", True),
              f"{h}.vq_planted": pick(h, "planted", "V3-post", True)}
    v |= {"H2.real": "planted data only", "H2.ae_real": NA, "H2.vq_planted": pick("H2", "planted", "V3-post", True),
          "H4.real": "no pass mark", "H4.ae_real": "no pass mark", "H4.vq_planted": "no pass mark"}
    return v


def exp_values(exps: dict) -> dict:
    """exps[(data, seed)] = parsed results/exp_<data>_seed<seed>.json"""
    def get(data, variant, path):
        out = []
        for s in SEEDS:
            o = exps[(data, s)]["variants"][variant]
            if "skipped" in o:
                raise KeyError(f"{data} seed {s} {variant} was skipped: {o['skipped']}")
            for k in path:
                o = o[k]
            out.append(o)
        return out

    return {"H1.ae_flip_grad": span(get("pneumonia", "AE", ["H1", "d_grad", "flip_rate", "value"]), pct, PCT),
            "H1.ae_flip_rand": span(get("pneumonia", "AE", ["H1", "d_rand", "flip_rate", "value"]), pct, PCT),
            "H2.mass_grad": span(get("planted", "V3-post", ["H2", "d_grad", "mass_fraction", "value"]), num),
            "H2.mass_rand": span(get("planted", "V3-post", ["H2", "d_rand", "mass_fraction", "value"]), num),
            "H3.ae_median_grad": span(get("pneumonia", "AE", ["H3", "d_grad", "median_spearman", "value"]), num),
            "H3.vq_median_grad": span(get("planted", "V3-post", ["H3", "d_grad", "median_spearman", "value"]), num),
            "H2.vg_mass": span([exps[("planted", s)]["attribution"]["vanilla_gradient"]["mass_fraction"]["value"]
                                for s in SEEDS], num),
            "H2.ig_mass": span([exps[("planted", s)]["attribution"]["integrated_gradients"]["mass_fraction"]["value"]
                                for s in SEEDS], num)}


def supp_values(results: Path) -> dict:
    """V1 fine grid (NOT pre-registered) from results/supp_planted_seed<k>.json, the seeds that exist."""
    recs, seeds = [], []
    for s in SEEDS:
        path = results / f"supp_planted_seed{s}.json"
        v1 = json.loads(path.read_text())["variants"].get("V1-requant", {}) if path.exists() else {}
        if "V1_fine_grid" in v1:  # the merged supplement (37771ac) has no V1 run for planted seed 0
            recs.append(v1["V1_fine_grid"]["d_grad"]["to_L2_0.4"])
            seeds.append(str(s))
    if not recs:
        return {}
    return {"S.v1_identical": span([r["fraction_consecutive_identical"]["value"] for r in recs], num),
            "S.v1_first_change": span([r["first_change_step_median"] for r in recs], lambda x: f"{x:g}"),
            "S.seeds": ("seed " if len(seeds) == 1 else "seeds ") + " and ".join(seeds)}


def load_exps(results: Path) -> dict:
    exps = {}
    for data in ("pneumonia", "planted"):
        for s in SEEDS:
            path = results / f"exp_{data}_seed{s}.json"
            res = json.loads(path.read_text())
            if res["meta"]["n_images_arg"]:
                raise ValueError(f"{path} is a dev subset (n_images_arg set); it is not a result")
            exps[(data, s)] = res
    return exps


def check_complete(values: dict, needed: set[str]) -> None:
    missing = sorted(needed - set(values))
    if missing:
        raise KeyError(f"placeholders with no value: {missing}")


def build(results: Path) -> dict:
    values = gate_values(json.loads((results / "gates.json").read_text()))
    values |= verdict_values(json.loads((results / "verdicts.json").read_text()))
    values |= exp_values(load_exps(results))
    values |= supp_values(results)
    scenes, _ = nr.load()
    check_complete(values, nr.all_placeholders(scenes))
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=HERE.parent / "results")
    ap.add_argument("--out", type=Path, default=HERE / "build" / "values.json")
    a = ap.parse_args()
    values = build(a.results)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(values, indent=1, sort_keys=True))
    print(f"wrote {a.out}: {len(values)} values")


if __name__ == "__main__":
    main()
