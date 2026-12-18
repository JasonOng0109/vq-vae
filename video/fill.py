"""Fill every video placeholder from results/*.json. Writes video/build/values.json.

  uv run python video/fill.py [--results results] [--out video/build/values.json]

Sources (keys confirmed against scripts/run_experiments.py and scripts/make_verdicts.py
on origin/exp/hypotheses at d2adcff):
  results/gates.json                 thresholds, seeds.<k>.{pneumonia,planted}.G1..G4
  results/verdicts.json              headline_V3-post_d_grad_pneumonia, predictions, verdicts[]
  results/exp_<data>_seed<k>.json    variants.<V>.H1..H5 (dev subsets with meta.n_images_arg are ignored)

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


def agree(verdicts: list[str]) -> str:
    if not verdicts:
        raise KeyError("no verdict rows")
    if len(set(verdicts)) == 1:
        return verdicts[0]
    return "MIXED: " + ", ".join(verdicts)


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


PREDICTION_PHRASE = {"held": "held", "wrong": "was wrong", "mixed or untested": "gave mixed or no results",
                     "mixed": "gave mixed results", "untested": "was not tested"}


def verdict_values(ver: dict) -> dict:
    rows = ver["verdicts"]

    def pick(h, data, variant):
        return agree([r["verdict"] for r in sorted(rows, key=lambda r: r["seed"]) if r["hypothesis"] == h
                      and r["dataset"] == data and r["variant"] == variant and r["direction"] == "d_grad"])

    head = ver["headline_V3-post_d_grad_pneumonia"]
    pred = ver["predictions"]
    v1 = [p["distinct_images_median"] for p in pred["V1_piecewise_constant"]["paths"]
          if p["dataset"] == "planted" and p["direction"] == "d_grad"]
    if not v1:
        raise KeyError("no V1-requant planted d_grad path in predictions.V1_piecewise_constant")
    hv = [head[h]["verdict"] for h in ("H1", "H3", "H5")]
    v = {"H.headlines": f"all three {hv[0]}" if len(set(hv)) == 1
         else ", ".join(f"{h} {x}" for h, x in zip(("H1", "H3", "H5"), hv))}
    v |= {"H1.ae_verdict": pick("H1", "pneumonia", "AE"), "H5.ae_verdict": pick("H5", "pneumonia", "AE"),
          "H2.verdict": pick("H2", "planted", "V3-post"),
          "H4.v1_distinct": span(v1, lambda x: f"{x:g}"),
          "H3.centroid_prediction": PREDICTION_PHRASE[pred["d_centroid_fails_H3"]["result"]]}
    for h in ("H1", "H3", "H5"):
        v |= {f"{h}.real": head[h]["verdict"], f"{h}.ae_real": pick(h, "pneumonia", "AE"),
              f"{h}.vq_planted": pick(h, "planted", "V3-post")}
    v |= {"H2.real": "planted data only", "H2.ae_real": NA, "H2.vq_planted": v["H2.verdict"],
          "H4.real": "no pass mark", "H4.ae_real": "no pass mark",
          "H4.vq_planted": "V1 staircase " + pred["V1_piecewise_constant"]["result"]}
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
            "H3.vq_median_grad": span(get("planted", "V3-post", ["H3", "d_grad", "median_spearman", "value"]), num)}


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
