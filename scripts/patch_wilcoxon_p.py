"""Replace only the Wilcoxon p values in results/exp_*.json with those of a rerun (float64 fix, docs/buglog.md).

The rerun is the run_variant output that run_supplement.py writes with --rerun-out. The script stops when any
other numeric leaf of a variant differs (the field `seconds` is run time and is ignored).
Usage: patch_wilcoxon_p.py RERUN_DIR [--write]
"""
import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE = {"seconds"}


def leaves(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, path + (k,))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, path + (i,))
    else:
        yield path, o


def patch(old: dict, new: dict):
    """Copy of old with new p values; list of (variant, path, old p, new p) that changed."""
    out, changed = copy.deepcopy(old), []
    for vname, ov in old["variants"].items():
        if "skipped" in ov:
            assert vname not in new["variants"] or "skipped" in new["variants"][vname], vname
            continue
        if vname not in new["variants"]:
            changed.append((vname, "not rerun, p not changed", None, None))
            continue
        a = {p: x for p, x in leaves(ov) if p[-1] not in IGNORE}
        b = {p: x for p, x in leaves(new["variants"][vname]) if p[-1] not in IGNORE}
        assert a.keys() == b.keys(), (vname, a.keys() ^ b.keys())
        for p, x in a.items():
            if len(p) >= 2 and p[-2] == "wilcoxon_vs_d_rand" and p[-1] == "p":
                if x != b[p]:
                    node = out["variants"][vname]
                    for k in p[:-1]:
                        node = node[k]
                    node["p"] = b[p]
                    changed.append((vname, ".".join(map(str, p)), x, b[p]))
            else:
                assert x == b[p], (vname, p, x, b[p])
    return out, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rerun_dir")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    for f in sorted((ROOT / "results").glob("exp_*_seed*.json")):
        old = json.loads(f.read_text())
        rr = Path(a.rerun_dir) / f.name.replace("exp_", "rerun_")
        if old["meta"]["n_images_arg"] or not rr.exists():
            print(f.name, "no rerun, not changed")
            continue
        out, changed = patch(old, json.loads(rr.read_text()))
        n = sum(1 for v in old["variants"].values() if "skipped" not in v for _ in leaves(v))
        print(f"{f.name}: {n} numeric leaves compared; all identical except {len(changed)} p values")
        for c in changed:
            print("  ", *c)
        if a.write:
            f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
