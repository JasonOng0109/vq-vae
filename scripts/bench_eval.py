"""Time the evaluation (scripts/run_experiments.py) on the old code and on the current code,
and compare every numeric result.

The old code is taken from a git ref (default: the baseline commit of the speed task) with
`git archive`, so the old path stays callable without a copy in the tree.

Usage: scripts/bench_eval.py --dataset planted --seed 0 [--device cpu] [--n-images N]
         [--old-json PATH --old-seconds S]   reuse an earlier old run instead of running it
         [--md docs/bench.md]                 append the printed report to this file
         [--new-args "--jobs 4"]              extra arguments for the new run
Prints old time, new time, factor, the max absolute difference over all numeric leaves
(old vs new) and, for a full run, the max difference against the committed results/*.json.
Ignored fields: meta.git, meta.device, meta.seconds_total, variants.*.seconds.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_REF = "8a451ad"  # origin/overnight when the speed task started
IGNORE = {("meta", "git"), ("meta", "device"), ("meta", "seconds_total")}


def leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (i,))
    else:
        yield path, obj


def ignored(path):
    return path[:2] in IGNORE or (len(path) == 3 and path[0] == "variants" and path[2] == "seconds")


def compare(a, b):
    """Max |a - b| over numeric leaves, and a list of structural or non-numeric mismatches."""
    la = {p: v for p, v in leaves(a) if not ignored(p)}
    lb = {p: v for p, v in leaves(b) if not ignored(p)}
    bad = [f"missing {p}" for p in la.keys() ^ lb.keys()]
    worst, where = 0.0, None
    for p in la.keys() & lb.keys():
        x, y = la[p], lb[p]
        if isinstance(x, (int, float)) and not isinstance(x, bool) and isinstance(y, (int, float)):
            if math.isnan(x) and math.isnan(y):
                continue
            d = abs(x - y)
            if d > worst:
                worst, where = d, p
        elif x != y:
            bad.append(f"{p}: {x!r} != {y!r}")
    return worst, where, bad


def run(script_root, src, args, out, extra=()):
    env = dict(os.environ, PYTHONPATH=str(src))
    cmd = [sys.executable, str(script_root / "scripts/run_experiments.py"), "--dataset", args.dataset,
           "--seed", str(args.seed), "--device", args.device, "--n-images", str(args.n_images), "--out", str(out), *extra]
    t = time.time()
    subprocess.run(cmd, env=env, check=True, cwd=script_root, stdout=subprocess.DEVNULL)
    return time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-images", type=int, default=0)
    ap.add_argument("--old-ref", default=BASELINE_REF)
    ap.add_argument("--old-json")
    ap.add_argument("--old-seconds", type=float)
    ap.add_argument("--old-device", default="cpu")
    ap.add_argument("--md")
    ap.add_argument("--new-args", default="", help='extra arguments for the new run, e.g. "--jobs 4"')
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="bench_eval_"))
    if a.old_json:
        old_json, t_old, old_how = Path(a.old_json), a.old_seconds, f"reused {a.old_json}"
    else:
        old_root = tmp / "old"
        old_root.mkdir()
        tar = subprocess.run(["git", "archive", a.old_ref, "src", "scripts", "results/gates.json"],
                             cwd=ROOT, check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(old_root)], input=tar, check=True)
        old_json = tmp / "old.json"
        dev, a.device = a.device, a.old_device
        t_old = run(old_root, old_root / "src", a, old_json)
        a.device, old_how = dev, f"git {a.old_ref}, device {a.old_device}"
    new_json = tmp / "new.json"
    data_json = ROOT / "results/data.json"
    keep = data_json.read_bytes() if data_json.exists() else None
    t_new = run(ROOT, ROOT / "src", a, new_json, a.new_args.split())
    if keep is not None:  # run_experiments rewrites it with the new git hash; the bench must not
        data_json.write_bytes(keep)
    old, new = json.loads(old_json.read_text()), json.loads(new_json.read_text())
    worst, where, bad = compare(old, new)
    lines = [f"bench_eval: dataset {a.dataset}, seed {a.seed}, n_images {a.n_images or 'all'}, "
             f"new device {a.device} {a.new_args}, old: {old_how}",
             f"old time  {t_old:.1f} s", f"new time  {t_new:.1f} s", f"factor    {t_old / t_new:.2f}x",
             f"max |old - new| over numeric leaves: {worst:.3g} at {where}",
             f"non-numeric or structural mismatches: {len(bad)}"]
    lines += [f"  {b}" for b in bad[:10]]
    committed = ROOT / f"results/exp_{a.dataset}_seed{a.seed}.json"
    if not a.n_images and committed.exists():
        w2, where2, bad2 = compare(json.loads(committed.read_text()), new)
        lines.append(f"max |committed - new|: {w2:.3g} at {where2}; mismatches: {len(bad2)}")
        lines += [f"  {b}" for b in bad2[:10]]
    print("\n".join(lines))
    if a.md:
        with open(a.md, "a") as fh:
            fh.write("\n```\n$ uv run python scripts/bench_eval.py " + " ".join(sys.argv[1:]) + "\n"
                     + "\n".join(lines) + "\n```\n")


if __name__ == "__main__":
    main()
