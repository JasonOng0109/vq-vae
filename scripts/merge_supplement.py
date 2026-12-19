"""Join per-variant outputs of run_supplement.py --variants into one file (same keys as a single run)."""
import json
import sys
from pathlib import Path

from vqx.nudge import VARIANTS


def join(parts: list[dict]) -> dict:
    out = json.loads(json.dumps(parts[0]))
    for p in parts[1:]:
        for v, o in p["variants"].items():
            assert v not in out["variants"] or out["variants"][v] == o or "skipped" in o, v
            out["variants"].setdefault(v, o)
    if "meta" in out:
        out["meta"]["seconds_total"] = max(p["meta"]["seconds_total"] for p in parts)
        out["meta"]["note"] = "variants ran in separate processes (--variants); seconds_total is the longest"
    out["variants"] = {v: out["variants"][v] for v in VARIANTS if v in out["variants"]}
    return out


if __name__ == "__main__":
    dst, srcs = Path(sys.argv[1]), sys.argv[2:]
    dst.write_text(json.dumps(join([json.loads(Path(s).read_text()) for s in srcs]), indent=1))
    print("wrote", dst)
