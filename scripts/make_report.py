"""Write docs/report.md from docs/report.template.md. Every number comes from results/*.json.

Placeholders:
  {{exp.<data>.<seed>.<path>}}   results/exp_<data>_seed<seed>.json   ({{supp...}} for results/supp_*.json)
  {{gates.<path>}} {{data.<path>}} {{verdicts.<path>}}               results/<name>.json
  {{verdict.<H>.<data>.<variant>.<direction>.<seed>}}               verdict strings from verdicts.json
  {{fig.<file>}}                                                    script and commit from figures/manifest.json
  {{include:prereg}}  {{include:tables:<heading>}}                  sections copied from docs/
A "*" segment joins all keys at that level as "a / b / c". A {value, ci} summary prints as "v [a, b]".
<!-- if:PATH -->A<!-- else -->B<!-- end --> keeps A when PATH has a non-empty value, else B (nest with if2/else2/end2).
Supplementary runs can be partial: a {{supp...}} value that is missing prints as "not finished". Any other
missing value fails.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PH = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")
IF = re.compile(r"<!-- if(\d?):(\S+) -->(.*?)<!-- else\1 -->(.*?)<!-- end\1 -->", re.S)
MISSING = "not finished"


def load_context(root=ROOT):
    ctx = {"exp": {}, "supp": {}, "verdict": {}}
    for kind in ("exp", "supp"):
        for p in sorted((root / "results").glob(f"{kind}_*_seed*.json")):
            ds, seed = re.fullmatch(rf"{kind}_(\w+)_seed(\d+)", p.stem).groups()
            ctx[kind].setdefault(ds, {})[seed] = json.loads(p.read_text())
    for name in ("gates", "data", "verdicts"):
        ctx[name] = json.loads((root / f"results/{name}.json").read_text())
    for r in ctx["verdicts"]["verdicts"]:
        node = ctx["verdict"]
        for k in (r["hypothesis"], r["dataset"], r["variant"], r["direction"]):
            node = node.setdefault(k, {})
        node[str(r["seed"])] = r["verdict"]
    ctx["fig"] = json.loads((root / "figures/manifest.json").read_text())
    return ctx


def fmt(x):
    if isinstance(x, dict) and {"value", "ci"} <= x.keys():
        return "n/a" if x["value"] is None else f"{fmt(x['value'])} [{fmt(x['ci'][0])}, {fmt(x['ci'][1])}]"
    if isinstance(x, dict) and {"script", "git"} <= x.keys():
        return f"`{x['script']}`, commit `{x['git'][:7]}`"
    if isinstance(x, bool):
        return "pass" if x else "FAIL"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"{x:.1e}" if 0 < abs(x) < 5e-4 else f"{x:.3f}"
    if x is None:
        return "n/a"
    if isinstance(x, (list, tuple)) and len(x) == 2:
        return f"[{fmt(x[0])}, {fmt(x[1])}]"
    if isinstance(x, str):
        return x
    raise ValueError(f"cannot format {type(x).__name__}")


def resolve(obj, segs, name):
    """Walk segs through obj. Keys may contain dots (greedy longest match). '*' maps over all keys."""
    i = 0
    while i < len(segs):
        if segs[i] == "*":
            if not isinstance(obj, dict):
                raise KeyError(name)
            return " / ".join(resolve(obj[k], segs[i + 1:], name) for k in sorted(obj))
        if isinstance(obj, list):
            obj, i = obj[int(segs[i])], i + 1
            continue
        for j in range(len(segs), i, -1):
            key = ".".join(segs[i:j])
            if isinstance(obj, dict) and key in obj:
                obj, i = obj[key], j
                break
        else:
            raise KeyError(f"placeholder has no value: {name}")
    return fmt(obj)


def section(path, heading, level="## "):
    """Body of the markdown section whose heading starts with `heading`, up to the next heading of that level."""
    lines, out, on = path.read_text().splitlines(), [], False
    for ln in lines:
        if ln.startswith(level):
            on = ln[len(level):].startswith(heading)
            continue
        if on:
            out.append(ln)
    if not out:
        raise KeyError(f"no section {heading!r} in {path}")
    return "\n".join(out).strip("\n")


def include(arg, root):
    if arg == "prereg":
        body = (root / "docs/prereg.md").read_text().split("\n## ", 1)[1]
        return re.sub(r"^## ", "### ", "## " + body, flags=re.M).strip("\n")
    kind, heading = arg.split(":", 1)
    if kind != "tables":
        raise KeyError(arg)
    return re.sub(r"^### ", "#### ", section(root / "docs/tables.md", heading), flags=re.M)


def fill(text, ctx, root):
    def one(m):
        name = m.group(1)
        if name.startswith("include:"):
            return include(name[len("include:"):], root)
        segs = name.split(".")
        try:
            if segs[0] not in ctx:
                raise KeyError(f"placeholder has no value: {name}")
            return resolve(ctx[segs[0]], segs[1:], name)
        except (KeyError, IndexError):
            if segs[0] == "supp":
                return MISSING
            raise

    return PH.sub(one, text)


def exists(ctx, name):
    segs = name.split(".")
    try:
        return segs[0] in ctx and bool(ctx[segs[0]]) and resolve(ctx[segs[0]], segs[1:], name) not in ("", "n/a")
    except ValueError:  # the path exists, but its value is a whole object
        return True
    except (KeyError, IndexError):
        return False


def render(text, ctx, root=ROOT):
    while IF.search(text):
        text = IF.sub(lambda m: m.group(3) if exists(ctx, m.group(2)) else m.group(4), text)
    return fill(text, ctx, root)


def main():
    text = (ROOT / "docs/report.template.md").read_text()
    try:
        out = render(text, load_context())
    except (KeyError, IndexError, ValueError) as e:
        sys.exit(f"make_report: {e}")
    (ROOT / "docs/report.md").write_text(out)
    print("wrote docs/report.md")


if __name__ == "__main__":
    main()
