"""Fast checks of the video scaffold. No rendering."""

import sys
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video"))
import narration as nr  # noqa: E402

SCENES, LISTED = nr.load()
LINES = [line for s in SCENES for line in s.lines]
CONTENT_ORDER = ["question", "parts", "toy", "snap", "gates", "frames", "planted", "sanity", "verdict"]


def test_scenes_in_guide_order():
    assert [s.name for s in SCENES] == CONTENT_ORDER
    assert [s.number for s in SCENES] == list(range(1, len(SCENES) + 1))


def test_every_scene_names_a_source():
    assert all(s.source for s in SCENES)


def test_every_line_has_at_most_20_words():
    long = [line for line in LINES if nr.word_count(line) > nr.MAX_WORDS]
    assert not long


def test_total_length_is_3_to_4_minutes():
    # Kokoro at speed 1.0 read the filled script at 2.25 words per second (numbers are slow); at KOKORO_SPEED 1.15
    # that is about 2.6. Estimate with long filled values at 2.5 words per second.
    values = {p: "00.0 to 00.0 percent" for p in nr.all_placeholders(SCENES)}
    lay = nr.layout({s.name: [nr.line_seconds(nr.fill(x, values), wps=2.5) for x in s.lines] for s in SCENES})
    seconds = sum(t["duration"] for t in lay.values())
    assert 180 <= seconds <= 240, seconds


def test_placeholders_used_equal_placeholders_listed():
    used = {p for line in LINES for p in nr.placeholders_in(line)}
    assert used <= set(LISTED)
    assert set(LISTED) | set(nr.SCREEN_KEYS) == nr.all_placeholders(SCENES)
    assert len(LISTED) == len(set(LISTED))


def test_no_result_typed_by_hand():
    verdicts = ("SUPPORTED", "INCONCLUSIVE")
    assert not [line for line in LINES if any(v in line for v in verdicts)]


def test_fill_replaces_every_placeholder():
    values = {p: "X" for p in nr.all_placeholders(SCENES)}
    for line in LINES:
        assert "{{" not in nr.fill(line, values)


@given(st.lists(st.floats(min_value=0.0, max_value=30.0), max_size=50),
       st.floats(min_value=0.0, max_value=2.0))
def test_timings_are_monotone_and_do_not_overlap(durations, gap):
    spans = nr.timings(durations, gap=gap)
    assert len(spans) == len(durations)
    for (s, e), d in zip(spans, durations):
        assert e >= s and abs((e - s) - d) < 1e-9
    for (_, e1), (s2, _) in zip(spans, spans[1:]):
        assert s2 >= e1


@given(st.dictionaries(st.sampled_from(CONTENT_ORDER),
                       st.lists(st.floats(min_value=0.1, max_value=20.0), min_size=1, max_size=15),
                       min_size=1))
def test_layout_scenes_follow_each_other_and_lines_stay_inside(durations):
    lay = nr.layout(durations)
    end = 0.0
    for name in durations:
        t = lay[name]
        assert abs(t["offset"] - end) < 1e-9
        assert all(0 <= s <= e <= t["duration"] for s, e in t["spans"])
        end = t["offset"] + t["duration"]


def test_subtitle_rows_fit_the_box():
    import build
    from PIL import ImageFont

    font = ImageFont.truetype(build.FONT, build.FONT_SIZE)
    for line in LINES:
        rows = build.wrap(line, font)
        assert " ".join(rows) == " ".join(line.split())
        assert all(font.getlength(r) <= build.MAX_TEXT_W for r in rows)
        assert len(rows) <= 2


def test_every_scene_has_a_scene_class():
    import build

    assert list(build.SCENE_CLASS) == CONTENT_ORDER
    assert build.SCAFFOLD == CONTENT_ORDER[:4]


def test_every_subtitle_line_fits_its_rows():
    import build
    from PIL import ImageFont

    font = ImageFont.truetype(build.FONT, build.FONT_SIZE)
    values = {p: "NOT SUPPORTED in seeds 1 and 2" if p.endswith("verdict") else "all three INCONCLUSIVE"
              if p.endswith("headlines") else "gave mixed or no results"
              if p.endswith("prediction") else "00.0 to 00.0 percent" for p in LISTED}
    # A line with a result value may take 2 rows (one subtitle, one line at a time); other lines take 1.
    assert [x for x in LINES if len(build.wrap(nr.fill(x, values), font)) > (2 if nr.placeholders_in(x) else 1)] == []


# ---------- gates story and fill.py ----------

import json  # noqa: E402

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_no_vqvae_frames_on_real_xrays():
    with pytest.raises(ValueError):
        nr.frame_label("VQ-VAE", "real")
    assert nr.frame_label("AE", "real") == "AE, real chest X-ray"
    assert nr.frame_label("VQ-VAE", "planted") == "VQ-VAE, planted data"


def test_check_complete_fails_loudly():
    import fill

    with pytest.raises(KeyError, match="H9.x"):
        fill.check_complete({"H1.a": "1"}, {"H1.a", "H9.x"})


def _fake_results(tmp_path, n_images_arg=None):
    """gates.json is the real file; verdicts and experiments are synthetic, with the keys of exp/hypotheses."""
    (tmp_path / "gates.json").write_text((ROOT / "results" / "gates.json").read_text())
    rows = [{"hypothesis": h, "dataset": ds, "variant": v, "direction": "d_grad", "seed": s, "verdict": "INCONCLUSIVE"}
            for h in ("H1", "H2", "H3", "H5") for ds, v in (("pneumonia", "AE"), ("planted", "V3-post"))
            for s in (0, 1, 2)]
    ver = {"thresholds": {"H1_rand_max": 0.1}, "headline_V3-post_d_grad_pneumonia": {h: {"verdict": "INCONCLUSIVE"} for h in ("H1", "H3", "H5")},
           "predictions": {"d_centroid_fails_H3": {"result": "mixed or untested"},
                           "V1_piecewise_constant": {"result": "untested", "paths": [
                               {"dataset": "planted", "seed": s, "direction": "d_grad", "distinct_images_median": 5.0}
                               for s in (0, 1, 2)]}},
           "verdicts": rows}
    (tmp_path / "verdicts.json").write_text(json.dumps(ver))
    s = {"value": 0.25, "ci": [0.2, 0.3], "n": 10}
    hyp = {"H1": {d: {"flip_rate": s} for d in ("d_grad", "d_rand")},
           "H2": {d: {"mass_fraction": s} for d in ("d_grad", "d_rand")},
           "H3": {d: {"median_spearman": s} for d in ("d_grad", "d_rand")}}
    for ds in ("pneumonia", "planted"):
        for k in range(3):
            res = {"meta": {"n_images_arg": n_images_arg},
                   "variants": {"AE": hyp, "V3-post": hyp, "V1-requant": {"skipped": "G2"}},
                   "attribution": {m: {"mass_fraction": s} for m in ("vanilla_gradient", "integrated_gradients")}}
            (tmp_path / f"exp_{ds}_seed{k}.json").write_text(json.dumps(res))
    fine = {"fraction_consecutive_identical": s, "first_change_step_median": 5.5}
    supp = {"variants": {"V1-requant": {"V1_fine_grid": {"d_grad": {"to_L2_0.4": fine}}}}}
    (tmp_path / "supp_planted_seed0.json").write_text(json.dumps(supp))
    (tmp_path / "supp_planted_seed1.json").write_text(json.dumps({"variants": {"AE": {}}}))  # no V1 run: skipped
    return tmp_path


def test_fill_gives_a_value_for_every_placeholder(tmp_path):
    import fill

    values = fill.build(_fake_results(tmp_path))
    assert nr.all_placeholders(SCENES) <= set(values)
    assert values["H1.ae_flip_grad"] == "25.0 percent"
    for line in LINES:
        assert "{{" not in nr.fill(line, values)


def test_fill_rejects_dev_subsets(tmp_path):
    import fill

    with pytest.raises(ValueError, match="dev subset"):
        fill.build(_fake_results(tmp_path, n_images_arg=8))


@given(st.lists(st.floats(min_value=0, max_value=1), min_size=1, max_size=3))
def test_span_is_one_value_or_low_to_high(xs):
    import fill

    out = fill.span(xs, fill.num)
    assert out == fill.num(min(xs)) or out == f"{fill.num(min(xs))} to {fill.num(max(xs))}"


@given(st.integers(0, 5000), st.integers(1, 3000), st.integers(0, 5000))
@settings(max_examples=50, deadline=None)
def test_trim_keeps_the_loud_part_and_is_idempotent(pre, n, post):
    import build
    import numpy as np

    rate = 1000
    loud = np.full(n, 2000, np.int16)
    a = np.concatenate([np.zeros(pre, np.int16), loud, np.zeros(post, np.int16)])
    b = build.trim(a, rate)
    assert (np.abs(b) > 300).sum() == n
    assert len(b) <= n + int(0.05 * rate) + int(0.12 * rate)
    assert np.array_equal(build.trim(b, rate), b)


def _inputs_contract_mismatch(src: str) -> dict:
    """Keys documented for each result scene in the INPUTS comment against the scene function's parameters."""
    import ast
    import re

    lines = src.splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith("# INPUTS"))
    doc = " ".join(line[1:] for line in lines[i + 1:] if line.startswith("#   "))
    funcs = {n.name: [a.arg for a in n.args.args[1:]] for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    out = {}
    for key in ("frames", "planted", "sanity"):
        body = re.search(rf'"{key}":\s*\{{(.*?)\}}', doc).group(1)
        keys = set(re.findall(r'"(\w+)":', body))
        params = set(funcs[f"{key}_scene"])
        if keys != params:
            out[key] = (sorted(keys), sorted(params))
    return out


def test_result_scene_parameters_match_the_inputs_contract():
    # Bug (docs/buglog.md, commit 6960133): the contract said "label" but frames_scene took label_text,
    # so frames_scene(**inputs["frames"]) raised TypeError on a file that followed the contract.
    src = (Path(__file__).resolve().parents[1] / "video" / "scenes.py").read_text()
    assert _inputs_contract_mismatch(src) == {}
