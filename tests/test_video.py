"""Fast checks of the video scaffold. No rendering."""

import sys
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video"))
import narration as nr  # noqa: E402

SCENES, LISTED = nr.load()
LINES = [line for s in SCENES for line in s.lines]
CONTENT_ORDER = ["question", "parts", "toy", "snap", "frames", "planted", "sanity", "verdict"]


def test_scenes_in_guide_order():
    assert [s.name for s in SCENES] == CONTENT_ORDER
    assert [s.number for s in SCENES] == list(range(1, len(SCENES) + 1))


def test_every_scene_names_a_source():
    assert all(s.source for s in SCENES)


def test_every_line_has_at_most_20_words():
    long = [line for line in LINES if nr.word_count(line) > nr.MAX_WORDS]
    assert not long


def test_total_length_is_3_to_4_minutes():
    lay = nr.layout({s.name: [nr.line_seconds(x) for x in s.lines] for s in SCENES})
    seconds = sum(t["duration"] for t in lay.values())
    assert 180 <= seconds <= 240, seconds


def test_placeholders_used_equal_placeholders_listed():
    used = {p for line in LINES for p in nr.placeholders_in(line)}
    assert used == set(LISTED)
    assert len(LISTED) == len(set(LISTED))


def test_no_result_typed_by_hand():
    verdicts = ("SUPPORTED", "INCONCLUSIVE")
    assert not [line for line in LINES if any(v in line for v in verdicts)]


def test_fill_replaces_every_placeholder():
    values = {p: "X" for p in LISTED}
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


def test_every_subtitle_line_fits_on_one_row():
    import build
    from PIL import ImageFont

    font = ImageFont.truetype(build.FONT, build.FONT_SIZE)
    values = {p: "NOT SUPPORTED" if p.endswith("verdict") else "0.000" for p in LISTED}
    assert [x for x in LINES if len(build.wrap(nr.fill(x, values), font)) > 1] == []
