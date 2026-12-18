"""Manim scenes for video/01-latent-nudges-explained.mp4.

Render one scene (low quality check):
  uv run --with manim manim -ql --disable_caching video/scenes.py QuestionScene

Scenes 1-4 do not depend on results. Scenes 5-9 read video/build/values.json
(video/fill.py) and video/build/inputs.json (see the notes above GatesScene) and
are not rendered until those files exist.

Layout: 1920x1080, dark background. The bottom band (y < -2.7) is kept free
for the burned-in subtitles. Each scene waits for the start of its narration
lines (video/build/timings.json, else 2.5 words per second).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, Cross, DashedLine, Dot,
    FadeIn, FadeOut, GrowArrow, ImageMobject, Line, Polygon, Rectangle, RoundedRectangle,
    Scene, Square, Text, ValueTracker, VGroup, Write, always_redraw, config,
)
from manim.constants import RESAMPLING_ALGORITHMS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import narration as nr  # noqa: E402

config.pixel_width, config.pixel_height = 1920, 1080

BUILD = Path(__file__).resolve().parent / "build"
TIMINGS = BUILD / "timings.json"
INPUTS = Path(os.environ.get("VQX_VIDEO_INPUTS", BUILD / "inputs.json"))

BG = "#111418"
FG = "#E8E8E8"
DIM = "#8A8F98"
BLUE = "#58A6FF"
ORANGE = "#F0883E"
GREEN = "#56D364"
RED = "#F85149"
YELLOW = "#E3B341"
GREY = "#6E7681"


def scene_timing(name: str) -> tuple[list[tuple[float, float]], float]:
    """Line spans and total duration of a scene, from timings.json or from word counts."""
    if TIMINGS.exists():
        t = json.loads(TIMINGS.read_text()).get(name)
        if t:
            return [tuple(s) for s in t["spans"]], t["duration"]
    scenes, _ = nr.load()
    lines = next(s for s in scenes if s.name == name).lines
    t = nr.layout({name: [nr.line_seconds(x) for x in lines]})[name]
    return t["spans"], t["duration"]


def label(text: str, size: int = 28, colour: str = FG, **kw) -> Text:
    return Text(text, font_size=size, color=colour, **kw)


def illustration_tag() -> Text:
    return label("illustration", 26, YELLOW).to_corner(UP + RIGHT, buff=0.4)


def score_bar(tracker: ValueTracker, height: float = 3.0, title: str = "f score") -> VGroup:
    """Vertical bar for a value in [0, 1] with a mark at the 0.5 decision threshold."""
    frame = Rectangle(width=0.5, height=height, color=DIM, stroke_width=2)
    fill = always_redraw(lambda: Rectangle(
        width=0.5, height=max(tracker.get_value(), 1e-3) * height, stroke_width=0,
        fill_color=ORANGE if tracker.get_value() >= 0.5 else BLUE, fill_opacity=0.9,
    ).align_to(frame, DOWN).align_to(frame, LEFT))
    mark = DashedLine(frame.get_left() + LEFT * 0.15, frame.get_right() + RIGHT * 0.15, color=FG)
    mark_lbl = label("0.5", 22, DIM).next_to(mark, RIGHT, buff=0.1)
    value = always_redraw(lambda: label(f"{tracker.get_value():.2f}", 26).next_to(frame, DOWN, buff=0.15))
    head = label(title, 24, DIM).next_to(frame, UP, buff=0.15)
    return VGroup(frame, fill, mark, mark_lbl, value, head)


def image(path: str, height: float) -> ImageMobject:
    img = ImageMobject(path).set_height(height)
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return img


class NarratedScene(Scene):
    key = ""  # scene name in script.md

    def setup(self):
        self.camera.background_color = BG
        scenes, _ = nr.load()
        info = next(s for s in scenes if s.name == self.key)
        self.spans, self.total = scene_timing(self.key)
        title = label(f"{info.number}. {self.key}", 30, DIM).to_corner(UP + LEFT, buff=0.4)
        source = label(f"Source: {info.source}", 20, GREY).next_to(title, DOWN, aligned_edge=LEFT, buff=0.12)
        if source.width > 9.0:
            source.scale_to_fit_width(9.0).next_to(title, DOWN, aligned_edge=LEFT, buff=0.12)
        self.add(title, source)

    def until(self, i: int):
        """Wait for the start of narration line i."""
        dt = self.spans[i][0] - self.renderer.time
        if dt > 1e-3:
            self.wait(dt)

    def finish(self):
        dt = self.total - self.renderer.time
        if dt > 1e-3:
            self.wait(dt)

    def caption(self, old, text: str, y: float = -2.2, colour: str = FG):
        """Replace the one caption on screen."""
        new = label(text, 30, colour).move_to([0, y, 0])
        self.play(*([FadeOut(old)] if old else []), FadeIn(new), run_time=0.5)
        return new


# ---------- Scene 1: question (result-independent) ----------

def chest_icon() -> VGroup:
    """Schematic X-ray: a dark rounded square with two light lung shapes."""
    body = RoundedRectangle(corner_radius=0.2, width=2.4, height=2.4, color=DIM,
                            fill_color="#1E232A", fill_opacity=1)
    lungs = VGroup(*[Circle(radius=0.55, color=FG, fill_color=FG, fill_opacity=0.35, stroke_width=0)
                     .stretch(1.5, 1).shift(dx * RIGHT) for dx in (-0.55, 0.55)])
    return VGroup(body, lungs)


class QuestionScene(NarratedScene):
    key = "question"

    def construct(self):
        xray = chest_icon().move_to([-4.2, 0.4, 0])
        xlbl = label("chest X-ray (schematic)", 22, DIM).next_to(xray, DOWN, buff=0.15)
        f = RoundedRectangle(corner_radius=0.15, width=1.6, height=1.2, color=FG).move_to([0, 0.4, 0])
        flbl = label("f", 40).move_to(f)
        a1 = Arrow(xray.get_right(), f.get_left(), color=FG, buff=0.15)
        p = ValueTracker(0.72)
        bar = score_bar(p, 2.4, "P(pneumonia)").move_to([3.8, 0.4, 0])
        a2 = Arrow(f.get_right(), bar[0].get_left() + LEFT * 0.2, color=FG, buff=0.15)
        tag = illustration_tag()
        diagram = VGroup(xray, xlbl, a1, f, flbl, a2)
        self.until(0)
        self.play(FadeIn(xray), FadeIn(xlbl), run_time=0.6)
        self.play(GrowArrow(a1), Create(f), Write(flbl), run_time=0.8)
        self.play(GrowArrow(a2), FadeIn(bar), FadeIn(tag), run_time=0.8)
        self.until(1)
        q = label("Which parts of the image change the score?", 40).move_to([0, -2.0, 0])
        self.play(FadeIn(q), run_time=0.6)
        self.until(2)
        idea = label("Idea: change the image a little, keep it realistic.", 36).move_to(q)
        self.play(FadeOut(q), FadeIn(idea), run_time=0.5)
        glow = xray[1].copy().set_fill(ORANGE, opacity=0.35)
        self.play(FadeIn(glow), p.animate.set_value(0.38), run_time=1.5)
        self.play(FadeOut(glow), p.animate.set_value(0.72), run_time=1.0)
        self.until(3)
        self.play(FadeOut(VGroup(diagram, bar, idea, tag)), run_time=0.5)
        claim = label("An empirical test, not a proof.", 44)
        self.play(Write(claim), run_time=1.0)
        self.finish()


# ---------- Scene 2: parts (result-independent) ----------

def trapezoid(narrow_right: bool, colour: str) -> VGroup:
    w, h1, h2 = 1.0, 1.6, 0.8
    l, r = (h1, h2) if narrow_right else (h2, h1)
    return Polygon([-w / 2, l / 2, 0], [w / 2, r / 2, 0], [w / 2, -r / 2, 0], [-w / 2, -l / 2, 0],
                   color=colour, fill_color=colour, fill_opacity=0.15)


def latent_grid(n: int = 16, size: float = 1.2, seed: int = 0) -> VGroup:
    rng = np.random.default_rng(seed)
    cell = size / n
    return VGroup(*[Square(cell, stroke_width=0, fill_color=BLUE, fill_opacity=float(rng.uniform(0.15, 0.9)))
                    .move_to([(j - n / 2 + 0.5) * cell, (n / 2 - i - 0.5) * cell, 0])
                    for i in range(n) for j in range(n)])


class PartsScene(NarratedScene):
    key = "parts"

    def construct(self):
        y = 0.5
        xs = [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]
        x_in = chest_icon().scale(0.5).move_to([xs[0], y, 0])
        enc = VGroup(trapezoid(True, BLUE), label("E", 34)).move_to([xs[1], y, 0])
        grid = latent_grid().move_to([xs[2], y, 0])
        quant = VGroup(Square(1.1, color=YELLOW, fill_color=YELLOW, fill_opacity=0.15), label("Q", 34)).move_to([xs[3], y, 0])
        dec = VGroup(trapezoid(False, BLUE), label("D", 34)).move_to([xs[4], y, 0])
        x0 = chest_icon().scale(0.5).move_to([xs[5], y, 0])
        clf = VGroup(RoundedRectangle(corner_radius=0.12, width=1.0, height=1.0, color=ORANGE,
                                      fill_color=ORANGE, fill_opacity=0.15), label("f", 34)).move_to([xs[6], y, 0])
        names = [label(t, 22, DIM).next_to(m, DOWN, buff=0.2) for t, m in
                 [("x", x_in), ("encoder", enc), ("latent z", grid), ("quantizer", quant),
                  ("decoder", dec), ("x0", x0), ("classifier", clf)]]
        items = [x_in, enc, grid, quant, dec, x0, clf]
        arrows = [Arrow(a.get_right(), b.get_left(), buff=0.1, color=DIM, stroke_width=3,
                        max_tip_length_to_length_ratio=0.3) for a, b in zip(items, items[1:])]
        book = VGroup(*[Rectangle(width=0.9, height=0.07, stroke_width=0, fill_color=YELLOW,
                                  fill_opacity=0.3 + 0.07 * (k % 9)) for k in range(12)]).arrange(DOWN, buff=0.04)
        book.next_to(quant, UP, buff=0.5)
        book_lbl = label("codebook", 22, YELLOW).next_to(book, UP, buff=0.1)
        lock = label("frozen", 24, ORANGE).next_to(clf, UP, buff=0.3)

        cap = None
        self.until(0)
        self.play(FadeIn(x_in), FadeIn(names[0]), GrowArrow(arrows[0]), FadeIn(enc), FadeIn(names[1]), run_time=0.8)
        self.play(GrowArrow(arrows[1]), FadeIn(grid), FadeIn(names[2]), run_time=0.8)
        cap = self.caption(cap, "latent: a 16 x 16 grid of vectors, not one point")
        self.until(1)
        self.play(GrowArrow(arrows[2]), FadeIn(quant), FadeIn(names[3]), run_time=0.8)
        cap = self.caption(cap, "Q: each vector -> nearest codebook row")
        self.until(2)
        self.play(FadeIn(book), FadeIn(book_lbl), run_time=0.8)
        cap = self.caption(cap, "codebook: 256 rows, learned from images only (no labels)")
        self.until(3)
        self.play(GrowArrow(arrows[3]), FadeIn(dec), FadeIn(names[4]), GrowArrow(arrows[4]), FadeIn(x0),
                  FadeIn(names[5]), run_time=0.8)
        cap = self.caption(cap, "D: latent -> image. x0 = D(E(x)) is the reconstruction")
        self.until(4)
        self.play(GrowArrow(arrows[5]), FadeIn(clf), FadeIn(names[6]), run_time=0.8)
        cap = self.caption(cap, "f: probability of pneumonia")
        self.until(5)
        self.play(FadeIn(lock), clf[0].animate.set_stroke(width=6), run_time=0.6)
        cap = self.caption(cap, "f is trained first, then frozen")
        self.finish()


# ---------- Scene 3: toy latent plane (result-independent, illustration) ----------

TOY_A = np.array([-3.6, -0.9, 0.0])   # centre of "normal"
TOY_B = np.array([1.2, 1.1, 0.0])     # centre of "pneumonia"
TOY_W = np.array([0.45, 0.89, 0.0])   # toy classifier weight: gradient direction
TOY_START = np.array([-3.2, -1.3, 0.0])
TOY_RAND = np.array([-0.62, 0.78, 0.0])


def toy_f(p: np.ndarray) -> float:
    mid = (TOY_A + TOY_B) / 2
    return float(1 / (1 + np.exp(-2.2 * np.dot(TOY_W, p - mid))))


class ToyScene(NarratedScene):
    key = "toy"

    def construct(self):
        rng = np.random.default_rng(0)
        tag = illustration_tag()
        proj = label("2-D projection of a 16 x 16 latent grid", 22, YELLOW).next_to(tag, DOWN, aligned_edge=RIGHT)
        blue = VGroup(*[Dot(TOY_A + np.r_[rng.normal(0, 0.55, 2), 0], radius=0.05, color=BLUE) for _ in range(45)])
        orange = VGroup(*[Dot(TOY_B + np.r_[rng.normal(0, 0.55, 2), 0], radius=0.05, color=ORANGE) for _ in range(45)])
        legend = VGroup(label("normal", 24, BLUE), label("pneumonia", 24, ORANGE)).arrange(RIGHT, buff=0.5)
        legend.move_to([-1.2, -2.3, 0])

        self.until(0)
        self.play(FadeIn(tag), FadeIn(proj), run_time=0.6)
        self.until(1)
        self.play(FadeIn(blue, lag_ratio=0.02), FadeIn(orange, lag_ratio=0.02), FadeIn(legend), run_time=1.2)
        self.until(2)
        start = Dot(TOY_START, radius=0.1, color=FG)
        start_lbl = label("z = E(x)", 24).next_to(start, DOWN, buff=0.35)
        self.play(FadeIn(start, scale=2), FadeIn(start_lbl), run_time=0.6)

        L = 2.4
        names = {}
        self.until(3)
        g = Arrow(TOY_START, TOY_START + L * TOY_W, buff=0, color=GREEN, stroke_width=6)
        names["g"] = label("gradient", 26, GREEN).next_to(g.get_end(), LEFT, buff=0.15)
        names["g"].add_background_rectangle(color=BG, opacity=0.9).set_z_index(2)
        mid = (TOY_A + TOY_B) / 2
        perp = np.array([-TOY_W[1], TOY_W[0], 0])
        boundary = DashedLine(mid - 2.6 * perp, mid + 2.6 * perp, color=DIM)
        b_lbl = label("toy f = 0.5", 20, DIM).next_to(boundary.get_end(), UP, buff=0.05)
        self.play(GrowArrow(g), FadeIn(names["g"]), Create(boundary), FadeIn(b_lbl), run_time=1.0)
        self.until(4)
        ca, cb = Cross(scale_factor=0.12, stroke_color=FG).move_to(TOY_A), Cross(scale_factor=0.12, stroke_color=FG).move_to(TOY_B)
        joint = DashedLine(TOY_A, TOY_B, color=FG, stroke_width=2)
        u = (TOY_B - TOY_A) / np.linalg.norm(TOY_B - TOY_A)
        c = Arrow(TOY_START, TOY_START + L * u, buff=0, color=FG, stroke_width=6)
        names["c"] = label("centroid", 26).next_to(c.get_end(), RIGHT, buff=0.1)
        self.play(FadeIn(ca), FadeIn(cb), Create(joint), run_time=0.8)
        self.play(GrowArrow(c), FadeIn(names["c"]), run_time=0.8)
        self.until(6)
        r = Arrow(TOY_START, TOY_START + L * TOY_RAND, buff=0, color=GREY, stroke_width=6)
        names["r"] = label("random", 26, GREY).next_to(r.get_end(), LEFT, buff=0.1)
        self.play(GrowArrow(r), FadeIn(names["r"]), run_time=0.8)

        self.until(7)
        p = ValueTracker(toy_f(TOY_START))
        bar = score_bar(p, 2.6, "toy f").move_to([5.4, -0.2, 0])
        mover = Dot(TOY_START, radius=0.1, color=GREEN)
        self.play(FadeIn(bar), FadeIn(mover), run_time=0.5)
        end = TOY_START + 1.25 * L * TOY_W
        lam = ValueTracker(0.0)
        mover.add_updater(lambda m: m.move_to(TOY_START + lam.get_value() * (end - TOY_START)))
        p.add_updater(lambda t: t.set_value(toy_f(TOY_START + lam.get_value() * (end - TOY_START))))
        self.add(p)
        self.play(lam.animate.set_value(1.0), run_time=max(1.0, min(3.0, self.total - self.renderer.time - 0.1)))
        p.clear_updaters()
        mover.clear_updaters()
        self.finish()


# ---------- Scene 4: codebook snap-back (result-independent, illustration) ----------

SNAP_STEP = 0.95
SNAP_ORIGIN = np.array([-5.4, -1.425, 0.0])
SNAP_COLS, SNAP_ROWS = 5, 4


def code_points() -> np.ndarray:
    return np.array([SNAP_ORIGIN + [c * SNAP_STEP, r * SNAP_STEP, 0]
                     for r in range(SNAP_ROWS) for c in range(SNAP_COLS)])


def nearest(points: np.ndarray, p: np.ndarray) -> int:
    return int(np.argmin(np.linalg.norm(points - p, axis=1)))


class SnapScene(NarratedScene):
    key = "snap"

    def construct(self):
        pts = code_points()
        tag = illustration_tag()
        lo = SNAP_ORIGIN - SNAP_STEP / 2
        hi = SNAP_ORIGIN + [(SNAP_COLS - 0.5) * SNAP_STEP, (SNAP_ROWS - 0.5) * SNAP_STEP, 0]
        cells = VGroup(
            *[Line([lo[0] + k * SNAP_STEP, lo[1], 0], [lo[0] + k * SNAP_STEP, hi[1], 0], color=GREY, stroke_width=1)
              for k in range(SNAP_COLS + 1)],
            *[Line([lo[0], lo[1] + k * SNAP_STEP, 0], [hi[0], lo[1] + k * SNAP_STEP, 0], color=GREY, stroke_width=1)
              for k in range(SNAP_ROWS + 1)])
        codes = VGroup(*[Dot(p, radius=0.07, color=YELLOW) for p in pts])
        codes_lbl = label("codebook rows (yellow), cells of the nearest row", 22, YELLOW).next_to(cells, UP, buff=0.15)

        self.until(0)
        self.play(FadeIn(tag), Create(cells), FadeIn(codes, lag_ratio=0.05), FadeIn(codes_lbl), run_time=1.2)

        z = pts[6] + np.array([0.25, 0.15, 0])
        u = np.array([0.94, 0.34, 0])
        zdot = Dot(z, radius=0.09, color=FG)
        ring = always_redraw(lambda: Circle(radius=0.2, color=GREEN, stroke_width=4)
                             .move_to(pts[nearest(pts, zdot.get_center())]))
        z_lbl = label("z_e", 24).next_to(zdot, UP + RIGHT, buff=0.05)
        z_lbl.add_updater(lambda m: m.next_to(zdot, UP + RIGHT, buff=0.05))
        self.play(FadeIn(zdot), FadeIn(z_lbl), Create(ring), run_time=0.6)

        # staircase of a toy score along the nudge path (illustration)
        lams = np.linspace(0, 3.2, 161)
        idx = np.array([nearest(pts, z + l * u) for l in lams])
        level = {k: v for v, k in enumerate(dict.fromkeys(idx))}
        ys = np.array([level[k] for k in idx]) / max(len(level) - 1, 1)
        ox, oy, w, h = 1.6, -1.6, 4.4, 2.6
        axes = VGroup(Arrow([ox, oy, 0], [ox + w + 0.3, oy, 0], buff=0, color=DIM, stroke_width=3),
                      Arrow([ox, oy, 0], [ox, oy + h + 0.3, 0], buff=0, color=DIM, stroke_width=3))
        ax_lbl = VGroup(label("nudge size", 22, DIM).next_to(axes[0], DOWN, buff=0.1),
                        label("image change", 22, DIM).next_to(axes[1], UP, buff=0.1))
        stair = VGroup(*[Line([ox + w * lams[i] / lams[-1], oy + h * ys[i], 0],
                              [ox + w * lams[i + 1] / lams[-1], oy + h * ys[i + 1], 0], color=GREEN, stroke_width=4)
                         for i in range(len(lams) - 1)])

        cap = self.caption(None, "small nudge -> same code -> same image", y=-2.5)
        small = 0.3
        self.play(zdot.animate.move_to(z + small * u), run_time=1.2)
        self.play(zdot.animate.move_to(z), run_time=0.6)
        self.until(1)
        cap = self.caption(cap, "large nudge -> new code -> the image changes in steps", y=-2.5)
        self.play(FadeIn(axes), FadeIn(ax_lbl), run_time=0.5)
        lam = ValueTracker(0.0)
        zdot.add_updater(lambda m: m.move_to(z + lam.get_value() * u))
        self.play(lam.animate.set_value(lams[-1]), Create(stair), run_time=3.0)
        zdot.clear_updaters()

        self.until(2)
        self.play(*[FadeOut(m) for m in (cells, codes, codes_lbl, zdot, z_lbl, ring, axes, ax_lbl, stair, cap, tag)],
                  run_time=0.6)
        v = json.loads(VALUES.read_text()) if VALUES.exists() else {}
        rule = label("pre-registered test: 21 steps from 0 to L2 6.4", 30, DIM).move_to([0, 1.6, 0])
        verdict = label("prediction 'V1 is a staircase': recorded as wrong", 32, RED).next_to(rule, DOWN, buff=0.3)
        self.play(FadeIn(rule), FadeIn(verdict), run_time=0.6)
        self.until(3)
        tag2 = label(f"not pre-registered, {v.get('S.seeds', '')}", 26, YELLOW).to_corner(UP + RIGHT, buff=0.4)
        if "S.v1_identical" in v:
            fine = [label("finer grid: 201 steps from 0 to L2 0.4, planted data, V1, d_grad", 26, DIM),
                    label(f"identical consecutive decodes: {v['S.v1_identical']}", 32),
                    label(f"median first change: step {v['S.v1_first_change']} of 200", 32)]
        else:
            fine = [label("a finer grid is needed to decide", 32, YELLOW)]
        VGroup(*fine).arrange(DOWN, buff=0.3).move_to([0, -0.7, 0])
        if len(fine) == 1:  # no fine-grid values: nothing on screen is "not pre-registered"
            tag2 = VGroup()
        self.play(FadeIn(tag2), FadeIn(fine[0]), *([FadeIn(fine[1])] if len(fine) > 1 else []), run_time=0.6)
        if len(fine) > 2:
            self.until(4)
            self.play(FadeIn(fine[2]), run_time=0.5)
        self.until(6)
        self.play(*[FadeOut(m) for m in (rule, verdict, tag2, *fine)], run_time=0.5)
        head = label("Four variants", 40).move_to([0, 2.2, 0])
        note = label("results for V1, V2, V3: measured on planted data only (gate G2)", 24, YELLOW).next_to(head, DOWN, buff=0.2)
        self.play(FadeIn(head), FadeIn(note), run_time=0.5)
        rows = [("V1 requant", "nudge z_e  ->  Q  ->  D"),
                ("V2 bypass", "nudge z_e  ->  D  (no Q)"),
                ("V3 post", "Q  ->  nudge z_q  ->  D"),
                ("AE", "no codebook: nudge z  ->  D")]
        for i, (name, path) in enumerate(rows):
            self.until(7 + i)
            row = VGroup(label(name, 32, YELLOW), label(path, 32)).arrange(RIGHT, buff=0.6)
            row.move_to([0, 0.6 - 0.8 * i, 0])
            row.shift((-4.8 - row[0].get_left()[0]) * RIGHT)
            row[1].shift((-1.4 - row[1].get_left()[0]) * RIGHT)
            self.play(FadeIn(row, shift=0.2 * RIGHT), run_time=0.5)
        self.finish()


# ---------- Scenes 5-9: result-dependent ----------
#
# VALUES (video/build/values.json) is written by video/fill.py from results/*.json.
# INPUTS (video/build/inputs.json) is written by video/export_frames.py from the checkpoints (seed 0, CPU). Each
# scene class adds "stats" ([[name, value_str], ...], from values.json) before it calls the scene function:
#   "frames":  {"model": "AE", "data": "real", "frames": [png, ...], "diffs": [png, ...],
#               "scores": [float, ...], "levels": [float, ...], "stats": [...]}   # stat rows from line 2
#   "planted": {"model": "VQ-VAE", "data": "planted", "normal": png, "planted": png, "mask": png, "diff": png,
#               "diff_mass_this_image": float, "stats": [...]}                      # stat rows from line 4
#   "sanity":  {"map_trained": png, "map_random": png, "rho_this_image": float, "stats": [...]}  # rows from line 3
# narration.frame_label() refuses a VQ-VAE nudge on real X-rays (gate G2 failed).

VALUES = Path(os.environ.get("VQX_VIDEO_VALUES", BUILD / "values.json"))


def load_json(path: Path, what: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: scene '{what}' needs results (see the notes in scenes.py)")
    return json.loads(path.read_text())


def load_inputs(name: str) -> dict:
    return load_json(INPUTS, name)[name]


def colour_for(text: str) -> str:
    t = str(text).upper()
    for prefix, colour in (("NOT SUPPORTED", RED), ("FAIL", RED), ("SUPPORTED", GREEN), ("PASS", GREEN),
                           ("INCONCLUSIVE", YELLOW), ("MIXED", YELLOW), ("ALL THREE INCONCLUSIVE", YELLOW)):
        if t.startswith(prefix):
            return colour
    return FG


def stat_rows(scene: NarratedScene, stats: list, first_line: int, y0: float = 1.6):
    """Show one stat row per narration line, from `first_line` on."""
    for i, (name, value) in enumerate(stats):
        scene.until(min(first_line + i, len(scene.spans) - 1))
        y = y0 - 0.7 * i
        row = VGroup(label(name, 32, DIM).move_to([-0.3, y, 0], aligned_edge=RIGHT),
                     label(str(value), 36, colour_for(value)).move_to([0.3, y, 0], aligned_edge=LEFT))
        scene.play(FadeIn(row, shift=0.2 * UP), run_time=0.5)


def model_tag(model: str, data: str) -> Text:
    return label(nr.frame_label(model, data), 26, YELLOW).to_corner(UP + RIGHT, buff=0.4)


def gates_scene(scene: NarratedScene, v: dict):
    """G2 fidelity per model, the pass mark, and what the failed gate stopped."""
    scene.until(0)
    four = VGroup(*[label(t, 30) for t in ("G1 classifier", "G2 fidelity", "G3 codebook", "G4 leakage")])
    four.arrange(RIGHT, buff=0.8).move_to([0, 1.8, 0])
    auc = label(f"AUC {v['G1.auc']}", 22, DIM).next_to(four[0], DOWN, buff=0.15)
    scene.play(FadeIn(four, lag_ratio=0.2), FadeIn(auc), run_time=0.8)
    scene.until(1)
    q = label("f(x)  vs  f(D(E(x))): same decision?", 36).move_to([0, 0.6, 0])
    scene.play(four.animate.set_opacity(0.35), four[1].animate.set_opacity(1).set_color(YELLOW), FadeOut(auc), FadeIn(q),
               run_time=0.6)
    scene.until(2)
    mark = label(f"pass mark: agreement on {v['G2.threshold']} of test images", 28, DIM).next_to(q, DOWN, buff=0.4)
    scene.play(FadeIn(mark), run_time=0.5)
    scene.play(FadeOut(q), mark.animate.move_to([0, 0.9, 0]), run_time=0.5)
    rows = VGroup()
    names = dict(nr.GATE_MODELS)
    for k, (m, line) in enumerate([("ae", 3), ("vqvae", 4), ("vqvae_syn", 5), ("ae_syn", 5)]):
        scene.until(line)
        y, name = 0.1 - 0.6 * k, names[m]
        res = v[f"G2.{m}_result"]
        row = VGroup(label(name, 28, DIM).move_to([-1.0, y, 0], aligned_edge=RIGHT),
                     label(v[f"G2.{m}_agreement"], 28).move_to([-0.6, y, 0], aligned_edge=LEFT),
                     label(res, 28, colour_for(res)).move_to([3.6, y, 0], aligned_edge=LEFT))
        rows.add(row)
        scene.play(FadeIn(row, shift=0.2 * UP), run_time=0.5)
    scene.until(6)
    scene.play(FadeOut(VGroup(four, mark, rows)), run_time=0.5)
    out = [(6, "Real X-ray test of V1, V2, V3: not run", RED),
           (7, "A result, not an excuse. No threshold changed.", FG),
           (8, "Continue: AE on real X-rays, all models on planted data", FG)]
    for k, (line, text, colour) in enumerate(out):
        scene.until(line)
        scene.play(FadeIn(label(text, 32, colour).move_to([0, 1.0 - 0.9 * k, 0]), shift=0.2 * UP), run_time=0.5)
    scene.finish()


def frames_scene(scene: NarratedScene, model: str, data: str, frames: list, diffs: list, scores: list, stats: list,
                 levels: list):
    """Real x_lambda frames (left), difference maps (right), f score as a moving bar."""
    tag = model_tag(model, data)
    p = ValueTracker(scores[0])
    bar = score_bar(p, 3.0, "f(x_lambda)").move_to([5.3, 0.2, 0])
    heads = VGroup(label("x_lambda", 26, DIM).move_to([-3.4, 2.4, 0]), label("|x_lambda - x0|", 26, DIM).move_to([1.4, 2.4, 0]))
    scene.until(0)
    cur = [image(frames[0], 4.0).move_to([-3.4, 0.2, 0]), image(diffs[0], 4.0).move_to([1.4, 0.2, 0])]
    scene.play(FadeIn(cur[0]), FadeIn(cur[1]), FadeIn(bar), FadeIn(heads), FadeIn(tag), run_time=0.6)
    loop_end = scene.spans[min(1, len(scene.spans) - 1)][1]
    dt = max((loop_end - scene.renderer.time) / max(len(frames), 1), 1 / 15)
    lvl = label("L2 = 0.0", 24, DIM).move_to([-3.4, -2.1, 0])
    scene.add(lvl)
    for fr, df, s, l2 in zip(frames, diffs, scores, levels):
        new = [image(fr, 4.0).move_to(cur[0]), image(df, 4.0).move_to(cur[1]),
               label(f"L2 = {l2:.1f}", 24, DIM).move_to(lvl)]
        scene.remove(*cur, lvl)
        scene.add(*new)
        cur, lvl = new[:2], new[2]
        scene.play(p.animate.set_value(s), run_time=dt)
    cur.append(lvl)
    scene.until(min(2, len(scene.spans) - 1))
    scene.play(FadeOut(VGroup(bar, heads)), *[FadeOut(c) for c in cur], run_time=0.5)
    stat_rows(scene, stats, 2)
    scene.finish()


def planted_scene(scene: NarratedScene, model: str, data: str, normal: str, planted: str, mask: str, diff: str,
                  stats: list, diff_mass_this_image: float):
    tag = model_tag(model, data)
    panels = [(normal, "normal"), (planted, "planted square"), (mask, "mask (truth)"), (diff, "difference map")]
    xs = [-4.8, -1.6, 1.6, 4.8]
    shown = []
    for k, (path, name), x in zip((0, 1, 1, 2), panels, xs):
        scene.until(min(k, len(scene.spans) - 1))
        img = image(path, 2.6).move_to([x, 0.6, 0])
        txt = label(name, 24, DIM).next_to(img, DOWN, buff=0.15)
        scene.play(FadeIn(img), FadeIn(txt), *([FadeIn(tag)] if k == 2 else []), run_time=0.5)
        shown += [img, txt]
    scene.until(min(3, len(scene.spans) - 1))
    m = label(f"mass inside the square, this image: {diff_mass_this_image:.3f}  (pass mark: 0.5)", 26)
    m.move_to([0, -1.5, 0])
    scene.play(FadeIn(m), run_time=0.5)
    shown.append(m)
    scene.until(min(4, len(scene.spans) - 1))
    scene.play(*[FadeOut(m) for m in shown], run_time=0.5)
    stat_rows(scene, stats, 4)
    scene.finish()


def sanity_scene(scene: NarratedScene, map_trained: str, map_random: str, stats: list, rho_this_image: float):
    a = image(map_trained, 3.6).move_to([-2.6, 0.5, 0])
    b = image(map_random, 3.6).move_to([2.6, 0.5, 0])
    la = label("trained f", 26, DIM).next_to(a, DOWN, buff=0.15)
    lb = label("f with random weights", 26, DIM).next_to(b, DOWN, buff=0.15)
    scene.until(0)
    scene.play(FadeIn(a), FadeIn(la), run_time=0.5)
    scene.until(1)
    scene.play(FadeIn(b), FadeIn(lb), run_time=0.5)
    scene.until(2)
    r = label(f"AE, real chest X-ray, this image: rho = {rho_this_image:.2f}  (pass mark: median below 0.3)", 24)
    r.move_to([0, -1.9, 0])
    scene.play(FadeIn(r), run_time=0.5)
    scene.until(min(3, len(scene.spans) - 1))
    scene.play(*[FadeOut(m) for m in (a, b, la, lb, r)], run_time=0.5)
    stat_rows(scene, stats, 3)
    scene.finish()


def verdict_scene(scene: NarratedScene, v: dict):
    """Verdict table from values.json. Failures have the same size and position as passes."""
    scene.until(0)
    xs = [-6.9, -6.3, -4.2, -0.6, 3.2]
    head = VGroup(*[label(name, 22, DIM).move_to([x, 2.5, 0], aligned_edge=LEFT)
                    for (_, name), x in zip(nr.TABLE_COLS, xs[2:])])
    lines = VGroup(head)
    for i, (rid, name) in enumerate(nr.TABLE_ROWS):
        y = 2.0 - 0.5 * i
        cells = [label(rid, 22, DIM), label(name, 22)] + [label(v[f"{rid}.{c}"], 22, colour_for(v[f"{rid}.{c}"]))
                                                          for c, _ in nr.TABLE_COLS]
        for c, x in zip(cells, xs):
            c.move_to([x, y, 0], aligned_edge=LEFT)
        lines.add(VGroup(*cells))
    scene.play(FadeIn(lines, lag_ratio=0.1), run_time=2.0)
    scene.until(len(scene.spans) - 1)
    end = VGroup(label("Not for clinical use.", 44),
                 label("64x64 images, one data source, no clinician review.", 34, DIM)).arrange(DOWN, buff=0.4)
    scene.play(FadeOut(lines), FadeIn(end), run_time=0.8)
    scene.finish()


class GatesScene(NarratedScene):
    key = "gates"

    def construct(self):
        gates_scene(self, load_json(VALUES, self.key))


class FramesScene(NarratedScene):
    key = "frames"

    def construct(self):
        v, inp = load_json(VALUES, self.key), dict(load_inputs(self.key))
        inp["stats"] = [["flip rate, gradient", v["H1.ae_flip_grad"]],
                        ["flip rate, random control", v["H1.ae_flip_rand"]],
                        ["pass mark, control", "at most " + v["H1.rand_max"]],
                        ["H1 effect, AE real", v["H1.ae_real"]],
                        ["H5 plausibility, AE real", v["H5.ae_real"]]]
        frames_scene(self, **inp)


class PlantedScene(NarratedScene):
    key = "planted"

    def construct(self):
        v, inp = load_json(VALUES, self.key), dict(load_inputs(self.key))
        inp["stats"] = [["mass inside, gradient (V3)", v["H2.mass_grad"]],
                        ["vanilla gradient", v["H2.vg_mass"]],
                        ["Integrated Gradients", v["H2.ig_mass"]],
                        ["H2, every variant", v["H2.verdict_all"].split(",")[0]]]
        planted_scene(self, **inp)


class SanityScene(NarratedScene):
    key = "sanity"

    def construct(self):
        v, inp = load_json(VALUES, self.key), dict(load_inputs(self.key))
        inp["stats"] = [["median rho, gradient, AE real", v["H3.ae_median_grad"]],
                        ["median rho, gradient, VQ planted", v["H3.vq_median_grad"]],
                        ["centroid and random", "do not use f"],
                        ["their value near 1", "true by construction"]]
        sanity_scene(self, **inp)


class VerdictScene(NarratedScene):
    key = "verdict"

    def construct(self):
        verdict_scene(self, load_json(VALUES, self.key))
