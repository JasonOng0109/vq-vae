"""Build the video: voice, timings, Manim scenes, burned-in subtitles, one MP4.

Scaffold preview (scenes 1-4, no results needed):
  uv run --group video python video/build.py --voice kokoro --quality low
Full video, after video/fill.py (values.json) and video/export_frames.py (inputs.json):
  uv run --group video python video/build.py --all --voice kokoro --quality high

--voice: kokoro (Kokoro-82M, local), say (macOS), none (2.5 words per second).
The ffmpeg on this machine has no libass and no drawtext, so each subtitle line
is a PNG (white text on a grey box at 50% opacity, bottom centre) put on the
video with the ffmpeg overlay filter, one line at a time.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import narration as nr  # noqa: E402
import tts  # noqa: E402

BUILD = HERE / "build"
FINAL = HERE / "01-latent-nudges-explained.mp4"
PREVIEW = BUILD / "preview.mp4"
W, H = 1920, 1080
SCENE_CLASS = {"question": "QuestionScene", "parts": "PartsScene", "toy": "ToyScene", "snap": "SnapScene",
               "gates": "GatesScene", "frames": "FramesScene", "planted": "PlantedScene", "sanity": "SanityScene", "verdict": "VerdictScene"}
SCAFFOLD = ["question", "parts", "toy", "snap"]

FONT = "/System/Library/Fonts/Helvetica.ttc"
FONT_SIZE, PAD, BOTTOM, MAX_TEXT_W = 46, 16, 48, 1600
BOX_RGBA = (128, 128, 128, 128)  # grey, 50% opacity


def run(cmd: list, **kw):
    print("+", " ".join(map(str, cmd))[:200], flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def wrap(text: str, font, max_w: int = MAX_TEXT_W) -> list[str]:
    """Greedy word wrap so that each row fits in max_w pixels."""
    rows, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and font.getlength(trial) > max_w:
            rows.append(cur)
            cur = word
        else:
            cur = trial
    return rows + ([cur] if cur else [])


def subtitle_png(text: str, out: Path) -> None:
    font = ImageFont.truetype(FONT, FONT_SIZE)
    rows = wrap(text, font)
    line_h = int(FONT_SIZE * 1.25)
    text_w = max(int(font.getlength(r)) for r in rows)
    box_w, box_h = text_w + 2 * PAD, line_h * len(rows) + 2 * PAD
    x0, y0 = (W - box_w) // 2, H - BOTTOM - box_h
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=BOX_RGBA)
    for i, r in enumerate(rows):
        d.text((W // 2, y0 + PAD + i * line_h + line_h // 2), r, font=font, fill=(255, 255, 255, 255), anchor="mm")
    img.save(out)


def trim(a: np.ndarray, rate: int, level: int = 300, lead: float = 0.05, tail: float = 0.12) -> np.ndarray:
    """Cut silence: keep `lead` s before the first and `tail` s after the last sample above `level`. Idempotent."""
    loud = np.nonzero(np.abs(a.astype(np.int32)) > level)[0]
    if len(loud) == 0:
        return a
    return a[max(0, loud[0] - int(lead * rate)):loud[-1] + 1 + int(tail * rate)]


def trim_wav(path: Path) -> None:
    with wave.open(str(path)) as w:
        params, a = w.getparams(), np.frombuffer(w.readframes(w.getnframes()), np.int16)
    b = trim(a, params.framerate)
    if len(b) < len(a):
        with wave.open(str(path), "wb") as w:
            w.setparams(params)
            w.writeframes(b.tobytes())


def voice(lines: list[str], backend: str) -> tuple[list[float], list[Path] | None]:
    """Synthesize missing lines (cached by text). Return each line's duration and WAV path."""
    if backend == "none":
        return [nr.line_seconds(x) for x in lines], None
    audio_dir = BUILD / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    tag = f"@{tts.KOKORO_SPEED}" if backend == "kokoro" else ""
    paths = [audio_dir / f"{backend}_{hashlib.sha1((x + tag).encode()).hexdigest()[:12]}.wav" for x in lines]
    todo = [[x, str(p)] for x, p in zip(lines, paths) if not p.exists()]
    if todo and backend == "kokoro":
        jobs = BUILD / "tts_jobs.json"
        jobs.write_text(json.dumps(todo))
        run(tts.KOKORO_CMD + [HERE / "tts.py", "kokoro", jobs], env={**os.environ})
    elif todo:
        for x, p in todo:
            tts.synthesize(backend, x, Path(p))
    for p in paths:  # Kokoro adds about 0.24 s of silence before and 0.48 s after each line
        trim_wav(p)
    return [tts.audio_seconds(p) for p in paths], paths


def mix(paths: list[Path], starts: list[float], total: float, out: Path) -> None:
    """Place each line WAV at its start time in one mono track."""
    track = np.zeros(int(total * tts.SAMPLE_RATE) + 1, dtype=np.float64)
    for p, s in zip(paths, starts):
        with wave.open(str(p)) as w:
            assert w.getframerate() == tts.SAMPLE_RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, p
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
        i = int(round(s * tts.SAMPLE_RATE))
        x = x[: max(len(track) - i, 0)]
        track[i:i + len(x)] += x
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(tts.SAMPLE_RATE)
        w.writeframes(np.clip(track, -32768, 32767).astype(np.int16).tobytes())


def render(names: list[str], quality: str) -> list[Path]:
    flags = ["-ql"] if quality == "low" else ["-qh", "--fps", "30"]
    fps = 15 if quality == "low" else 30
    out = []
    for name in names:
        cls = SCENE_CLASS[name]
        run([sys.executable, "-m", "manim", *flags, "--disable_caching", "--media_dir", BUILD / "media",
             HERE / "scenes.py", cls])
        out.append(BUILD / "media" / "videos" / "scenes" / f"1080p{fps}" / f"{cls}.mp4")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", choices=["kokoro", "say", "none"], default="kokoro")
    ap.add_argument("--quality", choices=["low", "high"], default="low")
    ap.add_argument("--all", action="store_true",
                    help="all scenes; needs build/values.json (video/fill.py) and build/inputs.json")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    scenes, _ = nr.load()
    if not a.all:
        scenes = [s for s in scenes if s.name in SCAFFOLD]
    values = json.loads((BUILD / "values.json").read_text()) if a.all else {}
    lines = {s.name: [nr.fill(x, values) for x in s.lines] for s in scenes}
    BUILD.mkdir(exist_ok=True)

    flat = [x for s in scenes for x in lines[s.name]]
    durs, paths = voice(flat, a.voice)
    per_scene, k = {}, 0
    for s in scenes:
        n = len(lines[s.name])
        per_scene[s.name] = durs[k:k + n]
        k += n
    lay = nr.layout(per_scene)
    (BUILD / "timings.json").write_text(json.dumps(lay, indent=1))

    clips = render([s.name for s in scenes], a.quality)
    concat = BUILD / "concat.txt"
    concat.write_text("".join(f"file '{c}'\n" for c in clips))
    joined = BUILD / "scenes.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", concat, "-c", "copy", joined])

    starts, ends = [], []
    for s in scenes:
        t = lay[s.name]
        starts += [t["offset"] + b for b, _ in t["spans"]]
        ends += [t["offset"] + e for _, e in t["spans"]]
    total = sum(t["duration"] for t in lay.values())

    subs = BUILD / "subs"
    subs.mkdir(exist_ok=True)
    inputs, chain, prev = [], [], "0:v"
    for i, (x, b, e) in enumerate(zip(flat, starts, ends)):
        png = subs / f"{i:03d}.png"
        subtitle_png(x, png)
        inputs += ["-i", png]
        chain.append(f"[{prev}][{i + 1 + (paths is not None)}:v]overlay=enable='between(t,{b:.3f},{e:.3f})'[v{i}]")
        prev = f"v{i}"
    audio = []
    if paths is not None:
        wav = BUILD / "narration.wav"
        mix(paths, starts, total, wav)
        audio = ["-i", wav]
    out = a.out or (FINAL if a.all else PREVIEW)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", joined, *audio, *inputs,
           "-filter_complex", ";".join(chain), "-map", f"[{prev}]"]
    if audio:
        cmd += ["-map", "1:a", "-c:a", "aac", "-b:a", "128k"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-t", f"{total:.3f}", out]
    run(cmd)
    print(f"wrote {out} ({total:.1f} s, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
