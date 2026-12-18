"""Text to speech for the narration. CPU only.

Backends, in the order of OVERNIGHT_GUIDE.md section 8:
  kokoro : Kokoro-82M, local open weights, model files in $VQX_ARTIFACTS/tts
  say    : macOS `say -v Daniel`, converted to WAV with ffmpeg
  none   : no audio; the caller times subtitles at 2.5 words per second

Kokoro needs its own environment: torch 2.16 in the project env has no
torch.jit.script, and current transformers fails with old torch. KOKORO_CMD pins
a set that works (probe on 2026-12-19: first line 57 s with model load, then about
1 s for 4.5 s of audio on CPU). Usage:
  python video/tts.py <backend> jobs.json      # jobs.json: [[text, out.wav], ...]
"""

import os
import subprocess
import sys
import time
from pathlib import Path

EN_CORE_WEB_SM_URL = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
)
KOKORO_CMD = [
    "uv", "run", "--no-project", "--python", "3.12",
    "--with", "torch==2.6.*", "--with", "torchvision==0.21.*",
    "--with", "transformers==4.51.*", "--with", "kokoro==0.9.4",
    "--with", "soundfile", "--with", "numpy", "--with", EN_CORE_WEB_SM_URL,
    "python",
]
KOKORO_VOICE = "bm_daniel"  # British male; matches the `say -v Daniel` fallback.
KOKORO_SPEED = 1.15  # 1.0 reads the filled script at about 2.25 words per second: too slow for 4 minutes.
SAMPLE_RATE = 24000

_pipeline = None


def _kokoro(text: str, out: Path) -> None:
    global _pipeline
    tts_dir = Path(os.environ["VQX_ARTIFACTS"]) / "tts"
    os.environ.setdefault("HF_HOME", str(tts_dir / "hf"))
    import numpy as np
    import soundfile as sf
    from kokoro import KPipeline

    if _pipeline is None:
        _pipeline = KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M", device="cpu")
    chunks = [audio for _, _, audio in _pipeline(text, voice=KOKORO_VOICE, speed=KOKORO_SPEED)]
    sf.write(out, np.concatenate(chunks), SAMPLE_RATE)


def _say(text: str, out: Path) -> None:
    aiff = out.with_suffix(".aiff")
    subprocess.run(["say", "-v", "Daniel", "-o", str(aiff), text], check=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", str(SAMPLE_RATE), str(out)],
        check=True,
    )
    aiff.unlink()


BACKENDS = {"kokoro": _kokoro, "say": _say}


def synthesize(backend: str, text: str, out: Path) -> float:
    """Write `text` as WAV to `out`. Return the wall-clock seconds it took."""
    t0 = time.perf_counter()
    BACKENDS[backend](text, out)
    return time.perf_counter() - t0


def audio_seconds(path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(r.stdout.strip())


if __name__ == "__main__":
    import json

    backend, jobs = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    for text, out in jobs:
        took = synthesize(backend, text, Path(out))
        print(f"{backend}: {took:.2f} s wall, {audio_seconds(Path(out)):.2f} s audio -> {out}")
